"""
test_metrics.py
---------------
Unit tests for FormAnalyzer and GravityCalculator.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.form_analyzer import (
    BaselineStats,
    FormAnalyzer,
    FormAnalyzerConfig,
    _consecutive_true_streak,
)
from src.gravity_calculator import (
    GravityCalculator,
    GravityConfig,
    GravityWeights,
    GravityColumns,
    PlayerGravityResult,
    normalise_series,
    score_to_tier,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_game_log(pts_values: list[float]) -> pd.DataFrame:
    """Build a minimal game log DataFrame from a list of PTS values."""
    n = len(pts_values)
    dates = pd.date_range("2024-10-22", periods=n, freq="2D")
    return pd.DataFrame(
        {
            "GAME_DATE": dates,
            "PTS": pts_values,
            "TS_PCT": [0.55] * n,
            "EFG_PCT": [0.50] * n,
            "PER_PROXY": [1.0] * n,
        }
    )


@pytest.fixture()
def stable_log() -> pd.DataFrame:
    """20-game log with consistent 25 PTS per game — no slumps."""
    return _make_game_log([25.0] * 20)


@pytest.fixture()
def slump_log() -> pd.DataFrame:
    """20-game log: 10 average games then 10 very poor games."""
    good = [25.0] * 10
    poor = [5.0] * 10          # well below any reasonable threshold
    return _make_game_log(good + poor)


# ---------------------------------------------------------------------------
# _consecutive_true_streak
# ---------------------------------------------------------------------------

class TestConsecutiveTrueStreak:
    def test_all_false(self) -> None:
        s = pd.Series([False, False, False])
        assert list(_consecutive_true_streak(s)) == [0, 0, 0]

    def test_all_true(self) -> None:
        s = pd.Series([True, True, True])
        assert list(_consecutive_true_streak(s)) == [1, 2, 3]

    def test_mixed(self) -> None:
        s = pd.Series([False, True, True, True, False, True, True])
        assert list(_consecutive_true_streak(s)) == [0, 1, 2, 3, 0, 1, 2]

    def test_single_true(self) -> None:
        s = pd.Series([False, True, False])
        assert list(_consecutive_true_streak(s)) == [0, 1, 0]


# ---------------------------------------------------------------------------
# FormAnalyzerConfig validation
# ---------------------------------------------------------------------------

class TestFormAnalyzerConfig:
    def test_defaults(self) -> None:
        cfg = FormAnalyzerConfig()
        assert cfg.alpha == 0.05
        assert cfg.primary_metric == "PTS"
        assert 5 in cfg.windows

    def test_invalid_alpha(self) -> None:
        with pytest.raises(Exception):
            FormAnalyzerConfig(alpha=1.5)

    def test_invalid_threshold_std(self) -> None:
        with pytest.raises(Exception):
            FormAnalyzerConfig(poor_game_threshold_std=-0.1)


# ---------------------------------------------------------------------------
# FormAnalyzer — validation
# ---------------------------------------------------------------------------

class TestFormAnalyzerValidation:
    def test_raises_on_missing_column(self) -> None:
        df = _make_game_log([20.0] * 15)
        df = df.drop(columns=["TS_PCT"])
        with pytest.raises(ValueError, match="missing required columns"):
            FormAnalyzer(df)

    def test_raises_on_too_few_games(self) -> None:
        df = _make_game_log([20.0] * 5)
        with pytest.raises(ValueError, match="at least"):
            FormAnalyzer(df, config=FormAnalyzerConfig(min_games_for_analysis=10))


# ---------------------------------------------------------------------------
# FormAnalyzer — baselines
# ---------------------------------------------------------------------------

class TestBaselines:
    def test_baseline_mean(self, stable_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(stable_log)
        assert fa.baselines["PTS"].mean == pytest.approx(25.0)

    def test_baseline_std_zero_for_constant(self, stable_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(stable_log)
        assert fa.baselines["PTS"].std == pytest.approx(0.0, abs=1e-9)

    def test_poor_game_prob_zero_for_constant(self, stable_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(stable_log)
        assert fa.baselines["PTS"].poor_game_prob == pytest.approx(0.0)

    def test_poor_game_prob_nonzero_for_slump(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        # 10/20 games are well below the mean → p should be > 0
        assert fa.baselines["PTS"].poor_game_prob > 0.0


# ---------------------------------------------------------------------------
# FormAnalyzer — analyze() output shape & columns
# ---------------------------------------------------------------------------

class TestAnalyzeOutput:
    def test_returns_dataframe(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        result = fa.analyze()
        assert isinstance(result, pd.DataFrame)

    def test_row_count_preserved(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        result = fa.analyze()
        assert len(result) == len(slump_log)

    def test_rolling_columns_present(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        result = fa.analyze()
        assert "PTS_ROLL_5" in result.columns
        assert "PTS_ROLL_10" in result.columns
        assert "PTS_ROLL_5_UPPER" in result.columns
        assert "PTS_ROLL_5_LOWER" in result.columns

    def test_zscore_columns_present(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        result = fa.analyze()
        assert "PTS_ZSCORE" in result.columns
        assert "PTS_ROLL_5_ZSCORE" in result.columns

    def test_slump_columns_present(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        result = fa.analyze()
        for col in ("IS_POOR_GAME", "CONSEC_POOR_GAMES", "SLUMP_PVALUE",
                    "IS_SLUMP", "SLUMP_MIN_N", "FORM_SCORE"):
            assert col in result.columns

    def test_upper_band_above_lower(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        result = fa.analyze()
        valid = result["PTS_ROLL_5_UPPER"].dropna()
        lower = result["PTS_ROLL_5_LOWER"].dropna()
        assert (valid.values >= lower.values).all()


# ---------------------------------------------------------------------------
# FormAnalyzer — slump detection logic
# ---------------------------------------------------------------------------

class TestSlumpDetection:
    def test_no_slump_for_stable_player(self, stable_log: pd.DataFrame) -> None:
        """A player with zero variance should never be flagged as in a slump."""
        fa = FormAnalyzer(stable_log)
        result = fa.analyze()
        # std=0 → threshold = mean → no games below threshold
        assert result["IS_SLUMP"].sum() == 0

    def test_slump_flagged_after_long_bad_run(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        result = fa.analyze()
        # The last 10 games are very poor — at least some should be flagged
        assert result["IS_SLUMP"].iloc[-1] is np.bool_(True) or \
               result["IS_SLUMP"].tail(5).any()

    def test_consec_streak_increases(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        result = fa.analyze()
        streak = result["CONSEC_POOR_GAMES"].values
        # At least one position should have a streak > 1
        assert streak.max() > 1

    def test_pvalue_decreases_with_streak(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        result = fa.analyze()
        # Where streak grows, p-value should shrink
        idx_long = result["CONSEC_POOR_GAMES"].idxmax()
        if idx_long > 0:
            assert result.loc[idx_long, "SLUMP_PVALUE"] <= \
                   result.loc[max(0, idx_long - 1), "SLUMP_PVALUE"] + 1e-9


# ---------------------------------------------------------------------------
# FormAnalyzer — get_slump_threshold
# ---------------------------------------------------------------------------

class TestSlumpThreshold:
    def test_formula_correctness(self) -> None:
        """N_min = ceil(log(alpha) / log(p))."""
        cfg = FormAnalyzerConfig(alpha=0.05)
        fa = FormAnalyzer(_make_game_log([20.0] * 10 + [5.0] * 10), config=cfg)
        p = fa.baselines["PTS"].poor_game_prob
        if 0 < p < 1:
            expected = math.ceil(math.log(cfg.alpha) / math.log(p))
            assert fa.get_slump_threshold() == expected

    def test_returns_large_int_when_p_is_zero(self, stable_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(stable_log)
        assert fa.get_slump_threshold() == 2_147_483_647


# ---------------------------------------------------------------------------
# FormAnalyzer — get_current_form
# ---------------------------------------------------------------------------

class TestGetCurrentForm:
    def test_returns_dict(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        form = fa.get_current_form()
        assert isinstance(form, dict)

    def test_required_keys_present(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        form = fa.get_current_form()
        for key in ("is_in_slump", "current_streak", "slump_pvalue",
                    "slump_min_n", "form_score", "window"):
            assert key in form

    def test_window_parameter_respected(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        form = fa.get_current_form(n_recent=10)
        assert form["window"] == 10


# ---------------------------------------------------------------------------
# FormAnalyzer — get_slump_periods
# ---------------------------------------------------------------------------

class TestGetSlumpPeriods:
    def test_returns_dataframe(self, slump_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(slump_log)
        periods = fa.get_slump_periods()
        assert isinstance(periods, pd.DataFrame)

    def test_no_periods_for_stable_player(self, stable_log: pd.DataFrame) -> None:
        fa = FormAnalyzer(stable_log)
        periods = fa.get_slump_periods()
        assert len(periods) == 0


# ===========================================================================
# GravityCalculator tests
# ===========================================================================

def _make_tracking_df(n: int = 10) -> pd.DataFrame:
    """Build a synthetic tracking DataFrame with ``n`` players."""
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "PLAYER_ID": range(1, n + 1),
            "PLAYER_NAME": [f"Player {i}" for i in range(1, n + 1)],
            "THREE_PA_RATE": rng.uniform(0.1, 0.6, n),
            "THREE_P_PCT": rng.uniform(0.28, 0.45, n),
            "AVG_DEFENDER_DISTANCE": rng.uniform(2.0, 6.0, n),
            "OFF_BALL_SCORING_FREQ": rng.uniform(0.1, 0.5, n),
            "PULLUP_FREQ": rng.uniform(0.1, 0.5, n),
            "CS_FREQ": rng.uniform(0.1, 0.5, n),
            "USG_RATE": rng.uniform(0.15, 0.38, n),
        }
    )


@pytest.fixture()
def tracking_df() -> pd.DataFrame:
    return _make_tracking_df(n=15)


@pytest.fixture()
def gc(tracking_df: pd.DataFrame) -> GravityCalculator:
    return GravityCalculator(tracking_df)


# ---------------------------------------------------------------------------
# normalise_series (standalone helper)
# ---------------------------------------------------------------------------

class TestNormaliseSeries:
    def test_output_in_unit_interval(self) -> None:
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = normalise_series(s)
        assert result.between(0.0, 1.0).all()

    def test_inversion(self) -> None:
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        normal = normalise_series(s)
        inverted = normalise_series(s, invert=True)
        # Inversion should flip the ordering
        assert (inverted.values + normal.values == pytest.approx(
            [1.0] * len(s), abs=0.1
        ))

    def test_constant_series_returns_half(self) -> None:
        s = pd.Series([3.0] * 8)
        result = normalise_series(s)
        assert result.eq(0.5).all()

    def test_nan_propagated(self) -> None:
        s = pd.Series([1.0, np.nan, 3.0])
        result = normalise_series(s)
        assert np.isnan(result.iloc[1])


# ---------------------------------------------------------------------------
# score_to_tier (standalone helper)
# ---------------------------------------------------------------------------

class TestScoreToTier:
    _thresholds = {"Elite": 75.0, "High": 50.0, "Average": 25.0}

    def test_elite(self) -> None:
        assert score_to_tier(90.0, self._thresholds) == "Elite"

    def test_high(self) -> None:
        assert score_to_tier(60.0, self._thresholds) == "High"

    def test_average(self) -> None:
        assert score_to_tier(35.0, self._thresholds) == "Average"

    def test_low(self) -> None:
        assert score_to_tier(10.0, self._thresholds) == "Low"

    def test_boundary_elite(self) -> None:
        assert score_to_tier(75.0, self._thresholds) == "Elite"

    def test_boundary_high(self) -> None:
        assert score_to_tier(50.0, self._thresholds) == "High"


# ---------------------------------------------------------------------------
# GravityConfig validation
# ---------------------------------------------------------------------------

class TestGravityConfig:
    def test_defaults_instantiate(self) -> None:
        cfg = GravityConfig()
        assert cfg.weights.on_ball_blend + cfg.weights.off_ball_blend > 0

    def test_invalid_blend_raises(self) -> None:
        with pytest.raises(Exception):
            GravityWeights(on_ball_blend=0.0, off_ball_blend=0.0)

    def test_negative_weight_raises(self) -> None:
        with pytest.raises(Exception):
            GravityWeights(usg_rate=-0.1)


# ---------------------------------------------------------------------------
# GravityCalculator — validation
# ---------------------------------------------------------------------------

class TestGravityCalculatorValidation:
    def test_raises_on_missing_required_col(self) -> None:
        df = _make_tracking_df().drop(columns=["USG_RATE"])
        with pytest.raises(ValueError, match="required columns missing"):
            GravityCalculator(df)

    def test_raises_on_too_few_players(self) -> None:
        df = _make_tracking_df(n=3)
        with pytest.raises(ValueError, match="at least"):
            GravityCalculator(df, config=GravityConfig(min_players=5))

    def test_optional_col_imputed_without_error(self) -> None:
        df = _make_tracking_df().drop(columns=["AVG_DEFENDER_DISTANCE"])
        gc = GravityCalculator(df)   # should not raise
        result = gc.calculate()
        assert "GRAVITY_SCORE" in result.columns


# ---------------------------------------------------------------------------
# GravityCalculator — calculate() output
# ---------------------------------------------------------------------------

class TestCalculateOutput:
    def test_returns_dataframe(self, gc: GravityCalculator) -> None:
        result = gc.calculate()
        assert isinstance(result, pd.DataFrame)

    def test_row_count_preserved(self, gc: GravityCalculator, tracking_df: pd.DataFrame) -> None:
        result = gc.calculate()
        assert len(result) == len(tracking_df)

    def test_required_output_columns(self, gc: GravityCalculator) -> None:
        result = gc.calculate()
        for col in ("ON_BALL_GRAVITY", "OFF_BALL_GRAVITY",
                    "GRAVITY_SCORE", "GRAVITY_RANK", "GRAVITY_TIER"):
            assert col in result.columns

    def test_no_internal_columns_leaked(self, gc: GravityCalculator) -> None:
        result = gc.calculate()
        internal = [c for c in result.columns if c.startswith("_")]
        assert internal == [], f"Internal columns leaked: {internal}"

    def test_gravity_score_in_range(self, gc: GravityCalculator) -> None:
        result = gc.calculate()
        assert result["GRAVITY_SCORE"].between(0.0, 100.0).all()

    def test_on_ball_in_unit_interval(self, gc: GravityCalculator) -> None:
        result = gc.calculate()
        assert result["ON_BALL_GRAVITY"].between(0.0, 1.0).all()

    def test_off_ball_in_unit_interval(self, gc: GravityCalculator) -> None:
        result = gc.calculate()
        assert result["OFF_BALL_GRAVITY"].between(0.0, 1.0).all()

    def test_ranks_are_unique(self, gc: GravityCalculator) -> None:
        result = gc.calculate()
        assert result["GRAVITY_RANK"].nunique() == len(result)

    def test_tier_labels_valid(self, gc: GravityCalculator) -> None:
        valid_tiers = {"Elite", "High", "Average", "Low"}
        result = gc.calculate()
        assert set(result["GRAVITY_TIER"]).issubset(valid_tiers)


# ---------------------------------------------------------------------------
# GravityCalculator — determinism
# ---------------------------------------------------------------------------

class TestDeterminism:
    def test_same_result_on_repeated_calls(self, tracking_df: pd.DataFrame) -> None:
        gc = GravityCalculator(tracking_df)
        r1 = gc.calculate()
        r2 = gc.calculate()
        pd.testing.assert_frame_equal(r1, r2)


# ---------------------------------------------------------------------------
# GravityCalculator — get_player_gravity
# ---------------------------------------------------------------------------

class TestGetPlayerGravity:
    def test_returns_result_dataclass(self, gc: GravityCalculator) -> None:
        result = gc.get_player_gravity(player_id=1)
        assert isinstance(result, PlayerGravityResult)

    def test_score_matches_dataframe(
        self, gc: GravityCalculator, tracking_df: pd.DataFrame
    ) -> None:
        df_result = gc.calculate()
        player_result = gc.get_player_gravity(player_id=3)
        df_score = df_result.loc[
            df_result["PLAYER_ID"] == 3, "GRAVITY_SCORE"
        ].iloc[0]
        assert player_result.gravity_score == pytest.approx(df_score, abs=0.01)

    def test_raises_on_unknown_player(self, gc: GravityCalculator) -> None:
        with pytest.raises(KeyError):
            gc.get_player_gravity(player_id=9999)


# ---------------------------------------------------------------------------
# GravityCalculator — get_tier_summary
# ---------------------------------------------------------------------------

class TestGetTierSummary:
    def test_returns_dataframe(self, gc: GravityCalculator) -> None:
        summary = gc.get_tier_summary()
        assert isinstance(summary, pd.DataFrame)

    def test_required_columns_present(self, gc: GravityCalculator) -> None:
        summary = gc.get_tier_summary()
        for col in ("n_players", "mean_gravity", "min_gravity", "max_gravity"):
            assert col in summary.columns

    def test_n_players_sums_to_total(
        self, gc: GravityCalculator, tracking_df: pd.DataFrame
    ) -> None:
        summary = gc.get_tier_summary()
        assert summary["n_players"].sum() == len(tracking_df)


# ---------------------------------------------------------------------------
# GravityCalculator — custom column mapping
# ---------------------------------------------------------------------------

class TestCustomColumnMapping:
    def test_custom_column_names_accepted(self) -> None:
        """GravityCalculator should work with non-default column names."""
        df = _make_tracking_df().rename(columns={
            "THREE_PA_RATE": "three_pa",
            "THREE_P_PCT": "three_pct",
            "USG_RATE": "usg",
        })
        cols = GravityColumns(
            three_pa_rate="three_pa",
            three_p_pct="three_pct",
            usg_rate="usg",
        )
        gc = GravityCalculator(df, config=GravityConfig(columns=cols))
        result = gc.calculate()
        assert "GRAVITY_SCORE" in result.columns

