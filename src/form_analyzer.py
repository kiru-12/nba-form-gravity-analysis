"""
form_analyzer.py
----------------
Probabilistic form / slump detection engine.

Core thesis (adapted from cricket analytics):
    Basketball performance is probabilistic.  A player having a bad stretch of
    games is not automatically a slump — but at some point the probability of
    it being "just bad luck" becomes statistically negligible.  This module
    finds that threshold.

Statistical model
-----------------
For a given player we model each game outcome (good / poor) as an independent
Bernoulli trial with parameter ``p = P(poor game)``, estimated empirically from
the season.  Under this null hypothesis:

    P(N consecutive poor games) = p^N

We reject H₀ at significance level ``α = 0.05`` when ``p^N < α``, i.e. when:

    N >= N_min = ceil(log(α) / log(p))

Classes:
    FormAnalyzerConfig — Pydantic settings for the analysis pipeline.
    BaselineStats      — Dataclass holding season-level summary stats.
    FormAnalyzer       — Full pipeline: rolling stats, z-scores, slump flags.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class FormAnalyzerConfig(BaseModel):
    """Settings that control the form analysis pipeline.

    Args:
        windows: Rolling window sizes (games) for trend computation.
        metrics: DataFrame columns to analyse.
        primary_metric: Column used for slump / poor-game detection.
        poor_game_threshold_std: A game is "poor" when the primary metric
            falls below ``mean - poor_game_threshold_std * std``.  Lower
            values (e.g. 0.5) flag mild underperformance; higher values
            (e.g. 1.0) flag only severe dips.
        alpha: Significance level for slump detection (default 0.05).
        min_games_for_analysis: Minimum number of season games required
            before analysis is attempted.
        min_window_periods: Minimum observations required to compute a
            rolling statistic (avoids NaN-heavy early-season rows).
        confidence_z: Z-value for rolling confidence bands
            (default 1.96 → 95 %).
    """

    windows: list[int] = Field(default=[5, 10, 15])
    metrics: list[str] = Field(
        default=["PTS", "TS_PCT", "EFG_PCT", "PER_PROXY"]
    )
    primary_metric: str = "PTS"
    poor_game_threshold_std: float = Field(default=0.5, ge=0.0)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    min_games_for_analysis: int = Field(default=10, ge=3)
    min_window_periods: int = Field(default=3, ge=1)
    confidence_z: float = Field(default=1.96, gt=0.0)


# ---------------------------------------------------------------------------
# Baseline statistics dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BaselineStats:
    """Season-level summary statistics for a single metric.

    Attributes:
        metric: Column name this baseline refers to.
        mean: Season arithmetic mean.
        std: Season standard deviation (ddof=1).
        n_games: Number of non-NaN observations.
        poor_threshold: Value below which a game is classified as "poor"
            (``mean - poor_game_threshold_std * std``).
        poor_game_prob: Empirical probability of a poor game this season.
    """

    metric: str
    mean: float
    std: float
    n_games: int
    poor_threshold: float
    poor_game_prob: float


# ---------------------------------------------------------------------------
# Standalone helper
# ---------------------------------------------------------------------------

def _consecutive_true_streak(mask: pd.Series) -> pd.Series:
    """Count the length of the True-streak ending at each position.

    For a boolean Series ``[F, T, T, T, F, T, T]`` the result is
    ``[0, 1, 2, 3, 0, 1, 2]``.

    Args:
        mask: Boolean Series (True = poor game).

    Returns:
        Integer Series of the same length and index as ``mask``.
    """
    mask = mask.reset_index(drop=True)
    # Group ID increments every time the value changes
    group = (mask != mask.shift(1, fill_value=False)).cumsum()
    # 1-based cumulative count within each group
    within = mask.groupby(group).cumcount() + 1
    return within.where(mask, other=0).set_axis(mask.index)


# ---------------------------------------------------------------------------
# FormAnalyzer
# ---------------------------------------------------------------------------

class FormAnalyzer:
    """Probabilistic form and slump detection for a single NBA player.

    The pipeline (executed by :meth:`analyze`) runs in this order:

    1. Validate input and compute season baseline stats.
    2. Add rolling means + confidence bands for each metric × window.
    3. Add per-game z-scores and rolling z-scores.
    4. Add slump-detection columns (poor-game flag, streak, p-value, flag).
    5. Add a composite ``FORM_SCORE`` column.

    Example:
        >>> from src.form_analyzer import FormAnalyzer, FormAnalyzerConfig
        >>> config = FormAnalyzerConfig(primary_metric="PTS", alpha=0.05)
        >>> fa = FormAnalyzer(player_df, config=config)
        >>> enriched = fa.analyze()
        >>> print(fa.get_slump_threshold())   # minimum streak to call a slump
        >>> print(fa.get_current_form())       # last-N-games summary dict

    Args:
        game_log: DataFrame containing at least a ``GAME_DATE`` column and
            the metric columns listed in ``config.metrics``.  Typically the
            output of :meth:`~src.data_collector.DataCollector.collect_player`.
        config: :class:`FormAnalyzerConfig` instance.  Defaults to
            ``FormAnalyzerConfig()``.
    """

    def __init__(
        self,
        game_log: pd.DataFrame,
        config: FormAnalyzerConfig | None = None,
    ) -> None:
        self.config = config or FormAnalyzerConfig()
        self._raw = game_log.copy()
        self._validate()
        self.baselines: dict[str, BaselineStats] = self._compute_baselines()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self) -> pd.DataFrame:
        """Run the full analysis pipeline.

        Returns:
            A copy of the input game log enriched with all computed columns:

            Rolling stats (for each ``metric`` × ``window``):
                ``{METRIC}_ROLL_{W}``        — rolling mean
                ``{METRIC}_ROLL_{W}_STD``     — rolling std
                ``{METRIC}_ROLL_{W}_UPPER``   — upper confidence band
                ``{METRIC}_ROLL_{W}_LOWER``   — lower confidence band

            Z-scores:
                ``{METRIC}_ZSCORE``           — per-game z-score vs. season
                ``{METRIC}_ROLL_{W}_ZSCORE``  — z-score of rolling mean

            Slump detection (based on ``primary_metric``):
                ``IS_POOR_GAME``              — bool: below poor-game threshold
                ``CONSEC_POOR_GAMES``         — consecutive poor-game streak length
                ``SLUMP_PVALUE``              — p = poor_game_prob ^ streak_length
                ``IS_SLUMP``                  — bool: p-value < alpha
                ``SLUMP_MIN_N``               — season-level N_min threshold

            Composite:
                ``FORM_SCORE``                — mean z-score across all metrics
        """
        df = self._raw.copy()
        df = self._add_rolling_stats(df)
        df = self._add_zscores(df)
        df = self._add_slump_detection(df)
        df = self._add_form_score(df)
        return df

    def get_slump_threshold(self) -> int:
        """Return the minimum consecutive poor-game streak to call a real slump.

        Under the Bernoulli null model, N_min is the smallest N such that:

        .. math::

            p^{N_{min}} < \\alpha

        i.e.

        .. math::

            N_{min} = \\left\\lceil \\frac{\\log(\\alpha)}{\\log(p)} \\right\\rceil

        Returns:
            Minimum integer streak length for statistical significance at
            ``config.alpha``.  Returns ``sys.maxsize`` if the player has
            never had a poor game (``p == 0``).
        """
        return self._calc_slump_min_n(
            self.baselines[self.config.primary_metric].poor_game_prob,
            self.config.alpha,
        )

    def get_current_form(self, n_recent: int = 5) -> dict[str, Any]:
        """Summarise a player's form over the most recent ``n_recent`` games.

        Args:
            n_recent: Number of most-recent games to evaluate.  Defaults to 5.

        Returns:
            Dictionary with keys:

            - ``n_games_analysed``
            - ``window`` — the ``n_recent`` value used
            - ``is_in_slump`` — bool
            - ``current_streak`` — consecutive poor-game count at last game
            - ``slump_pvalue`` — p-value at last game
            - ``slump_min_n`` — season threshold
            - For each metric: ``mean_{metric}``, ``zscore_{metric}``
            - ``form_score`` — mean z-score composite
        """
        enriched = self.analyze()
        recent = enriched.tail(n_recent)

        result: dict[str, Any] = {
            "n_games_analysed": len(enriched),
            "window": n_recent,
            "is_in_slump": bool(enriched["IS_SLUMP"].iloc[-1]),
            "current_streak": int(enriched["CONSEC_POOR_GAMES"].iloc[-1]),
            "slump_pvalue": float(enriched["SLUMP_PVALUE"].iloc[-1]),
            "slump_min_n": int(enriched["SLUMP_MIN_N"].iloc[-1]),
            "form_score": round(float(recent["FORM_SCORE"].mean()), 3),
        }

        for metric in self.config.metrics:
            if metric in enriched.columns:
                result[f"mean_{metric.lower()}"] = round(
                    float(recent[metric].mean(skipna=True)), 4
                )
                zscore_col = f"{metric}_ZSCORE"
                if zscore_col in enriched.columns:
                    result[f"zscore_{metric.lower()}"] = round(
                        float(recent[zscore_col].mean(skipna=True)), 3
                    )
        return result

    def get_slump_periods(self) -> pd.DataFrame:
        """Return a table of every statistically significant slump episode.

        A slump episode is a contiguous run of games where ``IS_SLUMP`` is
        ``True``.

        Returns:
            DataFrame with columns:

            - ``start_date``, ``end_date``
            - ``duration_games`` — number of games in the slump
            - ``peak_streak`` — maximum consecutive poor-game count
            - ``mean_{primary_metric}`` — average primary metric during slump
            - ``min_{primary_metric}`` — worst single-game value
            - ``min_pvalue`` — smallest (most extreme) p-value in the episode
        """
        enriched = self.analyze()
        metric = self.config.primary_metric

        # Identify contiguous True blocks in IS_SLUMP
        in_slump = enriched["IS_SLUMP"].fillna(False)
        episode_id = (in_slump != in_slump.shift(1, fill_value=False)).cumsum()
        slump_games = enriched[in_slump].copy()
        slump_games["_episode"] = episode_id[in_slump]

        if slump_games.empty:
            return pd.DataFrame(
                columns=[
                    "start_date", "end_date", "duration_games",
                    "peak_streak", f"mean_{metric}", f"min_{metric}", "min_pvalue",
                ]
            )

        records = []
        for _, episode in slump_games.groupby("_episode"):
            records.append(
                {
                    "start_date": episode["GAME_DATE"].iloc[0],
                    "end_date": episode["GAME_DATE"].iloc[-1],
                    "duration_games": len(episode),
                    "peak_streak": int(episode["CONSEC_POOR_GAMES"].max()),
                    f"mean_{metric}": round(float(episode[metric].mean()), 2),
                    f"min_{metric}": round(float(episode[metric].min()), 2),
                    "min_pvalue": float(episode["SLUMP_PVALUE"].min()),
                }
            )
        return pd.DataFrame(records).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Private — validation & baselines
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        """Raise informative errors for unsupported input DataFrames.

        Raises:
            ValueError: If required columns are missing or the game log is
                too short for meaningful analysis.
        """
        required = {"GAME_DATE"} | set(self.config.metrics)
        missing = required - set(self._raw.columns)
        if missing:
            raise ValueError(
                f"FormAnalyzer: game_log is missing required columns: {sorted(missing)}"
            )
        if len(self._raw) < self.config.min_games_for_analysis:
            raise ValueError(
                f"FormAnalyzer: need at least {self.config.min_games_for_analysis} games, "
                f"got {len(self._raw)}."
            )
        if self.config.primary_metric not in self._raw.columns:
            raise ValueError(
                f"FormAnalyzer: primary_metric='{self.config.primary_metric}' "
                "not found in game_log columns."
            )

    def _compute_baselines(self) -> dict[str, BaselineStats]:
        """Compute season mean, std, and poor-game stats for every metric.

        Returns:
            Dict mapping metric name → :class:`BaselineStats`.
        """
        baselines: dict[str, BaselineStats] = {}
        cfg = self.config

        for metric in cfg.metrics:
            series = pd.to_numeric(self._raw[metric], errors="coerce").dropna()
            mu = float(series.mean())
            sigma = float(series.std(ddof=1)) if len(series) > 1 else 0.0
            threshold = mu - cfg.poor_game_threshold_std * sigma
            poor_prob = float((series < threshold).mean())

            baselines[metric] = BaselineStats(
                metric=metric,
                mean=mu,
                std=sigma,
                n_games=len(series),
                poor_threshold=threshold,
                poor_game_prob=poor_prob,
            )
            logger.debug(
                "Baseline [%s]: mean=%.3f  std=%.3f  threshold=%.3f  p_poor=%.3f",
                metric, mu, sigma, threshold, poor_prob,
            )

        return baselines

    # ------------------------------------------------------------------
    # Private — pipeline stages
    # ------------------------------------------------------------------

    def _add_rolling_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append rolling mean, std, and 95 % confidence bands.

        For each ``(metric, window)`` pair adds:
            ``{METRIC}_ROLL_{W}``       — rolling mean
            ``{METRIC}_ROLL_{W}_STD``   — rolling std
            ``{METRIC}_ROLL_{W}_UPPER`` — mean + confidence_z * (season_std / sqrt(W))
            ``{METRIC}_ROLL_{W}_LOWER`` — mean - confidence_z * (season_std / sqrt(W))

        The confidence bands use the *season* standard deviation so they stay
        stable across the whole chart and represent the expected uncertainty of
        a W-game rolling estimate from this player's distribution.

        Args:
            df: Working copy of the game log DataFrame.

        Returns:
            DataFrame with rolling stat columns appended.
        """
        cfg = self.config
        for metric in cfg.metrics:
            col = pd.to_numeric(df[metric], errors="coerce")
            season_std = self.baselines[metric].std

            for W in cfg.windows:
                roll = col.rolling(window=W, min_periods=cfg.min_window_periods)
                roll_mean = roll.mean()
                roll_std = roll.std(ddof=1)
                half_width = cfg.confidence_z * (season_std / math.sqrt(W))

                df[f"{metric}_ROLL_{W}"] = roll_mean
                df[f"{metric}_ROLL_{W}_STD"] = roll_std
                df[f"{metric}_ROLL_{W}_UPPER"] = roll_mean + half_width
                df[f"{metric}_ROLL_{W}_LOWER"] = roll_mean - half_width

        return df

    def _add_zscores(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append per-game and rolling z-scores for every metric.

        Per-game z-score:
            ``{METRIC}_ZSCORE = (x - season_mean) / season_std``

        Rolling z-score (z-statistic for "is this rolling mean unusual?"):
            ``{METRIC}_ROLL_{W}_ZSCORE = (roll_mean - season_mean) / (season_std / sqrt(W))``

        Args:
            df: Working copy of the game log DataFrame.

        Returns:
            DataFrame with z-score columns appended.
        """
        cfg = self.config
        for metric in cfg.metrics:
            bl = self.baselines[metric]
            col = pd.to_numeric(df[metric], errors="coerce")

            if bl.std > 0:
                df[f"{metric}_ZSCORE"] = (col - bl.mean) / bl.std
            else:
                df[f"{metric}_ZSCORE"] = 0.0

            for W in cfg.windows:
                roll_col = f"{metric}_ROLL_{W}"
                if roll_col in df.columns and bl.std > 0:
                    se = bl.std / math.sqrt(W)
                    df[f"{roll_col}_ZSCORE"] = (df[roll_col] - bl.mean) / se
                else:
                    df[f"{roll_col}_ZSCORE"] = np.nan

        return df

    def _add_slump_detection(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append poor-game flags, streak lengths, p-values, and slump flags.

        Columns added:
            ``IS_POOR_GAME``     — True when ``primary_metric < poor_threshold``
            ``CONSEC_POOR_GAMES``— consecutive poor-game streak ending at each row
            ``SLUMP_PVALUE``     — ``poor_game_prob ^ CONSEC_POOR_GAMES``
            ``IS_SLUMP``         — True when ``SLUMP_PVALUE < alpha``
            ``SLUMP_MIN_N``      — season-level N_min (constant column, for reference)

        Args:
            df: Working copy of the game log DataFrame.

        Returns:
            DataFrame with slump detection columns appended.
        """
        cfg = self.config
        bl = self.baselines[cfg.primary_metric]
        col = pd.to_numeric(df[cfg.primary_metric], errors="coerce")

        is_poor = col < bl.poor_threshold
        df["IS_POOR_GAME"] = is_poor

        streak = _consecutive_true_streak(is_poor).values
        df["CONSEC_POOR_GAMES"] = streak

        p = bl.poor_game_prob
        # p^0 = 1.0 (no streak → no evidence of slump)
        if p > 0:
            pvalues = np.where(streak > 0, p ** streak, 1.0)
        else:
            # p=0 means we've never observed a poor game; p^N is undefined → 1.0
            pvalues = np.ones(len(streak))

        df["SLUMP_PVALUE"] = pvalues
        df["IS_SLUMP"] = df["SLUMP_PVALUE"] < cfg.alpha

        n_min = self.get_slump_threshold()
        df["SLUMP_MIN_N"] = n_min

        logger.info(
            "Slump detection — primary=%s  p_poor=%.3f  N_min=%d  alpha=%.2f",
            cfg.primary_metric, p, n_min, cfg.alpha,
        )
        return df

    def _add_form_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append a composite ``FORM_SCORE`` column.

        ``FORM_SCORE`` is the row-wise mean of all ``{METRIC}_ZSCORE`` columns.
        A score of 0 = playing exactly to season average; negative = below
        average; positive = above average.

        Args:
            df: Working copy of the game log DataFrame.

        Returns:
            DataFrame with ``FORM_SCORE`` column appended.
        """
        zscore_cols = [
            f"{m}_ZSCORE"
            for m in self.config.metrics
            if f"{m}_ZSCORE" in df.columns
        ]
        if zscore_cols:
            df["FORM_SCORE"] = df[zscore_cols].mean(axis=1, skipna=True)
        else:
            df["FORM_SCORE"] = np.nan
        return df

    # ------------------------------------------------------------------
    # Private — static utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _calc_slump_min_n(poor_game_prob: float, alpha: float) -> int:
        """Calculate the minimum streak length to reject the null at ``alpha``.

        Args:
            poor_game_prob: Empirical P(poor game) for this player.
            alpha: Significance level (e.g. 0.05).

        Returns:
            Minimum integer N such that ``poor_game_prob ** N < alpha``.
            Returns ``2_147_483_647`` (``sys.maxsize``) when
            ``poor_game_prob == 0`` (threshold unreachable).
        """
        if poor_game_prob <= 0.0:
            return 2_147_483_647  # effectively infinity
        if poor_game_prob >= 1.0:
            return 1
        return math.ceil(math.log(alpha) / math.log(poor_game_prob))

