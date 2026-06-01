"""
gravity_calculator.py
---------------------
Computes the **Gravity Proxy Score** — a 0–100 composite metric that measures
how much defensive attention a player commands, both on-ball and off-ball.

Motivation
----------
High-gravity players (Curry, Luka, Durant) warp defenses just by standing on
the floor.  Since raw AWS/AWS tracking data is not publicly available, this
module approximates gravity from publicly accessible NBA.com stats.

Score architecture
------------------

Off-ball gravity  (spacing / shooting threat)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  component                  default weight
  3PA rate                       0.25       ← threat volume
  3P%                            0.25       ← threat quality
  avg. defender distance (↓)     0.30       ← direct defensive pressure (inverted)
  off-ball scoring frequency     0.20       ← movement / cutting gravity

On-ball gravity  (primary-handler creation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  usage rate                     0.40       ← offensive centrality
  pull-up frequency              0.35       ← self-creation ability
  pull-up / C&S ratio            0.25       ← independence from ball-movement

Final score
~~~~~~~~~~~
  GRAVITY_SCORE = normalise( blend(ON_BALL, OFF_BALL) ) × 100

All component normalisation uses percentile-clipped min-max (default: [p5, p95])
so outliers don't compress the rest of the population.

Classes:
    GravityWeights      — Pydantic model for per-component weights.
    GravityColumns      — Pydantic model for column name mapping.
    GravityConfig       — Top-level configuration container.
    PlayerGravityResult — Frozen dataclass for a single player's breakdown.
    GravityCalculator   — Population-level score computation engine.

Standalone helpers:
    normalise_series    — Percentile-clipped min-max normaliser.
    score_to_tier       — Maps a raw score to a tier label.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration models
# ---------------------------------------------------------------------------

class GravityWeights(BaseModel):
    """Per-component weights for the Gravity Proxy Score.

    Off-ball components are used to compute ``OFF_BALL_GRAVITY``.
    On-ball components are used to compute ``ON_BALL_GRAVITY``.
    The two sub-scores are blended using ``on_ball_blend`` and
    ``off_ball_blend``.

    Weights within each group do **not** need to sum to 1 — they are
    normalised internally when computing the weighted average.

    Args:
        three_pa_rate: Weight for 3-point attempt rate.
        three_p_pct: Weight for 3-point percentage.
        avg_defender_distance: Weight for avg. closest defender (inverted).
        off_ball_scoring_freq: Weight for off-ball scoring frequency.
        usg_rate: Weight for usage rate.
        pullup_freq: Weight for pull-up shot frequency.
        pullup_cs_ratio: Weight for pull-up / catch-and-shoot ratio.
        on_ball_blend: Blending coefficient for the on-ball sub-score.
        off_ball_blend: Blending coefficient for the off-ball sub-score.
    """

    # Off-ball group
    three_pa_rate: float = Field(default=0.25, ge=0.0)
    three_p_pct: float = Field(default=0.25, ge=0.0)
    avg_defender_distance: float = Field(default=0.30, ge=0.0)
    off_ball_scoring_freq: float = Field(default=0.20, ge=0.0)

    # On-ball group
    usg_rate: float = Field(default=0.40, ge=0.0)
    pullup_freq: float = Field(default=0.35, ge=0.0)
    pullup_cs_ratio: float = Field(default=0.25, ge=0.0)

    # Final blend
    on_ball_blend: float = Field(default=0.45, ge=0.0)
    off_ball_blend: float = Field(default=0.55, ge=0.0)

    @model_validator(mode="after")
    def _check_blend_nonzero(self) -> "GravityWeights":
        if self.on_ball_blend + self.off_ball_blend == 0:
            raise ValueError("on_ball_blend + off_ball_blend must be > 0.")
        return self


class GravityColumns(BaseModel):
    """Mapping from logical field names to actual DataFrame column names.

    Override individual fields if the source DataFrame uses different headers.

    Args:
        player_id: Primary key column.
        player_name: Human-readable player name (optional).
        three_pa_rate: 3-point attempt rate (3PA / FGA).
        three_p_pct: 3-point percentage (3P%).
        avg_defender_distance: Average closest defender distance (feet).
        off_ball_scoring_freq: Fraction of points scored off-ball.
        pullup_freq: Fraction of FGA that are pull-up shots.
        cs_freq: Fraction of FGA that are catch-and-shoot shots.
        usg_rate: Usage rate.
    """

    player_id: str = "PLAYER_ID"
    player_name: str = "PLAYER_NAME"
    three_pa_rate: str = "THREE_PA_RATE"
    three_p_pct: str = "THREE_P_PCT"
    avg_defender_distance: str = "AVG_DEFENDER_DISTANCE"
    off_ball_scoring_freq: str = "OFF_BALL_SCORING_FREQ"
    pullup_freq: str = "PULLUP_FREQ"
    cs_freq: str = "CS_FREQ"
    usg_rate: str = "USG_RATE"


class GravityConfig(BaseModel):
    """Top-level configuration for :class:`GravityCalculator`.

    Args:
        weights: :class:`GravityWeights` instance.
        columns: :class:`GravityColumns` mapping.
        tier_thresholds: Ordered dict of ``{tier_label: min_score}``.
            The highest matching threshold wins.  Defaults to
            ``{"Elite": 75, "High": 50, "Average": 25}``.
        norm_clip_low: Lower percentile for min-max clip (default 0.05).
        norm_clip_high: Upper percentile for min-max clip (default 0.95).
        min_players: Minimum rows required for valid population analysis.
    """

    weights: GravityWeights = Field(default_factory=GravityWeights)
    columns: GravityColumns = Field(default_factory=GravityColumns)
    tier_thresholds: dict[str, float] = Field(
        default={"Elite": 75.0, "High": 50.0, "Average": 25.0}
    )
    norm_clip_low: float = Field(default=0.05, ge=0.0, lt=0.5)
    norm_clip_high: float = Field(default=0.95, gt=0.5, le=1.0)
    min_players: int = Field(default=5, ge=2)


# ---------------------------------------------------------------------------
# Result dataclass for a single player
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlayerGravityResult:
    """Gravity score breakdown for a single player.

    Attributes:
        player_id: NBA player ID.
        player_name: Player name (if available in input data).
        gravity_score: Final 0–100 gravity score.
        on_ball_gravity: Normalised on-ball sub-score (0–1).
        off_ball_gravity: Normalised off-ball sub-score (0–1).
        gravity_rank: Rank within the analysed population (1 = highest).
        gravity_tier: Qualitative tier label.
        components: Dict of all normalised component values.
    """

    player_id: Any
    player_name: str
    gravity_score: float
    on_ball_gravity: float
    off_ball_gravity: float
    gravity_rank: int
    gravity_tier: str
    components: dict[str, float]


# ---------------------------------------------------------------------------
# Standalone helpers
# ---------------------------------------------------------------------------

def normalise_series(
    series: pd.Series,
    clip_low: float = 0.05,
    clip_high: float = 0.95,
    invert: bool = False,
) -> pd.Series:
    """Percentile-clipped min-max normalisation to the [0, 1] range.

    Clips the series at the ``clip_low`` and ``clip_high`` quantiles before
    normalising to limit the influence of extreme outliers.

    Args:
        series: Numeric Series to normalise.  NaN values are propagated.
        clip_low: Lower quantile for clipping (default 0.05).
        clip_high: Upper quantile for clipping (default 0.95).
        invert: When ``True``, returns ``1 - normalised`` so that higher raw
            values map to lower scores (e.g. for defender distance where
            *shorter* distance means *more* defensive pressure → higher gravity).

    Returns:
        Normalised Series with values in ``[0, 1]``.  Returns a constant
        ``0.5`` Series when all non-NaN values are identical.
    """
    valid = series.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index)

    lo = float(valid.quantile(clip_low))
    hi = float(valid.quantile(clip_high))

    if hi == lo:
        # Degenerate case — all players identical on this dimension
        logger.debug("normalise_series: all values identical (%.4f); returning 0.5", lo)
        return pd.Series(0.5, index=series.index).where(series.notna(), other=np.nan)

    clipped = series.clip(lower=lo, upper=hi)
    normalised = (clipped - lo) / (hi - lo)

    if invert:
        normalised = 1.0 - normalised

    return normalised.clip(0.0, 1.0)


def score_to_tier(score: float, thresholds: dict[str, float]) -> str:
    """Map a 0–100 gravity score to a qualitative tier label.

    Thresholds are checked in descending order; the first matching label is
    returned.  Scores below all thresholds are labelled ``"Low"``.

    Args:
        score: Gravity score in the range [0, 100].
        thresholds: Mapping of ``{tier_label: minimum_score}``.

    Returns:
        Tier label string, e.g. ``"Elite"``, ``"High"``, ``"Average"``,
        or ``"Low"``.
    """
    for tier, min_score in sorted(thresholds.items(), key=lambda x: -x[1]):
        if score >= min_score:
            return tier
    return "Low"


# ---------------------------------------------------------------------------
# GravityCalculator
# ---------------------------------------------------------------------------

class GravityCalculator:
    """Population-level Gravity Proxy Score computation engine.

    Accepts a DataFrame where each row is one player and columns correspond
    to NBA.com tracking stats (configurable via :class:`GravityColumns`).
    Computes on-ball and off-ball gravity sub-scores, blends them into a
    final 0–100 ``GRAVITY_SCORE``, and assigns rank and tier labels.

    All normalisation is population-relative — a player's score reflects
    their standing among the peers in the supplied DataFrame.

    Example:
        >>> from src.gravity_calculator import GravityCalculator, GravityConfig
        >>> gc = GravityCalculator(tracking_df, config=GravityConfig())
        >>> results = gc.calculate()
        >>> print(results[["PLAYER_NAME", "GRAVITY_SCORE", "GRAVITY_TIER"]].head(10))
        >>> print(gc.get_player_gravity(player_id=201939))  # Curry

    Args:
        tracking_df: One row per player.  Must contain the columns named in
            ``config.columns``.  Missing optional columns are imputed with the
            population median and a warning is emitted.
        config: :class:`GravityConfig` instance.  Defaults to
            ``GravityConfig()``.
    """

    # Columns that are strictly required; analysis cannot proceed without them
    _REQUIRED_COLS: tuple[str, ...] = (
        "player_id", "three_pa_rate", "three_p_pct", "usg_rate",
    )
    # Optional columns — imputed with population median if missing
    _OPTIONAL_COLS: tuple[str, ...] = (
        "avg_defender_distance", "off_ball_scoring_freq",
        "pullup_freq", "cs_freq",
    )

    def __init__(
        self,
        tracking_df: pd.DataFrame,
        config: GravityConfig | None = None,
    ) -> None:
        self.config = config or GravityConfig()
        self._df = tracking_df.copy()
        self._validate()
        self._impute_missing()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calculate(self) -> pd.DataFrame:
        """Run the full gravity scoring pipeline.

        Returns:
            A copy of the input DataFrame enriched with:

            Normalised components (prefixed ``_NORM_``, dropped from output):
                Used internally only; stripped before returning.

            Sub-scores:
                ``OFF_BALL_GRAVITY``  — normalised off-ball sub-score (0–1)
                ``ON_BALL_GRAVITY``   — normalised on-ball sub-score (0–1)

            Final score:
                ``GRAVITY_SCORE``     — blended, normalised score (0–100)
                ``GRAVITY_RANK``      — rank in population (1 = highest gravity)
                ``GRAVITY_TIER``      — ``"Elite"`` | ``"High"`` | ``"Average"`` | ``"Low"``
        """
        df = self._df.copy()
        df = self._add_derived_features(df)
        df = self._add_normalised_components(df)
        df = self._add_off_ball_gravity(df)
        df = self._add_on_ball_gravity(df)
        df = self._add_gravity_score(df)
        df = self._add_rank_and_tier(df)
        df = self._drop_internal_cols(df)
        logger.info(
            "GravityCalculator.calculate() complete — %d players, "
            "score range [%.1f, %.1f]",
            len(df), df["GRAVITY_SCORE"].min(), df["GRAVITY_SCORE"].max(),
        )
        return df

    def get_player_gravity(self, player_id: Any) -> PlayerGravityResult:
        """Return the gravity breakdown for a single player.

        Args:
            player_id: Value matching the ``player_id`` column in the
                input DataFrame.

        Returns:
            :class:`PlayerGravityResult` dataclass with all score components.

        Raises:
            KeyError: If ``player_id`` is not found in the dataset.
        """
        results = self.calculate()
        col_id = self.config.columns.player_id
        col_name = self.config.columns.player_name

        row_mask = results[col_id] == player_id
        if not row_mask.any():
            raise KeyError(
                f"player_id={player_id!r} not found in tracking DataFrame."
            )

        row = results[row_mask].iloc[0]
        name = str(row[col_name]) if col_name in results.columns else str(player_id)

        # Collect per-component normalised values
        component_cols = [c for c in results.columns if c.startswith("_NORM_")]
        # Note: _drop_internal_cols removed them; rebuild from full pipeline
        df_full = self._df.copy()
        df_full = self._add_derived_features(df_full)
        df_full = self._add_normalised_components(df_full)
        player_row = df_full[df_full[col_id] == player_id].iloc[0]
        components = {
            col: round(float(player_row[col]), 4)
            for col in df_full.columns
            if col.startswith("_NORM_") and col in df_full.columns
        }

        return PlayerGravityResult(
            player_id=player_id,
            player_name=name,
            gravity_score=round(float(row["GRAVITY_SCORE"]), 2),
            on_ball_gravity=round(float(row["ON_BALL_GRAVITY"]), 4),
            off_ball_gravity=round(float(row["OFF_BALL_GRAVITY"]), 4),
            gravity_rank=int(row["GRAVITY_RANK"]),
            gravity_tier=str(row["GRAVITY_TIER"]),
            components=components,
        )

    def get_tier_summary(self) -> pd.DataFrame:
        """Return aggregated statistics grouped by gravity tier.

        Returns:
            DataFrame indexed by ``GRAVITY_TIER`` with columns:
            ``n_players``, ``mean_gravity``, ``min_gravity``,
            ``max_gravity``, ``mean_on_ball``, ``mean_off_ball``.
        """
        results = self.calculate()
        agg = (
            results.groupby("GRAVITY_TIER")
            .agg(
                n_players=("GRAVITY_SCORE", "count"),
                mean_gravity=("GRAVITY_SCORE", "mean"),
                min_gravity=("GRAVITY_SCORE", "min"),
                max_gravity=("GRAVITY_SCORE", "max"),
                mean_on_ball=("ON_BALL_GRAVITY", "mean"),
                mean_off_ball=("OFF_BALL_GRAVITY", "mean"),
            )
            .round(2)
        )
        # Sort by mean_gravity descending
        return agg.sort_values("mean_gravity", ascending=False)

    def get_tier(self, score: float) -> str:
        """Return the tier label for an arbitrary gravity score.

        Args:
            score: A gravity score in the range [0, 100].

        Returns:
            Tier label string.
        """
        return score_to_tier(score, self.config.tier_thresholds)

    # ------------------------------------------------------------------
    # Private — validation & imputation
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        """Ensure required columns are present and enough rows exist.

        Raises:
            ValueError: If required columns are missing or fewer than
                ``config.min_players`` rows are present.
        """
        col = self.config.columns
        required_actual = {
            "player_id": col.player_id,
            "three_pa_rate": col.three_pa_rate,
            "three_p_pct": col.three_p_pct,
            "usg_rate": col.usg_rate,
        }
        missing = [
            actual for logical, actual in required_actual.items()
            if actual not in self._df.columns
        ]
        if missing:
            raise ValueError(
                f"GravityCalculator: required columns missing from tracking_df: "
                f"{missing}"
            )
        if len(self._df) < self.config.min_players:
            raise ValueError(
                f"GravityCalculator: need at least {self.config.min_players} "
                f"players, got {len(self._df)}."
            )

    def _impute_missing(self) -> None:
        """Fill missing optional columns or NaNs with population medians.

        If an optional column is entirely absent from the DataFrame, it is
        created and filled with the median of that column's data type (0.0),
        and a warning is emitted.
        """
        col = self.config.columns
        optional_map = {
            col.avg_defender_distance: "AVG_DEFENDER_DISTANCE",
            col.off_ball_scoring_freq: "OFF_BALL_SCORING_FREQ",
            col.pullup_freq: "PULLUP_FREQ",
            col.cs_freq: "CS_FREQ",
        }
        for actual_col, logical in optional_map.items():
            if actual_col not in self._df.columns:
                logger.warning(
                    "Optional column '%s' not found; imputing with 0.0. "
                    "Gravity scores will be less accurate.",
                    actual_col,
                )
                self._df[actual_col] = 0.0
            else:
                median = self._df[actual_col].median()
                if pd.isna(median):
                    median = 0.0  # all values NaN (e.g. every API call failed)
                n_nan = self._df[actual_col].isna().sum()
                if n_nan > 0:
                    logger.debug(
                        "Imputing %d NaN values in '%s' with median=%.4f",
                        n_nan, actual_col, median,
                    )
                    self._df[actual_col] = self._df[actual_col].fillna(median)

    # ------------------------------------------------------------------
    # Private — pipeline stages
    # ------------------------------------------------------------------

    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute derived columns before normalisation.

        Derived columns:
            ``_PULLUP_CS_RATIO`` — pull-up FGA / (C&S FGA + ε).  Captures
            a player's tendency to create their own shot vs. spotting up.
            High ratio → primary creator; low ratio → off-ball specialist.

        Args:
            df: Working copy of the tracking DataFrame.

        Returns:
            DataFrame with derived columns appended.
        """
        col = self.config.columns
        eps = 1e-6
        df["_PULLUP_CS_RATIO"] = (
            pd.to_numeric(df[col.pullup_freq], errors="coerce")
            / (pd.to_numeric(df[col.cs_freq], errors="coerce") + eps)
        )
        return df

    def _add_normalised_components(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalise every raw component to [0, 1] (prefixed ``_NORM_``).

        Defender distance is **inverted** so that a shorter distance
        (tighter coverage) maps to a higher normalised value — indicating
        higher defensive attention and therefore higher gravity.

        Args:
            df: Working copy of the tracking DataFrame.

        Returns:
            DataFrame with ``_NORM_*`` columns appended.
        """
        col = self.config.columns
        lo = self.config.norm_clip_low
        hi = self.config.norm_clip_high

        # Off-ball components
        df["_NORM_3PA_RATE"] = normalise_series(
            pd.to_numeric(df[col.three_pa_rate], errors="coerce"), lo, hi
        )
        df["_NORM_3P_PCT"] = normalise_series(
            pd.to_numeric(df[col.three_p_pct], errors="coerce"), lo, hi
        )
        df["_NORM_DEF_DIST"] = normalise_series(
            pd.to_numeric(df[col.avg_defender_distance], errors="coerce"),
            lo, hi, invert=True,  # shorter distance → higher gravity
        )
        df["_NORM_OFF_BALL"] = normalise_series(
            pd.to_numeric(df[col.off_ball_scoring_freq], errors="coerce"), lo, hi
        )

        # On-ball components
        df["_NORM_USG"] = normalise_series(
            pd.to_numeric(df[col.usg_rate], errors="coerce"), lo, hi
        )
        df["_NORM_PULLUP"] = normalise_series(
            pd.to_numeric(df[col.pullup_freq], errors="coerce"), lo, hi
        )
        df["_NORM_PULLUP_CS"] = normalise_series(
            df["_PULLUP_CS_RATIO"], lo, hi
        )

        return df

    def _add_off_ball_gravity(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute the off-ball gravity sub-score as a weighted average.

        Uses ``_NORM_3PA_RATE``, ``_NORM_3P_PCT``, ``_NORM_DEF_DIST``,
        and ``_NORM_OFF_BALL`` with the weights from
        ``config.weights``.

        Args:
            df: Working copy containing ``_NORM_*`` columns.

        Returns:
            DataFrame with ``OFF_BALL_GRAVITY`` column appended.
        """
        w = self.config.weights
        weights = [w.three_pa_rate, w.three_p_pct, w.avg_defender_distance, w.off_ball_scoring_freq]
        total_w = sum(weights)
        if total_w == 0:
            df["OFF_BALL_GRAVITY"] = 0.0
            return df

        df["OFF_BALL_GRAVITY"] = (
            df["_NORM_3PA_RATE"] * w.three_pa_rate
            + df["_NORM_3P_PCT"] * w.three_p_pct
            + df["_NORM_DEF_DIST"] * w.avg_defender_distance
            + df["_NORM_OFF_BALL"] * w.off_ball_scoring_freq
        ) / total_w

        return df

    def _add_on_ball_gravity(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute the on-ball gravity sub-score as a weighted average.

        Uses ``_NORM_USG``, ``_NORM_PULLUP``, and ``_NORM_PULLUP_CS``
        with the weights from ``config.weights``.

        Args:
            df: Working copy containing ``_NORM_*`` columns.

        Returns:
            DataFrame with ``ON_BALL_GRAVITY`` column appended.
        """
        w = self.config.weights
        weights = [w.usg_rate, w.pullup_freq, w.pullup_cs_ratio]
        total_w = sum(weights)
        if total_w == 0:
            df["ON_BALL_GRAVITY"] = 0.0
            return df

        df["ON_BALL_GRAVITY"] = (
            df["_NORM_USG"] * w.usg_rate
            + df["_NORM_PULLUP"] * w.pullup_freq
            + df["_NORM_PULLUP_CS"] * w.pullup_cs_ratio
        ) / total_w

        return df

    def _add_gravity_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Blend on-ball and off-ball sub-scores and normalise to 0–100.

        The raw blend is normalised **again** across the population so the
        final scores span the full [0, 100] range regardless of input scale.

        Args:
            df: Working copy containing ``ON_BALL_GRAVITY`` and
                ``OFF_BALL_GRAVITY`` columns.

        Returns:
            DataFrame with ``GRAVITY_SCORE`` column appended.
        """
        w = self.config.weights
        blend_total = w.on_ball_blend + w.off_ball_blend

        raw = (
            df["ON_BALL_GRAVITY"] * w.on_ball_blend
            + df["OFF_BALL_GRAVITY"] * w.off_ball_blend
        ) / blend_total

        df["GRAVITY_SCORE"] = (
            normalise_series(raw, self.config.norm_clip_low, self.config.norm_clip_high) * 100.0
        ).clip(0.0, 100.0).fillna(0.0)  # players with missing data get minimum score

        return df

    def _add_rank_and_tier(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append ``GRAVITY_RANK`` (1 = highest) and ``GRAVITY_TIER`` columns.

        Args:
            df: Working copy containing ``GRAVITY_SCORE``.

        Returns:
            DataFrame with rank and tier columns appended.
        """
        df["GRAVITY_RANK"] = (
            df["GRAVITY_SCORE"]
            .rank(ascending=False, method="min", na_option="bottom")
            .fillna(len(df))  # belt-and-suspenders guard
            .astype(int)
        )
        df["GRAVITY_TIER"] = df["GRAVITY_SCORE"].apply(
            lambda s: score_to_tier(s, self.config.tier_thresholds)
        )
        return df

    @staticmethod
    def _drop_internal_cols(df: pd.DataFrame) -> pd.DataFrame:
        """Remove intermediate ``_NORM_*`` and ``_PULLUP_CS_RATIO`` columns.

        Args:
            df: Working copy with all pipeline columns present.

        Returns:
            Clean DataFrame without internal computation columns.
        """
        internal = [c for c in df.columns if c.startswith("_")]
        return df.drop(columns=internal, errors="ignore")

