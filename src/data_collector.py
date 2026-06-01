"""
data_collector.py
-----------------
Fetches NBA season game logs via nba_api, computes per-game efficiency metrics
(TS%, eFG%, PER proxy), and persists data to the data/ directory.

Classes:
    CollectorConfig  — Pydantic settings model for runtime configuration.
    DataCollector    — Fetches, enriches, caches, and combines player game logs.

Standalone helpers:
    compute_ts_pct   — True Shooting % formula.
    compute_efg_pct  — Effective Field Goal % formula.
    compute_per_proxy — Simplified PER proxy from basic box-score columns.
    parse_minutes    — Parses "MM:SS" or numeric minute strings to float.

Additional classes:
    TrackingCollector — Fetches shot-type frequencies, official USG%, and
        rotation player rosters from NBA.com tracking endpoints.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from nba_api.stats.endpoints import (
    LeagueDashPlayerStats,
    LeagueDashPtStats,
    PlayerGameLog,
    ShotChartDetail,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Logging setup (called once at module level; notebooks can override)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ---------------------------------------------------------------------------
# Configuration model
# ---------------------------------------------------------------------------

class CollectorConfig(BaseModel):
    """Runtime configuration for :class:`DataCollector`.

    Args:
        season: NBA season string in ``YYYY-YY`` format, e.g. ``'2024-25'``.
        season_type: One of ``'Regular Season'``, ``'Playoffs'``,
            or ``'Pre Season'``.
        raw_data_dir: Directory for raw per-player CSV files.
        processed_data_dir: Directory for the combined processed CSV.
        request_delay: Polite pause (seconds) inserted between API calls.
        max_retries: Maximum retry attempts for a single failing request.
        retry_min_wait: Minimum back-off wait (seconds) before the first retry.
        retry_max_wait: Upper cap (seconds) on exponential back-off wait.
    """

    season: str = "2024-25"
    season_type: str = "Regular Season"
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    request_delay: float = Field(default=0.6, ge=0.0)
    max_retries: int = Field(default=5, ge=1)
    retry_min_wait: float = Field(default=2.0, ge=0.0)
    retry_max_wait: float = Field(default=60.0, ge=1.0)

    model_config = {"arbitrary_types_allowed": True}


# ---------------------------------------------------------------------------
# Standalone metric helpers
# ---------------------------------------------------------------------------

def parse_minutes(value: Any) -> float:
    """Convert a ``MIN`` field value to a decimal float.

    The ``nba_api`` ``PlayerGameLog`` endpoint returns minutes either as a
    numeric string (e.g. ``'33'``) or in ``'MM:SS'`` format (e.g. ``'33:24'``).
    Both forms are handled here.

    Args:
        value: Raw value from the ``MIN`` column (string, float, or NaN).

    Returns:
        Decimal minutes as a float, or ``NaN`` if the value cannot be parsed.
    """
    if pd.isna(value):
        return float("nan")
    raw = str(value).strip()
    if ":" in raw:
        parts = raw.split(":", 1)
        try:
            return float(parts[0]) + float(parts[1]) / 60.0
        except ValueError:
            return float("nan")
    try:
        return float(raw)
    except ValueError:
        return float("nan")


def compute_ts_pct(
    pts: pd.Series,
    fga: pd.Series,
    fta: pd.Series,
) -> pd.Series:
    """Compute True Shooting Percentage per game.

    Formula:

    .. math::

        TS\\% = \\frac{PTS}{2 \\times (FGA + 0.44 \\times FTA)}

    Args:
        pts: Points scored per game.
        fga: Field goal attempts per game.
        fta: Free throw attempts per game.

    Returns:
        ``TS%`` as a float Series. Rows with a zero denominator become ``NaN``.
    """
    denominator = 2.0 * (fga + 0.44 * fta)
    return pts.divide(denominator.replace(0.0, np.nan))


def compute_efg_pct(
    fgm: pd.Series,
    fg3m: pd.Series,
    fga: pd.Series,
) -> pd.Series:
    """Compute Effective Field Goal Percentage per game.

    Formula:

    .. math::

        eFG\\% = \\frac{FGM + 0.5 \\times FG3M}{FGA}

    Args:
        fgm: Field goals made per game.
        fg3m: Three-pointers made per game.
        fga: Field goal attempts per game.

    Returns:
        ``eFG%`` as a float Series. Rows with zero FGA become ``NaN``.
    """
    return (fgm + 0.5 * fg3m).divide(fga.replace(0.0, np.nan))


def compute_per_proxy(df: pd.DataFrame) -> pd.Series:
    """Compute a simplified PER proxy from standard box-score columns.

    This is an approximation of John Hollinger's Player Efficiency Rating
    using only the columns available from ``PlayerGameLog``.

    Formula (per minute):

    .. math::

        PER_{proxy} = \\frac{1}{MIN} \\times \\left(
            PTS + 0.4 \\cdot FGM - 0.7 \\cdot FGA
            - 0.4 \\cdot (FTA - FTM)
            + 0.7 \\cdot OREB + 0.3 \\cdot DREB
            + STL + 0.7 \\cdot AST + 0.7 \\cdot BLK
            - 0.4 \\cdot PF - TOV
        \\right)

    Args:
        df: DataFrame with standard box-score columns. Must include ``MIN``,
            ``PTS``, ``FGM``, ``FGA``, ``FTM``, ``FTA``, ``OREB``, ``DREB``,
            ``STL``, ``AST``, ``BLK``, ``PF``, and ``TOV``.

    Returns:
        PER proxy as a float Series. Rows where ``MIN <= 0`` become ``NaN``.
    """
    minutes = df["MIN_DECIMAL"].replace(0.0, np.nan)
    raw = (
        df["PTS"]
        + 0.4 * df["FGM"]
        - 0.7 * df["FGA"]
        - 0.4 * (df["FTA"] - df["FTM"])
        + 0.7 * df["OREB"]
        + 0.3 * df["DREB"]
        + df["STL"]
        + 0.7 * df["AST"]
        + 0.7 * df["BLK"]
        - 0.4 * df["PF"]
        - df["TOV"]
    )
    return raw.divide(minutes)


# ---------------------------------------------------------------------------
# DataCollector
# ---------------------------------------------------------------------------

class DataCollector:
    """Fetches, enriches, caches, and combines NBA player game logs.

    Handles NBA.com rate limiting via polite request delays and exponential
    back-off retry logic (powered by ``tenacity``). Computed efficiency
    columns (``TS_PCT``, ``EFG_PCT``, ``PER_PROXY``) are appended before
    data is written to disk.

    Example:
        >>> from src.data_collector import DataCollector, CollectorConfig
        >>> config = CollectorConfig(season="2024-25")
        >>> collector = DataCollector(player_ids=[2544, 1629029], config=config)
        >>> df = collector.collect_all()
        >>> print(df[["PLAYER_ID", "GAME_DATE", "PTS", "TS_PCT"]].head())

    Args:
        player_ids: List of NBA player IDs to collect game logs for.
            Do **not** hard-code these here — pass them from a constants file
            or a config dictionary in the calling notebook.
        config: :class:`CollectorConfig` instance. Defaults to a
            ``CollectorConfig()`` with season ``'2024-25'``.
    """

    _NUMERIC_COLS: tuple[str, ...] = (
        "PTS", "FGM", "FGA", "FG_PCT",
        "FG3M", "FG3A", "FG3_PCT",
        "FTM", "FTA", "FT_PCT",
        "OREB", "DREB", "REB",
        "AST", "STL", "BLK", "TOV", "PF",
        "PLUS_MINUS",
    )

    def __init__(
        self,
        player_ids: list[int],
        config: CollectorConfig | None = None,
    ) -> None:
        self.player_ids = player_ids
        self.config = config or CollectorConfig()
        self._ensure_dirs()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ensure_dirs(self) -> None:
        """Create ``raw_data_dir`` and ``processed_data_dir`` if absent."""
        self.config.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.config.processed_data_dir.mkdir(parents=True, exist_ok=True)

    def _fetch_with_retry(self, player_id: int) -> pd.DataFrame:
        """Fetch the raw ``PlayerGameLog`` DataFrame with exponential back-off.

        Retries on any exception (network errors, JSON decode errors, HTTP
        rate-limit responses) up to ``config.max_retries`` times.

        Args:
            player_id: NBA player ID.

        Returns:
            Raw DataFrame as returned by ``nba_api``.

        Raises:
            RetryError: If all retry attempts are exhausted.
            Exception: Re-raised last exception if ``reraise=True``.
        """

        @retry(
            reraise=True,
            retry=retry_if_exception_type(Exception),
            stop=stop_after_attempt(self.config.max_retries),
            wait=wait_exponential(
                multiplier=1,
                min=self.config.retry_min_wait,
                max=self.config.retry_max_wait,
            ),
        )
        def _call() -> pd.DataFrame:
            logger.info("Fetching game log — player_id=%d, season=%s", player_id, self.config.season)
            endpoint = PlayerGameLog(
                player_id=str(player_id),
                season=self.config.season,
                season_type_all_star=self.config.season_type,
            )
            frames = endpoint.get_data_frames()
            if not frames or frames[0].empty:
                raise ValueError(f"Empty response for player_id={player_id}")
            return frames[0]

        return _call()

    def _enrich(self, df: pd.DataFrame, player_id: int) -> pd.DataFrame:
        """Append derived efficiency columns to a raw game log DataFrame.

        Added columns:
            - ``MIN_DECIMAL`` — Minutes played as a decimal float.
            - ``TS_PCT``      — True Shooting %.
            - ``EFG_PCT``     — Effective Field Goal %.
            - ``PER_PROXY``   — Simplified PER proxy (per minute).
            - ``PLAYER_ID``   — Integer player identifier.
            - ``GAME_DATE``   — Parsed as ``datetime64``.

        Args:
            df: Raw game log DataFrame from ``nba_api``.
            player_id: NBA player ID injected as a column.

        Returns:
            Enriched DataFrame sorted ascending by ``GAME_DATE``.
        """
        df = df.copy()

        # --- Date parsing ---------------------------------------------------
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
        df = df.sort_values("GAME_DATE").reset_index(drop=True)

        # --- Numeric coercion -----------------------------------------------
        for col in self._NUMERIC_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # --- Minutes (handle both numeric and MM:SS formats) ----------------
        df["MIN_DECIMAL"] = df["MIN"].apply(parse_minutes)

        # --- Derived metrics ------------------------------------------------
        df["TS_PCT"] = compute_ts_pct(df["PTS"], df["FGA"], df["FTA"])
        df["EFG_PCT"] = compute_efg_pct(df["FGM"], df["FG3M"], df["FGA"])
        df["PER_PROXY"] = compute_per_proxy(df)

        # --- Inject player ID -----------------------------------------------
        df["PLAYER_ID"] = player_id

        return df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def collect_player(
        self,
        player_id: int,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch, enrich, and cache game logs for a single player.

        If a cached CSV already exists at
        ``data/raw/<player_id>_gamelogs.csv`` and ``force_refresh`` is
        ``False``, the file is read directly without making an API call.

        Args:
            player_id: NBA player ID.
            force_refresh: When ``True``, re-fetches from the API even if a
                cached file exists.

        Returns:
            Enriched game log DataFrame for the requested player.

        Raises:
            RetryError: If all API retry attempts are exhausted.
        """
        cache_path = self.config.raw_data_dir / f"{player_id}_gamelogs.csv"

        if cache_path.exists() and not force_refresh:
            logger.info(
                "Cache hit — loading player_id=%d from %s", player_id, cache_path
            )
            return pd.read_csv(cache_path, parse_dates=["GAME_DATE"])

        raw_df = self._fetch_with_retry(player_id)
        time.sleep(self.config.request_delay)

        enriched_df = self._enrich(raw_df, player_id)
        enriched_df.to_csv(cache_path, index=False)
        logger.info(
            "Saved %d games for player_id=%d → %s",
            len(enriched_df), player_id, cache_path,
        )
        return enriched_df

    def collect_all(self, force_refresh: bool = False) -> pd.DataFrame:
        """Collect game logs for every player ID and combine into one DataFrame.

        Players whose requests fail on every retry attempt are skipped with a
        warning; the remaining successful players are still returned.

        Args:
            force_refresh: When ``True``, re-fetches all players from the API,
                ignoring any cached files.

        Returns:
            Combined DataFrame sorted by ``PLAYER_ID`` then ``GAME_DATE``.
            The result is also saved to
            ``data/processed/all_players_gamelogs.csv``.

        Raises:
            RuntimeError: If **every** player fails to fetch.
        """
        frames: list[pd.DataFrame] = []
        failed: list[int] = []

        for pid in self.player_ids:
            try:
                frames.append(self.collect_player(pid, force_refresh=force_refresh))
            except (RetryError, Exception) as exc:
                logger.warning(
                    "Skipping player_id=%d — all retries exhausted: %s", pid, exc
                )
                failed.append(pid)

        if not frames:
            raise RuntimeError(
                f"No game logs could be fetched. All {len(failed)} player(s) failed."
            )

        if failed:
            logger.warning("Skipped %d player(s): %s", len(failed), failed)

        combined = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["PLAYER_ID", "GAME_DATE"])
            .reset_index(drop=True)
        )

        out_path = self.config.processed_data_dir / "all_players_gamelogs.csv"
        combined.to_csv(out_path, index=False)
        logger.info(
            "Combined dataset written: %d rows × %d cols → %s",
            len(combined), combined.shape[1], out_path,
        )
        return combined

    def load_processed(self) -> pd.DataFrame:
        """Load the previously saved combined game log from disk.

        Returns:
            Combined DataFrame loaded from
            ``data/processed/all_players_gamelogs.csv``.

        Raises:
            FileNotFoundError: If :meth:`collect_all` has not been run yet.
        """
        path = self.config.processed_data_dir / "all_players_gamelogs.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Processed data not found at '{path}'. "
                "Run collect_all() first to generate it."
            )
        return pd.read_csv(path, parse_dates=["GAME_DATE"])

    def get_player_summary(self, player_id: int) -> dict[str, Any]:
        """Return season-level summary statistics for a single player.

        Loads from the cached raw CSV if available; calls
        :meth:`collect_player` otherwise.

        Args:
            player_id: NBA player ID.

        Returns:
            Dictionary with keys ``player_id``, ``games``, ``mean_pts``,
            ``std_pts``, ``mean_ts_pct``, ``mean_efg_pct``, ``mean_per_proxy``.
        """
        df = self.collect_player(player_id)
        return {
            "player_id": player_id,
            "games": len(df),
            "mean_pts": round(df["PTS"].mean(), 2),
            "std_pts": round(df["PTS"].std(), 2),
            "mean_ts_pct": round(df["TS_PCT"].mean(), 4),
            "mean_efg_pct": round(df["EFG_PCT"].mean(), 4),
            "mean_per_proxy": round(df["PER_PROXY"].mean(), 4),
        }


# ---------------------------------------------------------------------------
# TrackingCollector
# ---------------------------------------------------------------------------

class TrackingCollector:
    """Fetches per-player tracking and usage stats from NBA.com endpoints.

    Provides three real data columns that replace the approximated values
    used in earlier gravity-score computations:

    - ``USG_RATE``    — official usage rate from ``LeagueDashPlayerStats``
      (replaces the game-log approximation).
    - ``CS_FREQ``     — catch-and-shoot FGA share from ``LeagueDashPtStats``
      (replaces median imputation).
    - ``PULLUP_FREQ`` — pull-up FGA share from ``LeagueDashPtStats``
      (replaces median imputation).

    Also exposes :meth:`fetch_rotation_players` to discover all qualifying
    rotation players dynamically rather than using a hard-coded top-30 list.

    Results are cached to ``data/processed/tracking_stats.csv`` so
    subsequent runs load from disk without hitting the API again.

    Args:
        config: :class:`CollectorConfig` instance (season, dirs, delays, etc.).
    """

    def __init__(self, config: CollectorConfig | None = None) -> None:
        self.config = config or CollectorConfig()
        self.config.processed_data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_rotation_players(
        self,
        min_games: int = 30,
        min_mpg: float = 20.0,
    ) -> tuple[list[int], pd.DataFrame]:
        """Return all rotation-level players meeting minimum thresholds.

        Uses ``LeagueDashPlayerStats`` (PerGame) to filter by games played
        and minutes per game — no hard-coded player list required.

        Args:
            min_games: Minimum games-played threshold (default 30).
            min_mpg: Minimum minutes-per-game threshold (default 20.0).

        Returns:
            ``(player_id_list, summary_DataFrame)`` where the DataFrame
            contains ``PLAYER_ID``, ``PLAYER_NAME``, ``TEAM_ABBREVIATION``,
            ``GP``, ``MIN``, ``PTS``, ``USG_PCT``.
        """
        logger.info(
            "Fetching rotation players — season=%s, GP≥%d, MPG≥%.1f",
            self.config.season, min_games, min_mpg,
        )
        raw = LeagueDashPlayerStats(
            season=self.config.season,
            season_type_all_star=self.config.season_type,
            per_mode_detailed="PerGame",
        ).get_data_frames()[0]
        time.sleep(self.config.request_delay)

        rotation = raw[
            (raw["GP"].astype(float) >= min_games) &
            (raw["MIN"].astype(float) >= min_mpg)
        ].copy()

        summary_cols = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION",
                        "GP", "MIN", "PTS", "USG_PCT"]
        summary = (
            rotation[[c for c in summary_cols if c in rotation.columns]]
            .sort_values("PTS", ascending=False)
            .reset_index(drop=True)
        )
        logger.info("Found %d rotation players.", len(summary))
        return summary["PLAYER_ID"].tolist(), summary

    def fetch_tracking_stats(
        self,
        player_ids: list[int] | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch and merge official USG% plus shot-type tracking frequencies.

        Makes three NBA.com API calls:
        1. ``LeagueDashPlayerStats`` → official ``USG_RATE`` and per-game FGA.
        2. ``LeagueDashPtStats(CatchShoot)`` → catch-and-shoot FGA per game.
        3. ``LeagueDashPtStats(PullUpShoot)`` → pull-up FGA per game.

        Derives:
        - ``CS_FREQ     = CATCH_SHOOT_FGA / FGA``
        - ``PULLUP_FREQ = PULL_UP_FGA / FGA``

        Results are cached at ``data/processed/tracking_stats.csv``.

        Args:
            player_ids: Optional list of player IDs to return. When ``None``,
                all players in the season are returned.
            force_refresh: Re-fetch from the API even if a cache file exists.

        Returns:
            DataFrame with columns:
            ``PLAYER_ID``, ``PLAYER_NAME``, ``GP``, ``MIN``,
            ``USG_RATE``, ``CS_FREQ``, ``PULLUP_FREQ``.
        """
        cache_path = self.config.processed_data_dir / "tracking_stats.csv"

        if cache_path.exists() and not force_refresh:
            logger.info("Loading tracking stats from cache: %s", cache_path)
            df = pd.read_csv(cache_path)
            if player_ids is not None:
                df = df[df["PLAYER_ID"].isin(player_ids)].reset_index(drop=True)
            return df

        logger.info("Fetching tracking stats from NBA.com (3 API calls)...")

        # ── 1. Official per-game stats (USG%, FGA) ────────────────────────
        # MeasureType="Advanced" is required — USG_PCT is absent from Base.
        dash = LeagueDashPlayerStats(
            season=self.config.season,
            season_type_all_star=self.config.season_type,
            per_mode_detailed="PerGame",
            measure_type_detailed_defense="Advanced",
        ).get_data_frames()[0]
        time.sleep(self.config.request_delay)

        player_stats = dash[
            ["PLAYER_ID", "PLAYER_NAME", "GP", "MIN", "FGA", "USG_PCT"]
        ].copy()
        player_stats["PLAYER_ID"] = player_stats["PLAYER_ID"].astype(int)
        player_stats["USG_RATE"]  = (player_stats["USG_PCT"] / 100.0).round(4)

        # ── 2. Catch-and-shoot tracking ───────────────────────────────────
        cs_raw = LeagueDashPtStats(
            season=self.config.season,
            season_type_all_star=self.config.season_type,
            per_mode_simple="PerGame",
            player_or_team="Player",
            pt_measure_type="CatchShoot",
        ).get_data_frames()[0]
        time.sleep(self.config.request_delay)

        cs = cs_raw[["PLAYER_ID", "CATCH_SHOOT_FGA"]].copy()
        cs["PLAYER_ID"] = cs["PLAYER_ID"].astype(int)

        # ── 3. Pull-up tracking ───────────────────────────────────────────
        pu_raw = LeagueDashPtStats(
            season=self.config.season,
            season_type_all_star=self.config.season_type,
            per_mode_simple="PerGame",
            player_or_team="Player",
            pt_measure_type="PullUpShot",
        ).get_data_frames()[0]
        time.sleep(self.config.request_delay)

        pu = pu_raw[["PLAYER_ID", "PULL_UP_FGA"]].copy()
        pu["PLAYER_ID"] = pu["PLAYER_ID"].astype(int)

        # ── Merge and derive shot-type frequencies ────────────────────────
        merged = (
            player_stats
            .merge(cs, on="PLAYER_ID", how="left")
            .merge(pu, on="PLAYER_ID", how="left")
        )
        merged["CATCH_SHOOT_FGA"] = pd.to_numeric(
            merged["CATCH_SHOOT_FGA"], errors="coerce"
        ).fillna(0.0)
        merged["PULL_UP_FGA"] = pd.to_numeric(
            merged["PULL_UP_FGA"], errors="coerce"
        ).fillna(0.0)

        fga_safe = pd.to_numeric(merged["FGA"], errors="coerce").clip(lower=1)
        merged["CS_FREQ"]     = (merged["CATCH_SHOOT_FGA"] / fga_safe).clip(0, 1).round(4)
        merged["PULLUP_FREQ"] = (merged["PULL_UP_FGA"]     / fga_safe).clip(0, 1).round(4)
        # CS_FREQ is the best available proxy for off-ball scoring participation.
        merged["OFF_BALL_SCORING_FREQ"] = merged["CS_FREQ"]

        result = merged[[
            "PLAYER_ID", "PLAYER_NAME", "GP", "MIN",
            "USG_RATE", "CS_FREQ", "PULLUP_FREQ", "OFF_BALL_SCORING_FREQ",
        ]].copy()

        # ── 4. Closest-defender distance (ShotChartDetail per player) ─────
        # Fetch only for the requested subset to keep runtime manageable.
        fetch_ids = player_ids if player_ids is not None else result["PLAYER_ID"].tolist()
        def_dist = self._fetch_defender_distance(fetch_ids)
        result = result.merge(def_dist, on="PLAYER_ID", how="left")

        result.to_csv(cache_path, index=False)
        logger.info(
            "Tracking stats saved → %s  (%d players)", cache_path, len(result)
        )

        if player_ids is not None:
            result = result[result["PLAYER_ID"].isin(player_ids)].reset_index(drop=True)
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fetch_defender_distance(self, player_ids: list[int]) -> pd.DataFrame:
        """Fetch average closest-defender distance per player from ShotChartDetail.

        Aggregates ``CLOSE_DEF_DIST_RANGE`` buckets across all FGA using
        midpoint-weighted averaging:

        * ``"0-2 Feet - Very Tight"`` → 1.0 ft
        * ``"2-4 Feet - Tight"``      → 3.0 ft
        * ``"4-6 Feet - Open"``       → 5.0 ft
        * ``"6+ Feet - Wide Open"``   → 7.5 ft

        Lower values indicate tighter coverage (higher defensive attention),
        so ``gravity_calculator`` normalises this column with ``invert=True``.

        Args:
            player_ids: Player IDs to fetch. One API call is made per player.

        Returns:
            DataFrame with columns ``PLAYER_ID`` and ``AVG_DEFENDER_DISTANCE``
            (``NaN`` for players whose shot chart is unavailable).
        """
        BUCKET_MIDPOINTS: dict[str, float] = {
            "0-2 Feet - Very Tight": 1.0,
            "2-4 Feet - Tight":      3.0,
            "4-6 Feet - Open":       5.0,
            "6+ Feet - Wide Open":   7.5,
        }

        records: list[dict[str, Any]] = []
        n = len(player_ids)
        for idx, pid in enumerate(player_ids, 1):
            logger.debug("  Defender distance [%d/%d] player_id=%d", idx, n, pid)
            try:
                shots = ShotChartDetail(
                    player_id=pid,
                    team_id=0,
                    season_nullable=self.config.season,
                    season_type_all_star=self.config.season_type,
                    context_measure_simple="FGA",
                ).get_data_frames()[0]
                time.sleep(self.config.request_delay)

                if shots.empty or "CLOSE_DEF_DIST_RANGE" not in shots.columns:
                    records.append({"PLAYER_ID": pid, "AVG_DEFENDER_DISTANCE": float("nan")})
                    continue

                bucket_counts = shots["CLOSE_DEF_DIST_RANGE"].value_counts()
                total = float(bucket_counts.sum())
                if total == 0:
                    records.append({"PLAYER_ID": pid, "AVG_DEFENDER_DISTANCE": float("nan")})
                    continue

                weighted_sum = sum(
                    float(bucket_counts.get(bucket, 0)) * midpt
                    for bucket, midpt in BUCKET_MIDPOINTS.items()
                )
                avg_dist = round(weighted_sum / total, 3)
                records.append({"PLAYER_ID": pid, "AVG_DEFENDER_DISTANCE": avg_dist})

            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not fetch shot chart for player %d: %s", pid, exc
                )
                records.append({"PLAYER_ID": pid, "AVG_DEFENDER_DISTANCE": float("nan")})

        logger.info(
            "Defender distance fetched for %d players (NaN: %d).",
            len(records),
            sum(1 for r in records if pd.isna(r["AVG_DEFENDER_DISTANCE"])),
        )
        return pd.DataFrame(records)

