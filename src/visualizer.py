"""
visualizer.py
-------------
Plotting utilities for:
  - Player form trajectories with rolling-average confidence bands
  - Gravity score leaderboards and tier heat-maps
  - Combined form × gravity scatter plots
"""

from __future__ import annotations

import logging
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)

_TIER_ORDER: list[str] = ["Elite", "High", "Average", "Low"]
_TIER_FILL: dict[str, str] = {
    "Elite":   "#2ca02c",
    "High":    "#3182bd",
    "Average": "#e6a817",
    "Low":     "#c0392b",
}


class Visualizer:
    """Plotting utilities for form trajectories and gravity charts.

    Args:
        analyzed_dfs: Mapping of ``{player_id: enriched_game_log}`` produced
            by :meth:`~src.form_analyzer.FormAnalyzer.analyze`.
        gravity_df: DataFrame produced by
            :meth:`~src.gravity_calculator.GravityCalculator.calculate`.
            Must contain ``PLAYER_NAME``, ``GRAVITY_SCORE``, ``GRAVITY_TIER``,
            ``ON_BALL_GRAVITY``, ``OFF_BALL_GRAVITY``.
        form_df: Optional aggregated form-summary DataFrame (one row per player).
            Required for :meth:`plot_form_gravity_scatter`.
        id_to_name: Optional ``{player_id: name}`` mapping used to label
            trajectory plots.
    """

    def __init__(
        self,
        analyzed_dfs: dict[int, pd.DataFrame],
        gravity_df: pd.DataFrame,
        form_df: pd.DataFrame | None = None,
        id_to_name: dict[int, str] | None = None,
    ) -> None:
        self.analyzed_dfs = analyzed_dfs
        self.gravity_df = gravity_df.copy()
        self.form_df = form_df.copy() if form_df is not None else None
        self.id_to_name = id_to_name or {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plot_form_trajectory(
        self,
        player_id: int,
        window: int = 5,
        metric: str = "PTS",
        figsize: tuple[float, float] = (14, 4),
    ) -> plt.Figure:
        """Plot a single player's rolling-average form trajectory.

        Displays individual game dots, a rolling mean with 95 % confidence
        band, a secondary rolling mean at ``window * 2``, a season mean
        reference line, and red shading over statistically significant slump
        periods.

        Args:
            player_id: NBA player ID.  Must be a key in :attr:`analyzed_dfs`.
            window: Primary rolling window size in games.  Defaults to 5.
            metric: Column to plot.  Defaults to ``"PTS"``.
            figsize: Matplotlib figure size.

        Returns:
            :class:`matplotlib.figure.Figure`.

        Raises:
            KeyError: If ``player_id`` is not present in :attr:`analyzed_dfs`.
            ValueError: If the required rolling columns are absent from the data.
        """
        if player_id not in self.analyzed_dfs:
            raise KeyError(f"player_id {player_id} not in analyzed_dfs.")

        df = self.analyzed_dfs[player_id]
        roll_col  = f"{metric}_ROLL_{window}"
        lower_col = f"{metric}_ROLL_{window}_LOWER"
        upper_col = f"{metric}_ROLL_{window}_UPPER"
        roll2_col = f"{metric}_ROLL_{window * 2}"

        for col in (roll_col, lower_col, upper_col):
            if col not in df.columns:
                raise ValueError(
                    f"Column '{col}' not found. "
                    "Run FormAnalyzer.analyze() with the matching window."
                )

        name = self.id_to_name.get(player_id, str(player_id))
        fig, ax = plt.subplots(figsize=figsize)

        ax.fill_between(
            df["GAME_DATE"],
            df[lower_col],
            df[upper_col],
            alpha=0.15,
            color="steelblue",
            label=f"{window}-gm band",
        )
        ax.scatter(
            df["GAME_DATE"], df[metric],
            s=14, alpha=0.4, color="gray", zorder=2, label=f"Game {metric}",
        )
        ax.plot(
            df["GAME_DATE"], df[roll_col],
            color="steelblue", lw=2.0, label=f"{window}-gm avg",
        )
        if roll2_col in df.columns:
            ax.plot(
                df["GAME_DATE"], df[roll2_col],
                color="darkorange", lw=1.4, ls="--",
                label=f"{window * 2}-gm avg",
            )
        if "IS_SLUMP" in df.columns and df["IS_SLUMP"].any():
            for _, row in df[df["IS_SLUMP"]].iterrows():
                ax.axvspan(
                    row["GAME_DATE"] - pd.Timedelta(days=1),
                    row["GAME_DATE"] + pd.Timedelta(days=1),
                    alpha=0.10,
                    color="red",
                )
        mu = float(df[metric].mean())
        ax.axhline(mu, color="black", lw=0.8, ls=":", alpha=0.6)
        ax.text(
            df["GAME_DATE"].iloc[-1], mu + 0.5,
            f"μ={mu:.1f}", fontsize=7.5, color="black",
        )
        ax.set_ylabel(metric, fontsize=10)
        ax.set_title(
            f"{name} — Rolling {metric} Trajectory  (2024-25)",
            fontsize=11, fontweight="bold",
        )
        ax.tick_params(axis="x", labelsize=8, rotation=20)
        ax.legend(fontsize=8, loc="upper left", ncol=4, framealpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return fig

    def plot_gravity_leaderboard(
        self,
        figsize: tuple[float, float] = (10, 10),
    ) -> plt.Figure:
        """Horizontal bar chart of gravity scores coloured by tier.

        Args:
            figsize: Matplotlib figure size.

        Returns:
            :class:`matplotlib.figure.Figure`.
        """
        df = self.gravity_df.sort_values("GRAVITY_SCORE", ascending=True)
        fig, ax = plt.subplots(figsize=figsize)
        bar_colours = [_TIER_FILL.get(str(t), "#888888") for t in df["GRAVITY_TIER"]]
        bars = ax.barh(
            df["PLAYER_NAME"], df["GRAVITY_SCORE"],
            color=bar_colours, edgecolor="white", linewidth=0.5,
        )
        for bar, score in zip(bars, df["GRAVITY_SCORE"]):
            ax.text(
                float(score) + 0.4,
                bar.get_y() + bar.get_height() / 2,
                f"{score:.1f}", va="center", fontsize=7.5,
            )
        for threshold, label in [(75, "Elite"), (50, "High"), (25, "Average")]:
            ax.axvline(threshold, ls="--", lw=0.8, color="gray", alpha=0.6)
            ax.text(
                threshold + 0.5, 0.5, label, fontsize=7, color="gray",
                transform=ax.get_xaxis_transform(), va="bottom",
            )
        patches = [mpatches.Patch(color=_TIER_FILL[t], label=t) for t in _TIER_ORDER]
        ax.legend(handles=patches, fontsize=9, loc="lower right", framealpha=0.9)
        ax.set_xlabel("Gravity Score (0–100)", fontsize=10)
        ax.set_title(
            "Player Gravity Proxy Scores — 2024-25 Season\n"
            "(higher = more defensive attention commanded)",
            fontsize=12, pad=10,
        )
        ax.set_xlim(0, 106)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        return fig

    def plot_form_gravity_scatter(
        self,
        figsize: tuple[float, float] = (12, 8),
    ) -> plt.Figure:
        """Scatter of on-ball vs off-ball gravity scores, coloured by tier.

        Args:
            figsize: Matplotlib figure size.

        Returns:
            :class:`matplotlib.figure.Figure`.
        """
        df = self.gravity_df
        fig, ax = plt.subplots(figsize=figsize)
        for tier in _TIER_ORDER:
            sub = df[df["GRAVITY_TIER"] == tier]
            ax.scatter(
                sub["OFF_BALL_GRAVITY"], sub["ON_BALL_GRAVITY"],
                label=f"{tier} (n={len(sub)})",
                color=_TIER_FILL[tier], s=90, alpha=0.85, zorder=3,
            )
            for _, row in sub.iterrows():
                last_name = str(row["PLAYER_NAME"]).split()[-1]
                ax.annotate(
                    last_name,
                    (row["OFF_BALL_GRAVITY"], row["ON_BALL_GRAVITY"]),
                    xytext=(4, 3), textcoords="offset points",
                    fontsize=7, alpha=0.85,
                )
        ax.axhline(0.5, ls="--", lw=0.8, color="gray", alpha=0.45)
        ax.axvline(0.5, ls="--", lw=0.8, color="gray", alpha=0.45)
        kw: dict[str, Any] = dict(fontsize=8, color="gray", alpha=0.55)
        ax.text(0.02, 0.97, "High creation\nLow spacing",
                transform=ax.transAxes, va="top", **kw)
        ax.text(0.98, 0.97, "Elite gravity\n(both dimensions)",
                transform=ax.transAxes, va="top", ha="right", **kw)
        ax.text(0.02, 0.03, "Role player zone",
                transform=ax.transAxes, **kw)
        ax.text(0.98, 0.03, "Pure shooter\n/ spacer",
                transform=ax.transAxes, ha="right", **kw)
        ax.set_xlabel("Off-Ball Gravity  (spacing / shooting threat)", fontsize=11)
        ax.set_ylabel("On-Ball Gravity  (creation / usage)", fontsize=11)
        ax.set_title(
            "Player Gravity — On-Ball vs Off-Ball Sub-Scores (2024-25)",
            fontsize=13, pad=12,
        )
        ax.legend(fontsize=9, framealpha=0.9, loc="lower center",
                  bbox_to_anchor=(0.5, -0.12), ncol=4)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        return fig
