# NBA Player Form & Gravity Analysis

> *"Basketball performance is probabilistic. A player having a bad stretch of
> games is not automatically a slump — but at some point, the probability of
> it being 'just bad luck' becomes statistically negligible. We want to find
> that threshold."*

A portfolio-quality Python data science project that applies probabilistic
thinking and sports-analytics intuition to NBA player performance data.
Inspired by the way ESPNcricinfo's analytics teams model batting form in
cricket — where slumps are treated as statistical phenomena rather than
narrative ones — this project asks the same question of basketball.

---

## Table of Contents

1. [Motivation](#motivation)
2. [Research Questions](#research-questions)
3. [Methodology](#methodology)
4. [Project Structure](#project-structure)
5. [Setup](#setup)
6. [Usage](#usage)
7. [Findings by Notebook](#findings-by-notebook)
8. [Key Inferences](#key-inferences)
9. [Limitations & Future Work](#limitations--future-work)

---

## Motivation

Traditional basketball commentary treats a player's bad run of games as a
story — fatigue, confidence, coaching decisions. What it rarely does is ask
*how likely* that bad run is under the null hypothesis that the player's
underlying ability has not changed.

This project borrows a framework from cricket analytics:

> A batsman's scoring follows an approximately exponential distribution.
> Successive scores are (roughly) independent. Therefore the probability of
> N consecutive scores below a threshold is p^N — and at some N, that
> probability drops below any reasonable significance threshold.

We apply the same logic to NBA per-game scoring and efficiency, replacing
the exponential distribution with each player's empirical game-score
distribution, and ask: **at what streak length can we confidently say a
player is in a real slump?**

We pair this with a second novel metric — **Player Gravity** — that
measures how much defensive attention a player commands even *off* the ball,
and then connects the two to explore whether high-gravity players are more
resilient to slumps.

---

## Research Questions

| # | Question |
|---|---|
| 1 | Do high-gravity players recover from scoring slumps faster than low-gravity players? |
| 2 | Does a player's gravity score remain stable even when their scoring dips into a statistically significant slump? |
| 3 | Which players have the largest gap between gravity score and actual scoring output? (Who creates the most value *off* the ball?) |
| 4 | Does the distribution of gravity scores across a roster correlate with team offensive efficiency (ORtg)? |

---

## Methodology

### Pillar 1 — Player Form Analysis

Each player's game-by-game scoring and efficiency (TS%, eFG%, PER proxy)
are modelled as samples from their own empirical distribution. The analysis
pipeline:

1. **Baseline** — Compute each player's season mean (μ) and standard
   deviation (σ) across all metrics.

2. **Rolling averages** — Compute rolling means over 5, 10, and 15-game
   windows to capture short-, medium-, and long-run form trends.

3. **Z-scores** — Standardise each game relative to the player's own
   baseline:

$$z_i = \frac{x_i - \mu}{\sigma}$$

4. **Rolling z-scores** — Test whether a rolling window is significantly
   below the baseline:

$$z_{roll,W} = \frac{\bar{x}_W - \mu}{\sigma / \sqrt{W}}$$

5. **Slump probability** — Model each game as a Bernoulli trial where
   `p = P(poor game)` is estimated empirically. Under the null hypothesis
   of i.i.d. outcomes:

$$P(N \text{ consecutive poor games}) = p^N$$

6. **Significance threshold** — The minimum streak length to reject the
   null at α = 0.05:

$$N_{min} = \left\lceil \frac{\log(\alpha)}{\log(p)} \right\rceil$$

7. **Slump flag** — A current streak of length N is a **statistically
   significant slump** when `p^N < 0.05`.

### Pillar 2 — Player Gravity Metric

The Gravity Proxy Score is a 0–100 composite built from publicly available
NBA.com tracking statistics. It has two sub-scores:

**Off-ball gravity** (spacing / shooting threat):

| Component | Weight | Rationale |
|---|---|---|
| 3PA rate | 0.25 | Threat volume — how often they attempt 3s |
| 3P% | 0.25 | Threat quality — how well they convert |
| Avg. defender distance (↓) | 0.30 | Direct defensive pressure (inverted: closer = higher gravity) |
| Off-ball scoring frequency | 0.20 | Movement and cutting danger |

**On-ball gravity** (primary-handler creation):

| Component | Weight | Rationale |
|---|---|---|
| Usage rate | 0.40 | Offensive centrality |
| Pull-up frequency | 0.35 | Self-creation ability |
| Pull-up / C&S ratio | 0.25 | Creation independence |

The final score is a configurable blend of both sub-scores, then
min-max normalised (with percentile clipping) to [0, 100].
Tiers: **Elite** ≥ 75 · **High** ≥ 50 · **Average** ≥ 25 · **Low** < 25.

---

## Project Structure

```
nba-form-gravity-analysis/
│
├── data/
│   ├── raw/                        # Per-player game log CSVs (auto-generated)
│   └── processed/                  # Combined dataset + EDA plots
│
├── notebooks/
│   ├── 01_data_collection.ipynb        # Fetch data, EDA, data quality checks
│   ├── 02_form_analysis.ipynb          # Slump detection for all 30 players
│   ├── 03_gravity_metric.ipynb         # Gravity score computation & leaderboard
│   ├── 04_combined_analysis.ipynb      # Form × Gravity cross-pillar research Qs
│   ├── 05_visualizations.ipynb         # Portfolio-quality charts & dashboards
│   └── 06_rotation_players_analysis.ipynb  # Full rotation pool (~150–180 players)
│
├── src/
│   ├── __init__.py
│   ├── data_collector.py           # DataCollector class + efficiency helpers
│   ├── form_analyzer.py            # FormAnalyzer class + probabilistic engine
│   ├── gravity_calculator.py       # GravityCalculator class + normalisation
│   └── visualizer.py               # Plotting utilities (Step 8)
│
├── tests/
│   └── test_metrics.py             # 50+ unit tests for FormAnalyzer & GravityCalculator
│
├── conftest.py                     # pytest path setup
├── requirements.txt                # Pinned dependencies (Python 3.9+)
└── README.md
```

---

## Setup

### Prerequisites

- Python 3.9 or later (tested on 3.9 and 3.11)
- Git

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/nba-form-gravity-analysis.git
cd nba-form-gravity-analysis

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Python 3.9 note

The pinned `requirements.txt` targets Python 3.11+. If you are on 3.9,
swap three lines before installing:

```
scipy==1.12.0        # was 1.13.1
pyarrow==16.1.0      # was 17.0.0
jupyterlab==4.1.8    # was 4.2.5
```

No source code changes are required — all files use
`from __future__ import annotations` for forward-compatible type hints.

### Launch Jupyter

```bash
jupyter lab
# or, for the classic interface:
jupyter notebook
```

Open the `notebooks/` folder and run the notebooks in order (01 → 06).

---

## Usage

### Running the full pipeline

```python
# Notebook 01 — collect data for the top-30 scorers
from src.data_collector import DataCollector, CollectorConfig

config    = CollectorConfig(season="2024-25")
collector = DataCollector(player_ids=PLAYER_IDS, config=config)
df        = collector.collect_all()          # cached to data/raw/
```

```python
# Notebook 02 — detect slumps for a single player
from src.form_analyzer import FormAnalyzer, FormAnalyzerConfig

fa      = FormAnalyzer(df[df.PLAYER_ID == 201939], config=FormAnalyzerConfig())
results = fa.analyze()

print(fa.get_slump_threshold())   # e.g. 6 — need 6 bad games in a row
print(fa.get_current_form())      # dict: form_score, is_in_slump, ...
print(fa.get_slump_periods())     # DataFrame of all slump episodes
```

```python
# Notebook 03 — compute gravity scores
from src.gravity_calculator import GravityCalculator, GravityConfig

gc      = GravityCalculator(tracking_df, config=GravityConfig())
scores  = gc.calculate()          # adds GRAVITY_SCORE, GRAVITY_TIER, GRAVITY_RANK
print(gc.get_player_gravity(player_id=201939))   # Curry's breakdown
print(gc.get_tier_summary())
```

```python
# Notebook 06 — expand to the full rotation pool
from src.data_collector import TrackingCollector, CollectorConfig

tc = TrackingCollector(config=CollectorConfig(season="2024-25"))
player_ids, roster_df = tc.fetch_rotation_players(min_games=30, min_mpg=20.0)
# Then run FormAnalyzer + GravityCalculator exactly as in notebooks 02–04
```

### Running the test suite

```bash
pytest tests/ -v
```

---

## Findings by Notebook

### Notebook 01 · Data Collection

- **30 players** fetched for 2024-25 (Shai Gilgeous-Alexander, Giannis,
  Jokić, Dončić, Tatum, KAT, LeBron, AD, Mitchell, Brunson, Haliburton,
  Booker, Lillard, Kyrie, Trae, Fox, Morant, Siakam, Adebayo, Garland,
  Cunningham, Banchero, Edwards, Curry, Durant, Leonard, Zion, Butler,
  Brown, Paul George).
- Efficiency metrics computed per game: `TS_PCT`, `EFG_PCT`, `PER_PROXY`.
- Three tracking columns merged in: `USG_RATE`, `CS_FREQ`, `PULLUP_FREQ`.
- Players with fewer than 30 games flagged (injury / trade mid-season).
- Pearson correlation heatmap shows PTS and MIN are the strongest
  co-variates; TS% and EFG% are tightly coupled but largely independent
  of rebounding and assist rate.

### Notebook 02 · Form Analysis

- **`N_min` threshold** varies substantially across the 30 players. Players
  with high game-to-game variance (typically high-usage ball-handlers) have
  larger `N_min` — a longer run of poor games is required to reject the null
  of random variation at α = 0.05.
- A player whose poor-game probability `p` is low (they rarely have a
  below-average game) can have an effectively infinite `N_min`, making them
  statistically un-slumpable within a normal season length.
- **Form leaderboard** identifies which of the 30 players are currently
  trending above or below their own season baseline on the composite
  5-game form score.
- Rolling trajectory plots reveal multi-week red-shaded slump regions;
  most confirmed slumps last 4–8 games before the streak resets.

### Notebook 03 · Gravity Metric

- **On-ball / off-ball split** separates three structural archetypes
  among the top-30:

  | Archetype | On-Ball | Off-Ball | Typical examples |
  |---|---|---|---|
  | Primary creator | High | Moderate | SGA, Dončić, Trae Young |
  | Pure spacer / shooter | Moderate | High | Curry, Booker |
  | Dual-threat elite | High | High | KD, LeBron, Jokić |

- Players in the upper-right quadrant (high on both axes) are the hardest
  to defend: no single scheme neutralises them.
- Missing tracking columns are imputed with population medians, giving all
  players a neutral baseline rather than penalising data gaps.
- Tier distribution in the top-30 cohort skews toward **High / Elite**,
  validating the player selection — high scorers tend to be structurally
  supported by the attention they command.

### Notebook 04 · Combined Form × Gravity

| RQ | Finding |
|---|---|
| **RQ1 — Slump recovery** | Boxplots show Elite/High-tier players trend toward shorter mean slump durations. OLS regression of gravity score vs episode length shows a negative slope, though significance depends on sample size per tier. |
| **RQ2 — Gravity stability** | Pearson r between `form_score` and `GRAVITY_SCORE` is near zero (expected < ±0.15), confirming the two metrics are largely orthogonal — gravity does not collapse during a scoring slump. |
| **RQ3 — Gravity–scoring gap** | The diverging bar chart reveals players whose gravity rank substantially exceeds their PPG rank: elite spacing specialists and high-USG bigs who draw double-teams disproportionate to their scoring volume. |
| **RQ4 — Consistency by tier** | Violin plots show Elite-tier players tend toward lower CV (more consistent scoring), though the relationship is noisy — some high-gravity players are also high-variance shot-creators. |

### Notebook 05 · Visualizations

Five publication-quality outputs saved to `data/processed/`:

| File | Type | Description |
|---|---|---|
| `viz_form_gravity_scatter.html` | Plotly interactive | Bubble chart: x = form score, y = gravity, size = PPG, colour = tier, hover = full stats |
| `viz_gravity_leaderboard.html` | Plotly interactive | Horizontal bar chart with on/off-ball sub-score hover |
| `viz_slump_duration.html` | Plotly interactive | Strip plot of slump episode durations by gravity tier |
| `viz_gravity_heatmap.png` | Matplotlib static | Z-score heatmap of all gravity components across 30 players, sorted by tier |
| `viz_form_gallery.png` | Matplotlib static | 6×5 trajectory gallery for all 30 players, slump periods shaded red |

### Notebook 06 · Full Rotation Pool

- Extends the framework to **all qualifying rotation players** (GP ≥ 30,
  MPG ≥ 20), dynamically discovered via `TrackingCollector.fetch_rotation_players()`
  — approximately **150–180 players** depending on the season.
- Roster, game logs, and tracking stats cached separately
  (`rotation_roster.csv`, `rotation_players_gamelogs.csv`,
  `rotation_tracking_stats.csv`) to avoid overwriting top-30 files.
- **Key new insight — stretch-4s and off-ball wings:** players scoring
  10–15 PPG can hold Elite or High gravity because their 3-point threat
  demands persistent coverage. These players are invisible in a top-30
  PPG list but structurally impactful.
- **Gravity–PPG gap is more pronounced** in the full pool: with 150+
  players in the rank denominator, spacing specialists show rank gaps
  that dwarf anything visible in the 30-player cohort.
- **RQ2 correlation remains near zero** in the larger sample, confirming
  that gravity's orthogonality to form is a structural property of the
  metric, not an artefact of a small cohort.
- **Low-gravity slumps are qualitatively different**: when a Low-tier
  player scores poorly there is no defensive compensation — teammates
  do not gain open looks. The same slump flag at Elite/High gravity
  is a temporary production dip, not a structural collapse.
- **"Buy-low" window**: the High-gravity + Poor-form quadrant identifies
  players whose off-ball value is intact but whose recent scoring is
  depressed — the most actionable quadrant for roster and DFS decisions.

---

## Key Inferences

### Player Archetypes from the On-Ball / Off-Ball Split

The two-dimensional gravity scatter (notebook 03, section 6) reveals three
structurally distinct profiles among the top-30 scorers:

| Archetype | On-Ball | Off-Ball | Examples |
|---|---|---|---|
| **Primary creator** | High | Moderate | SGA, Doncic, Trae Young |
| **Pure spacer / shooter** | Moderate | High | Curry, Booker |
| **Dual-threat elite** | High | High | KD, LeBron, Jokic |

Players in the top-right quadrant (high on both axes) are the most difficult
to defend because no single scheme neutralises them — they punish both
ball-denial and help-side coverage simultaneously.

---

### What the Gravity Score Captures That Box Scores Miss

The gravity score is a **season-level structural metric**, not a game-by-game
production metric. Two key properties make it analytically distinct:

1. **Stability** — Gravity reflects shooting credibility and role, both of
   which are slow-moving. A player's score does not collapse after a cold
   five-game stretch. This makes it a complementary signal to the form score
   computed in notebook 02.

2. **Threat-without-possession** — A high off-ball gravity player (e.g. Curry
   at 0.0 touches on a possession) still pulls one or two defenders out of the
   paint, improving drive and post lanes for teammates. The `AVG_DEFENDER_DISTANCE`
   component directly captures this: defenders cannot afford to sag off high-gravity
   players even when they haven't scored recently.

---

### The Form × Gravity Quadrants

Combining the two pillars (notebook 04 / 05) produces four analytically
meaningful quadrants:

| Quadrant | Meaning | Implication |
|---|---|---|
| High gravity + hot form | Peak value — creating *and* scoring | Both dimensions active simultaneously |
| **High gravity + poor form** | "Gravity in slump" — best buy-low window | Defense still respects them; teammates get open looks |
| Low gravity + hot form | Exploiting a hot streak, not structurally dangerous | Defensible with standard rotations |
| Low gravity + poor form | Both dimensions struggling | Minimal offensive impact |

The **high gravity + poor form** quadrant is the most actionable: these players
are undervalued by traditional box-score metrics because their off-ball value
persists even when scoring dips. Their N_min threshold also tends to be higher,
meaning their slumps take longer to confirm statistically.

---

### Tier Distribution and What It Signals

The 25 / 50 / 75 thresholds are designed so that:
- **Elite (≥ 75)** — players whose presence alone forces schematic adjustments
- **High (50–75)** — consistent primary threats, respected system-wide
- **Average (25–50)** — selective threats, guardable with standard rotations
- **Low (< 25)** — scoring output is not backed by spacing or creation pressure

A top-30 scorer cohort skewed toward High / Elite validates the player
selection — these are players whose scoring is *structurally supported* by
the attention they demand, not just volume.

---

## Limitations & Future Work

| Limitation | Notes |
|---|---|
| Gravity uses proxy data | True gravity would require raw AWS optical tracking data (not public). The proxy score is an approximation using NBA.com aggregates. |
| Independence assumption | The Bernoulli slump model assumes game outcomes are i.i.d. This ignores back-to-back fatigue, opponent strength, and injury load. |
| Single season | Results are season-specific. A multi-season extension would allow tracking gravity stability over careers. |
| Top-30 scorers only (notebooks 01–05) | Addressed in notebook 06, which extends to the full rotation pool (~150–180 players) and surfaces off-ball gravity specialists invisible in the top-30. |

**Planned extensions:**
- Bayesian updating of the poor-game probability as the season progresses
- Opponent-adjusted gravity (accounting for the quality of defenses faced)
- Interactive Plotly dashboard for real-time form tracking
- Multi-season career arc analysis for gravity and form correlation
- Team-level gravity aggregation: test whether rosters with two or more
  Elite-tier gravity players show higher offensive ratings (ORtg)

