# IPL Franchise Analytics Platform (2008–2026)

**An end-to-end cricket analytics project: 295,557 deliveries across all 1,243 IPL matches, turned into a SQL warehouse, two predictive models, a ball-by-ball player valuation metric and a franchise recruitment board.**

> Built as a portfolio project for data analyst roles in professional cricket franchises.
> Interactive dashboard: *add your dashboard link here*

---

## The questions a franchise analyst actually gets asked

| Question from the dressing room / front office | Where this project answers it |
|---|---|
| How has the game changed, and is our batting approach keeping up? | Era trends (`era_trends.csv`, Fig. 1) |
| In which phase of the game do we win or lose matches? | Franchise DNA heat map (Fig. 2) |
| Which players add the most to winning, not just to the scorecard? | Runs Value Added (RVA) leaderboards (Fig. 3) |
| Who should we target at the auction to fix our weakest unit? | Recruitment board (`analytics_summary.json → recruitment`) |
| What is our chance of winning this chase right now? | Ball-by-ball win-probability model (Fig. 4) |
| What's a par score here? Should we bat or bowl first? | Venue profiles and toss analysis |

## Key findings

1. **Scoring has exploded since the Impact Player rule.** The average first-innings score rose from 163 in 2008 to **196 in 2026**. In 2026, **52% of first innings passed 200**; from 2008 to 2022 that figure was never above 20%. The powerplay changed most: run rate there hovered around 7–8 an over until 2022 and reached **10.1 in 2026**.
2. **The toss barely matters; the decision does.** Toss winners won 51.4% of decided matches (p = 0.35, not significant). Teams that chose to field won 54.4% of the time and teams that chose to bat won 45.4%, and since 2023, 78% of toss winners have chosen to bowl first.
3. **Chasing got easier than even a scoring-adjusted model expects.** On held-out 2025–26 data, chasing sides beat their predicted win probability across the 20–80% range. That is a live tactical edge worth exploring further (dew, deeper Impact Player batting).
4. **One run of target is worth about 0.9% of win probability.** From the model's slope, about **109 runs ≈ one win**. This single exchange rate puts batting and bowling, and both innings, on one scale.
5. **Franchise DNA differs sharply.** In 2024–26, SRH and RR led the league in powerplay batting (+0.99 and +0.67 runs/over vs average) but conceded heavily with the ball early. KKR's death bowling (+0.96) was the best unit in the league. CSK's batting lagged in every phase, with the powerplay costing them the most, about 9 RVA per match.
6. **Value ≠ volume.** Ranked by RVA (2024–26), Abhishek Sharma (+394) and Jasprit Bumrah (+395 runs saved) are the most valuable batter and bowler. V Kohli scored the most runs (2,073), but his RVA per 100 balls (15) is less than a third of Abhishek Sharma's (53).

## Architecture

```
data/raw/*.csv ─▶ src/etl.py ─▶ data/processed/*.parquet + data/ipl.duckdb (star schema + SQL views)
                                  │
                                  ▼
                         src/models.py  ── Expected Runs model (1st inns)
                                        ── Win Probability model (chase)
                                  │        → every ball valued (runs_added, WPA)
                                  ▼
                         src/analytics.py ─▶ outputs/tables/*  (trends, DNA, RVA, recruitment, venues, toss)
                                  ▼
             src/export_dashboard.py + src/figures.py ─▶ dashboard data + outputs/figures/*.png
                                  ▼
                         tests/  (7 data-quality & model checks)
```

Run everything with `pip install -r requirements.txt && python run_all.py` (about 20 seconds).

## Data engineering (src/etl.py)

- **Source:** ball-by-ball and match-info CSVs for every IPL match 2008–2026 ([ritesh-ojha/IPL-DATASET](https://github.com/ritesh-ojha/IPL-DATASET), derived from Cricsheet).
- **Franchise renames merged:** Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, RCB Bangalore → Bengaluru, Rising Pune Supergiants → Rising Pune Supergiant.
- **Venue names standardised:** 60 raw spellings → 37 grounds (e.g. "Feroz Shah Kotla" → "Arun Jaitley Stadium").
- **Super-over balls removed.** The source appends them to innings 2, so they are detected by the over counter resetting.
- **Cricket rules encoded:** legal balls (wides and no-balls excluded), balls faced (wides excluded), runs charged to the bowler (byes and leg-byes excluded), bowler-credited dismissals (run-outs excluded), phase labels.
- **Rain/DLS games flagged:** 44 matches are excluded from model training and par scores.
- **Real-world quirks kept, not "fixed":** 4 overs with 7 legal balls are umpiring errors and are logged as warnings.
- **Warehouse:** DuckDB with `fact_deliveries`, `dim_match`, `dim_team`, `dim_player`, `dim_venue`, `agg_innings` and analytical views (`sql/views.sql`). Example analyst queries are in `sql/example_queries.sql`: death-over economy, head-to-head records, batter-vs-bowler match-ups, venue par scores.

## Models (src/models.py)

**Validation is strictly out-of-time.** Training uses 2008–22, validation 2023–24 and testing 2025–26. This is how a franchise would actually deploy a model.

| Model | Target | Features | Out-of-time result |
|---|---|---|---|
| Expected Runs | Remaining 1st-innings runs | balls left, wickets lost, current RR, scoring environment | MAE **17.3** runs vs 50.8 naive baseline |
| Win Probability | Chasing side wins | runs needed, balls left, wickets in hand, required RR, RRR − environment | Brier **0.122**, AUC **0.920** (logistic baseline: 0.131 / 0.918) |

**A lesson worth discussing in interview.** The first version used raw `season` and `target` as features, and on 2025–26 it was *worse than logistic regression* and badly miscalibrated. Tree models can't extrapolate to record targets they have never seen. Replacing those features with a leak-free **scoring environment** (league run rate over the previous 70 matches) and *required rate relative to it* fixed both problems. Monotonic constraints keep the models cricket-sensible: more wickets in hand can never lower win probability.

## Runs Value Added (RVA): the player metric

- **1st innings:** RVA = runs off the ball + E[remaining runs after] − E[remaining runs before]. A wicket therefore costs runs, and a dot ball at the death costs more than one in over 3.
- **Chase:** RVA = ΔWin probability × 109.3 runs per win. Finishing a tight chase earns more than padding a won one.
- The striker is credited +RVA and the bowler −RVA. Ranking uses the 2024–26 window (min 250 balls faced / 240 bowled).

**Limitations, stated up front:** RVA doesn't yet credit fielding or adjust for opposition strength. Run-outs are charged to the striker. Auction prices and retention status aren't in the data, so the recruitment board is a **shortlist by on-field fit**, not a budget plan.

## Repository layout

```
src/            etl.py · models.py · analytics.py · export_dashboard.py · figures.py
sql/            views.sql (warehouse views) · example_queries.sql
tests/          test_data_quality.py
data/raw/       source CSVs
data/processed/ parquet outputs + ipl.duckdb (rebuilt by run_all.py)
outputs/        tables/ (CSV + JSON results) · figures/ (PNG) · models/ (joblib) · dashboard_data/
```

## Figures

| | |
|---|---|
| ![](outputs/figures/01_scoring_inflation.png) | ![](outputs/figures/02_franchise_dna.png) |
| ![](outputs/figures/03_player_value.png) | ![](outputs/figures/04_win_probability.png) |

## Next steps (what I'd build inside a franchise)

1. Add player roles, bowling type (pace/spin, arm) and batting hand to build match-up models.
2. Fold the 1st-innings model into a full **match** win-probability model (pre-toss, live in both innings).
3. Join auction prices to compute **RVA per crore** and an auction optimiser under purse and overseas-slot constraints.
4. Opposition-adjusted ratings (a hierarchical model of batter and bowler skill).
5. Tracking/ball-tracking data (line, length, speed) to explain *why* a bowler saves runs.
