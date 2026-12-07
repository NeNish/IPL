"""
Stage 4 — Export dashboard datasets as JSON files: {rows, meta}.
Each file carries this script's own source text in `meta`, so anyone reading the
dashboard can see exactly how each number was produced.
"""
from pathlib import Path
import json
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tables"
D = ROOT / "outputs" / "dashboard_data"
D.mkdir(parents=True, exist_ok=True)
CODE = Path(__file__).read_text()


def clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


def write(name, rows, inputs):
    meta = [{"label": "export_dashboard.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs},
            {"label": "Pipeline", "value": "src/etl.py -> src/models.py -> src/analytics.py -> src/export_dashboard.py"},
            {"label": "Raw data", "value": "IPL ball-by-ball 2008-2026, github.com/ritesh-ojha/IPL-DATASET (Cricsheet-derived)"}]
    (D / f"{name}.json").write_text(json.dumps(clean({"rows": rows, "meta": meta}), indent=0))


def main():
    S = json.loads((T / "analytics_summary.json").read_text())
    M = json.loads((T / "model_metrics.json").read_text())
    m = pd.read_parquet(ROOT / "data" / "processed" / "matches.parquet")
    d = pd.read_parquet(ROOT / "data" / "processed" / "deliveries.parquet", columns=["match_id"])

    era = pd.read_csv(T / "era_trends.csv")
    write("era", era.to_dict("records"), "outputs/tables/era_trends.csv")

    teams = pd.read_csv(T / "team_profiles.csv").sort_values("win_pct_2024_26", ascending=False)
    write("teams", teams.to_dict("records"), "outputs/tables/team_profiles.csv")

    # Long format for the franchise DNA heatmap
    dna = []
    for _, r in teams.iterrows():
        for dept, pre in [("Batting", "bat_vs_league_"), ("Bowling", "bowl_vs_league_")]:
            for ph in ["powerplay", "middle", "death"]:
                dna.append({"abbr": r.abbr, "unit": f"{dept} · {ph.capitalize()}",
                            "vs_league": r[pre + ph]})
    write("dna", dna, "outputs/tables/team_profiles.csv (reshaped)")

    v = pd.read_csv(T / "venue_profiles.csv")
    v = v[v.last_season >= 2023].sort_values("par_score_2023_26", ascending=False)
    write("venues", v.to_dict("records"), "outputs/tables/venue_profiles.csv (grounds used since 2023)")

    bat = pd.read_csv(T / "player_value_batting_2024_26.csv").head(20)
    write("batters", bat[["player", "team", "matches", "balls", "runs", "strike_rate", "average",
                          "rva", "rva_per_100"]].to_dict("records"),
          "outputs/tables/player_value_batting_2024_26.csv (top 20 by RVA)")
    bowl = pd.read_csv(T / "player_value_bowling_2024_26.csv").head(20)
    write("bowlers", bowl[["player", "team", "matches", "balls", "wickets", "economy", "dot_pct",
                           "rva", "rva_per_24"]].to_dict("records"),
          "outputs/tables/player_value_bowling_2024_26.csv (top 20 by RVA)")

    rec = []
    for r in S["recruitment"]:
        for i, t in enumerate(r["targets"], 1):
            rec.append({"abbr": r["abbr"], "team": r["team"], "weakest_unit": r["weakest_unit"],
                        "unit_rva_per_match": r["rva_per_match"], "rank": i, "player": t["player"],
                        "current_team": t["current_team"], "rva_rate": t["rva_rate"],
                        "rate_label": r["rate_label"], "key_stat": t["key_stat"],
                        "stat_label": r["stat_label"]})
    write("recruit", rec, "outputs/tables/analytics_summary.json -> recruitment")

    cb = pd.read_csv(T / "biggest_comebacks.csv")
    curves = []
    for _, r in cb.iterrows():
        c = S["comeback_curves"][str(r.match_id)]
        label = f"{r.season}: {r.winner} beat {r.loser}"
        for ball, wp in zip(c["ball"], c["wp"]):
            curves.append({"match": label, "chasing_team": c["chasing_team"], "ball": ball,
                           "chase_wp": wp})
    write("wpcurves", curves, "outputs/tables/analytics_summary.json -> comeback_curves")
    write("comebacks", cb.assign(match=lambda x: x.season.astype(str) + ": " + x.winner + " beat " + x.loser)
          .to_dict("records"), "outputs/tables/biggest_comebacks.csv")

    cal = pd.read_csv(T / "wp_calibration_test.csv")
    cal[["predicted", "actual"]] = (cal[["predicted", "actual"]] * 100).round(1)
    write("calibration", cal.to_dict("records"), "outputs/tables/wp_calibration_test.csv (2025-26 test seasons)")

    wp = M["win_probability"]
    met = []
    for model, key in [("Gradient boosting (chosen)", "gbm"), ("Logistic regression (baseline)", "logit")]:
        for split, sk in [("Validation 2023-24", "valid"), ("Test 2025-26", "test")]:
            met.append({"model": model, "split": split, **wp[f"{key}_{sk}"]})
    write("metrics", met, "outputs/tables/model_metrics.json")

    toss = S["toss"]
    write("toss", [{"decision": k, **val} for k, val in toss["by_decision"].items()],
          "outputs/tables/analytics_summary.json -> toss")

    kpi = [{"matches": int(len(m)), "deliveries": int(len(d)), "seasons": int(m.season.nunique()),
            "first_season": int(m.season.min()), "last_season": int(m.season.max()),
            "venues": int(m.venue.nunique()), "runs_per_win": S["runs_per_win"],
            "toss_winner_win_pct": toss["toss_winner_win_pct"], "toss_p_value": toss["p_value"],
            "er_mae": M["expected_runs"]["test_mae_remaining_runs"],
            "er_baseline_mae": M["expected_runs"]["naive_baseline_mae"],
            "wp_test_brier": wp["gbm_test"]["brier"], "wp_test_auc": wp["gbm_test"]["auc"]}]
    write("kpis", kpi, "data/processed/*.parquet, model_metrics.json, analytics_summary.json")
    print(sorted(p.name for p in D.glob("*.json")))


if __name__ == "__main__":
    main()
