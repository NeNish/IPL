"""Data-quality and sanity tests. Run after the pipeline:  pytest -q tests"""
from pathlib import Path
import json
import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"


def test_every_delivery_belongs_to_a_match():
    d = pd.read_parquet(P / "deliveries.parquet", columns=["match_id"])
    m = pd.read_parquet(P / "matches.parquet", columns=["match_id"])
    assert d.match_id.isin(m.match_id).all()


def test_no_super_over_balls_left():
    d = pd.read_parquet(P / "deliveries.parquet", columns=["match_id", "innings", "batting_team"])
    assert (d.groupby(["match_id", "innings"]).batting_team.nunique() == 1).all()


def test_renamed_franchises_merged():
    m = pd.read_parquet(P / "matches.parquet")
    teams = set(m.team1) | set(m.team2)
    assert not teams & {"Delhi Daredevils", "Kings XI Punjab", "Royal Challengers Bangalore"}


def test_known_champions():
    m = pd.read_parquet(P / "matches.parquet")
    finals = m[m.match_seq == m.n_in_season].set_index("season").final_winner
    known = {2008: "Rajasthan Royals", 2016: "Sunrisers Hyderabad", 2019: "Mumbai Indians",
             2022: "Gujarat Titans", 2023: "Chennai Super Kings", 2024: "Kolkata Knight Riders"}
    for s, w in known.items():
        assert finals[s] == w


def test_sql_views_work():
    db = duckdb.connect(str(ROOT / "data" / "ipl.duckdb"), read_only=True)
    top = db.sql("select batter from v_batting_innings group by 1 order by sum(runs) desc limit 1").fetchall()[0][0]
    assert top == "V Kohli"


def test_model_beats_baseline_out_of_time():
    met = json.loads((ROOT / "outputs" / "tables" / "model_metrics.json").read_text())
    er = met["expected_runs"]
    assert er["test_mae_remaining_runs"] < er["naive_baseline_mae"]
    wp = met["win_probability"]
    assert wp["gbm_test"]["brier"] <= wp["logit_test"]["brier"]
    assert wp["gbm_test"]["auc"] > 0.85


def test_win_probability_bounded():
    v = pd.read_parquet(P / "deliveries_valued.parquet", columns=["wp_before", "wp_after"])
    x = v.dropna()
    assert x.wp_before.between(0, 1).all() and x.wp_after.between(0, 1).all()
