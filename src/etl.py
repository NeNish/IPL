"""
Stage 1 — ETL: raw IPL CSVs  ->  cleaned, enriched tables  ->  DuckDB star schema.

Raw source: ball-by-ball and match-info CSVs for every IPL match 2008-2026
(github.com/ritesh-ojha/IPL-DATASET, derived from Cricsheet).

Outputs
  data/processed/deliveries.parquet   one row per delivery (fact table)
  data/processed/matches.parquet      one row per match    (dimension)
  data/processed/innings.parquet      one row per innings  (aggregate)
  data/ipl.duckdb                     warehouse with fact/dim tables + views
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Reference mappings — franchises that were renamed are tracked as one entity
# --------------------------------------------------------------------------
TEAM_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}
TEAM_ABBR = {
    "Chennai Super Kings": "CSK", "Mumbai Indians": "MI", "Kolkata Knight Riders": "KKR",
    "Royal Challengers Bengaluru": "RCB", "Sunrisers Hyderabad": "SRH", "Delhi Capitals": "DC",
    "Punjab Kings": "PBKS", "Rajasthan Royals": "RR", "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG", "Deccan Chargers": "DEC", "Pune Warriors": "PWI",
    "Gujarat Lions": "GL", "Rising Pune Supergiant": "RPS", "Kochi Tuskers Kerala": "KTK",
}
ACTIVE_FRANCHISES = ["CSK", "MI", "KKR", "RCB", "SRH", "DC", "PBKS", "RR", "GT", "LSG"]

# Same ground, different spellings / sponsor names over the years
VENUE_ALIASES = {
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "Punjab Cricket Association Stadium": "Punjab Cricket Association IS Bindra Stadium",
    "Sardar Patel Stadium": "Narendra Modi Stadium",
    "Zayed Cricket Stadium": "Sheikh Zayed Stadium",
}
VENUE_CITY_FIX = {"Narendra Modi Stadium": "Ahmedabad", "Sheikh Zayed Stadium": "Abu Dhabi"}

# Dismissals credited to the bowler
BOWLER_WICKETS = {"caught", "bowled", "lbw", "caught and bowled", "stumped", "hit wicket"}
# Dismissals that end a batter's innings (excludes retired hurt, which isn't a wicket)
TEAM_WICKETS = BOWLER_WICKETS | {"run out", "retired out", "obstructing the field"}


def clean_venue(v: str) -> str:
    base = v.split(",")[0].strip()
    return VENUE_ALIASES.get(base, base)


def phase_of(over0: int) -> str:
    # Overs are 0-indexed in source: 0-5 powerplay, 6-14 middle, 15-19 death
    if over0 <= 5:
        return "Powerplay"
    if over0 <= 14:
        return "Middle"
    return "Death"


def load_matches() -> pd.DataFrame:
    m = pd.read_csv(RAW / "Match_Info.csv")
    m = m.rename(columns={"match_number": "match_id"})
    m["match_date"] = pd.to_datetime(m["match_date"])
    m["season"] = m["match_date"].dt.year
    for c in ["team1", "team2", "toss_winner", "winner", "eliminator"]:
        m[c] = m[c].replace(TEAM_MAP)
    m["venue_raw"] = m["venue"]
    m["venue"] = m["venue_raw"].map(clean_venue)
    m["city"] = m.apply(lambda r: VENUE_CITY_FIX.get(r.venue, r.city), axis=1)
    # Ties decided by super over: 'eliminator' holds the super-over winner
    m["result_type"] = m["result"].str.lower()
    m["final_winner"] = np.where(m["result_type"] == "tie", m["eliminator"], m["winner"])
    m.loc[m["result_type"] == "no result", "final_winner"] = np.nan
    m["toss_won_match"] = (m["toss_winner"] == m["final_winner"]).where(m["final_winner"].notna())
    # A match-level "stage" proxy: last 4 matches of each season = playoffs
    m = m.sort_values(["season", "match_date", "match_id"]).reset_index(drop=True)
    m["match_seq"] = m.groupby("season").cumcount() + 1
    m["n_in_season"] = m.groupby("season")["match_id"].transform("count")
    m["is_playoff"] = m["match_seq"] > m["n_in_season"] - 4
    m["era"] = pd.cut(m["season"], [2007, 2012, 2017, 2022, 2030],
                      labels=["2008-12", "2013-17", "2018-22", "2023-26 (Impact Player)"])
    m["team1_players"] = m["team1_players"].fillna("")
    m["team2_players"] = m["team2_players"].fillna("")
    return m.drop(columns=["result", "winner"])


def load_deliveries(m: pd.DataFrame) -> pd.DataFrame:
    b = pd.read_csv(RAW / "Ball_By_Ball_Match_Data.csv", na_values=["NA"], keep_default_na=True)
    b = b.rename(columns={
        "ID": "match_id", "Innings": "innings", "Overs": "over", "BallNumber": "ball",
        "Batter": "batter", "Bowler": "bowler", "NonStriker": "non_striker",
        "ExtraType": "extra_type", "BatsmanRun": "batter_runs", "ExtrasRun": "extra_runs",
        "TotalRun": "total_runs", "IsWicketDelivery": "is_wicket", "PlayerOut": "player_out",
        "Kind": "dismissal_kind", "FieldersInvolved": "fielders", "BattingTeam": "batting_team",
    })
    b = b[b["innings"].isin([1, 2])].copy()
    # Source appends super-over balls to innings 2 (over counter resets to 0).
    # Detect the reset in file order and drop everything from that point on.
    prev_over = b.groupby(["match_id", "innings"])["over"].shift()
    reset = (b["over"] < prev_over).astype(int)
    b = b[reset.groupby([b.match_id, b.innings]).cumsum() == 0].copy()
    b["batting_team"] = b["batting_team"].replace(TEAM_MAP)
    teams = m.set_index("match_id")[["team1", "team2", "season", "venue", "era"]]
    b = b.join(teams, on="match_id")
    b["bowling_team"] = np.where(b["batting_team"] == b["team1"], b["team2"], b["team1"])
    b = b.drop(columns=["team1", "team2"])

    et = b["extra_type"].fillna("")
    b["is_wide"] = et.str.contains("wides")
    b["is_noball"] = et.str.contains("noballs")
    b["is_legal"] = ~(b["is_wide"] | b["is_noball"])
    b["faced"] = ~b["is_wide"]  # balls faced by batter include no-balls
    # Runs charged to bowler: off the bat + wides + no-ball penalty (not byes/leg-byes)
    nb_pen = np.where(b["is_noball"], 1, 0)
    wide_runs = np.where(b["is_wide"], b["extra_runs"], 0)
    b["bowler_runs"] = b["batter_runs"] + wide_runs + nb_pen
    kind = b["dismissal_kind"].fillna("")
    b["bowler_wicket"] = (b["is_wicket"] == 1) & kind.isin(BOWLER_WICKETS)
    b["team_wicket"] = (b["is_wicket"] == 1) & kind.isin(TEAM_WICKETS)
    b["is_four"] = (b["batter_runs"] == 4)
    b["is_six"] = (b["batter_runs"] == 6)
    b["is_boundary"] = b["is_four"] | b["is_six"]
    b["is_dot"] = (b["total_runs"] == 0) & b["is_legal"]
    b["phase"] = b["over"].map(phase_of)

    # Order & running state within each innings
    b = b.sort_values(["match_id", "innings", "over", "ball"]).reset_index(drop=True)
    b["delivery_seq"] = b.groupby(["match_id", "innings"]).cumcount() + 1
    g = b.groupby(["match_id", "innings"])
    b["legal_balls_so_far"] = g["is_legal"].cumsum()
    b["runs_so_far"] = g["total_runs"].cumsum()
    b["wkts_so_far"] = g["team_wicket"].cumsum()
    return b


def build_innings(b: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    inn = (b.groupby(["match_id", "innings", "batting_team", "bowling_team"], as_index=False)
             .agg(runs=("total_runs", "sum"), wickets=("team_wicket", "sum"),
                  legal_balls=("is_legal", "sum"), last_over=("over", "max"),
                  fours=("is_four", "sum"), sixes=("is_six", "sum"), dots=("is_dot", "sum"),
                  extras=("extra_runs", "sum")))
    inn = inn.merge(m[["match_id", "season", "venue", "final_winner", "result_type", "era",
                       "is_playoff"]], on="match_id")
    inn["won"] = (inn["batting_team"] == inn["final_winner"])
    inn["run_rate"] = inn["runs"] / (inn["legal_balls"] / 6)

    # Flag rain-reduced / DLS-affected matches so models can exclude them
    first = inn[inn.innings == 1].set_index("match_id")
    second = inn[inn.innings == 2].set_index("match_id")
    reduced = first[(first.legal_balls < 120) & (first.wickets < 10)].index
    target = first["runs"] + 1
    dls = second[(second.won) & (second.runs < target.reindex(second.index))].index
    dls2 = second[(~second.won) & (second.runs >= target.reindex(second.index))
                  & (second.result_type == "win")].index
    flagged = set(reduced) | set(dls) | set(dls2)
    inn["reduced_or_dls"] = inn["match_id"].isin(flagged)
    return inn


def write_duckdb(b, m, inn):
    db = duckdb.connect(str(ROOT / "data" / "ipl.duckdb"))
    abbr = pd.DataFrame([{"team": k, "abbr": v, "active": v in ACTIVE_FRANCHISES}
                         for k, v in TEAM_ABBR.items()])
    players = pd.DataFrame({"player": pd.unique(pd.concat([b.batter, b.bowler, b.non_striker]))})
    venues = (m.groupby("venue", as_index=False)
                .agg(city=("city", "first"), matches=("match_id", "count"),
                     first_season=("season", "min"), last_season=("season", "max")))
    for name, df in [("fact_deliveries", b), ("dim_match", m), ("agg_innings", inn),
                     ("dim_team", abbr), ("dim_player", players), ("dim_venue", venues)]:
        d = df.copy()
        for c in d.columns:
            if isinstance(d[c].dtype, pd.CategoricalDtype):
                d[c] = d[c].astype(str)
        db.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM d")
    db.execute((ROOT / "sql" / "views.sql").read_text())
    db.close()


def main():
    m = load_matches()
    b = load_deliveries(m)
    inn = build_innings(b, m)
    # Data-quality assertions
    assert b["match_id"].isin(m["match_id"]).all(), "orphan deliveries"
    assert inn.groupby("match_id").size().max() <= 2
    # Real-world umpiring errors exist (e.g. a 7-ball over in 2010), so these are warnings
    per_over = b["is_legal"].groupby([b.match_id, b.innings, b.over]).sum()
    long_overs = per_over[per_over > 6]
    if len(long_overs):
        print(f"[DQ warning] {len(long_overs)} over(s) with >6 legal balls (umpiring errors) — kept as recorded")
    assert (inn["legal_balls"] <= 122).all(), "innings implausibly long"

    for name, df in [("deliveries", b), ("matches", m), ("innings", inn)]:
        d = df.copy()
        for c in d.columns:
            if isinstance(d[c].dtype, pd.CategoricalDtype):
                d[c] = d[c].astype(str)
        d.to_parquet(OUT / f"{name}.parquet", index=False)
    write_duckdb(b, m, inn)
    print(f"deliveries={len(b):,}  matches={len(m):,}  innings={len(inn):,}  "
          f"seasons={m.season.min()}-{m.season.max()}  venues={m.venue.nunique()}  "
          f"rain/DLS-flagged matches={inn[inn.reduced_or_dls].match_id.nunique()}")


if __name__ == "__main__":
    main()
