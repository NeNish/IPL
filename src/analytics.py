"""
Stage 3 — Analytics

Produces every table behind the dashboard and the case-study findings:
  era_trends        how the game has changed season by season
  team_profiles     franchise DNA: phase-by-phase batting & bowling vs league
  venue_profiles    par scores and chase bias by ground
  toss_analysis     does winning the toss matter?
  player_value      Runs Value Added (RVA) for every batter and bowler, 2024-26
  phase_specialists best powerplay / middle / death performers
  recruitment       per-franchise weakest phase + ranked external targets
  comebacks         biggest chase comebacks according to the win-probability model

Runs Value Added (RVA)
  1st innings : value = runs on ball + E[rest]_after - E[rest]_before   (expected-runs model)
  2nd innings : value = WPA x RUNS_PER_WIN                              (win-probability model)
  RUNS_PER_WIN is derived from the win-probability model itself (how many runs of
  target move a chase by one full win), so both innings sit on one runs scale.
  Batter (striker) is credited +value, bowler -value. Measured vs. league-average state.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
T = ROOT / "outputs" / "tables"
T.mkdir(parents=True, exist_ok=True)

ACTIVE = {"Chennai Super Kings": "CSK", "Mumbai Indians": "MI", "Kolkata Knight Riders": "KKR",
          "Royal Challengers Bengaluru": "RCB", "Sunrisers Hyderabad": "SRH",
          "Delhi Capitals": "DC", "Punjab Kings": "PBKS", "Rajasthan Royals": "RR",
          "Gujarat Titans": "GT", "Lucknow Super Giants": "LSG"}
RECENT = (2024, 2026)          # scouting window
MIN_BAT_BALLS, MIN_BOWL_BALLS = 250, 240


def runs_per_win(env_rr):
    """Slope of the chase win-probability curve w.r.t. target at the start of a chase."""
    gbm = joblib.load(ROOT / "outputs" / "models" / "win_probability.joblib")
    slopes = []
    for env in np.quantile(env_rr, [0.25, 0.5, 0.75]):
        targets = np.arange(int(env * 20) - 25, int(env * 20) + 26)
        X = pd.DataFrame({"runs_needed": targets, "balls_left": 120, "wkts_in_hand": 10,
                          "rrr": targets / 20, "env_rr": env})
        X["rrr_vs_env"] = X["rrr"] - env
        p = gbm.predict_proba(X)[:, 1]
        slopes.append(-np.polyfit(targets, p, 1)[0])
    return 1.0 / float(np.mean(slopes))


def load():
    v = pd.read_parquet(P / "deliveries_valued.parquet")
    m = pd.read_parquet(P / "matches.parquet")
    inn = pd.read_parquet(P / "innings.parquet")
    return v, m, inn


def era_trends(v, m, inn):
    clean = inn[~inn.reduced_or_dls & (inn.result_type != "no result")]
    s = clean[clean.innings == 1].groupby("season").agg(
        avg_first_innings=("runs", "mean"),
        pct_200_plus=("runs", lambda x: (x >= 200).mean() * 100))
    s["chase_win_pct"] = clean[clean.innings == 2].groupby("season")["won"].mean() * 100
    legal = v[v.is_legal]
    s["run_rate"] = v.groupby("season").total_runs.sum() * 6 / legal.groupby("season").size()
    for ph in ["Powerplay", "Middle", "Death"]:
        x = v[v.phase == ph]
        s[f"rr_{ph.lower()}"] = x.groupby("season").total_runs.sum() * 6 / \
            x[x.is_legal].groupby("season").size()
    s["sixes_per_match"] = v.groupby("season").is_six.sum() / m.groupby("season").size()
    s["dot_ball_pct"] = legal.groupby("season").is_dot.mean() * 100
    s["toss_field_pct"] = m.groupby("season").toss_decision.apply(lambda x: (x == "field").mean() * 100)
    return s.round(2).reset_index()


def team_profiles(v, m):
    lo, hi = RECENT
    r = v[v.season.between(lo, hi)]
    league = r.groupby("phase").apply(lambda x: x.total_runs.sum() * 6 / x.is_legal.sum(),
                                      include_groups=False)
    rows = []
    for team, ab in ACTIVE.items():
        row = {"team": team, "abbr": ab}
        tm = m[(m.team1 == team) | (m.team2 == team)]
        dec = tm[tm.final_winner.notna()]
        row["matches_all_time"] = len(tm)
        row["win_pct_all_time"] = round((dec.final_winner == team).mean() * 100, 1)
        rec = dec[dec.season.between(lo, hi)]
        row["win_pct_2024_26"] = round((rec.final_winner == team).mean() * 100, 1)
        finals = m[m.match_seq == m.n_in_season]
        row["titles"] = int((finals.final_winner == team).sum())
        for ph in ["Powerplay", "Middle", "Death"]:
            bat = r[(r.batting_team == team) & (r.phase == ph)]
            bowl = r[(r.bowling_team == team) & (r.phase == ph)]
            row[f"bat_rr_{ph.lower()}"] = round(bat.total_runs.sum() * 6 / bat.is_legal.sum(), 2)
            row[f"bowl_econ_{ph.lower()}"] = round(bowl.total_runs.sum() * 6 / bowl.is_legal.sum(), 2)
            row[f"bat_vs_league_{ph.lower()}"] = round(row[f"bat_rr_{ph.lower()}"] - league[ph], 2)
            # positive = better than league (concedes fewer)
            row[f"bowl_vs_league_{ph.lower()}"] = round(league[ph] - row[f"bowl_econ_{ph.lower()}"], 2)
        rows.append(row)
    return pd.DataFrame(rows), league.round(2).to_dict()


def venue_profiles(inn, m):
    clean = inn[~inn.reduced_or_dls & (inn.result_type != "no result")]
    g = clean.groupby("venue")
    out = pd.DataFrame({
        "matches": g.match_id.nunique(),
        "par_score_all": g.apply(lambda x: x[x.innings == 1].runs.median(), include_groups=False),
        "par_score_2023_26": g.apply(lambda x: x[(x.innings == 1) & (x.season >= 2023)].runs.median(),
                                     include_groups=False),
        "chase_win_pct": g.apply(lambda x: x[x.innings == 2].won.mean() * 100, include_groups=False),
        "last_season": g.season.max(),
    })
    city = m.groupby("venue").city.first()
    out = out.join(city)
    out = out[(out.matches >= 15)].sort_values("matches", ascending=False)
    return out.round(1).reset_index()


def toss_analysis(m):
    d = m[m.final_winner.notna()]
    overall = d.toss_won_match.mean() * 100
    by_dec = d.groupby("toss_decision").toss_won_match.agg(["mean", "size"])
    by_dec["mean"] *= 100
    # Binomial test that toss-winner win rate differs from 50%
    from scipy.stats import binomtest
    k = int(d.toss_won_match.sum())
    p = binomtest(k, len(d), 0.5).pvalue
    recent = d[d.season >= 2023]
    return {
        "toss_winner_win_pct": round(overall, 1), "n_matches": int(len(d)), "p_value": round(p, 3),
        "by_decision": {k2: {"win_pct": round(r["mean"], 1), "n": int(r["size"])}
                        for k2, r in by_dec.iterrows()},
        "toss_winner_win_pct_2023_26": round(recent.toss_won_match.mean() * 100, 1),
        "field_first_pct_2023_26": round((recent.toss_decision == "field").mean() * 100, 1),
    }


def add_value(v, rpw):
    v = v.copy()
    v["value"] = np.where(v.innings == 1, v.runs_added, v.wpa * rpw)
    return v


def latest_team(v):
    a = v[["season", "match_id", "batter", "batting_team"]].rename(columns={"batter": "player", "batting_team": "team"})
    b = v[["season", "match_id", "bowler", "bowling_team"]].rename(columns={"bowler": "player", "bowling_team": "team"})
    x = pd.concat([a, b]).sort_values(["season", "match_id"])
    return x.groupby("player").agg(team=("team", "last"), last_season=("season", "max"))


def player_value(v):
    lo, hi = RECENT
    r = v[v.season.between(lo, hi) & v.value.notna()]
    lt = latest_team(v)

    bat = r.groupby("batter").agg(
        balls=("faced", "sum"), runs=("batter_runs", "sum"), rva=("value", "sum"),
        matches=("match_id", "nunique"), sixes=("is_six", "sum"), fours=("is_four", "sum"))
    outs = r[r.team_wicket].groupby("player_out").size()
    bat["outs"] = outs.reindex(bat.index).fillna(0).astype(int)
    bat["strike_rate"] = bat.runs / bat.balls * 100
    bat["average"] = bat.runs / bat.outs.replace(0, np.nan)
    bat["rva_per_100"] = bat.rva / bat.balls * 100
    for ph in ["Powerplay", "Middle", "Death"]:
        x = r[r.phase == ph].groupby("batter").agg(b=("faced", "sum"), val=("value", "sum"),
                                                   rr=("batter_runs", "sum"))
        bat[f"balls_{ph.lower()}"] = x.b.reindex(bat.index).fillna(0)
        bat[f"sr_{ph.lower()}"] = (x.rr / x.b * 100).reindex(bat.index)
        bat[f"rva_100_{ph.lower()}"] = (x.val / x.b * 100).reindex(bat.index)
    bat = bat[bat.balls >= MIN_BAT_BALLS].join(lt).reset_index().rename(columns={"batter": "player"})
    bat["role"] = "Batter"

    bowl = r.groupby("bowler").agg(
        balls=("is_legal", "sum"), runs_conceded=("bowler_runs", "sum"),
        wickets=("bowler_wicket", "sum"), dots=("is_dot", "sum"),
        rva=("value", lambda x: -x.sum()), matches=("match_id", "nunique"))
    bowl["economy"] = bowl.runs_conceded / bowl.balls * 6
    bowl["bowl_avg"] = bowl.runs_conceded / bowl.wickets.replace(0, np.nan)
    bowl["dot_pct"] = bowl.dots / bowl.balls * 100
    bowl["rva_per_24"] = bowl.rva / bowl.balls * 24          # per 4 overs (a full spell)
    for ph in ["Powerplay", "Middle", "Death"]:
        x = r[r.phase == ph].groupby("bowler").agg(b=("is_legal", "sum"), val=("value", "sum"),
                                                   rc=("bowler_runs", "sum"))
        bowl[f"balls_{ph.lower()}"] = x.b.reindex(bowl.index).fillna(0)
        bowl[f"econ_{ph.lower()}"] = (x.rc / x.b * 6).reindex(bowl.index)
        bowl[f"rva_24_{ph.lower()}"] = (-x.val / x.b * 24).reindex(bowl.index)
    bowl = bowl[bowl.balls >= MIN_BOWL_BALLS].join(lt).reset_index().rename(columns={"bowler": "player"})
    bowl["role"] = "Bowler"
    return bat.round(2), bowl.round(2)


def phase_specialists(bat, bowl, n=10, min_phase_balls=90):
    out = {}
    for ph in ["powerplay", "middle", "death"]:
        b = bat[bat[f"balls_{ph}"] >= min_phase_balls].nlargest(n, f"rva_100_{ph}")
        w = bowl[bowl[f"balls_{ph}"] >= min_phase_balls].nlargest(n, f"rva_24_{ph}")
        out[ph] = {
            "batters": b[["player", "team", f"balls_{ph}", f"sr_{ph}", f"rva_100_{ph}"]]
                        .rename(columns=lambda c: c.replace(f"_{ph}", "")).to_dict("records"),
            "bowlers": w[["player", "team", f"balls_{ph}", f"econ_{ph}", f"rva_24_{ph}"]]
                        .rename(columns=lambda c: c.replace(f"_{ph}", "")).to_dict("records"),
        }
    return out


def recruitment(v, bat, bowl, rpw, n=3, min_phase_balls=90):
    """For each franchise: which phase cost them most in RVA (2024-26), and who to target."""
    lo, hi = RECENT
    r = v[v.season.between(lo, hi) & v.value.notna()]
    recs = []
    for team, ab in ACTIVE.items():
        units = {}
        for ph in ["Powerplay", "Middle", "Death"]:
            bt = r[(r.batting_team == team) & (r.phase == ph)]
            bw = r[(r.bowling_team == team) & (r.phase == ph)]
            per_match_bat = bt.value.sum() / bt.match_id.nunique()
            per_match_bowl = -bw.value.sum() / bw.match_id.nunique()
            units[("Batting", ph)] = per_match_bat
            units[("Bowling", ph)] = per_match_bowl
        (dept, ph), worst = min(units.items(), key=lambda kv: kv[1])
        key = ph.lower()
        if dept == "Batting":
            pool = bat[(bat.team != team) & (bat[f"balls_{key}"] >= min_phase_balls) & (bat.last_season == hi)]
            tg = pool.nlargest(n, f"rva_100_{key}")[["player", "team", f"rva_100_{key}", f"sr_{key}"]]
            tg.columns = ["player", "current_team", "rva_rate", "key_stat"]
            unit_label = "RVA per 100 balls"
            stat_label = "strike rate"
        else:
            pool = bowl[(bowl.team != team) & (bowl[f"balls_{key}"] >= min_phase_balls) & (bowl.last_season == hi)]
            tg = pool.nlargest(n, f"rva_24_{key}")[["player", "team", f"rva_24_{key}", f"econ_{key}"]]
            tg.columns = ["player", "current_team", "rva_rate", "key_stat"]
            unit_label = "RVA per 4 overs"
            stat_label = "economy"
        recs.append({"team": team, "abbr": ab, "weakest_unit": f"{ph} {dept.lower()}",
                     "rva_per_match": round(worst, 2),
                     "all_units": {f"{d} {p}": round(val, 2) for (d, p), val in units.items()},
                     "rate_label": unit_label, "stat_label": stat_label,
                     "targets": tg.round(2).to_dict("records")})
    return recs


def comebacks(v, m, n=8):
    c = v[(v.innings == 2) & v.wp_before.notna()]
    ok = m.set_index("match_id")
    g = c.groupby("match_id")
    lo = g.wp_after.min()
    chase_won = g.apply(lambda x: x.wp_after.iloc[-1] >= 0.99, include_groups=False)
    hi = g.wp_after.max()
    rows = []
    for mid in c.match_id.unique():
        won = chase_won[mid]
        low = lo[mid] if won else 1 - hi[mid]       # lowest point for the eventual winner
        x = c[c.match_id == mid]
        winner = x.batting_team.iloc[0] if won else x.bowling_team.iloc[0]
        rows.append({"match_id": mid, "season": int(x.season.iloc[0]), "winner": winner,
                     "loser": x.bowling_team.iloc[0] if won else x.batting_team.iloc[0],
                     "chasing_side_won": bool(won), "winner_low_wp": round(float(low) * 100, 1),
                     "venue": ok.loc[mid, "venue"], "date": str(ok.loc[mid, "match_date"].date())})
    df = pd.DataFrame(rows).nsmallest(n, "winner_low_wp")
    curves = {}
    for mid in df.match_id:
        x = c[c.match_id == mid].sort_values("delivery_seq")
        curves[int(mid)] = {"ball": (x.legal_balls_so_far).tolist(),
                            "wp": (x.wp_after * 100).round(1).tolist(),
                            "chasing_team": x.batting_team.iloc[0]}
    return df, curves


def main():
    v, m, inn = load()
    env = v.groupby("match_id").env_rr.first() if "env_rr" in v else None
    if env is None:
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from models import scoring_environment
        env = scoring_environment(inn, m)
    rpw = runs_per_win(env.values)
    v = add_value(v, rpw)
    v.to_parquet(P / "deliveries_valued.parquet", index=False)

    era = era_trends(v, m, inn)
    teams, league_phase = team_profiles(v, m)
    venues = venue_profiles(inn, m)
    toss = toss_analysis(m)
    bat, bowl = player_value(v)
    spec = phase_specialists(bat, bowl)
    recs = recruitment(v, bat, bowl, rpw)
    cb, curves = comebacks(v, m)

    era.to_csv(T / "era_trends.csv", index=False)
    teams.to_csv(T / "team_profiles.csv", index=False)
    venues.to_csv(T / "venue_profiles.csv", index=False)
    bat.sort_values("rva", ascending=False).to_csv(T / "player_value_batting_2024_26.csv", index=False)
    bowl.sort_values("rva", ascending=False).to_csv(T / "player_value_bowling_2024_26.csv", index=False)
    cb.to_csv(T / "biggest_comebacks.csv", index=False)
    summary = {"runs_per_win": round(rpw, 1), "league_phase_rr_2024_26": league_phase,
               "toss": toss, "phase_specialists": spec, "recruitment": recs,
               "comeback_curves": curves}
    (T / "analytics_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"Runs per win: {rpw:.1f}")
    print(era[["season", "avg_first_innings", "run_rate", "pct_200_plus", "chase_win_pct", "sixes_per_match"]].to_string(index=False))
    print(teams[["abbr", "titles", "win_pct_all_time", "win_pct_2024_26"]].to_string(index=False))
    print(json.dumps(toss, indent=1))
    print(bat.nlargest(12, "rva")[["player", "team", "balls", "runs", "strike_rate", "rva", "rva_per_100"]].to_string(index=False))
    print(bowl.nlargest(12, "rva")[["player", "team", "balls", "wickets", "economy", "rva", "rva_per_24"]].to_string(index=False))
    for r in recs:
        print(r["abbr"], r["weakest_unit"], r["rva_per_match"], [t["player"] for t in r["targets"]])
    print(cb.to_string(index=False))
    print(venues.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
