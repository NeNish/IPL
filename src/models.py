"""
Stage 2 — Models

A) Expected Runs model (1st innings)
   E[remaining runs | balls left, wickets lost, current run rate, scoring environment]
   -> every 1st-innings delivery gets a "Runs Added" value:
      runs_on_ball + E_after - E_before   (a wicket costs the batting side runs)

B) Win Probability model (2nd innings / chase)
   P(chasing team wins | runs needed, balls left, wickets in hand, required rate vs scoring environment)
   -> every chase delivery gets a "Win Probability Added" (WPA) value.

Validation is strictly time-based (train on past seasons, test on future ones),
which is how a franchise would actually deploy the model.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (brier_score_loss, log_loss, roc_auc_score,
                             mean_absolute_error)
import joblib

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
(OUT / "models").mkdir(parents=True, exist_ok=True)
(OUT / "tables").mkdir(parents=True, exist_ok=True)

TRAIN_MAX, VALID_MAX = 2022, 2024   # train 2008-22 | validate 2023-24 | test 2025-26


def scoring_environment(inn, m, window=70):
    """League run rate over the previous `window` matches (strictly before this one).
    Lets models adapt to scoring inflation (e.g. Impact Player era) without leakage."""
    per_match = (inn[~inn.reduced_or_dls].groupby("match_id")
                   .apply(lambda x: x.runs.sum() * 6 / x.legal_balls.sum(), include_groups=False)
                   .rename("rr"))
    order = m[["match_id", "match_date"]].sort_values(["match_date", "match_id"])
    order = order.join(per_match, on="match_id")
    order["env_rr"] = order["rr"].shift(1).rolling(window, min_periods=20).mean()
    order["env_rr"] = order["env_rr"].fillna(order["rr"].iloc[:60].mean())
    return order.set_index("match_id")["env_rr"]


def load():
    b = pd.read_parquet(P / "deliveries.parquet")
    inn = pd.read_parquet(P / "innings.parquet")
    m = pd.read_parquet(P / "matches.parquet")
    env = scoring_environment(inn, m)
    b["env_rr"] = b["match_id"].map(env)
    m["env_rr"] = m["match_id"].map(env)
    return b, inn, m


# ----------------------------------------------------------------------------
# A) Expected runs
# ----------------------------------------------------------------------------
ER_FEATS = ["balls_left", "wkts_lost", "crr", "env_rr"]


def _state_before(df):
    """State *before* each delivery (pre-ball balls/wickets/runs)."""
    s = pd.DataFrame(index=df.index)
    s["balls_left"] = 120 - (df["legal_balls_so_far"] - df["is_legal"].astype(int))
    s["wkts_lost"] = df["wkts_so_far"] - df["team_wicket"].astype(int)
    s["runs"] = df["runs_so_far"] - df["total_runs"]
    bb = (120 - s["balls_left"]).clip(lower=1)
    s["crr"] = np.where(120 - s["balls_left"] > 0, s["runs"] * 6 / bb, 8.0)
    s["env_rr"] = df["env_rr"]
    return s


def _state_after(df):
    s = pd.DataFrame(index=df.index)
    s["balls_left"] = 120 - df["legal_balls_so_far"]
    s["wkts_lost"] = df["wkts_so_far"]
    s["runs"] = df["runs_so_far"]
    bb = (120 - s["balls_left"]).clip(lower=1)
    s["crr"] = s["runs"] * 6 / bb
    s["env_rr"] = df["env_rr"]
    return s


def expected_runs_model(b, inn):
    clean = inn.loc[(inn.innings == 1) & ~inn.reduced_or_dls, ["match_id", "runs"]]
    d = b[(b.innings == 1)].merge(clean.rename(columns={"runs": "final"}), on="match_id")
    before = _state_before(d)
    y = d["final"] - before["runs"]
    tr = d.season <= TRAIN_MAX
    te = d.season > VALID_MAX
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6,
                                        monotonic_cst=[1, -1, 0, 1], random_state=7)
    # balls_left: more balls -> more runs (+1); wickets lost -> fewer runs (-1)
    reg.fit(before.loc[tr, ER_FEATS], y[tr])
    # Score test seasons from the start-of-innings state only (a 'par score' forecast)
    mae_test = mean_absolute_error(y[te], reg.predict(before.loc[te, ER_FEATS]))
    baseline = mean_absolute_error(y[te], np.full(te.sum(), y[tr].mean()))
    # Refit on all clean data for valuation
    reg.fit(before[ER_FEATS], y)

    # Value every 1st-innings delivery (including rain-hit games: value is per-ball)
    d1 = b[b.innings == 1].copy()
    e_before = reg.predict(_state_before(d1)[ER_FEATS])
    after = _state_after(d1)
    e_after = np.where(after["balls_left"] <= 0, 0.0, reg.predict(after[ER_FEATS]))
    e_after = np.where(after["wkts_lost"] >= 10, 0.0, e_after)
    d1["runs_added"] = d1["total_runs"] + e_after - e_before
    joblib.dump(reg, OUT / "models" / "expected_runs.joblib")
    return d1[["match_id", "innings", "delivery_seq", "runs_added"]], {
        "test_mae_remaining_runs": round(mae_test, 2),
        "naive_baseline_mae": round(baseline, 2),
    }


# ----------------------------------------------------------------------------
# B) Win probability (chase)
# ----------------------------------------------------------------------------
WP_FEATS = ["runs_needed", "balls_left", "wkts_in_hand", "rrr", "env_rr", "rrr_vs_env"]


def _chase_state(df, target, after=False):
    s = pd.DataFrame(index=df.index)
    if after:
        balls_bowled = df["legal_balls_so_far"]
        runs = df["runs_so_far"]
        wk = df["wkts_so_far"]
    else:
        balls_bowled = df["legal_balls_so_far"] - df["is_legal"].astype(int)
        runs = df["runs_so_far"] - df["total_runs"]
        wk = df["wkts_so_far"] - df["team_wicket"].astype(int)
    s["runs_needed"] = target - runs
    s["balls_left"] = 120 - balls_bowled
    s["wkts_in_hand"] = 10 - wk
    s["rrr"] = s["runs_needed"] * 6 / s["balls_left"].clip(lower=1)
    s["env_rr"] = df["env_rr"]
    s["rrr_vs_env"] = s["rrr"] - s["env_rr"]
    return s


def win_probability_model(b, inn):
    first = inn[inn.innings == 1].set_index("match_id")
    second = inn[inn.innings == 2].set_index("match_id")
    ok = second.index[(~second.reduced_or_dls) & (second.result_type == "win")]
    d = b[(b.innings == 2) & b.match_id.isin(ok)].copy()
    d["target"] = d["match_id"].map(first["runs"] + 1)
    d["y"] = d["match_id"].map(second["won"]).astype(int)
    X = _chase_state(d, d["target"])[WP_FEATS]

    tr, va, te = d.season <= TRAIN_MAX, d.season.between(TRAIN_MAX + 1, VALID_MAX), d.season > VALID_MAX
    gbm = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_depth=5,
                                         l2_regularization=1.0, random_state=7,
                                         monotonic_cst=[-1, 1, 1, -1, 1, -1])
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    gbm.fit(X[tr], d.y[tr])
    logit.fit(X[tr], d.y[tr])

    def score(model, mask):
        p = np.clip(model.predict_proba(X[mask])[:, 1], 1e-4, 1 - 1e-4)
        return {"log_loss": round(log_loss(d.y[mask], p), 4),
                "brier": round(brier_score_loss(d.y[mask], p), 4),
                "auc": round(roc_auc_score(d.y[mask], p), 4)}

    metrics = {
        "train_seasons": f"2008-{TRAIN_MAX}", "valid_seasons": f"{TRAIN_MAX+1}-{VALID_MAX}",
        "test_seasons": f"{VALID_MAX+1}-2026",
        "n_train_balls": int(tr.sum()), "n_test_balls": int(te.sum()),
        "gbm_valid": score(gbm, va), "gbm_test": score(gbm, te),
        "logit_valid": score(logit, va), "logit_test": score(logit, te),
        "base_rate_test": round(float(d.y[te].mean()), 3),
    }
    # Calibration on test seasons
    p_te = gbm.predict_proba(X[te])[:, 1]
    cal = (pd.DataFrame({"p": p_te, "y": d.y[te].values})
             .assign(bin=lambda x: pd.cut(x.p, np.linspace(0, 1, 11), include_lowest=True))
             .groupby("bin", observed=True).agg(predicted=("p", "mean"), actual=("y", "mean"),
                                                n=("y", "size")).reset_index())
    cal["bin"] = cal["bin"].astype(str)

    # Final model on all seasons, then value all chase deliveries
    gbm.fit(X, d.y)
    allc = b[b.innings == 2].copy()
    tgt = allc["match_id"].map(first["runs"] + 1)
    keep = allc["match_id"].isin(ok)
    allc = allc[keep]
    tgt = tgt[keep]
    p_before = gbm.predict_proba(_chase_state(allc, tgt)[WP_FEATS])[:, 1]
    sa = _chase_state(allc, tgt, after=True)
    p_after = gbm.predict_proba(sa[WP_FEATS])[:, 1]
    # Terminal states
    p_after = np.where(sa["runs_needed"] <= 0, 1.0, p_after)
    p_after = np.where((sa["wkts_in_hand"] <= 0) & (sa["runs_needed"] > 0), 0.0, p_after)
    p_after = np.where((sa["balls_left"] <= 0) & (sa["runs_needed"] > 0), 0.0, p_after)
    allc["wp_before"], allc["wp_after"] = p_before, p_after
    allc["wpa"] = p_after - p_before
    joblib.dump(gbm, OUT / "models" / "win_probability.joblib")
    return allc[["match_id", "innings", "delivery_seq", "wp_before", "wp_after", "wpa"]], metrics, cal


def main():
    b, inn, m = load()
    ra, er_metrics = expected_runs_model(b, inn)
    wp, wp_metrics, cal = win_probability_model(b, inn)
    vals = b.merge(ra, on=["match_id", "innings", "delivery_seq"], how="left") \
            .merge(wp, on=["match_id", "innings", "delivery_seq"], how="left")
    vals.to_parquet(P / "deliveries_valued.parquet", index=False)
    cal.to_csv(OUT / "tables" / "wp_calibration_test.csv", index=False)
    metrics = {"expected_runs": er_metrics, "win_probability": wp_metrics}
    (OUT / "tables" / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(cal.to_string(index=False))


if __name__ == "__main__":
    main()
