"""Stage 5 — Static figures for the README / slide deck (outputs/figures/*.png)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tables"
F = ROOT / "outputs" / "figures"
F.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, GREY = "#2a6fdb", "#e07b39", "#2e9e6b", "#8a8f98"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})


def era():
    e = pd.read_csv(T / "era_trends.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(e.season, e.avg_first_innings, "-o", color=BLUE, ms=4)
    ax[0].axvline(2022.5, ls="--", color=GREY)
    ax[0].text(2022.3, e.avg_first_innings.min(), "Impact Player\nrule", ha="right", color=GREY, fontsize=8)
    ax[0].set_title("Average first-innings score")
    for col, c, lab in [("rr_powerplay", BLUE, "Powerplay"), ("rr_middle", GREEN, "Middle"), ("rr_death", ORANGE, "Death")]:
        ax[1].plot(e.season, e[col], "-o", color=c, ms=3, label=lab)
    ax[1].axvline(2022.5, ls="--", color=GREY)
    ax[1].set_title("Run rate by phase"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(F / "01_scoring_inflation.png"); plt.close(fig)


def dna():
    t = pd.read_csv(T / "team_profiles.csv").sort_values("win_pct_2024_26", ascending=False)
    cols = [f"{d}_vs_league_{p}" for d in ["bat", "bowl"] for p in ["powerplay", "middle", "death"]]
    M = t[cols].values
    fig, ax = plt.subplots(figsize=(8, 5))
    lim = np.abs(M).max()
    ax.imshow(M, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(6), ["Bat PP", "Bat Mid", "Bat Death", "Bowl PP", "Bowl Mid", "Bowl Death"])
    ax.set_yticks(range(len(t)), t.abbr)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    ax.grid(False)
    ax.set_title("Franchise DNA 2024-26: runs per over vs league average (green = better)")
    fig.tight_layout(); fig.savefig(F / "02_franchise_dna.png"); plt.close(fig)


def leaders():
    bat = pd.read_csv(T / "player_value_batting_2024_26.csv").head(12)[::-1]
    bowl = pd.read_csv(T / "player_value_bowling_2024_26.csv").head(12)[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ax[0].barh(bat.player, bat.rva, color=BLUE); ax[0].set_title("Batters: Runs Value Added 2024-26")
    ax[1].barh(bowl.player, bowl.rva, color=ORANGE); ax[1].set_title("Bowlers: runs saved 2024-26")
    fig.tight_layout(); fig.savefig(F / "03_player_value.png"); plt.close(fig)


def model():
    S = json.loads((T / "analytics_summary.json").read_text())
    cb = pd.read_csv(T / "biggest_comebacks.csv")
    cal = pd.read_csv(T / "wp_calibration_test.csv")
    pick = cb[cb.chasing_side_won].iloc[0]
    c = S["comeback_curves"][str(pick.match_id)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(np.array(c["ball"]) / 6, c["wp"], color=BLUE)
    ax[0].axhline(50, ls="--", color=GREY); ax[0].set_ylim(0, 100); ax[0].set_xlim(0, 20)
    ax[0].set_title(f"{pick.season}: {pick.winner} chase vs {pick.loser}\nlowest win prob {pick.winner_low_wp}%")
    ax[0].set_xlabel("Over"); ax[0].set_ylabel("Chasing side win %")
    ax[1].plot([0, 1], [0, 1], "--", color=GREY)
    ax[1].scatter(cal.predicted, cal.actual, s=cal.n / 20, color=BLUE)
    ax[1].plot(cal.predicted, cal.actual, color=BLUE, lw=1)
    ax[1].set_title("Calibration on unseen 2025-26 seasons")
    ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("Actual")
    fig.tight_layout(); fig.savefig(F / "04_win_probability.png"); plt.close(fig)


if __name__ == "__main__":
    era(); dna(); leaders(); model()
    print(sorted(p.name for p in F.glob("*.png")))
