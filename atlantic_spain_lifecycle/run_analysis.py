"""Batch run: validates data, builds lifecycle tables, writes CSVs + PNG figures to outputs/.
Usage:  python run_analysis.py [path/to/Atlantic_Spain.csv]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.lifecycle import (STAGES, STAGE_COLORS, compare_groups, compute_kpis, freshness_mix, km_curve, km_median,
                           load_all, mann_whitney, monthly_rotation, popularity_by_age, spearman,
                           stage_distribution, survival_by)

ROOT = Path(__file__).parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "Atlantic_Spain.csv"
FIG, TAB = ROOT / "outputs" / "figures", ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
C1, C2 = "#1f77b4", "#d62728"


def save(name):
    plt.tight_layout(); plt.savefig(FIG / name, bbox_inches="tight"); plt.close()


def main():
    df, rep, rows, songs, runs, flows = load_all(str(DATA))
    c = songs[songs["entered_in_window"]]
    rows = rows.merge(songs[["song_key", "explicit_label", "album_type_label"]], on="song_key")
    kpis = compute_kpis(songs, flows)
    month = monthly_rotation(flows)

    # ---------- tables ----------
    songs.to_csv(TAB / "song_lifecycle.csv", index=False)
    flows.to_csv(TAB / "daily_flows.csv", index=False)
    month.to_csv(TAB / "monthly_rotation.csv", index=False)
    comps = {k: compare_groups(songs, k) for k in ["explicit_label", "album_type_label", "duration_band", "album_size_band"]}
    for k, v in comps.items():
        v.to_csv(TAB / f"compare_{k}.csv", index=False)
    stage_distribution(rows).to_csv(TAB / "stage_distribution.csv", index=False)
    popularity_by_age(rows).to_csv(TAB / "popularity_by_age.csv", index=False)
    stats = {
        "mw_explicit_p": mann_whitney(songs, "explicit_label", "Explicit", "Clean"),
        "mw_single_album_p": mann_whitney(songs, "album_type_label", "Single", "Album"),
        "spearman_duration_days": spearman(songs, "duration_min", "days_on_playlist"),
        "spearman_albumsize_days": spearman(songs, "total_tracks", "days_on_playlist"),
        "spearman_peakpop_days": spearman(songs, "peak_popularity", "days_on_playlist"),
        "spearman_albumsize_rsi": spearman(songs, "total_tracks", "rsi"),
        "share_debut_at_peak": float((c["time_to_peak_days"] == 0).mean()),
        "share_debut_top10": float((c["entry_position"] <= 10).mean()),
        "share_songs_le7d": float((c["days_on_playlist"] <= 7).mean()),
        "share_songs_gt90d": float((c["days_on_playlist"] > 90).mean()),
        "share_slotdays_gt90d_songs": float(rows.merge(songs[["song_key", "days_on_playlist"]], on="song_key")
                                            .eval("days_on_playlist > 90").mean()),
        "share_songs_reentered": float((songs["n_runs"] > 1).mean()),
        "weekday_churn": flows.groupby("weekday")["churn_rate"].mean().to_dict(),
    }
    json.dump({"validation": rep.as_dict(), "kpis": kpis, "stats": stats}, open(ROOT / "outputs" / "summary.json", "w"),
              indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # ---------- figures ----------
    # 1 survival
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for col, a in [("explicit_label", ax[0]), ("album_type_label", ax[1])]:
        for (k, cv), colr in zip(survival_by(songs, col).items(), [C1, C2]):
            a.step(cv["day"], cv["survival"], where="post", label=f"{k} (median {km_median(cv):.0f}d)", color=colr)
        a.set_xlim(0, 180); a.axhline(.5, ls=":", c="grey"); a.set_xlabel("Days since debut"); a.set_ylabel("Share still on Top 50")
        a.legend(frameon=False)
    ax[0].set_title("Survival: explicit vs clean"); ax[1].set_title("Survival: single vs album")
    save("fig1_survival.png")

    # 2 tenure distribution
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(c["days_on_playlist"].clip(upper=200), bins=40, color=C1)
    ax.axvline(c["days_on_playlist"].median(), c=C2, ls="--", label=f"median {c['days_on_playlist'].median():.0f}d")
    ax.axvline(c["days_on_playlist"].mean(), c="k", ls="--", label=f"mean {c['days_on_playlist'].mean():.0f}d")
    ax.set_xlabel("Days on playlist (clipped at 200)"); ax.set_ylabel("Songs"); ax.legend(frameon=False)
    ax.set_title("Most songs are short-lived, a few are evergreen")
    save("fig2_tenure_hist.png")

    # 3 stage distribution
    sd = stage_distribution(rows).set_index("stage").loc[STAGES]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(STAGES, sd["share"] * 100, color=[STAGE_COLORS[s] for s in STAGES])
    for i, v in enumerate(sd["share"] * 100):
        ax.text(i, v + .5, f"{v:.0f}%", ha="center")
    ax.set_ylabel("% of song-days"); ax.set_title("Lifecycle stage distribution"); plt.xticks(rotation=15)
    save("fig3_stages.png")

    # 4 daily churn
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(flows["date"], flows["entries"], color="#9ecae1", width=1, label="Daily entries")
    ax.plot(flows["date"], flows["entries"].rolling(14, min_periods=5).mean(), c=C2, label="14-day average")
    ax.set_ylabel("Songs entering"); ax.legend(frameon=False); ax.set_title("Daily entries (= daily exits on a fixed 50-slot list)")
    save("fig4_daily_entries.png")

    # 5 monthly churn + volatility
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(month["month"], month["avg_churn_rate"] * 100, color=C1)
    ax.set_ylabel("Avg daily churn (%)"); ax2 = ax.twinx()
    ax2.plot(month["month"], month["avg_rank_volatility"], c=C2, marker="o"); ax2.set_ylabel("Avg rank shuffle (places)", color=C2)
    ax2.spines["right"].set_visible(True); plt.setp(ax.get_xticklabels(), rotation=60); ax.set_title("Monthly rotation intensity")
    save("fig5_monthly_churn.png")

    # 6 weekday churn
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    w = flows.groupby("weekday")["entries"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar([d[:3] for d in order], w.values, color=C1); ax.set_ylabel("Avg new entries per day"); ax.set_title("Entries by weekday")
    save("fig6_weekday.png")

    # 7 freshness mix
    fm = freshness_mix(rows).pivot(index="month", columns="age_band", values="share").fillna(0)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    fm.plot.bar(stacked=True, ax=ax, colormap="viridis", width=.85); ax.set_ylabel("Share of the 50 slots"); ax.set_xlabel("")
    ax.legend(title="Time since debut", bbox_to_anchor=(1.01, 1), frameon=False); ax.set_title("Who holds the slots: fresh vs long-running songs")
    save("fig7_freshness.png")

    # 8 attribute comparisons
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, (col, title) in zip(ax, [("explicit_label", "Explicit vs clean"), ("album_type_label", "Single vs album"),
                                    ("album_size_band", "Album size (tracks)")]):
        t = comps[col]
        a.bar(t[col], t["median_days"], color=C1, alpha=.85, label="median")
        a.plot(t[col], t["mean_days"], "o", c=C2, label="mean")
        a.set_title(title); a.set_ylabel("Days on playlist"); plt.setp(a.get_xticklabels(), rotation=20)
    ax[0].legend(frameon=False)
    save("fig8_attributes.png")

    # 9 duration
    t = comps["duration_band"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(t["duration_band"], t["median_days"], color=C1); ax.plot(t["duration_band"], t["mean_days"], "o-", c=C2)
    ax.set_ylabel("Days on playlist (bars=median, dots=mean)"); ax.set_title("Track length vs retention")
    save("fig9_duration.png")

    # 10 popularity by age
    pa = popularity_by_age(rows)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(pa["age_band"].astype(str), pa["avg_popularity"], "o-", c=C1); ax.set_xlabel("Days since debut")
    ax.set_ylabel("Avg popularity score"); ax.set_title("Popularity builds after debut, then plateaus")
    save("fig10_popularity_age.png")

    # 11 popularity by stage
    ps = rows.groupby("stage", observed=True)["popularity"].mean().loc[STAGES]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(STAGES, ps.values, color=[STAGE_COLORS[s] for s in STAGES]); ax.set_ylim(60, 90); plt.xticks(rotation=15)
    ax.set_ylabel("Avg popularity"); ax.set_title("Popularity by lifecycle stage")
    save("fig11_popularity_stage.png")

    print("Done. Tables ->", TAB, "| Figures ->", FIG)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in kpis.items() if not isinstance(v, tuple)}, indent=1))


if __name__ == "__main__":
    main()
