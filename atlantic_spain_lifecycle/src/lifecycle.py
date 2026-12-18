"""
Core analytics for the Atlantic Records - Spain Top 50 lifecycle project.

Everything the dashboard, the report generator and the tests use lives here,
so that the numbers in the paper and in the app always come from the same code.

Pipeline
--------
load_and_validate()  -> clean daily rows + a validation report
build_daily_rows()   -> rows enriched with age, smoothed rank, trend, lifecycle stage
build_song_table()   -> one row per song (entry, exit, peak, time-to-peak, RSI ...)
build_runs()         -> contiguous presence runs per song (for timeline charts)
daily_flows()        -> entries / exits / churn / rank volatility per day
km_curve()           -> Kaplan-Meier survival curve (handles still-on-chart songs)
compute_kpis()       -> the six KPIs required by the brief
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PLAYLIST_SIZE = 50
STAGES = ["New Entry", "Growth Phase", "Peak Phase", "Mature Phase", "Decline Phase"]
STAGE_COLORS = {
    "New Entry": "#4C78A8",
    "Growth Phase": "#54A24B",
    "Peak Phase": "#E45756",
    "Mature Phase": "#B279A2",
    "Decline Phase": "#9D9D9D",
}

# --- lifecycle-stage parameters (documented in the research paper) -------------
NEW_ENTRY_DAYS = 7        # <= 7 days since first appearance
SMOOTH_WINDOW = 7         # rolling mean of rank, in observations
TREND_LAG = 7             # compare smoothed rank now vs 7 observations ago
TREND_THRESHOLD = 3.0     # rank places gained / lost that count as a real move
PEAK_RANK = 10            # Top-10 = "peak" territory
UNIFORM_RANK_STD = float(np.std(np.arange(1, PLAYLIST_SIZE + 1)))  # ~14.43


# ------------------------------------------------------------------------------
# 1. Loading, validation, normalisation
# ------------------------------------------------------------------------------
def normalize_text(value: object) -> str:
    """Case/accents-insensitive-safe normalisation used to build song identity.

    NFKC + casefold + whitespace collapse + canonical ' & ' spacing.
    (Accents are kept: 'Rosalía' and 'Rosalia' are rare variants and dropping
    accents risks merging genuinely different names.)
    """
    s = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*&\s*", " & ", s)
    return s


@dataclass
class ValidationReport:
    raw_rows: int = 0
    clean_rows: int = 0
    first_date: pd.Timestamp | None = None
    last_date: pd.Timestamp | None = None
    snapshot_days: int = 0
    calendar_days: int = 0
    missing_dates: list = field(default_factory=list)
    over_full_dates: dict = field(default_factory=dict)   # date -> raw row count
    rows_dropped_duplicates: int = 0
    days_not_50_after_clean: int = 0
    raw_unique_song_strings: int = 0
    raw_unique_artist_strings: int = 0
    unique_songs_after_normalisation: int = 0
    inconsistent_attribute_songs: int = 0
    null_cells: int = 0

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["first_date"] = str(self.first_date.date())
        d["last_date"] = str(self.last_date.date())
        d["missing_dates"] = [str(x.date()) for x in self.missing_dates]
        d["over_full_dates"] = {str(k.date()): v for k, v in self.over_full_dates.items()}
        return d


def load_and_validate(path: str) -> tuple[pd.DataFrame, ValidationReport]:
    raw = pd.read_csv(path)
    rep = ValidationReport(raw_rows=len(raw), null_cells=int(raw.isna().sum().sum()))
    rep.raw_unique_song_strings = raw["song"].nunique()
    rep.raw_unique_artist_strings = raw["artist"].nunique()

    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
    df["is_explicit"] = (
        df["is_explicit"].astype(str).str.strip().str.upper().map({"TRUE": True, "FALSE": False})
    )
    df["album_type"] = df["album_type"].astype(str).str.strip().str.lower()

    # --- exactly 50 entries per day -------------------------------------------
    counts = df.groupby("date").size()
    rep.over_full_dates = counts[counts > PLAYLIST_SIZE].to_dict()
    before = len(df)
    # A day captured twice: keep the LAST snapshot (file order) for every rank.
    df = df.drop_duplicates(["date", "position"], keep="last")
    rep.rows_dropped_duplicates = before - len(df)
    counts = df.groupby("date").size()
    rep.days_not_50_after_clean = int((counts != PLAYLIST_SIZE).sum())

    all_days = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    rep.first_date, rep.last_date = df["date"].min(), df["date"].max()
    rep.snapshot_days = df["date"].nunique()
    rep.calendar_days = len(all_days)
    rep.missing_dates = sorted(set(all_days) - set(df["date"]))

    # --- normalise song / artist and build identity ---------------------------
    df["song_norm"] = df["song"].map(normalize_text)
    df["artist_norm"] = df["artist"].map(normalize_text)
    df["song_key"] = df["song_norm"] + " || " + df["artist_norm"]
    # a song must not occupy two ranks on the same day
    dup_in_day = df.duplicated(["date", "song_key"]).sum()
    if dup_in_day:
        df = df.drop_duplicates(["date", "song_key"], keep="first")
    rep.unique_songs_after_normalisation = df["song_key"].nunique()
    rep.inconsistent_attribute_songs = int(
        (df.groupby("song_key")[["album_type", "is_explicit"]].nunique() > 1).any(axis=1).sum()
    )

    # display label = most frequent raw spelling
    def mode(s):
        return s.value_counts().idxmax()

    disp = df.groupby("song_key").agg(song_display=("song", mode), artist_display=("artist", mode))
    df = df.join(disp, on="song_key")
    df["label"] = df["song_display"] + " — " + df["artist_display"]

    df = df.sort_values(["date", "position"]).reset_index(drop=True)
    rep.clean_rows = len(df)
    return df, rep


# ------------------------------------------------------------------------------
# 2. Row-level enrichment + lifecycle stage classification
# ------------------------------------------------------------------------------
def build_daily_rows(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["song_key", "date"]).copy()
    g = d.groupby("song_key")
    d["entry_date"] = g["date"].transform("min")
    d["age_days"] = (d["date"] - d["entry_date"]).dt.days
    first_day = d["date"].min()
    d["left_censored"] = d["entry_date"] == first_day

    d["rank_smooth"] = g["position"].transform(lambda s: s.rolling(SMOOTH_WINDOW, min_periods=3).mean())
    d["rank_trend"] = g["rank_smooth"].shift(TREND_LAG) - d["rank_smooth"]   # + = improving
    d["pop_change_from_entry"] = d["popularity"] - g["popularity"].transform("first")

    d["stage"] = _classify(d)
    d["stage"] = pd.Categorical(d["stage"], categories=STAGES, ordered=True)
    d["month"] = d["date"].dt.to_period("M").astype(str)
    return d.sort_values(["date", "position"]).reset_index(drop=True)


def _classify(d: pd.DataFrame) -> pd.Series:
    """Rule-based stage per song-day (first matching rule wins).

    1 New Entry   : <= 7 days since first appearance (only when the true debut is
                    observed, i.e. not already on the chart on day 1 of the data)
    2 Peak Phase  : smoothed rank in Top 10 and not in clear decline
    3 Growth      : smoothed rank improved by >= 3 places vs 7 obs. earlier
    4 Decline     : smoothed rank worsened by >= 3 places
    5 Mature      : everything else (stable, outside Top 10)
    """
    trend = d["rank_trend"]
    smooth = d["rank_smooth"].fillna(d["position"])
    is_new = (d["age_days"] <= NEW_ENTRY_DAYS) & (~d["left_censored"])
    peak = (smooth <= PEAK_RANK) & ~(trend <= -TREND_THRESHOLD)
    growth = trend >= TREND_THRESHOLD
    decline = trend <= -TREND_THRESHOLD
    out = np.select([is_new, peak, growth, decline], STAGES[:4][:1] + ["Peak Phase", "Growth Phase", "Decline Phase"],
                    default="Mature Phase")
    return pd.Series(out, index=d.index)


# ------------------------------------------------------------------------------
# 3. Song-level lifecycle table
# ------------------------------------------------------------------------------
def build_song_table(rows: pd.DataFrame) -> pd.DataFrame:
    first_day, last_day = rows["date"].min(), rows["date"].max()
    date_ord = {d: i for i, d in enumerate(sorted(rows["date"].unique()))}
    recs = []
    for key, g in rows.sort_values("date").groupby("song_key"):
        pos = g["position"].to_numpy()
        pop = g["popularity"].to_numpy()
        dates = g["date"]
        entry, exit_ = dates.iloc[0], dates.iloc[-1]
        peak_pos = int(pos.min())
        first_peak_date = dates.iloc[int(np.argmax(pos == peak_pos))]
        peak_pop = int(pop.max())
        peak_pop_date = dates.iloc[int(np.argmax(pop == peak_pop))]
        ords = np.array([date_ord[x] for x in dates])
        n_runs = 1 + int((np.diff(ords) > 1).sum())
        span = (exit_ - entry).days + 1
        days_on = len(g)
        std_pos = float(np.std(pos))
        continuity = days_on / span
        rsi = continuity * (1 - min(1.0, std_pos / UNIFORM_RANK_STD))
        tail = pop[-14:]
        decay_slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0]) if len(tail) >= 5 else np.nan
        recs.append(dict(
            song_key=key, label=g["label"].iloc[0], song=g["song_display"].iloc[0], artist=g["artist_display"].iloc[0],
            entry_date=entry, exit_date=exit_, days_on_playlist=days_on, span_days=span, n_runs=n_runs,
            entry_position=int(pos[0]), exit_position=int(pos[-1]), peak_position=peak_pos,
            first_peak_date=first_peak_date, time_to_peak_days=(first_peak_date - entry).days,
            mean_position=float(pos.mean()), std_position=std_pos, top10_days=int((pos <= PEAK_RANK).sum()),
            top3_days=int((pos <= 3).sum()),
            entry_popularity=int(pop[0]), peak_popularity=peak_pop, last_popularity=int(pop[-1]),
            peak_pop_date=peak_pop_date, days_to_peak_popularity=(peak_pop_date - entry).days,
            peak_pop_timing_pct=((peak_pop_date - entry).days / max(span - 1, 1)),
            pop_growth_to_peak=peak_pop - int(pop[0]), pop_decay_from_peak=peak_pop - int(pop[-1]),
            pop_decay_slope_last14=decay_slope,
            is_explicit=bool(g["is_explicit"].mode().iloc[0]), album_type=g["album_type"].mode().iloc[0],
            total_tracks=int(g["total_tracks"].median()), duration_ms=float(g["duration_ms"].median()),
            continuity=continuity, rsi=rsi,
            left_censored=entry == first_day, right_censored=exit_ == last_day,
            final_stage=str(g["stage"].iloc[-1]),
        ))
    s = pd.DataFrame(recs)
    s["entered_in_window"] = ~s["left_censored"]
    s["completed"] = ~s["left_censored"] & ~s["right_censored"]
    s["duration_min"] = s["duration_ms"] / 60000
    s["duration_band"] = pd.cut(s["duration_min"], [0, 2.5, 3, 3.5, 4, 99],
                                labels=["<2.5 min", "2.5-3", "3-3.5", "3.5-4", ">4 min"])
    s["album_size_band"] = pd.cut(s["total_tracks"], [0, 1, 5, 12, 20, 999],
                                  labels=["1 (single)", "2-5", "6-12", "13-20", "21+"])
    s["explicit_label"] = np.where(s["is_explicit"], "Explicit", "Clean")
    s["album_type_label"] = s["album_type"].str.title()
    # dominant stage = stage with most song-days
    dom = rows.groupby(["song_key", "stage"], observed=True).size().reset_index(name="n")
    dom = dom.sort_values("n", ascending=False).drop_duplicates("song_key").set_index("song_key")["stage"]
    s["dominant_stage"] = s["song_key"].map(dom).astype(str)
    return s


def build_runs(rows: pd.DataFrame) -> pd.DataFrame:
    """Contiguous presence runs (a break = song absent on at least one snapshot day)."""
    date_ord = {d: i for i, d in enumerate(sorted(rows["date"].unique()))}
    r = rows[["song_key", "label", "date", "is_explicit", "album_type"]].sort_values(["song_key", "date"]).copy()
    r["ord"] = r["date"].map(date_ord)
    r["run"] = (r.groupby("song_key")["ord"].diff().fillna(1) > 1).groupby(r["song_key"]).cumsum()
    out = (r.groupby(["song_key", "run"])
             .agg(label=("label", "first"), start=("date", "min"), end=("date", "max"), days=("date", "size"),
                  is_explicit=("is_explicit", "first"), album_type=("album_type", "first"))
             .reset_index())
    out["end_plot"] = out["end"] + pd.Timedelta(days=1)
    return out


# ------------------------------------------------------------------------------
# 4. Entry / exit flows and churn
# ------------------------------------------------------------------------------
def daily_flows(rows: pd.DataFrame) -> pd.DataFrame:
    """Entries, exits, churn and rank volatility per snapshot day.

    Only consecutive calendar days are compared, so the days around a missing
    snapshot are left empty instead of faking a huge churn spike.
    A 'debut' is the first-ever appearance; a 're-entry' is a return after absence.
    """
    by_day = {d: g.set_index("song_key") for d, g in rows.groupby("date")}
    first_seen = rows.groupby("song_key")["date"].min()
    out = []
    for d in sorted(by_day):
        prev_d = d - pd.Timedelta(days=1)
        cur = by_day[d]
        rec = dict(date=d, n_songs=len(cur), entries=np.nan, exits=np.nan, debuts=np.nan, reentries=np.nan,
                   churn_rate=np.nan, rank_volatility=np.nan, jaccard=np.nan)
        if prev_d in by_day:
            prev = by_day[prev_d]
            cur_s, prev_s = set(cur.index), set(prev.index)
            ent, ex = cur_s - prev_s, prev_s - cur_s
            kept = list(cur_s & prev_s)
            debuts = sum(first_seen[k] == d for k in ent)
            rec.update(
                entries=len(ent), exits=len(ex), debuts=debuts, reentries=len(ent) - debuts,
                churn_rate=len(ent) / max(len(prev_s), 1),
                rank_volatility=float((cur.loc[kept, "position"] - prev.loc[kept, "position"]).abs().mean()) if kept else np.nan,
                jaccard=len(cur_s & prev_s) / len(cur_s | prev_s),
            )
        out.append(rec)
    f = pd.DataFrame(out)
    f["month"] = f["date"].dt.to_period("M").astype(str)
    f["weekday"] = f["date"].dt.day_name()
    return f


def monthly_rotation(flows: pd.DataFrame) -> pd.DataFrame:
    m = flows.groupby("month").agg(
        days=("churn_rate", "count"), avg_entries=("entries", "mean"), avg_churn_rate=("churn_rate", "mean"),
        churn_std=("churn_rate", "std"), avg_rank_volatility=("rank_volatility", "mean"),
        avg_jaccard=("jaccard", "mean"), total_debuts=("debuts", "sum"), total_reentries=("reentries", "sum"),
    ).reset_index()
    m["stability_cv"] = m["churn_std"] / m["avg_churn_rate"].replace(0, np.nan)
    return m


# ------------------------------------------------------------------------------
# 5. Survival analysis
# ------------------------------------------------------------------------------
def km_curve(durations, events) -> pd.DataFrame:
    """Kaplan-Meier estimator.  event=1 means the song left the chart (observed exit),
    event=0 means it is still on the chart at the end of the data (right-censored)."""
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    if len(t) == 0:
        return pd.DataFrame({"day": [0], "survival": [1.0]})
    times = np.unique(t[e == 1])
    s, rows = 1.0, [(0, 1.0)]
    for u in times:
        at_risk = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= 1 - d / at_risk
        rows.append((u, s))
    return pd.DataFrame(rows, columns=["day", "survival"])


def km_median(curve: pd.DataFrame) -> float:
    below = curve[curve["survival"] <= 0.5]
    return float(below["day"].iloc[0]) if len(below) else np.nan


def survival_by(songs: pd.DataFrame, col: str | None = None) -> dict[str, pd.DataFrame]:
    """KM curves for songs whose debut is observed (left-censored songs excluded)."""
    c = songs[songs["entered_in_window"]]
    ev = lambda x: (~x["right_censored"]).astype(int)
    if col is None:
        return {"All songs": km_curve(c["days_on_playlist"], ev(c))}
    return {str(k): km_curve(g["days_on_playlist"], ev(g)) for k, g in c.groupby(col, observed=True) if len(g)}


# ------------------------------------------------------------------------------
# 6. Group comparisons
# ------------------------------------------------------------------------------
def compare_groups(songs: pd.DataFrame, col: str) -> pd.DataFrame:
    c = songs[songs["entered_in_window"]]
    rows = []
    for k, g in c.groupby(col, observed=True):
        curve = km_curve(g["days_on_playlist"], (~g["right_censored"]).astype(int))
        rows.append({
            col: str(k), "songs": len(g),
            "mean_days": g["days_on_playlist"].mean(), "median_days": g["days_on_playlist"].median(),
            "km_median_days": km_median(curve),
            "mean_entry_position": g["entry_position"].mean(), "mean_peak_position": g["peak_position"].mean(),
            "mean_time_to_peak": g["time_to_peak_days"].mean(), "median_time_to_peak": g["time_to_peak_days"].median(),
            "share_reaching_top10": (g["peak_position"] <= 10).mean(),
            "mean_rsi": g["rsi"].mean(), "mean_peak_popularity": g["peak_popularity"].mean(),
            "share_still_on_chart": g["right_censored"].mean(),
        })
    return pd.DataFrame(rows)


def mann_whitney(songs: pd.DataFrame, col: str, a, b, metric: str = "days_on_playlist"):
    from scipy.stats import mannwhitneyu
    c = songs[songs["entered_in_window"]]
    x, y = c.loc[c[col] == a, metric].dropna(), c.loc[c[col] == b, metric].dropna()
    if len(x) < 3 or len(y) < 3:
        return np.nan
    return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)


def spearman(songs: pd.DataFrame, x: str, y: str):
    from scipy.stats import spearmanr
    c = songs[songs["entered_in_window"]][[x, y]].dropna()
    if len(c) < 5:
        return np.nan, np.nan
    r = spearmanr(c[x], c[y])
    return float(r.statistic), float(r.pvalue)


def stage_distribution(rows: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    keys = [by] if by else []
    t = rows.groupby(keys + ["stage"], observed=True).size().reset_index(name="song_days")
    tot = t.groupby(keys)["song_days"].transform("sum") if keys else t["song_days"].sum()
    t["share"] = t["song_days"] / tot
    return t


def popularity_by_age(rows: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    r = rows[~rows["left_censored"]].copy()
    r["age_band"] = pd.cut(r["age_days"], [-1, 7, 14, 30, 60, 90, 180, 9999],
                           labels=["0-7", "8-14", "15-30", "31-60", "61-90", "91-180", "181+"])
    keys = ([by] if by else []) + ["age_band"]
    return r.groupby(keys, observed=True).agg(avg_popularity=("popularity", "mean"),
                                              avg_pop_change=("pop_change_from_entry", "mean"),
                                              avg_position=("position", "mean"), song_days=("position", "size")).reset_index()


def freshness_mix(rows: pd.DataFrame, burn_in_days: int = 90) -> pd.DataFrame:
    """Share of the 50 slots held by songs of each in-chart age band.
    The first `burn_in_days` are dropped because ages are unknown at the start of the data."""
    start = rows["date"].min() + pd.Timedelta(days=burn_in_days)
    r = rows[rows["date"] >= start].copy()
    r["age_band"] = pd.cut(r["age_days"], [-1, 7, 30, 90, 180, 9999],
                           labels=["Fresh (0-7d)", "Recent (8-30d)", "Established (31-90d)", "Mature (91-180d)", "Long-runner (181d+)"])
    t = r.groupby(["month", "age_band"], observed=True).size().reset_index(name="n")
    t["share"] = t["n"] / t.groupby("month")["n"].transform("sum")
    return t


# ------------------------------------------------------------------------------
# 7. KPIs
# ------------------------------------------------------------------------------
def compute_kpis(songs: pd.DataFrame, flows: pd.DataFrame) -> dict:
    c = songs[songs["entered_in_window"]]
    k: dict = {}
    k["songs_total"] = len(songs)
    k["songs_entered_in_window"] = len(c)
    k["avg_days_on_playlist_all"] = songs["days_on_playlist"].mean() if len(songs) else np.nan
    k["avg_days_on_playlist"] = c["days_on_playlist"].mean() if len(c) else np.nan
    k["median_days_on_playlist"] = c["days_on_playlist"].median() if len(c) else np.nan
    k["avg_days_completed"] = songs.loc[songs["completed"], "days_on_playlist"].mean()
    k["km_median_days"] = km_median(km_curve(c["days_on_playlist"], (~c["right_censored"]).astype(int))) if len(c) else np.nan
    k["entry_to_peak_days"] = c["time_to_peak_days"].mean() if len(c) else np.nan
    k["entry_to_peak_median"] = c["time_to_peak_days"].median() if len(c) else np.nan
    k["churn_rate"] = flows["churn_rate"].mean()
    k["daily_entries"] = flows["entries"].mean()
    k["rank_volatility"] = flows["rank_volatility"].mean()
    qual = songs[songs["days_on_playlist"] >= 7]
    k["rsi"] = qual["rsi"].mean() if len(qual) else np.nan
    for col, a, b, name in [("explicit_label", "Explicit", "Clean", "explicit_lifecycle"),
                            ("album_type_label", "Single", "Album", "single_vs_album")]:
        ga, gb = c.loc[c[col] == a, "days_on_playlist"], c.loc[c[col] == b, "days_on_playlist"]
        k[f"{name}_ratio"] = ga.mean() / gb.mean() if len(ga) and len(gb) and gb.mean() else np.nan
        k[f"{name}_median_ratio"] = ga.median() / gb.median() if len(ga) and len(gb) and gb.median() else np.nan
        k[f"{name}_n"] = (len(ga), len(gb))
    k["explicit_lifecycle_score"] = 100 * k["explicit_lifecycle_ratio"] if pd.notna(k["explicit_lifecycle_ratio"]) else np.nan
    return k


def load_all(path: str):
    """Convenience: everything the app/report needs from one call."""
    df, rep = load_and_validate(path)
    rows = build_daily_rows(df)
    songs = build_song_table(rows)
    runs = build_runs(rows)
    flows = daily_flows(rows)
    return df, rep, rows, songs, runs, flows
