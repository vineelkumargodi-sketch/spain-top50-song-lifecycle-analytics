"""
Atlantic Records - Spain Top 50: Song Lifecycle Intelligence (Streamlit dashboard)

Run:  streamlit run app.py
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.lifecycle import (PLAYLIST_SIZE, STAGE_COLORS, STAGES, compare_groups, compute_kpis, daily_flows,
                           freshness_mix, km_curve, km_median, load_all, monthly_rotation, popularity_by_age,
                           spearman, stage_distribution, survival_by)

st.set_page_config(page_title="Spain Top 50 – Lifecycle Intelligence", page_icon="🎧", layout="wide")
DEFAULT_CSV = Path(__file__).parent / "data" / "Atlantic_Spain.csv"


# ----------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Building lifecycle tables…")
def get_data(csv_bytes: bytes | None):
    if csv_bytes is None:
        path = str(DEFAULT_CSV)
    else:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        tmp.write(csv_bytes); tmp.close(); path = tmp.name
    df, rep, rows, songs, runs, flows = load_all(path)
    attrs = songs.set_index("song_key")[["explicit_label", "album_type_label"]]
    rows = rows.join(attrs, on="song_key")
    return rep, rows, songs, runs


def pct(x, d=1):
    return "–" if pd.isna(x) else f"{x * 100:.{d}f}%"


def num(x, d=1):
    return "–" if pd.isna(x) else f"{x:,.{d}f}"


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🎧 Filters")
upload = st.sidebar.file_uploader("Optional: upload another Top 50 CSV", type="csv")
rep, rows, songs, runs = get_data(upload.getvalue() if upload else None)

dmin, dmax = rows["date"].min().date(), rows["date"].max().date()
date_range = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(date_range, tuple) and len(date_range) == 2:
    d0, d1 = date_range
else:
    d0, d1 = dmin, dmax
stages_sel = st.sidebar.multiselect("Lifecycle stage", STAGES, default=STAGES)
explicit_sel = st.sidebar.radio("Explicit content", ["All", "Explicit only", "Clean only"], horizontal=True)
album_sel = st.sidebar.multiselect("Album type", ["Single", "Album"], default=["Single", "Album"])
st.sidebar.caption(
    "Date, explicit and album-type filters apply everywhere. The stage filter applies to stage, timeline, "
    "popularity and song tables (flow/churn charts always use all stages, otherwise a stage change would "
    "look like a song entering or leaving)."
)

mask = (rows["date"].dt.date >= d0) & (rows["date"].dt.date <= d1)
if explicit_sel != "All":
    mask &= rows["explicit_label"] == ("Explicit" if explicit_sel == "Explicit only" else "Clean")
mask &= rows["album_type_label"].isin(album_sel)
rows_nostage = rows[mask]
rows_f = rows_nostage[rows_nostage["stage"].isin(stages_sel)]
if rows_f.empty:
    st.warning("No data for the current filters.")
    st.stop()

songs_f = songs[songs["song_key"].isin(rows_f["song_key"].unique())]
runs_f = runs[runs["song_key"].isin(songs_f["song_key"])]
flows_f = daily_flows(rows_nostage)
kpi = compute_kpis(songs_f, flows_f)

# ----------------------------------------------------------------------------- header + KPIs
st.title("Spain Top 50 – Song Lifecycle Intelligence")
st.caption(f"Atlantic Recording Corporation · {d0} → {d1} · {rows_f['song_key'].nunique()} songs · "
           f"{len(rows_f):,} song-days")

c1, c2, c3 = st.columns(3)
c1.metric("Average days on playlist", num(kpi["avg_days_on_playlist"]),
          help="Songs whose debut falls inside the data window (left-censored songs excluded). "
               f"Median = {num(kpi['median_days_on_playlist'], 0)} days; Kaplan-Meier median = {num(kpi['km_median_days'], 0)} days.")
c2.metric("Entry-to-peak time (days)", num(kpi["entry_to_peak_days"]),
          help=f"Mean days from debut to first day at the song's best rank. Median = {num(kpi['entry_to_peak_median'], 0)}.")
c3.metric("Playlist churn rate (daily)", pct(kpi["churn_rate"], 2),
          help=f"Avg share of the list replaced each day (≈ {num(kpi['daily_entries'], 2)} songs/day).")
c4, c5, c6 = st.columns(3)
c4.metric("Retention Stability Index", num(kpi["rsi"], 2),
          help="continuity (days present ÷ span) × rank stability (1 − rank std ÷ 14.4). 0–1, higher = more durable. Songs with ≥7 days.")
c5.metric("Explicit Content Lifecycle Score", num(kpi["explicit_lifecycle_score"], 0),
          help="100 × (mean days explicit ÷ mean days clean). 100 = parity. Needs both groups in the filter.")
c6.metric("Single vs Album Longevity Ratio", num(kpi["single_vs_album_ratio"], 2) + "×",
          help=f"Mean days single ÷ mean days album. Median ratio = {num(kpi['single_vs_album_median_ratio'], 1)}×.")

tabs = st.tabs(["⏱ Song timeline", "↔ Entry vs exit", "🧬 Lifecycle stages", "🧪 Content maturity",
                "🔄 Churn analytics", "📈 Popularity", "🧹 Data quality"])

# ----------------------------------------------------------------------------- 1 timeline
with tabs[0]:
    st.subheader("Song lifecycle timeline")
    opts = songs_f.sort_values("days_on_playlist", ascending=False)
    pick = st.selectbox("Choose a song (sorted by days on playlist)", opts["label"].tolist())
    s = songs_f[songs_f["label"] == pick].iloc[0]
    g = rows_f[rows_f["song_key"] == s["song_key"]].sort_values("date")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Entry", str(s["entry_date"].date())); m2.metric("Exit", str(s["exit_date"].date()))
    m3.metric("Days on playlist", int(s["days_on_playlist"])); m4.metric("Peak position", int(s["peak_position"]))
    m5.metric("Time to peak (d)", int(s["time_to_peak_days"]))
    fig = px.scatter(g, x="date", y="position", color="stage", color_discrete_map=STAGE_COLORS,
                     category_orders={"stage": STAGES}, hover_data=["popularity", "rank_smooth"])
    fig.add_trace(go.Scatter(x=g["date"], y=g["position"], mode="lines", line=dict(color="lightgrey", width=1),
                             showlegend=False, hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed", range=[PLAYLIST_SIZE, 1], title="Chart position (1 = top)")
    fig.update_layout(height=340, margin=dict(t=30, b=10), title="Rank trajectory coloured by lifecycle stage")
    st.plotly_chart(fig)
    pf = px.line(g, x="date", y="popularity", title="Popularity score over time")
    pf.update_layout(height=260, margin=dict(t=40, b=10))
    st.plotly_chart(pf)

    st.markdown("**Playlist presence – longest-running songs in the current filter** (gaps = absent from the Top 50)")
    n_show = st.slider("Songs to show", 10, 40, 20)
    top_keys = songs_f.nlargest(n_show, "days_on_playlist")["song_key"]
    gantt = runs_f[runs_f["song_key"].isin(top_keys)].copy()
    gantt["Content"] = np.where(gantt["is_explicit"], "Explicit", "Clean")
    order = songs_f.set_index("song_key").loc[top_keys, "label"].tolist()
    gf = px.timeline(gantt, x_start="start", x_end="end_plot", y="label", color="Content",
                     category_orders={"label": order}, color_discrete_map={"Explicit": "#d62728", "Clean": "#1f77b4"})
    gf.update_yaxes(autorange="reversed", title="")
    gf.update_layout(height=max(380, 22 * n_show), margin=dict(t=10, b=10))
    st.plotly_chart(gf)

# ----------------------------------------------------------------------------- 2 flows
with tabs[1]:
    st.subheader("Entry vs exit flows")
    f = flows_f.dropna(subset=["entries"])
    fig = go.Figure()
    fig.add_bar(x=f["date"], y=f["entries"], name="Entries", marker_color="#2ca02c")
    fig.add_bar(x=f["date"], y=-f["exits"], name="Exits", marker_color="#d62728")
    fig.add_scatter(x=f["date"], y=f["entries"].rolling(14, min_periods=5).mean(), name="14-day avg entries",
                    line=dict(color="black"))
    fig.update_layout(barmode="relative", height=360, margin=dict(t=30, b=10), yaxis_title="Songs (exits shown negative)")
    st.plotly_chart(fig)
    a, b = st.columns(2)
    mon = f.groupby("month")[["debuts", "reentries"]].sum().reset_index()
    fm = px.bar(mon, x="month", y=["debuts", "reentries"], title="Entries per month: new debuts vs re-entries",
                labels={"value": "Entries", "variable": ""})
    a.plotly_chart(fm)
    sf = songs_f[songs_f["entered_in_window"]]
    fe = px.histogram(sf, x="entry_position", nbins=25, title="Where songs debut on the list (position)")
    b.plotly_chart(fe)
    st.caption(f"{pct((sf['entry_position'] <= 10).mean(), 0)} of debuts land in the Top 10 and "
               f"{pct((sf['time_to_peak_days'] == 0).mean(), 0)} of songs reach their best rank on debut day.")

# ----------------------------------------------------------------------------- 3 stages
with tabs[2]:
    st.subheader("Lifecycle stage distribution")
    st.markdown(
        "**Rules (per song-day):** *New Entry* ≤ 7 days since first appearance · *Peak* 7-day smoothed rank in Top 10 · "
        "*Growth* smoothed rank improved ≥ 3 places vs 7 observations earlier · *Decline* worsened ≥ 3 places · "
        "*Mature* everything else (stable, outside Top 10). Songs already on the chart on day 1 are never 'New Entry'.")
    sd = stage_distribution(rows_f)
    a, b = st.columns(2)
    fb = px.bar(sd, x="stage", y="share", color="stage", color_discrete_map=STAGE_COLORS,
                category_orders={"stage": STAGES}, text=sd["share"].map(lambda v: f"{v:.0%}"), title="Share of song-days")
    fb.update_layout(showlegend=False, yaxis_tickformat=".0%")
    a.plotly_chart(fb)
    ms = rows_f.groupby(["month", "stage"], observed=True).size().reset_index(name="n")
    fs = px.bar(ms, x="month", y="n", color="stage", color_discrete_map=STAGE_COLORS, category_orders={"stage": STAGES},
                title="Stage mix by month (%)")
    fs.update_layout(barnorm="percent")
    b.plotly_chart(fs)
    sc = songs_f["dominant_stage"].value_counts().reindex(STAGES).fillna(0).reset_index()
    sc.columns = ["stage", "songs"]
    fd = px.bar(sc, x="stage", y="songs", color="stage", color_discrete_map=STAGE_COLORS,
                title="Songs by their dominant stage (most song-days)")
    fd.update_layout(showlegend=False)
    st.plotly_chart(fd)
    fr = freshness_mix(rows_nostage) if rows_nostage["date"].nunique() > 120 else pd.DataFrame()
    if len(fr):
        ff = px.bar(fr, x="month", y="share", color="age_band", title="Who holds the 50 slots? (time since debut)",
                    color_discrete_sequence=px.colors.sequential.Viridis)
        ff.update_layout(yaxis_tickformat=".0%", legend_title="")
        st.plotly_chart(ff)
    else:
        st.info("Select a date range of 120+ days to see the fresh-vs-long-runner slot mix (first 90 days are a burn-in).")

# ----------------------------------------------------------------------------- 4 content maturity
with tabs[3]:
    st.subheader("Content maturity comparisons")
    st.caption("Songs whose debut is inside the data window; songs still charting at the end are handled as right-censored in the survival curves.")
    dim_name = st.selectbox("Compare by", ["Explicit vs clean", "Single vs album", "Track duration", "Album size (tracks)"])
    col = {"Explicit vs clean": "explicit_label", "Single vs album": "album_type_label",
           "Track duration": "duration_band", "Album size (tracks)": "album_size_band"}[dim_name]
    tbl = compare_groups(songs_f, col)
    if tbl.empty:
        st.info("No songs with an observed debut in the current filter.")
    else:
        a, b = st.columns(2)
        fk = go.Figure()
        for k, cv in survival_by(songs_f, col).items():
            fk.add_scatter(x=cv["day"], y=cv["survival"], mode="lines", line_shape="hv",
                           name=f"{k} (median {num(km_median(cv), 0)}d)")
        fk.update_layout(title="Survival curve (share still on Top 50)", xaxis_title="Days since debut",
                         yaxis_title="Survival", xaxis_range=[0, 200], height=380)
        a.plotly_chart(fk)
        fb = go.Figure()
        fb.add_bar(x=tbl[col], y=tbl["median_days"], name="Median days")
        fb.add_scatter(x=tbl[col], y=tbl["mean_days"], mode="markers", name="Mean days", marker=dict(size=11, color="#d62728"))
        fb.update_layout(title="Days on playlist", height=380)
        b.plotly_chart(fb)
        show = tbl.rename(columns={col: dim_name}).round(2)
        st.dataframe(show)
    rho, p = spearman(songs_f, "duration_min", "days_on_playlist")
    rho2, p2 = spearman(songs_f, "total_tracks", "rsi")
    st.markdown(f"Spearman ρ, track duration vs days on playlist: **{num(rho, 2)}** (p = {num(p, 3)}) · "
                f"album size vs Retention Stability Index: **{num(rho2, 2)}** (p = {num(p2, 3)})")

# ----------------------------------------------------------------------------- 5 churn
with tabs[4]:
    st.subheader("Playlist churn analytics")
    f = flows_f.dropna(subset=["churn_rate"])
    mon = monthly_rotation(flows_f)
    a, b, c = st.columns(3)
    a.metric("Avg daily churn", pct(f["churn_rate"].mean(), 2))
    b.metric("Avg rank shuffle (places/song)", num(f["rank_volatility"].mean(), 2))
    c.metric("Day-to-day overlap (Jaccard)", pct(f["jaccard"].mean(), 1))
    fl = go.Figure()
    fl.add_scatter(x=f["date"], y=f["churn_rate"], mode="lines", name="Daily churn", line=dict(color="lightgrey"))
    fl.add_scatter(x=f["date"], y=f["churn_rate"].rolling(14, min_periods=5).mean(), name="14-day avg", line=dict(color="#1f77b4"))
    fl.update_layout(yaxis_tickformat=".0%", title="Daily churn rate", height=330, margin=dict(t=40, b=10))
    st.plotly_chart(fl)
    a, b = st.columns(2)
    fm = px.bar(mon, x="month", y="avg_churn_rate", title="Rotation by month (avg daily churn)",
                color="avg_rank_volatility", color_continuous_scale="Blues", labels={"avg_rank_volatility": "Rank shuffle"})
    fm.update_layout(yaxis_tickformat=".1%")
    a.plotly_chart(fm)
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wd = f.groupby("weekday")["entries"].mean().reindex(order).reset_index()
    fw = px.bar(wd, x="weekday", y="entries", title="Average new entries by weekday")
    b.plotly_chart(fw)
    st.markdown("**Stability vs volatility by month** – `stability_cv` = std ÷ mean of daily churn (higher = lumpier rotation, driven by a few big-reshuffle days).")
    st.dataframe(mon.round(3))

# ----------------------------------------------------------------------------- 6 popularity
with tabs[5]:
    st.subheader("Popularity vs lifecycle maturity")
    a, b = st.columns(2)
    grp = a.radio("Split by", ["None", "Explicit", "Album type"], horizontal=True)
    by = {"None": None, "Explicit": "explicit_label", "Album type": "album_type_label"}[grp]
    pa = popularity_by_age(rows_f, by)
    if len(pa):
        fp = px.line(pa, x="age_band", y="avg_popularity", color=by, markers=True, title="Average popularity by days since debut")
        a.plotly_chart(fp)
    ps = rows_f.groupby("stage", observed=True)["popularity"].mean().reindex(STAGES).reset_index()
    fs = px.bar(ps, x="stage", y="popularity", color="stage", color_discrete_map=STAGE_COLORS, title="Average popularity by stage")
    fs.update_layout(showlegend=False, yaxis_range=[60, 95])
    b.plotly_chart(fs)
    sf = songs_f[songs_f["entered_in_window"]]
    a, b = st.columns(2)
    fsc = px.scatter(sf, x="peak_popularity", y="days_on_playlist", color="explicit_label", hover_name="label",
                     title="Peak popularity vs days on playlist", log_y=True)
    a.plotly_chart(fsc)
    fh = px.histogram(sf, x="peak_pop_timing_pct", nbins=20, title="When popularity peaks (0 = debut, 1 = last day)")
    b.plotly_chart(fh)
    st.caption("Peak popularity and tenure are partly mechanical (longer stays give more chances to hit a high max) – read the correlation as association, not cause.")
    st.dataframe(sf[["label", "entry_date", "exit_date", "days_on_playlist", "peak_position", "time_to_peak_days",
                     "entry_popularity", "peak_popularity", "pop_growth_to_peak", "pop_decay_from_peak", "final_stage"]]
                 .sort_values("days_on_playlist", ascending=False))

# ----------------------------------------------------------------------------- 7 data quality
with tabs[6]:
    st.subheader("Data validation & normalisation")
    r = rep.as_dict()
    st.markdown(f"""
- Raw rows **{r['raw_rows']:,}** → clean rows **{r['clean_rows']:,}** ({r['rows_dropped_duplicates']} duplicate rank rows removed).
- Snapshot days **{r['snapshot_days']}** of {r['calendar_days']} calendar days; every clean day has exactly **{PLAYLIST_SIZE}** entries (days ≠ 50 after cleaning: {r['days_not_50_after_clean']}).
- Days captured twice (kept last snapshot): `{r['over_full_dates']}`
- Missing snapshot days: `{r['missing_dates']}` – churn is not computed across these gaps.
- Song/artist strings normalised (case, whitespace, ' & ' spacing): {r['raw_unique_song_strings']} raw song titles → **{r['unique_songs_after_normalisation']}** unique song+artist identities.
- Songs with inconsistent explicit/album-type flags across days: {r['inconsistent_attribute_songs']} (modal value used).
- Left-censored songs (already charting on day 1): {int(songs['left_censored'].sum())}; right-censored (still charting on last day): {int(songs['right_censored'].sum())}.
""")
    st.download_button("Download song lifecycle table (CSV)", songs.drop(columns=["duration_band", "album_size_band"]).to_csv(index=False),
                       "song_lifecycle.csv", "text/csv")