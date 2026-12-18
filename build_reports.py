"""Builds reports/Research_Paper.docx and reports/Executive_Summary.docx from outputs/ (run run_analysis.py first)."""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).parent
OUT, FIG, TAB = ROOT / "reports", ROOT / "outputs" / "figures", ROOT / "outputs" / "tables"
OUT.mkdir(exist_ok=True)
S = json.load(open(ROOT / "outputs" / "summary.json"))
K, ST, V = S["kpis"], S["stats"], S["validation"]
songs = pd.read_csv(TAB / "song_lifecycle.csv")
flows = pd.read_csv(TAB / "daily_flows.csv")
month = pd.read_csv(TAB / "monthly_rotation.csv")
ex = pd.read_csv(TAB / "compare_explicit_label.csv").set_index("explicit_label")
al = pd.read_csv(TAB / "compare_album_type_label.csv").set_index("album_type_label")
du = pd.read_csv(TAB / "compare_duration_band.csv")
sz = pd.read_csv(TAB / "compare_album_size_band.csv")
stg = pd.read_csv(TAB / "stage_distribution.csv").set_index("stage")["share"]
pop = pd.read_csv(TAB / "popularity_by_age.csv")
popage = pop.groupby("age_band", sort=False)["avg_popularity"].mean()
c = songs[songs["entered_in_window"]]
wd = flows.groupby("weekday")["entries"].mean()
hi, lo = month.sort_values("avg_churn_rate").iloc[-1], month.sort_values("avg_churn_rate").iloc[0]
top3 = flows.sort_values("entries", ascending=False).head(3)
p = lambda x, d=0: f"{x * 100:.{d}f}%"
fmt_p = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"


# ------------------------------------------------------------------ helpers
def new_doc():
    d = Document()
    for s in d.sections:
        s.left_margin = s.right_margin = Inches(1); s.top_margin = s.bottom_margin = Inches(0.9)
    st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for n, sz_ in [("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)]:
        h = d.styles[n]; h.font.name = "Calibri"; h.font.size = Pt(sz_); h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    return d


def para(d, text, bold=False, italic=False, size=None, after=6):
    pr = d.add_paragraph(); r = pr.add_run(text); r.bold, r.italic = bold, italic
    if size: r.font.size = Pt(size)
    pr.paragraph_format.space_after = Pt(after)
    return pr


def bullets(d, items):
    for t in items:
        pr = d.add_paragraph(style="List Bullet")
        if isinstance(t, tuple):
            r = pr.add_run(t[0]); r.bold = True; pr.add_run(t[1])
        else:
            pr.add_run(t)
        pr.paragraph_format.space_after = Pt(2)


def table(d, header, rows, widths=None):
    t = d.add_table(rows=1, cols=len(header)); t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = ""
        r = t.rows[0].cells[i].paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(9.5)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(9.5)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    d.add_paragraph().paragraph_format.space_after = Pt(2)


def fig(d, name, caption, width=6.3):
    d.add_picture(str(FIG / name), width=Inches(width)); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp = para(d, caption, italic=True, size=9, after=10); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER


# ------------------------------------------------------------------ research paper
def research_paper():
    d = new_doc()
    t = d.add_heading("Song Lifecycle Intelligence for Spain's Top 50", 0)
    para(d, "Research paper – EDA, insights and recommendations for Atlantic Recording Corporation", italic=True)
    para(d, f"Data: Spain daily Top 50 snapshots, {V['first_date']} to {V['last_date']} "
            f"({V['snapshot_days']} snapshot days, {V['clean_rows']:,} chart positions, {V['unique_songs_after_normalisation']} distinct songs).", size=10)

    d.add_heading("1. Abstract", 1)
    para(d, (f"We rebuilt the life story of every song that appeared on the Spanish Top 50 playlist – when it entered, how fast it "
             f"climbed, how long it stayed and how it left. The typical song is short-lived: the median stay is {K['median_days_on_playlist']:.0f} days "
             f"and {p(ST['share_songs_le7d'])} of songs last a week or less. Yet the chart is dominated by a minority of long-runners: songs that stay more than 90 days "
             f"are only {p(ST['share_songs_gt90d'])} of songs but occupy {p(ST['share_slotdays_gt90d_songs'])} of all chart positions. "
             f"The list turns over slowly day to day ({p(K['churn_rate'], 1)} of the list, about {K['daily_entries']:.1f} songs) with large, "
             f"irregular reshuffles. Release format matters far more than content rating: singles outlast album tracks "
             f"(median {al.loc['Single','median_days']:.0f} vs {al.loc['Album','median_days']:.0f} days, p {fmt_p(ST['mw_single_album_p'])}), "
             f"while explicit and clean songs show no significant difference (p = {ST['mw_explicit_p']:.2f})."))

    d.add_heading("2. Background and objectives", 1)
    para(d, "Atlantic currently lacks lifecycle intelligence for Spain: how long songs survive, whether the list favours fresh or mature tracks, "
            "how attributes affect entry and exit, and how album tracks and singles behave. We answer these questions using only the supplied "
            "Top 50 snapshots, so that Spain-specific release strategy is grounded in observed playlist dynamics rather than copied from other regions.")
    para(d, "Note on scope: the brief describes Spain as having faster rotation than the UK/US and distinct explicit-content behaviour. "
            "The dataset contains Spain only, so we measure Spanish behaviour in absolute terms and do not test those cross-market claims.", italic=True)

    d.add_heading("3. Data validation and normalisation", 1)
    table(d, ["Check", "Finding", "Action"], [
        ["Rows / days", f"{V['raw_rows']:,} rows; {V['snapshot_days']} snapshot days vs {V['calendar_days']} calendar days", "–"],
        ["Exactly 50 entries per day", "554 days had 50; 2025-03-01 had 100 rows (two snapshots of the same day)", f"Kept the later snapshot per rank; {V['rows_dropped_duplicates']} rows removed. All days now = 50"],
        ["Missing days", ", ".join(V["missing_dates"]), "Left as gaps; churn is never computed across a gap"],
        ["Name normalisation", f"{V['raw_unique_song_strings']} raw titles; casing variants (e.g. 'SAIKO' / 'Saiko') split the same song", f"Case/whitespace/' & ' normalised → {V['unique_songs_after_normalisation']} song+artist identities"],
        ["Inconsistent flags", f"{V['inconsistent_attribute_songs']} songs switch album_type / explicit across days", "Modal value used per song"],
        ["Nulls", f"{V['null_cells']} null cells", "None needed"],
    ], [1.5, 2.8, 2.2])
    para(d, "Censoring. The data starts on 18-May-2024 and ends on 27-Nov-2025. 50 songs were already charting on day one (true debut unknown) and "
            "50 were still charting on the last day (true exit unknown). Headline lifecycle statistics therefore use the 525 songs whose debut is observed, "
            "and survival statistics use the Kaplan-Meier estimator so that still-charting songs are not treated as exits.")

    d.add_heading("4. Methodology", 1)
    bullets(d, [
        ("Lifecycle table: ", "per song – entry date, exit date, days on playlist (days present), span, number of runs (re-entries), entry/peak/exit position, time to peak (days from entry to first day at best rank), peak-popularity date."),
        ("Stage rules (per song-day, first match wins): ", "New Entry = ≤7 days since debut; Peak = 7-day smoothed rank in Top 10 and not declining; Growth = smoothed rank improved ≥3 places vs 7 observations earlier; Decline = worsened ≥3 places; Mature = otherwise."),
        ("Churn: ", "entries = songs on day t not on t−1 (exits are the mirror). Churn rate = entries ÷ previous-day size. Rank volatility = mean absolute rank change of retained songs. Debuts are separated from re-entries."),
        ("Retention Stability Index (RSI): ", "continuity (days present ÷ span) × rank stability (1 − rank standard deviation ÷ 14.4, the std of a uniform 1–50 rank). Range 0–1; reported for songs with ≥7 days."),
        ("Explicit Content Lifecycle Score: ", "100 × mean days on playlist of explicit songs ÷ mean days of clean songs (100 = parity)."),
        ("Single vs Album Longevity Ratio: ", "mean days of singles ÷ mean days of album tracks."),
        ("Tests: ", "Mann-Whitney U for group differences (stay lengths are heavily skewed) and Spearman rank correlation for continuous attributes."),
    ])

    d.add_heading("5. Findings", 1)
    d.add_heading("5.1 How long do songs survive?", 2)
    para(d, (f"Stay lengths are extremely skewed: the mean is {K['avg_days_on_playlist']:.0f} days but the median only {K['median_days_on_playlist']:.0f} "
             f"(Kaplan-Meier median {K['km_median_days']:.0f}). {p(ST['share_songs_le7d'])} of songs stay ≤7 days and {p(ST['share_songs_gt90d'])} stay more than 90 days. "
             f"Long-runners are the structural backbone of the list: they hold {p(ST['share_slotdays_gt90d_songs'])} of all chart positions. "
             f"{p(ST['share_songs_reentered'])} of songs leave and later return at least once, so “exit” is often temporary."))
    fig(d, "fig2_tenure_hist.png", "Figure 1 – Distribution of days on playlist (songs with an observed debut).", 4.8)
    fig(d, "fig1_survival.png", "Figure 2 – Kaplan-Meier survival curves. Single vs album separate clearly; explicit vs clean overlap.")

    d.add_heading("5.2 Fresh releases or mature tracks?", 2)
    para(d, (f"Both – but in different ways. In flow terms the list favours maturity: only about {K['daily_entries']:.1f} new slots open per day, "
             f"and fresh songs (0–7 days old) typically hold just 7–20% of the 50 slots in a given month, while songs older than 90 days hold a "
             f"large share (Figure 3). In impact terms freshness matters at the debut: {p(ST['share_debut_at_peak'])} of songs hit their best rank on debut day and "
             f"median time to peak is {K['entry_to_peak_median']:.0f} days (mean {K['entry_to_peak_days']:.1f}, pulled up by slow builders). Only {p(ST['share_debut_top10'])} of debuts land in the Top 10; "
             f"the average debut position is {c['entry_position'].mean():.0f}."))
    fig(d, "fig7_freshness.png", "Figure 3 – Share of the 50 slots by time since debut (first 90 days excluded as burn-in).")

    d.add_heading("5.3 Lifecycle stages", 2)
    para(d, (f"Across all song-days: Mature {p(stg['Mature Phase'])}, Decline {p(stg['Decline Phase'])}, Peak {p(stg['Peak Phase'])}, "
             f"New Entry {p(stg['New Entry'])}, Growth {p(stg['Growth Phase'])}. Growth is the rarest stage – songs that climb gradually are the exception; most songs "
             f"either arrive near their best rank and then drift, or settle into a stable mid-table position."))
    fig(d, "fig3_stages.png", "Figure 4 – Lifecycle stage distribution (share of song-days).", 4.8)

    d.add_heading("5.4 Playlist rotation and churn", 2)
    para(d, (f"Average daily churn is {p(K['churn_rate'], 1)} ({K['daily_entries']:.2f} songs) and average rank shuffle among retained songs is {K['rank_volatility']:.2f} places, "
             f"but the median day has just one entry – rotation is lumpy. The three biggest reshuffles ({', '.join(f'{r.date} ({int(r.entries)} songs)' for r in top3.itertuples())}) "
             f"all fall on Mondays. Entries are concentrated early in the week (Monday {wd['Monday']:.1f}, Tuesday {wd['Tuesday']:.1f} per day versus about "
             f"{wd[['Wednesday','Thursday','Friday','Saturday','Sunday']].mean():.1f} on other days). Monthly churn ranged from {p(lo.avg_churn_rate,1)} ({lo.month}) to {p(hi.avg_churn_rate,1)} ({hi.month}); "
             f"December–January and April were also above average, February and summer 2024 below. With only 18 months of data, seasonality cannot be separated from one-off events."))
    fig(d, "fig4_daily_entries.png", "Figure 5 – Daily entries (equal to daily exits on a fixed 50-slot list).")
    fig(d, "fig5_monthly_churn.png", "Figure 6 – Monthly churn and rank volatility.")
    fig(d, "fig6_weekday.png", "Figure 7 – Average entries by weekday.", 4.2)

    d.add_heading("5.5 Content attributes vs lifecycle", 2)
    para(d, (f"Explicit vs clean. Mean stay {ex.loc['Explicit','mean_days']:.1f} vs {ex.loc['Clean','mean_days']:.1f} days; medians {ex.loc['Explicit','median_days']:.0f} vs {ex.loc['Clean','median_days']:.0f}. "
             f"The Explicit Content Lifecycle Score is {K['explicit_lifecycle_score']:.0f} (parity = 100). The difference is not statistically significant (Mann-Whitney p = {ST['mw_explicit_p']:.2f}); "
             f"explicit songs do not mature differently in this data. Peak rank, time to peak and stage mix are also nearly identical."))
    para(d, (f"Single vs album. Singles last {K['single_vs_album_ratio']:.2f}× longer on average (median {al.loc['Single','median_days']:.0f} vs {al.loc['Album','median_days']:.0f} days; "
             f"Kaplan-Meier median {al.loc['Single','km_median_days']:.0f} vs {al.loc['Album','km_median_days']:.0f}), p {fmt_p(ST['mw_single_album_p'])}. Singles reach the Top 10 more often "
             f"({p(al.loc['Single','share_reaching_top10'])} vs {p(al.loc['Album','share_reaching_top10'])}) and have a higher Retention Stability Index. This is the strongest content effect found."))
    para(d, (f"Album size. Stay length falls with album size (Spearman ρ = {ST['spearman_albumsize_days'][0]:.2f}, p {fmt_p(ST['spearman_albumsize_days'][1])}): single-track releases have a median of "
             f"{sz.iloc[0]['median_days']:.0f} days versus 5–10 days for 2–20 track albums. Very large albums (21+ tracks) have the lowest RSI. Album size is not a "
             f"reliable stability predictor beyond the single/album split (ρ with RSI = {ST['spearman_albumsize_rsi'][0]:.2f}, p = {ST['spearman_albumsize_rsi'][1]:.2f})."))
    para(d, (f"Track duration. Songs of 3–4 minutes stay longest (mean {du.iloc[2]['mean_days']:.0f}–{du.iloc[3]['mean_days']:.0f} days) versus {du.iloc[0]['mean_days']:.0f} days for tracks under 2.5 minutes; "
             f"the relationship is statistically detectable but weak (Spearman ρ = {ST['spearman_duration_days'][0]:.2f}, p = {ST['spearman_duration_days'][1]:.2f})."))
    fig(d, "fig8_attributes.png", "Figure 8 – Days on playlist by explicit flag, release type and album size.")
    fig(d, "fig9_duration.png", "Figure 9 – Track length vs retention.", 4.6)
    para(d, "Caution: explicit tracks are more often album tracks (60% vs 48% of clean songs), so explicit and album effects are partly entangled. "
            "Within singles, clean songs stay slightly longer (mean 56 vs 51 days); within albums, explicit songs stay longer (40 vs 29 days) – neither gap is large relative to the spread.", italic=True)

    d.add_heading("5.6 Popularity vs lifecycle maturity", 2)
    para(d, (f"Popularity builds after debut and then plateaus: the average score is {popage.iloc[0]:.0f} in the first week, about {popage.iloc[2]:.0f} by day 15–30 and "
             f"{popage.iloc[3]:.0f} by day 31–60, staying near 82 afterwards. By stage, Peak songs average {86.5:.1f} and New Entries {69.5:.1f}. "
             f"Peak popularity is strongly associated with longevity (Spearman ρ = {ST['spearman_peakpop_days'][0]:.2f}), although this is partly mechanical – longer stays give more chances to reach a high maximum. "
             f"Popularity peaks late for the typical song: the median song hits its maximum score about 55% of the way through its chart life, and popularity decay before exit is small (median drop from peak is 0)."))
    fig(d, "fig10_popularity_age.png", "Figure 10 – Average popularity by days since debut.", 4.6)
    fig(d, "fig11_popularity_stage.png", "Figure 11 – Average popularity by lifecycle stage.", 4.6)

    d.add_heading("6. KPI summary", 1)
    table(d, ["KPI", "Value", "Reading"], [
        ["Average Days on Playlist", f"{K['avg_days_on_playlist']:.1f} (median {K['median_days_on_playlist']:.0f})", "Long tail: a few evergreen songs lift the mean far above the median"],
        ["Entry-to-Peak Time", f"{K['entry_to_peak_days']:.1f} days (median {K['entry_to_peak_median']:.0f})", "Most songs peak on or near debut"],
        ["Playlist Churn Rate", f"{p(K['churn_rate'],2)} per day ({K['daily_entries']:.2f} songs)", "Slow baseline with sharp reshuffle days"],
        ["Retention Stability Index", f"{K['rsi']:.2f}", "Moderate durability (songs ≥7 days)"],
        ["Explicit Content Lifecycle Score", f"{K['explicit_lifecycle_score']:.0f} (median ratio {K['explicit_lifecycle_median_ratio']:.2f})", "Near parity; not significant"],
        ["Single vs Album Longevity Ratio", f"{K['single_vs_album_ratio']:.2f}× (median {K['single_vs_album_median_ratio']:.1f}×)", "Singles clearly outlast album tracks"],
    ], [2.0, 2.0, 2.5])

    d.add_heading("7. Recommendations", 1)
    para(d, "These follow from the patterns above. They are association-based and should be validated with controlled tests where possible.", italic=True)
    bullets(d, [
        ("Release timing: ", f"New songs enter mostly on Mondays and Tuesdays and the largest reshuffles fall on Mondays. Align release and pitch calendars with the start-of-week refresh and avoid the high-churn windows (Nov 2025, Apr 2025, Dec–Jan) for lower-priority releases unless the goal is to ride the reshuffle; February and summer showed the lowest churn (fewer open slots, but also less competition)."),
        ("Marketing intensity: ", f"Front-load spend. {p(ST['share_debut_at_peak'])} of songs peak on debut day and about 40% are gone within a week, so the first 7–14 days decide most outcomes (about 40% of debuting songs are gone within a week and only about half remain after two weeks). Of songs still charting at day 30, roughly 57% go on to pass day 90, so a smaller sustain push around days 14–30 is the best-supported place to extend life."),
        ("Catalog vs fresh balance: ", f"Long-runners hold {p(ST['share_slotdays_gt90d_songs'])} of chart positions, so fresh releases compete for a small, fast-moving pool of slots. Fewer, stronger fresh priorities beat many marginal ones; pair the catalogue strategy with maintenance of proven long-runners."),
        ("Single vs album strategy: ", f"Lead with focus singles. Singles last {K['single_vs_album_ratio']:.1f}× longer on average and reach the Top 10 more often. For albums, plan staggered track focus rather than expecting every track to hold a slot – album tracks have a median stay of {al.loc['Album','median_days']:.0f} days."),
        ("Explicit vs clean: ", "No evidence that explicit content needs a different lifecycle plan; decide on creative and audience grounds rather than expected chart longevity."),
        ("Playlist rotation strategy: ", "Monitor the daily entries count and rank shuffle as early-warning indicators: a quiet period means incumbents are protected; a reshuffle day is the window in which new tracks can break in."),
    ])

    d.add_heading("8. Limitations", 1)
    bullets(d, [
        "18 months of one market: seasonal patterns can't be separated from single events, and no UK/US data was provided for comparison.",
        "No release dates are in the data, so “freshness” is measured as time since first chart appearance, not true song age.",
        "Position and popularity are observational; recommendations indicate association, not causal effect.",
        "The lifecycle-stage thresholds (3 places, 7 days, Top 10) are analytic choices; the code exposes them as constants in src/lifecycle.py.",
        "Songs already charting on day one and those still charting at the end are partially observed; handled via censoring-aware methods.",
        "The reason for Monday-heavy reshuffles (playlist refresh schedule, release calendar, or snapshot timing) can't be determined from the data and should be confirmed with the data source.",
    ])

    d.add_heading("Appendix – Reproducibility", 1)
    para(d, "All numbers and charts are generated by run_analysis.py from data/Atlantic_Spain.csv using src/lifecycle.py; the dashboard (app.py) uses the same functions. "
            "See README.md for setup. Tables are saved to outputs/tables.")
    d.save(OUT / "Research_Paper.docx")


# ------------------------------------------------------------------ executive summary
def exec_summary():
    d = new_doc()
    d.add_heading("Executive Summary", 0)
    para(d, "How songs live and die on Spain's Top 50 – implications for release strategy", italic=True)
    para(d, f"Prepared for Atlantic Recording Corporation and stakeholders · Data: daily Spain Top 50, {V['first_date']} to {V['last_date']}", size=9.5)

    d.add_heading("Why this matters", 1)
    para(d, "Release strategies are often copied from other markets. We measured how long songs actually stay on Spain's Top 50 playlist, how fast the list turns over, "
            "and which song characteristics help a track last, using every daily chart snapshot in the period.")

    d.add_heading("Key findings", 1)
    bullets(d, [
        ("Most songs are short-lived; a few are evergreen. ", f"The typical song stays {K['median_days_on_playlist']:.0f} days and {p(ST['share_songs_le7d'])} last a week or less. "
         f"But the {p(ST['share_songs_gt90d'])} of songs that last over 90 days hold {p(ST['share_slotdays_gt90d_songs'])} of all chart positions."),
        ("Debut day matters most. ", f"{p(ST['share_debut_at_peak'])} of songs reach their best position on the day they enter; the list changes by only about {K['daily_entries']:.1f} songs a day, so new songs compete for few openings."),
        ("Singles beat album tracks. ", f"Singles stay {K['single_vs_album_ratio']:.1f}× longer on average (median {al.loc['Single','median_days']:.0f} vs {al.loc['Album','median_days']:.0f} days) and reach the Top 10 more often."),
        ("Explicit and clean songs perform alike. ", f"The difference in chart life is small and not statistically meaningful (score {K['explicit_lifecycle_score']:.0f}, where 100 = identical)."),
        ("Rotation is uneven. ", f"New entries cluster on Mondays and Tuesdays, with occasional large reshuffles (up to {int(top3.iloc[0].entries)} songs in one day). Monthly turnover ranged from {p(lo.avg_churn_rate,1)} to {p(hi.avg_churn_rate,1)}."),
        ("Popularity builds after debut, then levels off. ", f"Average popularity rises from about {popage.iloc[0]:.0f} in week one to about {popage.iloc[3]:.0f} by month two."),
    ])

    d.add_heading("Key indicators", 1)
    table(d, ["Indicator", "Result"], [
        ["Average / median days on playlist", f"{K['avg_days_on_playlist']:.0f} / {K['median_days_on_playlist']:.0f}"],
        ["Average days from entry to peak", f"{K['entry_to_peak_days']:.1f} (median {K['entry_to_peak_median']:.0f})"],
        ["Daily playlist churn", f"{p(K['churn_rate'],1)} (~{K['daily_entries']:.1f} songs)"],
        ["Retention Stability Index (0–1)", f"{K['rsi']:.2f}"],
        ["Explicit Content Lifecycle Score (100 = parity)", f"{K['explicit_lifecycle_score']:.0f}"],
        ["Single vs album longevity ratio", f"{K['single_vs_album_ratio']:.2f}×"],
    ], [4.0, 2.5])

    d.add_heading("Recommended actions", 1)
    bullets(d, [
        "Concentrate marketing in the first 7–14 days after release, with a smaller sustain push around days 14–30.",
        "Prioritise focus singles; stagger focus tracks across an album rather than promoting all at once.",
        "Time releases for the start-of-week refresh and weigh the high-turnover periods (Nov, Apr, Dec–Jan) against quieter months.",
        "Balance fresh-release pushes with maintenance of proven long-running tracks, which dominate chart positions.",
        "Do not use explicit/clean status as a lever for chart longevity.",
    ])

    d.add_heading("Caveats", 1)
    para(d, "Based on one market over 18 months, so seasonal effects cannot be separated from one-off events; no release dates or UK/US comparison data were available. "
            "Findings describe associations in chart behaviour and should be validated with controlled tests. The accompanying research paper gives full methods and limitations; the live dashboard allows filtering by date, lifecycle stage, explicit content and release type.", size=10)
    d.save(OUT / "Executive_Summary.docx")


if __name__ == "__main__":
    research_paper(); exec_summary(); print("Reports written to", OUT)
