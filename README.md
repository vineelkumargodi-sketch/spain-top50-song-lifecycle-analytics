# Spain Top 50 – Song Lifecycle Intelligence (Atlantic Recording Corporation)

Lifecycle analytics for Spain's daily Top 50: how long songs survive, how fast the list rotates, and how song
attributes (explicit, single/album, duration, album size) relate to entry, peak and exit.

## Contents
| Path | What it is |
|---|---|
| `app.py` | Streamlit dashboard (timeline, entry/exit flows, stages, content maturity, churn, popularity, data quality) |
| `src/lifecycle.py` | All analytics (validation, lifecycle table, stage rules, churn, Kaplan-Meier, KPIs) |
| `run_analysis.py` | Writes tables (`outputs/tables`) and figures (`outputs/figures`), plus `outputs/summary.json` |
| `build_reports.py` | Builds the Word reports from the outputs |
| `reports/Research_Paper.docx` | Research paper: EDA, insights, recommendations |
| `reports/Executive_Summary.docx` | 2-page executive summary |
| `tests/` | Data-integrity and logic tests (`pytest`) |
| `data/Atlantic_Spain.csv` | Source data |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                          # optional sanity tests
python run_analysis.py             # regenerate tables + figures
python build_reports.py            # regenerate the two .docx reports
streamlit run app.py               # launch the dashboard
```
Python 3.10+ recommended.

## Dashboard filters
Date range · lifecycle stage · explicit content (All / Explicit only / Clean only) · album type (Single / Album).
Date, explicit and album-type filters apply to every chart. The stage filter applies to stage/timeline/popularity views;
entry-exit and churn charts ignore it on purpose (a stage change is not a song entering or leaving the playlist).
Lifecycle metrics (entry, exit, peak) always describe the song's full history; filters decide which songs/days are shown.

## Key method decisions
- **Cleaning:** 2025-03-01 appears twice (100 rows) → last snapshot kept. 4 calendar days have no snapshot → treated as gaps, no churn computed across them.
- **Identity:** song + artist normalised (case, whitespace, `&` spacing) → 575 song identities.
- **Censoring:** songs on the chart on day 1 / last day are flagged; headline stats use songs with an observed debut; survival uses Kaplan-Meier.
- **Stages:** New Entry ≤7 days · Peak = 7-day smoothed rank ≤10 · Growth/Decline = smoothed rank moves ≥3 places over 7 observations · Mature otherwise. Constants at the top of `src/lifecycle.py`.
- **KPIs:** see research paper section 4 for exact definitions (RSI, Explicit Content Lifecycle Score, Single vs Album Longevity Ratio).

## Limitations
One market, 18 months, no release dates, no UK/US data (the brief's cross-market claims are not tested). Findings are associations, not causal effects.
