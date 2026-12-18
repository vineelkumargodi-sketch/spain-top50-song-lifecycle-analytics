import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.lifecycle import PLAYLIST_SIZE, km_curve, km_median, load_all, normalize_text  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "Atlantic_Spain.csv"


@pytest.fixture(scope="module")
def built():
    return load_all(str(DATA))


def test_normalisation_merges_case_variants():
    assert normalize_text("SAIKO & Feid") == normalize_text(" Saiko  &Feid ")


def test_exactly_50_per_day(built):
    df, rep, *_ = built
    assert (df.groupby("date").size() == PLAYLIST_SIZE).all()
    assert rep.days_not_50_after_clean == 0


def test_no_song_twice_on_a_day(built):
    df = built[0]
    assert not df.duplicated(["date", "song_key"]).any()


def test_song_table_consistency(built):
    songs = built[3]
    assert (songs["exit_date"] >= songs["entry_date"]).all()
    assert (songs["days_on_playlist"] <= songs["span_days"]).all()
    assert songs["peak_position"].between(1, 50).all()
    assert (songs["time_to_peak_days"] >= 0).all()
    assert songs["rsi"].between(0, 1).all()


def test_slot_days_add_up(built):
    df, _, rows, songs, *_ = built
    assert songs["days_on_playlist"].sum() == len(df)


def test_flows_entries_equal_exits(built):
    flows = built[5].dropna(subset=["entries"])
    assert (flows["entries"] == flows["exits"]).all()


def test_no_churn_across_missing_days(built):
    rep, flows = built[1], built[5]
    for d in rep.missing_dates:
        nxt = flows[flows["date"] == d + pd.Timedelta(days=1)]
        assert nxt["entries"].isna().all()


def test_km_simple_case():
    cv = km_curve([1, 2, 3, 4], [1, 1, 1, 1])
    assert km_median(cv) == 2
    cv2 = km_curve([5, 5], [0, 0])   # all censored -> never drops
    assert np.isnan(km_median(cv2))
