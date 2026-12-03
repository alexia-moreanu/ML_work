"""Checks that the splits actually do what their docstrings claim."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from splits import folds, leakage_gap, split_diagnostics  # noqa: E402


@pytest.fixture
def toy():
    """120 photos, 8 cities, 3 trips each, 2 photos per burst."""
    rows = []
    for c in range(8):
        for t in range(3):
            for b in range(5):
                for _ in range(2):
                    rows.append({
                        "city": f"c{c}",
                        "trip_id": f"c{c}_t{t}",
                        "burst_id": f"c{c}_t{t}_b{b}",
                        "taken": pd.Timestamp("2025-01-01") + pd.Timedelta(days=t * 30 + b),
                    })
    return pd.DataFrame(rows)


def test_random_split_leaks_bursts(toy):
    """The leaky baseline must actually leak, or the comparison is meaningless."""
    split_bursts = sum(
        len(set(toy.burst_id.iloc[tr]) & set(toy.burst_id.iloc[te])) > 0
        for tr, te in folds(toy, "random")
    )
    assert split_bursts > 0


def test_burst_split_keeps_bursts_whole(toy):
    for tr, te in folds(toy, "burst"):
        assert not (set(toy.burst_id.iloc[tr]) & set(toy.burst_id.iloc[te]))


def test_trip_split_keeps_trips_whole(toy):
    for tr, te in folds(toy, "trip"):
        assert not (set(toy.trip_id.iloc[tr]) & set(toy.trip_id.iloc[te]))


def test_time_split_never_trains_on_the_future(toy):
    for tr, te in folds(toy, "time"):
        assert toy.taken.iloc[tr].max() <= toy.taken.iloc[te].min()


def test_every_row_is_tested_once_in_grouped_schemes(toy):
    for scheme in ("random", "burst", "trip"):
        tested = np.concatenate([te for _, te in folds(toy, scheme)])
        assert sorted(tested) == list(range(len(toy)))


def test_leakage_gap_endpoints():
    assert leakage_gap(0.90, 0.90, 8) == 0.0           # honest split costs nothing
    assert leakage_gap(0.90, 0.125, 8) == pytest.approx(1.0)  # all of it was shortcut
    assert np.isnan(leakage_gap(0.10, 0.10, 8))        # below chance: undefined


def test_split_diagnostics_detects_leakage_and_honesty(toy):
    d_rand = split_diagnostics(toy, "random")
    d_burst = split_diagnostics(toy, "burst")
    d_trip = split_diagnostics(toy, "trip")
    assert d_rand["pct_burst_overlap"] > 0
    assert d_burst["pct_burst_overlap"] == 0.0
    assert d_burst["pct_trip_overlap"] > 0
    assert d_trip["pct_burst_overlap"] == 0.0
    assert d_trip["pct_trip_overlap"] == 0.0
