"""Group photos into trips and bursts.

Two different leakage hazards, two different groupings.

A *burst* is a handful of near-identical frames taken seconds apart. Split them
across train and test and the model scores well by recognising a neighbour, not
a city. Pipeline 1 hit exactly this with overlapping 5-minute heart-rate windows.

A *trip* is a contiguous stay in one city, cut wherever the gap exceeds a few
days. Trips are the honest unit to hold out: predicting a city you have visited
before, from a visit the model has never seen.
"""

import pandas as pd

BURST_SECONDS = 20
TRIP_GAP_DAYS = 7


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add trip_id and burst_id. Both are per-city and time-ordered."""
    df = df.sort_values(["gps_city", "taken"]).copy()

    gap = df.groupby("gps_city")["taken"].diff()
    new_trip = (gap > pd.Timedelta(days=TRIP_GAP_DAYS)) | gap.isna()
    new_burst = (gap > pd.Timedelta(seconds=BURST_SECONDS)) | gap.isna()

    df["trip_id"] = df.gps_city + "_" + new_trip.groupby(df.gps_city).cumsum().astype(str)
    df["burst_id"] = df.gps_city + "_b" + new_burst.groupby(df.gps_city).cumsum().astype(str)
    return df
