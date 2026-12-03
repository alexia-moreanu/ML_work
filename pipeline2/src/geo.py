"""Turn coordinates into a city label, offline.

A web geocoder would be a rate-limited dependency that nobody cloning this repo
could reproduce, and the assignment specifically discourages leaning on an API.
We only care about eight known cities, so nearest-city-within-a-radius is both
enough and fully transparent: every label can be traced to one distance in km.
"""

import numpy as np
import pandas as pd

# (label, latitude, longitude)
CITIES = {
    "berlin":        (52.5200, 13.4050),
    "bucharest":     (44.4268, 26.1025),
    "buenosaires":   (-34.6037, -58.3816),
    "newyork":       (40.7128, -74.0060),
    "sanfrancisco":  (37.7749, -122.4194),
    "seoul":         (37.5665, 126.9780),
    "taipei":        (25.0330, 121.5654),
    "vancouver":     (49.2827, -123.1207),
}

# Generous enough to cover a metro area and day trips, tight enough that a photo
# from another country never silently inherits a city label.
RADIUS_KM = 100.0
EARTH_R_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance. Vectorised over the first pair."""
    lat1, lon1 = np.radians(lat1), np.radians(lon1)
    lat2, lon2 = np.radians(lat2), np.radians(lon2)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))


def label_by_gps(df: pd.DataFrame) -> pd.DataFrame:
    """Add gps_city (nearest city within RADIUS_KM, else None) and its distance."""
    dists = pd.DataFrame(
        {name: haversine_km(df.lat.values, df.lon.values, clat, clon)
         for name, (clat, clon) in CITIES.items()},
        index=df.index,
    )
    # Rows with no coordinates are all-NA; idxmin on those is deprecated and
    # will raise in a future pandas, so resolve them separately.
    valid = dists.notna().any(axis=1)
    nearest_km = dists.min(axis=1)
    nearest = pd.Series(index=dists.index, dtype=object)
    if valid.any():
        nearest.loc[valid] = dists.loc[valid].idxmin(axis=1)

    out = df.copy()
    out["gps_city"] = nearest.where(nearest_km <= RADIUS_KM)
    out["gps_km"] = nearest_km
    out.loc[~out.has_gps, ["gps_city", "gps_km"]] = [None, np.nan]
    out["album_city"] = out.album.str.replace("ML_", "", regex=False)
    out["agrees"] = out.gps_city == out.album_city
    return out
