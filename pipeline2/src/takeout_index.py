"""Read a Google Takeout photo export without unpacking it.

The export is 61GB of zips and the laptop has less free space than that, so
nothing is ever extracted wholesale. Python's zipfile can read one member at a
time straight out of the archive, so we walk the 31 parts, pull only the small
JSON sidecars, and build one table describing every photo. Pixels are only
touched later, for the few thousand photos we actually select.

Same move as pipeline1's stream-parse of the 270MB Apple Health export.xml:
read what you need, never materialise the whole thing.
"""

import json
import os
import zipfile
from pathlib import Path

import pandas as pd

IMAGE_EXT = {".heic", ".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".avi", ".3gp"}
SIDECAR_SUFFIX = ".supplemental-metadata.json"


def album_of(member: str) -> str:
    """'Takeout/Google Photos/ML_seoul/IMG_1.HEIC' -> 'ML_seoul'."""
    bits = member.split("/")
    return bits[2] if len(bits) > 3 else "(root)"


def scan_parts(photos_dir: Path) -> pd.DataFrame:
    """One row per member across every zip part, tagged by kind."""
    rows = []
    for part in sorted(photos_dir.glob("takeout-*.zip")):
        with zipfile.ZipFile(part) as z:
            for member in z.namelist():
                if member.endswith("/"):
                    continue
                ext = os.path.splitext(member)[1].lower()
                if member.endswith(SIDECAR_SUFFIX):
                    kind = "sidecar"
                elif ext in IMAGE_EXT:
                    kind = "image"
                elif ext in VIDEO_EXT:
                    kind = "video"
                else:
                    kind = "other"
                rows.append(
                    {"part": part.name, "member": member,
                     "album": album_of(member), "kind": kind, "ext": ext}
                )
    return pd.DataFrame(rows)


def read_sidecars(photos_dir: Path, members: pd.DataFrame) -> pd.DataFrame:
    """Decode every sidecar JSON. Grouped by part so each zip opens once."""
    out = []
    for part, group in members.groupby("part"):
        with zipfile.ZipFile(photos_dir / part) as z:
            for member in group["member"]:
                try:
                    meta = json.loads(z.read(member))
                except Exception:
                    continue
                geo = meta.get("geoData") or {}
                exif_geo = meta.get("geoDataExif") or {}
                # Google zeroes geoData when it has no location; fall back to EXIF.
                lat = geo.get("latitude") or exif_geo.get("latitude") or 0.0
                lon = geo.get("longitude") or exif_geo.get("longitude") or 0.0
                taken = (meta.get("photoTakenTime") or {}).get("timestamp")
                out.append(
                    {"member": member,
                     "describes": member[: -len(SIDECAR_SUFFIX)],
                     "title": meta.get("title", ""),
                     "taken_ts": int(taken) if taken else None,
                     "lat": float(lat), "lon": float(lon)}
                )
    return pd.DataFrame(out)


def build(photos_dir: Path, cache_dir: Path) -> pd.DataFrame:
    """Join media members to their sidecar metadata. Cached on disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / "photo_index.csv"
    if cached.exists():
        return pd.read_csv(cached, parse_dates=["taken"])

    members = scan_parts(photos_dir)
    sidecars = read_sidecars(photos_dir, members[members.kind == "sidecar"])

    photos = members[members.kind == "image"].copy()
    photos = photos.merge(
        sidecars.drop(columns=["member"]),
        left_on="member", right_on="describes", how="left",
    )
    photos["taken"] = pd.to_datetime(photos["taken_ts"], unit="s", utc=True)
    photos["has_gps"] = (photos.lat != 0.0) | (photos.lon != 0.0)
    photos.to_csv(cached, index=False)
    return photos


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    df = build(here / "data_private" / "photos", here / "data_private" / "cache")

    print(f"photos indexed: {len(df)}")
    print(f"with a timestamp: {df.taken.notna().sum()}")
    print(f"with GPS:         {df.has_gps.sum()}\n")
    summary = df.groupby("album").agg(
        photos=("member", "size"),
        with_gps=("has_gps", "sum"),
        first=("taken", "min"),
        last=("taken", "max"),
    )
    print(summary.to_string())
