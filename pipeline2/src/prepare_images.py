"""Pull the chosen photos out of the zips and write small JPEGs.

Nothing is unpacked to disk first: each image is read as bytes from inside its
zip, decoded in memory, downscaled, and written out at 256px. 10k HEICs at full
size would be ~30GB; the processed set is a few hundred MB and is what every
later stage reads.

Classes are balanced by sampling whole BURSTS rather than individual photos, so
a burst is never cut in half -- if it were, the same moment could land on both
sides of a split and quietly undo the grouping work.

Known bias: the fill is greedy, so a burst that would overshoot the per-city cap
is skipped and a smaller one takes its place. That mildly over-represents small
bursts -- bursts of more than ten photos are 2.3% of those eligible and 1.8% of
those selected. Small enough to leave, large enough to state.

HEIC decoding is the slow part, so parts are decoded in parallel and the whole
run is resumable: a photo already on disk is skipped, so interrupting and
rerunning costs nothing.
"""

import io
import os
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from takeout_index import build          # noqa: E402
from geo import label_by_gps             # noqa: E402
from grouping import add_groups          # noqa: E402

OUT_PX = 256
JPEG_QUALITY = 90
SEED = 156


def balanced_by_burst(df: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Take whole bursts per city, in random order, until the cap is reached."""
    keep = []
    for city, grp in df.groupby("gps_city"):
        bursts = grp.burst_id.drop_duplicates().sample(frac=1, random_state=SEED)
        taken, total = [], 0
        for b in bursts:
            size = int((grp.burst_id == b).sum())
            if total + size > cap:
                continue
            taken.append(b)
            total += size
        keep.append(grp[grp.burst_id.isin(taken)])
    return pd.concat(keep)


def dest_for(row: dict, out_dir: Path) -> Path:
    return out_dir / row["gps_city"] / f"{row['burst_id']}__{Path(row['member']).stem}.jpg"


def _decode_part(task):
    """Decode every selected member of one zip part. Runs in its own process."""
    part_path, rows, out_dir = task
    out_dir = Path(out_dir)
    done, failed = [], 0
    with zipfile.ZipFile(part_path) as z:
        for row in rows:
            dest = dest_for(row, out_dir)
            if dest.exists():
                done.append(row)
                continue
            try:
                img = Image.open(io.BytesIO(z.read(row["member"])))
                img = ImageOps.exif_transpose(img).convert("RGB")
                img = ImageOps.fit(img, (OUT_PX, OUT_PX), Image.LANCZOS)
                dest.parent.mkdir(parents=True, exist_ok=True)
                img.save(dest, "JPEG", quality=JPEG_QUALITY)
                done.append(row)
            except Exception:
                failed += 1
    return done, failed


def process(df: pd.DataFrame, photos_dir: Path, out_dir: Path, deadline_s=None):
    """Decode in parallel, one worker per zip part. Returns (manifest, finished)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (str(photos_dir / part), group.to_dict("records"), str(out_dir))
        for part, group in df.groupby("part")
    ]
    started = time.time()
    rows, failed, finished = [], 0, True

    with Pool(min(os.cpu_count() or 2, len(tasks))) as pool:
        for done, n_failed in pool.imap_unordered(_decode_part, tasks):
            rows.extend(done)
            failed += n_failed
            print(f"  {len(rows)}/{len(df)} decoded", flush=True)
            if deadline_s and time.time() - started > deadline_s:
                print("  deadline reached, stopping early (rerun to resume)", flush=True)
                pool.terminate()
                finished = False
                break

    manifest = pd.DataFrame(
        [{"path": str(dest_for(r, out_dir)), "city": r["gps_city"], "trip_id": r["trip_id"],
          "burst_id": r["burst_id"], "taken": r["taken"], "lat": r["lat"], "lon": r["lon"],
          "member": r["member"]} for r in rows]
    )
    print(f"decoded {len(manifest)}, failed {failed}", flush=True)
    return manifest, finished


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    cache = here / "data_private" / "cache"
    deadline = float(sys.argv[1]) if len(sys.argv) > 1 else None

    df = label_by_gps(build(here / "data_private" / "photos", cache))
    df = df[df.gps_city.notna() & df.taken.notna()]
    df = add_groups(df)

    cap = int(df.groupby("gps_city").size().min())
    chosen = balanced_by_burst(df, cap)
    print(f"target: {len(chosen)} photos, {cap} per city, "
          f"{chosen.burst_id.nunique()} bursts", flush=True)

    manifest, finished = process(chosen, here / "data_private" / "photos",
                                 here / "data_private" / "images", deadline)
    if finished:
        manifest.to_csv(cache / "manifest.csv", index=False)
        print("\n" + manifest.groupby("city").size().to_string(), flush=True)
        print(f"\nmanifest written: {cache / 'manifest.csv'}", flush=True)
