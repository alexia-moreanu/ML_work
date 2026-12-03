"""Detect faces, as a confound probe rather than as a goal.

A large part of this archive is selfies, portraits and interiors, which carry no
information about which city they were taken in. That matters because each city
occupies one disjoint block of the archive, so the subject's own appearance --
hair, clothes, the phone in the mirror -- is effectively a timestamp, and a
timestamp is almost a city label.

So faces are not a feature to classify with. They split the test set in two:
photos that could depict a place, and photos that cannot. If a model beats
chance on the second group, it is not reading the place.

Detector is YuNet (OpenCV Zoo). It finds frontal and moderately angled faces and
misses faces that are very small, back-turned or heavily occluded, so treat the
counts as a lower bound on "has a person in it", not as ground truth.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

MODEL = Path(__file__).resolve().parent.parent / "data_private/cache/models/yunet.onnx"
CONFIDENCE = 0.6
NMS = 0.3
# A face covering this much of the frame means the photo is about the person.
PORTRAIT_AREA = 0.06

_detector = None


def _get_detector(size):
    global _detector
    if _detector is None:
        _detector = cv2.FaceDetectorYN.create(str(MODEL), "", size, CONFIDENCE, NMS, 5000)
    _detector.setInputSize(size)
    return _detector


def _scan(path: str) -> dict:
    img = cv2.imread(path)
    if img is None:
        return {"path": path, "n_faces": -1, "max_face_frac": np.nan}
    h, w = img.shape[:2]
    det = _get_detector((w, h))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return {"path": path, "n_faces": 0, "max_face_frac": 0.0}
    # Each row is x, y, w, h, then landmarks, then score.
    areas = (faces[:, 2] * faces[:, 3]) / float(w * h)
    return {"path": path, "n_faces": int(len(faces)),
            "max_face_frac": float(areas.max())}


def scan_all(paths, workers=4) -> pd.DataFrame:
    with Pool(workers) as pool:
        rows = pool.map(_scan, list(paths), chunksize=32)
    df = pd.DataFrame(rows)
    df["has_face"] = df.n_faces > 0
    df["is_portrait"] = df.max_face_frac >= PORTRAIT_AREA
    return df


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    cache = here / "data_private" / "cache"
    manifest = pd.read_csv(cache / "manifest.csv").drop_duplicates("path")

    faces = scan_all(manifest.path)
    out = manifest.merge(faces, on="path")
    out.to_csv(cache / "faces.csv", index=False)

    print(f"scanned {len(out)} photos  (unreadable: {(out.n_faces < 0).sum()})\n")
    t = out.groupby("city").agg(
        n=("path", "size"),
        with_face=("has_face", "sum"),
        portrait=("is_portrait", "sum"),
    )
    t["pct_face"] = (100 * t.with_face / t.n).round(1)
    t["pct_portrait"] = (100 * t.portrait / t.n).round(1)
    print(t.to_string())
    print(f"\nOVERALL: {out.has_face.mean()*100:.1f}% contain a detected face, "
          f"{out.is_portrait.mean()*100:.1f}% are portraits "
          f"(largest face >= {PORTRAIT_AREA:.0%} of frame)")
    print(f"no face at all: {(~out.has_face).sum()} photos")
