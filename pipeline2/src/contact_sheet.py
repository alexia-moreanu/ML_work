"""Build a labelled grid of sample photos, to eyeball crop and orientation."""

import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

TILE = 150
PER_CITY = 6
LABEL_W = 130
PAD = 4


def build(manifest_csv: Path, out_png: Path, seed=156):
    m = pd.read_csv(manifest_csv)
    cities = sorted(m.city.unique())

    sheet = Image.new(
        "RGB",
        (LABEL_W + PER_CITY * (TILE + PAD), len(cities) * (TILE + PAD)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except OSError:
        font = ImageFont.load_default()

    for r, city in enumerate(cities):
        y = r * (TILE + PAD)
        draw.text((8, y + TILE // 2 - 8), city, fill="black", font=font)
        picks = m[m.city == city].sample(PER_CITY, random_state=seed)
        for c, path in enumerate(picks.path):
            try:
                sheet.paste(Image.open(path).resize((TILE, TILE)),
                            (LABEL_W + c * (TILE + PAD), y))
            except Exception:
                pass

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 156
    out = build(here / "data_private" / "cache" / "manifest.csv",
                here / "data_private" / "cache" / f"contact_sheet_{seed}.png", seed)
    print(out)
