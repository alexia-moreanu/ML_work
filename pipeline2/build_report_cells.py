"""Build notebooks/report_cells.ipynb: one code cell per (Code cell: ...)
placeholder in the draft, in draft order, each labelled with its section."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook(); C = []
def md(t): C.append(nbf.v4.new_markdown_cell(t.strip()))
def code(t): C.append(nbf.v4.new_code_cell(t.strip()))

md("""
# Code cells for the write-up

One cell per `(Code cell: …)` placeholder in the draft, in order. Every number is
**read back from a cached CSV**, never recomputed inline — so a cell can never quietly
disagree with the pipeline that produced it. Run `src/*.py` first (see README).
""")

md("### § 1 — Motivation · *load data + display `pipeline.png`*")
code("""
import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

# The notebook lives in notebooks/ but reads src/, figures/ and data_private/
# from the pipeline root, so run from there wherever it was launched.
if not Path("src").exists() and Path("../src").exists():
    os.chdir("..")
sys.path.insert(0, "src")

import pandas as pd
import report

pd.set_option("display.width", 130)

photos = report.photos()
print(f"{len(photos):,} photos · {photos.city.nunique()} cities · "
      f"{photos.trip_id.nunique()} trips · {photos.burst_id.nunique():,} bursts")
print(f"chance accuracy = 1/{photos.city.nunique()} = {report.CHANCE:.3f}")

report.show("pipeline.png")
""")

md("### § 3 — Data engineering · *per-city summary table*")
code("""
# Two columns here already predict half the results: pct_face swings 32%->69%
# across cities, and trip_photo_counts shows how lopsided the 2-trip cities are.
report.per_city_summary()
""")

md("### § 4 — The in-class toolkit · *`eigenphotos.png`, `pca_variance.png`*")
code("""
report.show("eigenphotos.png", "pca_variance.png")
""")

md("### § 5, Step 1 — Audit the splits · *`split_diagnostics.csv`*")
code("""
# What each split actually puts in train vs test, before any model is fitted.
report.split_diagnostics()
""")

md("### § 5, Step 2 — The untuned baseline grid · *`leakage_ladder.png` + gap table*")
code("""
report.show("leakage_ladder.png")

# Untuned grid: StandardScaler, C=1, no class balancing.
report.gap_table(source="baseline")
""")

md("### § 5, Step 3 — The face reversal · *MobileNetV2 face vs no-face table*")
code("""
# face_advantage > 0 means face photos scored HIGHER than scenery.
# Watch the sign flip between the random split and the trip split.
report.face_table("mobilenet", source="baseline")
""")

md("### § 6 — The plot twist · *`correction_ablation.csv`*")
code("""
# Six setups. Rows 1-3 barely move; row 4 (L2 norm AND balancing together) jumps;
# rows 5-6 add ridge. The interaction is the point.
report.correction_ablation()
""")

md("### § 6 — Characterising learning · *`learning_curves_multi.png`, `reg_sweep.png`*")
code("""
report.show("learning_curves_multi.png", "reg_sweep.png")

# The same sweep as a table: the two columns move in OPPOSITE directions,
# so tuning C on a random split picks the worst C for real generalisation.
report.reg_sweep_table("mobilenet")
""")

md("### § 8, Condition B — Representation & remedy · *gap table, `remedy_ladder.png`, `map_sweep.png`*")
code("""
# Same grid as § 5 but fixed: L2-normalised, class-balanced, regularised.
report.gap_table(source="remedy")
""")

code("""
report.show("remedy_ladder.png", "map_sweep.png")

# How the MAP prior strength trades zero-shot against trained.
report.map_sweep()
""")

md("### § 8, Condition C — Face reversal & the no-face ablation · *`face_reversal.png` + `noface_ablation.csv`*")
code("""
report.show("face_reversal.png")

# The natural student question: if faces hurt, why not delete them from training?
report.noface_ablation()
""")

md("### § 8, Condition D — Web bias & Bucharest's recovery · *`city_recovery.png` + per-city table*")
code("""
report.show("city_recovery.png")

report.per_city_recovery()
""")

md("### § 8, Condition E — Place-ness selective prediction · *`placeness_coverage.png` + table*")
code("""
report.show("placeness_coverage.png")

# Caveat 2 lives here: these are accuracies AT A COVERAGE, not overall accuracy.
report.placeness_coverage()
""")

md("### § 9 — Final performance · *confusion matrices + final scorecard*")
code("""
report.show("confusion_random.png", "confusion_trip.png",
            "confusion_clip.png", "confusion_best.png")
""")

code("""
# Final scorecard: every model on the honest trip split, worst to best.
baseline = report.gap_table(source="baseline").reset_index()
remedy   = report.gap_table(source="remedy").reset_index()
baseline["setup"] = "untuned"
remedy["setup"]   = "fixed (L2 + balanced + ridge)"

scorecard = pd.concat([baseline, remedy])
scorecard["model"] = scorecard.representation + " + " + scorecard.classifier
scorecard = (scorecard[["model", "setup", "random", "trip", "L_trip"]]
             .sort_values("trip")
             .reset_index(drop=True))
scorecard
""")

nb["cells"] = C
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python",
                              "name": "python3"},
               "language_info": {"name": "python", "version": "3.10.12"}}
Path("notebooks").mkdir(exist_ok=True)
nbf.write(nb, "notebooks/report_cells.ipynb")
print(f"{len(C)} cells ({sum(c.cell_type=='code' for c in C)} code)")
