# Code cells for the CS156 second-pipeline write-up.
# One block per '(Code cell: ...)' placeholder, in draft order.


# ==========================================================================
# § 1 — Motivation · load data + display `pipeline.png`
# ==========================================================================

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


# ==========================================================================
# § 3 — Data engineering · per-city summary table
# ==========================================================================

# Two columns here already predict half the results: pct_face swings 32%->69%
# across cities, and trip_photo_counts shows how lopsided the 2-trip cities are.
report.per_city_summary()


# ==========================================================================
# § 4 — The in-class toolkit · `eigenphotos.png`, `pca_variance.png`
# ==========================================================================

report.show("eigenphotos.png", "pca_variance.png")


# ==========================================================================
# § 5, Step 1 — Audit the splits · `split_diagnostics.csv`
# ==========================================================================

# What each split actually puts in train vs test, before any model is fitted.
report.split_diagnostics()


# ==========================================================================
# § 5, Step 2 — The untuned baseline grid · `leakage_ladder.png` + gap table
# ==========================================================================

report.show("leakage_ladder.png")

# Untuned grid: StandardScaler, C=1, no class balancing.
report.gap_table(source="baseline")


# ==========================================================================
# § 5, Step 3 — The face reversal · MobileNetV2 face vs no-face table
# ==========================================================================

# face_advantage > 0 means face photos scored HIGHER than scenery.
# Watch the sign flip between the random split and the trip split.
report.face_table("mobilenet", source="baseline")


# ==========================================================================
# § 6 — The plot twist · `correction_ablation.csv`
# ==========================================================================

# Six setups. Rows 1-3 barely move; row 4 (L2 norm AND balancing together) jumps;
# rows 5-6 add ridge. The interaction is the point.
report.correction_ablation()


# ==========================================================================
# § 6 — Characterising learning · `learning_curves_multi.png`, `reg_sweep.png`
# ==========================================================================

report.show("learning_curves_multi.png", "reg_sweep.png")

# The same sweep as a table: the two columns move in OPPOSITE directions,
# so tuning C on a random split picks the worst C for real generalisation.
report.reg_sweep_table("mobilenet")


# ==========================================================================
# § 8, Condition B — Representation & remedy · gap table, `remedy_ladder.png`, `map_sweep.png`
# ==========================================================================

# Same grid as § 5 but fixed: L2-normalised, class-balanced, regularised.
report.gap_table(source="remedy")

report.show("remedy_ladder.png", "map_sweep.png")

# How the MAP prior strength trades zero-shot against trained.
report.map_sweep()


# ==========================================================================
# § 8, Condition C — Face reversal & the no-face ablation · `face_reversal.png` + `noface_ablation.csv`
# ==========================================================================

report.show("face_reversal.png")

# The natural student question: if faces hurt, why not delete them from training?
report.noface_ablation()


# ==========================================================================
# § 8, Condition D — Web bias & Bucharest's recovery · `city_recovery.png` + per-city table
# ==========================================================================

report.show("city_recovery.png")

report.per_city_recovery()


# ==========================================================================
# § 8, Condition E — Place-ness selective prediction · `placeness_coverage.png` + table
# ==========================================================================

report.show("placeness_coverage.png")

# Caveat 2 lives here: these are accuracies AT A COVERAGE, not overall accuracy.
report.placeness_coverage()


# ==========================================================================
# § 9 — Final performance · confusion matrices + final scorecard
# ==========================================================================

report.show("confusion_random.png", "confusion_trip.png",
            "confusion_clip.png", "confusion_best.png")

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
