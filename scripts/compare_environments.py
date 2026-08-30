"""Compare this repository's run against the notebook of record, cell by cell.

    python scripts/compare_environments.py

The notebook of record (``notebooks/MG_FBLS_v4_fixed.ipynb``) was executed on
Colab; its printed values are the ones that appear in the manuscript.  This
repository re-runs the identical code path on a different operating system,
Python, NumPy and scikit-learn, and with the neural baselines on CPU rather than
CUDA.  This script quantifies what that changed.

Every cell is classified into exactly one bucket, and the bucket is decided by
the data, not asserted:

  identical            the two runs agree to the printed precision (0.01)
  fold-count fix       a fold that failed in the notebook now completes
  device-dependent     a reimplemented neural baseline (CUDA vs CPU)
  library-dependent    a method whose result depends on a library version

Writes results/environment_comparison.json.
"""
import json
import os
import sys

sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

import numpy as np
import pandas as pd

from config import RESULTS_DIR

TOL = 0.01

DATASETS = ["BBCSport", "BBC", "BBC4", "3Sources", "Handwritten"]

# Values printed by the notebook of record.  These are also the manuscript's
# Tables 3 and 4, which is why a disagreement here is a disagreement with the paper.
NOTEBOOK_ACC = {
    "MG-FBLS (ours)":    [98.34, 96.85, 96.40, 86.19, 98.57],
    "MG-FBLS + stack":   [96.38, 94.14, 96.25, 86.61, 98.67],
    "Best single view":  [98.28, 96.47, 92.55, 88.80, 98.12],
    "CCA + SVM":         [97.55, 96.60, 96.01, 84.04, 98.82],
    "Concat + SVM-RBF":  [98.71, 97.41, 96.84, 89.77, 98.63],
    "Concat + MLP":      [99.08, 97.18, 97.27, 91.54, 98.28],
    "Concat + RF":       [96.81, 96.11, 94.40, 90.94, 98.88],
    "Concat + LogReg":   [98.53, 97.25, 97.08, 90.15, 98.48],
    "Concat + BLS":      [98.16, 97.05, 97.18, 86.76, 98.68],
    "Concat + FBLS":     [94.49, 93.16, 87.98, 84.42, 88.65],
    "Concat + E-FBLS":   [97.79, 96.11, 92.70, 87.38, 95.32],
    "RSM-BLS":           [98.28, 96.95, 96.40, 86.61, 98.50],
    "TMC (reimpl.)":     [98.41, 96.92, 93.18, 68.84, 97.90],
    "ETMC (reimpl.)":    [98.65, 96.79, 93.67, 64.84, 97.93],
    "RCML (reimpl.)":    [98.34, 97.05, 93.09, 66.68, 97.70],
    "QMF (reimpl.)":     [98.53, 96.74, 93.62, 76.15, 97.42],
    "CVA-Net (reimpl.)": [96.75, 96.21, 91.18, 73.58, 97.83],
}
NOTEBOOK_F1 = {
    "MG-FBLS (ours)":    [98.44, 96.93, 96.37, 79.42, 98.57],
    "MG-FBLS + stack":   [96.93, 94.28, 96.24, 79.31, 98.67],
    "Best single view":  [98.45, 96.53, 92.25, 84.84, 98.11],
    "CCA + SVM":         [97.88, 96.72, 96.09, 74.57, 98.81],
    "Concat + SVM-RBF":  [98.93, 97.50, 96.97, 84.31, 98.63],
    "Concat + MLP":      [99.19, 97.27, 97.43, 86.94, 98.28],
    "Concat + RF":       [96.98, 96.19, 93.90, 84.69, 98.88],
    "Concat + LogReg":   [98.74, 97.34, 97.19, 84.59, 98.48],
    "Concat + BLS":      [98.52, 97.12, 97.26, 79.67, 98.68],
    "Concat + FBLS":     [94.83, 93.27, 87.74, 77.42, 88.54],
    "Concat + E-FBLS":   [98.08, 96.19, 92.56, 80.25, 95.29],
    "RSM-BLS":           [98.63, 97.04, 96.44, 80.41, 98.50],
    "TMC (reimpl.)":     [98.47, 97.01, 92.93, 47.01, 97.90],
    "ETMC (reimpl.)":    [98.68, 96.88, 93.48, 39.96, 97.93],
    "RCML (reimpl.)":    [98.40, 97.13, 92.74, 41.42, 97.69],
    "QMF (reimpl.)":     [98.64, 96.82, 93.34, 61.26, 97.42],
    "CVA-Net (reimpl.)": [97.03, 96.30, 91.12, 57.05, 97.83],
}

# Cells the notebook averaged over fewer than 30 folds because a fit crashed.
# This is a defect in the notebook run, not a property of either environment.
FOLD_COUNT_FIX = {("MG-FBLS (ours)", "Handwritten"),
                  ("MG-FBLS + stack", "Handwritten")}

# Methods whose result is not bitwise portable, with the reason.
DEVICE_DEPENDENT = {"TMC (reimpl.)", "ETMC (reimpl.)", "RCML (reimpl.)",
                    "QMF (reimpl.)", "CVA-Net (reimpl.)"}
LIBRARY_DEPENDENT = {"CCA + SVM"}


def classify(method, dataset):
    if (method, dataset) in FOLD_COUNT_FIX:
        return "fold-count fix"
    if method in DEVICE_DEPENDENT:
        return "device-dependent"
    if method in LIBRARY_DEPENDENT:
        return "library-dependent"
    return "unexplained"


def main():
    path = os.path.join(RESULTS_DIR, "mv_main.json")
    if not os.path.exists(path):
        print("results/mv_main.json not found -- run `python scripts/run_main.py` first.")
        return 1
    main_res = json.load(open(path))
    res = main_res["results"]

    rows = []
    for metric, snap in (("acc", NOTEBOOK_ACC), ("f1", NOTEBOOK_F1)):
        for method, vals in snap.items():
            for ds, nb in zip(DATASETS, vals):
                repo = float(np.nanmean(res[ds][method][metric]))
                delta = repo - nb
                same = abs(delta) <= TOL
                rows.append(dict(
                    metric=metric, method=method, dataset=ds,
                    notebook=round(nb, 2), repo=round(repo, 2),
                    delta=round(delta, 2),
                    status="identical" if same else classify(method, ds)))

    df = pd.DataFrame(rows)
    n_total = len(df)
    counts = df.status.value_counts().to_dict()

    # Deterministic methods are everything that is neither a neural reimplementation
    # nor the version-sensitive CCA baseline.
    det = df[~df.method.isin(DEVICE_DEPENDENT | LIBRARY_DEPENDENT)]
    det_excl_fix = det[det.status != "fold-count fix"]
    n_det_identical = int((det_excl_fix.status == "identical").sum())

    print("=" * 84)
    print("CROSS-ENVIRONMENT COMPARISON -- notebook of record vs this repository")
    print("=" * 84)
    print(f"  cells compared            : {n_total}  "
          f"(17 methods x 5 datasets x 2 metrics)")
    for k in ("identical", "fold-count fix", "library-dependent",
              "device-dependent", "unexplained"):
        if counts.get(k):
            print(f"  {k:26s}: {counts[k]}")
    print()
    print(f"  Deterministic methods (all but the 5 neural reimplementations and")
    print(f"  CCA + SVM), excluding the two fold-count fixes:")
    print(f"    {n_det_identical} / {len(det_excl_fix)} cells identical "
          f"-> {100.0 * n_det_identical / max(len(det_excl_fix), 1):.1f}%")

    if counts.get("unexplained"):
        print("\n  !! UNEXPLAINED DIFFERENCES -- these need an account:")
        print(df[df.status == "unexplained"].to_string(index=False))

    nz = df[df.status != "identical"].sort_values(
        ["status", "method", "metric"])
    print("\n" + "-" * 84)
    print("Cells that differ")
    print("-" * 84)
    print(nz.to_string(index=False))

    out = dict(
        tolerance=TOL, n_cells=n_total, counts=counts,
        deterministic_identical=n_det_identical,
        deterministic_total=len(det_excl_fix),
        differing=nz.to_dict(orient="records"))
    dest = os.path.join(RESULTS_DIR, "environment_comparison.json")
    json.dump(out, open(dest, "w"), indent=1)
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
