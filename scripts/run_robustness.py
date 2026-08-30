
import json
import os
import sys

sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from config import NF, RESULTS_DIR, SEEDS, ensure_dirs
from core import MVMGFBLS, reset_svd_driver_counts, svd_driver_counts
from baselines import BestSingleView, ConcatWrap
from data import fold_views, load_raw

ROB_DS = "Handwritten"
NOISE_LEVELS = [0.0, 0.25, 0.5, 1.0]
MISS_LEVELS = [0.0, 0.1, 0.3, 0.5]


def corrupt_noise(views, rng, sigma, frac=0.5):
    """Additive Gaussian noise on the first ``frac`` of the views."""
    out = [v.copy() for v in views]
    nv = max(1, int(frac * len(views)))
    for v in range(nv):
        sd = out[v].std()
        out[v] = out[v] + rng.randn(*out[v].shape) * sigma * (sd if sd > 0 else 1.0)
    return out


def make_mask(n, V, p, rng):
    """Each view independently missing with probability p; never drop all views."""
    M = (rng.rand(n, V) > p)
    dead = ~M.any(1)
    if dead.any():
        M[dead, rng.randint(0, V, dead.sum())] = True
    return M


def main():
    ensure_dirs()
    raw = load_raw()
    rawv, y, kind = raw[ROB_DS]
    seeds = SEEDS[:2]
    rows, n_fail, fails = [], 0, []
    reset_svd_driver_counts()

    for sd in seeds:
        rng = np.random.RandomState(sd)
        for k_fold, (tr, te) in enumerate(
                StratifiedKFold(NF, shuffle=True, random_state=sd).split(rawv[0], y)):
            try:
                Vtr, Vte = fold_views(rawv, kind, tr, te)
                mv = MVMGFBLS(hp=dict(c=10, scales=(0.5, 1.0, 2.0))).fit(Vtr, y[tr])
                bsv = BestSingleView().fit(Vtr, y[tr])
                svm = ConcatWrap(lambda: SVC(kernel="rbf", C=10)).fit(Vtr, y[tr])
            except Exception as e:
                n_fail += 1
                fails.append(dict(seed=sd, fold=k_fold, error=f"{type(e).__name__}: {e}"))
                print(f"  !! fold failed (seed {sd}, fold {k_fold}): "
                      f"{type(e).__name__}: {e}")
                continue

            for sig in NOISE_LEVELS:
                Vc = corrupt_noise(Vte, rng, sig)
                for nm, mdl in [("MG-FBLS", mv), ("Best single view", bsv),
                                ("Concat + SVM-RBF", svm)]:
                    rows.append(dict(regime="noise", level=sig, method=nm, seed=sd,
                                     fold=k_fold,
                                     acc=accuracy_score(y[te], mdl.predict(Vc)) * 100))

            for pmiss in MISS_LEVELS:
                M = make_mask(len(te), len(Vte), pmiss, rng)
                Vz = [v * M[:, i:i + 1] for i, v in enumerate(Vte)]
                rows.append(dict(regime="missing", level=pmiss, seed=sd, fold=k_fold,
                                 method="MG-FBLS (no renorm)",
                                 acc=accuracy_score(y[te], mv.predict(Vz)) * 100))
                rows.append(dict(regime="missing", level=pmiss, seed=sd, fold=k_fold,
                                 method="MG-FBLS + renorm",
                                 acc=accuracy_score(y[te], mv.predict(Vz, mask=M)) * 100))
                rows.append(dict(regime="missing", level=pmiss, seed=sd, fold=k_fold,
                                 method="Concat + SVM-RBF",
                                 acc=accuracy_score(y[te], svm.predict(Vz)) * 100))

    ROB = pd.DataFrame(rows)
    n_folds = ROB.groupby(["regime", "level", "method"]).size().min()
    print(f"\nROBUSTNESS on {ROB_DS}   "
          f"({n_folds} folds per cell over seeds {seeds}, {n_fail} folds skipped)\n")

    summary = {}
    for reg in ("noise", "missing"):
        sub = ROB[ROB.regime == reg]
        mean = sub.pivot_table(index="level", columns="method", values="acc", aggfunc="mean")
        std = sub.pivot_table(index="level", columns="method", values="acc", aggfunc="std")
        print(f"--- {reg} ---")
        print(pd.DataFrame({c: [f"{mean.loc[i, c]:6.2f} +- {std.loc[i, c]:4.2f}"
                                for i in mean.index] for c in mean.columns},
                           index=mean.index).to_string())
        print()
        summary[reg] = dict(mean=mean.to_dict(), std=std.to_dict())

    ROB.to_csv(os.path.join(RESULTS_DIR, "robustness.csv"), index=False)

    drivers = svd_driver_counts()
    print("SVD driver usage:", drivers)
    if drivers["gesvd"] or drivers["gram"]:
        print("  -> the default LAPACK driver failed on some folds; the robust "
              "solver carried them.")

    mn = ROB[ROB.regime == "missing"].pivot_table(index="level", columns="method",
                                                  values="acc")
    gain = None
    if "MG-FBLS + renorm" in mn and "MG-FBLS (no renorm)" in mn:
        gain = (mn["MG-FBLS + renorm"] - mn["MG-FBLS (no renorm)"]).round(2)
        print("\nGain from test-time renormalisation, by missing-view rate:")
        print(gain.to_string())
        print("\n-> If positive at p=0.3, absent-view handling stops being a")
        print("   limitation and becomes a contribution.")
        print("-> If ~0, the honest finding is that ZEROING the missing block is")
        print("   what matters and the magnitude rescale is secondary.")

    with open(os.path.join(RESULTS_DIR, "robustness.json"), "w") as f:
        json.dump(dict(dataset=ROB_DS, seeds=seeds, n_folds=int(n_folds),
                       n_failed_folds=n_fail, failures=fails,
                       noise_levels=NOISE_LEVELS, missing_levels=MISS_LEVELS,
                       summary=summary, svd_drivers=drivers,
                       renorm_gain=(gain.to_dict() if gain is not None else None)),
                  f, indent=1, default=float)
    print(f"\nwrote {RESULTS_DIR}/robustness.csv and robustness.json")


if __name__ == "__main__":
    main()
