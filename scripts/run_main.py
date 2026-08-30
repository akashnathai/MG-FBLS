
import json
import os
import sys
import time

sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

import numpy as np
import pandas as pd

from config import (NF, RESULTS_DIR, SEEDS, ensure_dirs, environment,
                           protocol_string)
from core import reset_svd_driver_counts, svd_driver_counts
from data import dataset_summary, load_raw
from evaluation import n_folds_table, run_suite, summarise
from zoo import build_zoo


def main():
    ensure_dirs()
    env = environment()
    print("ENVIRONMENT")
    for k, v in env.items():
        print(f"  {k:12s} {v}")
    print(f"\nPROTOCOL: {protocol_string()}")
    print("PREPROCESSING: fold-internal\n")

    raw = load_raw()
    zoo = build_zoo()
    print(dataset_summary(raw).to_string(index=False))
    print(f"\n{len(zoo)} methods registered\n")

    reset_svd_driver_counts()
    t0 = time.time()
    res, failures = run_suite(raw, zoo)
    wall = time.time() - t0
    print(f"\nTOTAL WALL CLOCK: {wall:.0f}s")

    methods, datasets = list(zoo), list(raw)

    print("\n\nACCURACY (%), mean +- std over", NF * len(SEEDS), "fold-evaluations\n")
    print(summarise(res, methods, datasets, "acc").to_string(index=False))
    print("\n\nMACRO-F1 (%)\n")
    print(summarise(res, methods, datasets, "f1").to_string(index=False))
    print("\n\nTRAIN TIME (s per fold, EXCLUDING shared preprocessing)\n")
    print(pd.DataFrame([{"Method": m,
                         **{ds: f"{np.nanmean(res[ds][m]['fit']):.3f}" for ds in datasets}}
                        for m in methods]).to_string(index=False))

  
    nf_tab = n_folds_table(res, methods, datasets)
    expected = NF * len(SEEDS)
    print(f"\n\nFOLDS CONTRIBUTING TO EACH CELL (must all be {expected})\n")
    print(nf_tab.to_string(index=False))
    short = [(m, ds) for m in methods for ds in datasets
             if int(nf_tab.loc[nf_tab.Method == m, ds].iloc[0]) != expected]
    if short:
        print(f"\n!! {len(short)} cell(s) are means over fewer than {expected} folds:")
        for m, ds in short:
            print(f"   {m} / {ds}")
    else:
        print(f"\nAll cells are means over the full {expected} fold-evaluations.")

    failures.report()
    drivers = svd_driver_counts()
    print("SVD driver usage:", drivers)
    if drivers["gesvd"] or drivers["gram"]:
        print("  -> the default LAPACK driver failed on some folds; the robust "
              "solver carried them.  Report this in the reproducibility statement.")


    print("\n" + "=" * 72)
    print("SANITY CHECKS")
    print("=" * 72)
    for ds in datasets:
        bsv = np.nanmean(res[ds]["Best single view"]["acc"])
        lose = [m for m in methods if m != "Best single view"
                and np.nanmean(res[ds][m]["acc"]) <= bsv]
        beat = len(methods) - 1 - len(lose)
        print(f"\n{ds}: best single view = {bsv:.2f}%")
        print(f"  methods that BEAT it : {beat}/{len(methods) - 1}")
        if lose:
            print(f"  methods that DO NOT  : {', '.join(lose)}")
    print("\n-> If any method loses to the best single view, the claim that every")
    print("   fusion method beats it must be rewritten.")

    print("\nColumn winners (accuracy):")
    winners = {}
    for ds in datasets:
        w = max(methods, key=lambda m: np.nanmean(res[ds][m]["acc"]))
        winners[ds] = w
        print(f"  {ds:14s} {w:22s} {np.nanmean(res[ds][w]['acc']):.2f}%")
    print("\n-> Every winner must be DISCUSSED, not merely bolded.")

    payload = dict(results=res, failures=failures.to_list(),
                   svd_drivers=drivers, environment=env,
                   protocol=protocol_string(), seeds=SEEDS, n_folds=NF,
                   wall_clock_s=wall, methods=methods, datasets=datasets,
                   winners=winners)
    with open(os.path.join(RESULTS_DIR, "mv_main.json"), "w") as f:
        json.dump(payload, f, indent=1, default=float)
    for metric in ("acc", "f1"):
        summarise(res, methods, datasets, metric).to_csv(
            os.path.join(RESULTS_DIR, f"table_{metric}.csv"), index=False)
        summarise(res, methods, datasets, metric, with_std=False).to_csv(
            os.path.join(RESULTS_DIR, f"table_{metric}_mean.csv"), index=False)
    nf_tab.to_csv(os.path.join(RESULTS_DIR, "fold_counts.csv"), index=False)
    print(f"\nwrote {RESULTS_DIR}/mv_main.json")

    if failures.n:
        print(f"\n!! run_main finished with {failures.n} FAILED FITS -- see above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
