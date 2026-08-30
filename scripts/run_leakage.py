
import json
import os
import sys

sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

import numpy as np
import pandas as pd

from config import RESULTS_DIR, SEEDS, ensure_dirs
from data import load_raw
from evaluation import run_suite
from zoo import build_zoo

SUBSET = ["MG-FBLS (ours)", "Concat + LogReg", "Concat + SVM-RBF", "Concat + RF"]


def main():
    ensure_dirs()
    raw = load_raw()
    zoo = build_zoo()
    methods = {k: zoo[k] for k in SUBSET if k in zoo}
    seed = SEEDS[:1]

    print("Fold-internal (correct) preprocessing ...\n")
    res_fold, fail_fold = run_suite(raw, methods, prep_mode="fold", seeds=seed,
                                    verbose=False)
    print("Global (leaky) preprocessing ...\n")
    res_glob, fail_glob = run_suite(raw, methods, prep_mode="global", seeds=seed,
                                    verbose=False)
    fail_fold.report("[fold] ")
    fail_glob.report("[global] ")

    rows = []
    for ds in raw:
        for m in methods:
            g = float(np.nanmean(res_glob[ds][m]["acc"]))
            f = float(np.nanmean(res_fold[ds][m]["acc"]))
            rows.append(dict(Dataset=ds, Method=m, Global=f"{g:.2f}", Fold=f"{f:.2f}",
                             Delta=f"{g - f:+.2f}", _delta=g - f))
    LEAK = pd.DataFrame(rows)
    print(f"\nAccuracy under global vs fold-internal preprocessing "
          f"(seed {seed[0]} only)\n")
    print(LEAK.drop(columns="_delta").to_string(index=False))

    worst = LEAK.loc[LEAK._delta.abs().idxmax()]
    print(f"\nLargest absolute delta: {worst.Dataset} / {worst.Method} "
          f"= {worst.Delta} points")
    print("\n-> Report this table in an appendix.  Where the delta is small the")
    print("   objection is closed; where it is large, the fold-internal numbers")
    print("   are the ones that go in the paper.")

    LEAK.drop(columns="_delta").to_csv(
        os.path.join(RESULTS_DIR, "leakage_delta.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "leakage.json"), "w") as fh:
        json.dump(dict(seed=seed[0], methods=list(methods),
                       rows=LEAK.drop(columns="_delta").to_dict("records"),
                       fold_results=res_fold, global_results=res_glob),
                  fh, indent=1, default=float)
    print(f"\nwrote {RESULTS_DIR}/leakage.json")


if __name__ == "__main__":
    main()
