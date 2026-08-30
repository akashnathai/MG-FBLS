
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from config import NF, PREP_MODE, SEED, SEEDS
from data import fold_views

__all__ = ["run_suite", "sv_eval", "summarise", "FailureCounter"]


class FailureCounter:
    """Records every fit that failed, so nothing is averaged away in silence."""

    def __init__(self):
        self.records = []

    def add(self, dataset, method, seed, fold, exc):
        self.records.append(dict(dataset=dataset, method=method, seed=seed,
                                 fold=fold, error=f"{type(exc).__name__}: {exc}"))

    @property
    def n(self):
        return len(self.records)

    def report(self, prefix=""):
        if not self.records:
            print(f"{prefix}FAILURE COUNT: 0  -- every fold completed.")
            return
        print(f"\n{prefix}{'!' * 72}")
        print(f"{prefix}FAILURE COUNT: {self.n}  -- these cells are means over "
              f"FEWER folds than the protocol states.")
        for r in self.records:
            print(f"{prefix}  !! {r['dataset']:12s} {r['method']:22s} "
                  f"seed={r['seed']} fold={r['fold']}  {r['error']}")
        print(f"{prefix}{'!' * 72}\n")

    def to_list(self):
        return list(self.records)


def run_suite(raw, methods, prep_mode=PREP_MODE, seeds=None, nf=NF, verbose=True,
              failures=None):

    seeds = list(seeds if seeds is not None else SEEDS)
    failures = failures if failures is not None else FailureCounter()
    R = {}
    for ds, (rawv, y, kind) in raw.items():
        R[ds] = {m: {"acc": [], "f1": [], "fit": []} for m in methods}
        t_ds = time.time()
        for sd in seeds:
            splitter = StratifiedKFold(nf, shuffle=True, random_state=sd)
            for k_fold, (tr, te) in enumerate(splitter.split(rawv[0], y)):
                Vtr, Vte = fold_views(rawv, kind, tr, te, mode=prep_mode)
                for name, mk in methods.items():
                    try:
                        m = mk().fit(Vtr, y[tr])
                        p = m.predict(Vte)
                        R[ds][name]["acc"].append(accuracy_score(y[te], p) * 100)
                        R[ds][name]["f1"].append(f1_score(y[te], p, average="macro") * 100)
                        R[ds][name]["fit"].append(getattr(m, "train_time", np.nan))
                    except Exception as e:
                        R[ds][name]["acc"].append(np.nan)
                        R[ds][name]["f1"].append(np.nan)
                        R[ds][name]["fit"].append(np.nan)
                        failures.add(ds, name, sd, k_fold, e)
                        warnings.warn(
                            f"FIT FAILED: method={name!r} dataset={ds!r} "
                            f"seed={sd} fold={k_fold}: {type(e).__name__}: {e}",
                            RuntimeWarning, stacklevel=2)
                        if verbose:
                            print(f"    !! {name} failed on {ds} "
                                  f"(seed {sd}, fold {k_fold}): {type(e).__name__}: {e}")
        if verbose:
            n_exp = len(seeds) * nf
            print(f"\n=== {ds}  n={len(y)} V={len(rawv)} K={len(np.unique(y))} "
                  f"({time.time() - t_ds:.0f}s) ===")
            for name in methods:
                a = np.array(R[ds][name]["acc"], float)
                f = np.array(R[ds][name]["f1"], float)
                n_ok = int(np.isfinite(a).sum())
                flag = "" if n_ok == n_exp else f"   [{n_ok}/{n_exp} FOLDS]"
                print(f"  {name:22s} Acc {np.nanmean(a):6.2f}+-{np.nanstd(a):5.2f}   "
                      f"F1 {np.nanmean(f):6.2f}+-{np.nanstd(f):5.2f}   "
                      f"fit {np.nanmean(R[ds][name]['fit']):7.3f}s{flag}")
    return R, failures


def sv_eval(mk, X, y, folds=10, seeds=(SEED,)):

    A, F, T = [], [], []
    for sd in seeds:
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=sd).split(X, y):
            sc = StandardScaler().fit(X[tr])
            m = mk().fit(sc.transform(X[tr]), y[tr])
            p = m.predict(sc.transform(X[te]))
            A.append(accuracy_score(y[te], p))
            F.append(f1_score(y[te], p, average="macro"))
            T.append(getattr(m, "train_time", np.nan))
    return np.array(A) * 100, np.array(F) * 100, np.array(T)


def summarise(results, methods, datasets, metric, with_std=True):
   
    rows = []
    for m in methods:
        r = {"Method": m}
        for ds in datasets:
            v = np.array(results[ds][m][metric], float)
            r[ds] = (f"{np.nanmean(v):.2f} +- {np.nanstd(v):.2f}" if with_std
                     else f"{np.nanmean(v):.2f}")
        rows.append(r)
    return pd.DataFrame(rows)


def n_folds_table(results, methods, datasets, metric="acc"):

    rows = []
    for m in methods:
        r = {"Method": m}
        for ds in datasets:
            v = np.array(results[ds][m][metric], float)
            r[ds] = int(np.isfinite(v).sum())
        rows.append(r)
    return pd.DataFrame(rows)
