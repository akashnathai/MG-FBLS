
import json
import os
import sys

sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

import numpy as np
import pandas as pd

from config import RESULTS_DIR, ensure_dirs
from stats import (average_ranks, friedman, nadeau_bengio_ttest,
                          nemenyi_cd, wilcoxon_descriptive)
from zoo import OURS, REFERENCE_BASELINE

MAIN = os.path.join(RESULTS_DIR, "mv_main.json")


def main():
    ensure_dirs()
    if not os.path.exists(MAIN):
        raise SystemExit(f"missing {MAIN} -- run scripts/run_main.py first")
    payload = json.load(open(MAIN))
    res = payload["results"]
    methods = payload["methods"]
    datasets = payload["datasets"]
    n_folds = payload["n_folds"]
    out = {"protocol": payload["protocol"], "seeds": payload["seeds"],
           "n_folds": n_folds}


    M = np.array([[np.nanmean(res[d][m]["f1"]) for m in methods] for d in datasets])
    ranks, avg = average_ranks(M, datasets, methods)
    print("Average rank by macro-F1 (1 = best):\n")
    print(avg.sort_values().to_string())

    stat, p = friedman(M)
    k, N = len(methods), len(datasets)
    CD = nemenyi_cd(k, N)
    print(f"\nFriedman chi2 = {stat:.3f}   p = {p:.4f}   (k={k}, N={N})")
    print(f"Nemenyi critical difference (alpha=.05) = {CD:.3f}")
    spread = float(avg.max() - avg.min())
    print(f"Observed rank range = {avg.min():.2f} to {avg.max():.2f} (spread {spread:.2f})")
    if CD > spread:
        # print("\n-> CD exceeds the entire observed rank range.  NO pairwise")
        # print("   comparison can reach significance.  Every rank statement is")
        # print("   DESCRIPTIVE: write 'best descriptive average rank among the")
        # print("   dedicated fusion methods', never 'leads', 'dominates', 'outranks'.")
    if p >= 0.05:
    #     print("\n-> Omnibus test is non-significant; a post-hoc test is NOT licensed.")
    # print(f"\n-> Note also that N={N} datasets is small for the chi-square")
    # print("   approximation; treat the omnibus p as indicative.")


    separable = []
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            d = abs(avg[a] - avg[b])
            if d > CD:
                hi, lo = (a, b) if avg[a] < avg[b] else (b, a)
                separable.append(dict(better=hi, worse=lo, rank_diff=float(d)))
    separable.sort(key=lambda r: -r["rank_diff"])
    if separable:
        print(f"\nPairs exceeding the critical difference ({len(separable)} of "
              f"{k * (k - 1) // 2}):")
        for r in separable:
            print(f"  {r['better']:22s} > {r['worse']:22s} "
                  f"(rank diff {r['rank_diff']:.2f} > {CD:.2f})")
        involves_ours = [r for r in separable if OURS in (r["better"], r["worse"])]
        print(f"\n-> {OURS} appears in {len(involves_ours)} of them.")
        if not involves_ours:
            print("   No Nemenyi comparison involving the proposed method reaches")
            print("   significance. Rank claims about it are DESCRIPTIVE ONLY.")
    else:
        print("\nNo pair exceeds the critical difference.")

    out["ranks"] = {m: float(avg[m]) for m in methods}
    out["friedman"] = dict(chi2=stat, p=p, k=k, N=N)
    out["nemenyi"] = dict(cd=CD, alpha=0.05, rank_spread=spread,
                          any_pair_separable=bool(spread > CD),
                          separable_pairs=separable,
                          n_pairs_total=k * (k - 1) // 2,
                          ours_in_separable_pairs=sum(
                              1 for r in separable if OURS in (r["better"], r["worse"])),
                          source="Demsar (2006), JMLR 7:1-30, Table 5")


    n_test_over_train = 1.0 / (n_folds - 1)          # 1/9 at 10-fold
    print("\n" + "=" * 78)
    print(f"NADEAU-BENGIO CORRECTED PAIRED t-TEST: {OURS}  vs  {REFERENCE_BASELINE}")
    print("=" * 78)
    print(f"corrected resampled t-test, n_test/n_train = 1/{n_folds - 1} "
          f"= {n_test_over_train:.4f}\n")

    paired = {}
    rows = []
    for metric in ("acc", "f1"):
        paired[metric] = {}
        for ds in datasets:
            a = np.array(res[ds][OURS][metric], float)
            b = np.array(res[ds][REFERENCE_BASELINE][metric], float)
            nb = nadeau_bengio_ttest(a, b, n_train=n_folds - 1, n_test=1)
            wx = wilcoxon_descriptive(a, b)
            paired[metric][ds] = dict(nadeau_bengio=nb, wilcoxon_descriptive=wx,
                                      mean_ours=float(np.nanmean(a)),
                                      mean_baseline=float(np.nanmean(b)))
            rows.append(dict(Metric=metric, Dataset=ds,
                             Ours=f"{np.nanmean(a):.2f}",
                             Base=f"{np.nanmean(b):.2f}",
                             Diff=f"{nb['mean_diff']:+.2f}",
                             CI=f"[{nb['ci_low']:+.2f}, {nb['ci_high']:+.2f}]",
                             t=f"{nb['t']:.3f}", df=nb["df"],
                             p_corrected=f"{nb['p']:.4g}",
                             sig=("yes" if nb["significant"] else "no"),
                             p_wilcoxon_desc=f"{wx['p']:.4g}"))
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))

    n_sig = sum(1 for m in ("acc", "f1") for d in datasets
                if paired[m][d]["nadeau_bengio"]["significant"])
    print(f"\nSignificant at alpha=0.05 (corrected): {n_sig} of {2 * len(datasets)} "
          f"dataset-metric comparisons.")
    print("\n-> These are the numbers for Section 5.4.  The 'p_wilcoxon_desc'")
    print("   column is DESCRIPTIVE ONLY -- repeated-CV folds are dependent, so")
    print("   an uncorrected Wilcoxon over them is not a valid test.  Do not")
    print("   quote it as one.")
    out["paired_vs_reference"] = dict(ours=OURS, baseline=REFERENCE_BASELINE,
                                      n_test_over_n_train=n_test_over_train,
                                      by_metric=paired)

    # ----------------------------------- all pairs against PROPOSED, for completeness
    print("\n" + "=" * 78)
    print(f"{OURS} vs EVERY other method (macro-F1, corrected test)")
    print("=" * 78)
    allrows = []
    out["paired_all_methods_f1"] = {}
    for other in methods:
        if other == OURS:
            continue
        out["paired_all_methods_f1"][other] = {}
        for ds in datasets:
            a = np.array(res[ds][OURS]["f1"], float)
            b = np.array(res[ds][other]["f1"], float)
            nb = nadeau_bengio_ttest(a, b, n_train=n_folds - 1, n_test=1)
            out["paired_all_methods_f1"][other][ds] = nb
            allrows.append(dict(Method=other, Dataset=ds,
                                Diff=f"{nb['mean_diff']:+.2f}",
                                p=f"{nb['p']:.4g}",
                                sig=("*" if nb["significant"] else "")))
    piv = pd.DataFrame(allrows).pivot(index="Method", columns="Dataset", values="Diff")
    sigp = pd.DataFrame(allrows).pivot(index="Method", columns="Dataset", values="sig")
    print("\nmean macro-F1 difference (ours - other), * = significant at .05\n")
    print(pd.DataFrame({c: [f"{piv.loc[i, c]}{sigp.loc[i, c]}" for i in piv.index]
                        for c in piv.columns}, index=piv.index).to_string())

    with open(os.path.join(RESULTS_DIR, "stats.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    avg.sort_values().to_csv(os.path.join(RESULTS_DIR, "avg_rank.csv"))
    tab.to_csv(os.path.join(RESULTS_DIR, "paired_tests.csv"), index=False)
    print(f"\nwrote {RESULTS_DIR}/stats.json, avg_rank.csv, paired_tests.csv")


if __name__ == "__main__":
    main()
