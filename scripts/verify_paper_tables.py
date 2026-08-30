
import argparse
import json
import os
import sys

sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

import numpy as np
import pandas as pd

from config import RESULTS_DIR

SNAPSHOT_SOURCE = "MG_FBLS_main.pdf (submitted manuscript)"

DATASETS = ["BBCSport", "BBC", "BBC4", "3Sources", "Handwritten"]

# --- Table 3: accuracy (%) ---------------------------------------------------
PAPER_ACC = {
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

# --- Table 4: macro-F1 (%) ---------------------------------------------------
PAPER_F1 = {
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

# --- Table 1: encoding study on Ionosphere (accuracy %) ----------------------
PAPER_TABLE1 = {
    "Normalised memberships only": 88.31,
    "Gaussian firing strengths only": 89.44,
    "Both": 95.14,
}

# --- Table 2: granularity vs prototype count (accuracy %) --------------------
PAPER_TABLE2 = {
    "5":  [88.87, 89.74, 92.30, 93.72],
    "10": [89.44, 94.29, 96.00, 95.71],
    "25": [94.86, 95.71, 96.00, 96.00],
    "40": [95.72, 95.44, 96.01, 96.01],
}

# --- Table 5: ablation (accuracy %) ------------------------------------------
PAPER_TABLE5 = {
    "Ionosphere": {
        "MG-FBLS (full)": 96.00,
        "- multi-granularity (1 scale)": 89.44,
        "- class-conditional (global FCM)": 94.00,
        "- firing strengths (norm. only)": 88.31,
        "- adaptive bandwidth (global sig)": 95.14,
        "  bandwidth scale eta = 3": 95.44,
        "+ normalised memberships too": 96.00,
        "+ enhancement nodes (E=100)": 90.88,
    },
    "BreastCancer": {
        "MG-FBLS (full)": 95.44,
        "- multi-granularity (1 scale)": 96.67,
        "- class-conditional (global FCM)": 96.14,
        "- firing strengths (norm. only)": 96.67,
        "- adaptive bandwidth (global sig)": 95.79,
        "  bandwidth scale eta = 3": 96.14,
        "+ normalised memberships too": 96.31,
        "+ enhancement nodes (E=100)": 95.96,
    },
}

# --- Robustness (accuracy %) -------------------------------------------------
PAPER_ROBUST_NOISE = {
    "MG-FBLS":          {0.0: 98.53, 0.25: 97.38, 0.5: 84.58, 1.0: 49.67},
    "Best single view": {0.0: 98.17, 0.25: 98.17, 0.5: 98.15, 1.0: 97.50},
    "Concat + SVM-RBF": {0.0: 98.62, 0.25: 98.62, 0.5: 98.58, 1.0: 98.30},
}
PAPER_ROBUST_MISSING = {
    "MG-FBLS (no renorm)": {0.0: 98.53, 0.1: 96.08, 0.3: 88.08, 0.5: 73.30},
    "MG-FBLS + renorm":    {0.0: 98.53, 0.1: 97.40, 0.3: 92.78, 0.5: 83.53},
    "Concat + SVM-RBF":    {0.0: 98.62, 0.1: 97.53, 0.3: 92.35, 0.5: 80.05},
}

# --- CKA between Gaussian scale blocks ---------------------------------------
PAPER_CKA = {("s=0.5", "s=1.0"): 0.570, ("s=0.5", "s=2.0"): 0.256,
             ("s=1.0", "s=2.0"): 0.743}
PAPER_CKA_MEAN_OFFDIAG = 0.523



# --- Table 4: average-rank column ------------------------------------------
PAPER_RANKS = {
    "Concat + MLP": 3.0, "Concat + SVM-RBF": 3.4, "Concat + LogReg": 4.0,
    "Concat + BLS": 5.0, "RSM-BLS": 6.0, "MG-FBLS (ours)": 7.8,
    "Concat + RF": 8.6, "CCA + SVM": 9.2, "Best single view": 9.6,
    "ETMC (reimpl.)": 10.2, "MG-FBLS + stack": 10.6, "TMC (reimpl.)": 10.8,
    "QMF (reimpl.)": 10.8, "RCML (reimpl.)": 11.6, "Concat + E-FBLS": 12.6,
    "CVA-Net (reimpl.)": 14.0, "Concat + FBLS": 15.8,
}

# --- Section 5.4 -------------------------------------------------------------
PAPER_FRIEDMAN_CHI2 = 43.294
PAPER_NEMENYI_CD = 11.044
# "Exactly three pairwise differences exceed the critical difference"
PAPER_N_SEPARABLE_PAIRS = 3
# "the largest such difference being 8.0 against Concat + FBLS"
PAPER_MGFBLS_MAX_RANK_GAP = 8.0

# --- Section 5.7 -------------------------------------------------------------
PAPER_RENORM_GAIN = {"0.1": 1.33, "0.3": 4.70, "0.5": 10.23}


def _load(name):
    path = os.path.join(RESULTS_DIR, name)
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=0.01,
                    help="report cells differing by more than this (default 0.01)")
    args = ap.parse_args()
    tol = args.tol

    print("=" * 92)
    print("VERIFY PAPER TABLES")
    print(f"  snapshot source : {SNAPSHOT_SOURCE}")
    print(f"  tolerance       : {tol}")
    print("=" * 92)

    diffs = []
    missing = []

    def cmp(table, method, dataset, paper, repo):
        if repo is None or (isinstance(repo, float) and not np.isfinite(repo)):
            missing.append((table, method, dataset))
            return
        d = repo - paper
        if abs(d) > tol:
            diffs.append(dict(table=table, method=method, dataset=dataset,
                              paper=paper, repo=repo, delta=d))

    # ---- main tables --------------------------------------------------------
    main_res = _load("mv_main.json")
    if main_res is None:
        print("\nSKIP Tables 3/4 -- results/mv_main.json not found "
              "(run scripts/run_main.py)")
    else:
        res = main_res["results"]
        for table, snap, metric in [("Table 3 (accuracy)", PAPER_ACC, "acc"),
                                    ("Table 4 (macro-F1)", PAPER_F1, "f1")]:
            for method, vals in snap.items():
                for ds, paper in zip(DATASETS, vals):
                    repo = (float(np.nanmean(res[ds][method][metric]))
                            if ds in res and method in res[ds] else None)
                    cmp(table, method, ds, paper, repo)

    # ---- development studies ------------------------------------------------
    dev = _load("development.json")
    if dev is None:
        print("SKIP Tables 1/2/5 -- results/development.json not found "
              "(run scripts/run_development.py)")
    else:
        for name, paper in PAPER_TABLE1.items():
            cmp("Table 1 (encoding)", name, "Ionosphere", paper,
                dev["table1_encoding"].get(name, {}).get("acc"))
        for c, vals in PAPER_TABLE2.items():
            for i, paper in enumerate(vals):
                repo = dev["table2_granularity"].get(c)
                cmp("Table 2 (granularity)", f"c={c}", f"{i + 1} scale(s)", paper,
                    repo[i] if repo else None)
        for ds, rows in PAPER_TABLE5.items():
            for name, paper in rows.items():
                cmp("Table 5 (ablation)", name, ds, paper,
                    dev["table5_ablation"].get(ds, {}).get(name, {}).get("acc"))

    # ---- robustness ---------------------------------------------------------
    rob = _load("robustness.json")
    if rob is None:
        print("SKIP robustness -- results/robustness.json not found "
              "(run scripts/run_robustness.py)")
    else:
        for regime, snap in [("noise", PAPER_ROBUST_NOISE),
                             ("missing", PAPER_ROBUST_MISSING)]:
            got = rob["summary"][regime]["mean"]
            for method, levels in snap.items():
                for lvl, paper in levels.items():
                    col = got.get(method, {})
                    repo = col.get(str(lvl), col.get(str(float(lvl))))
                    cmp(f"Robustness ({regime})", method, f"level={lvl}", paper,
                        None if repo is None else float(repo))

    # ---- CKA ----------------------------------------------------------------
    cka = _load("cka.json")
    if cka is None:
        print("SKIP CKA -- results/cka.json not found (run scripts/run_cka.py)")
    else:
        G = cka["gaussian"]
        for (a, b), paper in PAPER_CKA.items():
            cmp("CKA (Gaussian)", f"{a} vs {b}", "Ionosphere", paper,
                float(G[a][b]))
        cmp("CKA (Gaussian)", "mean off-diagonal", "Ionosphere",
            PAPER_CKA_MEAN_OFFDIAG, float(cka["gaussian_mean_offdiag"]))

    # ---- ranks and the Section 5.4 / 5.7 claims -----------------------------
    stats = _load("stats.json")
    claims = []
    if stats is None:
        print("SKIP ranks / Section 5.4 -- results/stats.json not found "
              "(run scripts/run_stats.py)")
    else:
        for m, paper in PAPER_RANKS.items():
            cmp("Table 4 (avg rank)", m, "-- all --", paper,
                stats["ranks"].get(m))

        nm, fr = stats["nemenyi"], stats["friedman"]
        n_sep = len(nm.get("separable_pairs", []))
        gap = (stats["ranks"]["Concat + FBLS"] - stats["ranks"]["MG-FBLS (ours)"])
        claims += [
            ("S5.4", "Friedman chi2", PAPER_FRIEDMAN_CHI2, fr["chi2"]),
            ("S5.4", "Nemenyi CD", PAPER_NEMENYI_CD, nm["cd"]),
            ("S5.4", "no. pairs exceeding CD", PAPER_N_SEPARABLE_PAIRS, n_sep),
            ("S5.4", "MG-FBLS largest rank gap", PAPER_MGFBLS_MAX_RANK_GAP, gap),
        ]

        # The one claim in the paper that no run supports.
        pm = stats["paired_vs_reference"]["by_metric"]
        for metric in ("acc", "f1"):
            n_rej = sum(1 for d in pm[metric].values()
                        if d["wilcoxon_descriptive"]["p"] < 0.05)
            claims.append(("S5.4", f"Wilcoxon rejects ({metric}) on N datasets",
                           5, n_rej))

    rob = _load("robustness.json")
    if rob and rob.get("renorm_gain"):
        for lvl, paper in PAPER_RENORM_GAIN.items():
            got = rob["renorm_gain"].get(lvl)
            if got is not None:
                claims.append(("S5.7", f"renorm gain at p={lvl}", paper, round(got, 2)))

    if claims:
        print("\n" + "=" * 92)
        print("DERIVED CLAIMS IN THE RUNNING TEXT")
        print("=" * 92)
        rows = []
        for sec, name, paper, repo in claims:
            ok = abs(float(paper) - float(repo)) <= tol
            rows.append([sec, name, paper, repo, "ok" if ok else "DIFFERS"])
        print(pd.DataFrame(rows, columns=["Section", "Claim", "Paper", "Repo",
                                          "Status"]).to_string(index=False))

    # ---- report -------------------------------------------------------------
    print()
    if not diffs:
        print("No cell differs by more than the tolerance.")
    else:
        print(f"{len(diffs)} cell(s) differ by more than {tol}:\n")
        df = pd.DataFrame(diffs)
        df = df.reindex(df.delta.abs().sort_values(ascending=False).index)
        df["paper"] = df.paper.map(lambda v: f"{v:.2f}")
        df["repo"] = df.repo.map(lambda v: f"{v:.2f}")
        df["delta"] = df.delta.map(lambda v: f"{v:+.2f}")
        print(df.to_string(index=False))
        df.to_csv(os.path.join(RESULTS_DIR, "paper_table_diffs.csv"), index=False)
        print(f"\nwrote {RESULTS_DIR}/paper_table_diffs.csv")

    if missing:
        print(f"\n{len(missing)} snapshot cell(s) had no counterpart in results/:")
        for t, m, d in missing[:40]:
            print(f"  {t} / {m} / {d}")
        if len(missing) > 40:
            print(f"  ... and {len(missing) - 40} more")

    print("\nReminder: the snapshot above is", SNAPSHOT_SOURCE)
    print("Replace it with the submitted PDF's values to check the manuscript itself.")
    return 1 if diffs else 0


if __name__ == "__main__":
    raise SystemExit(main())
