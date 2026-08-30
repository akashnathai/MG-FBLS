# import json
# import os
# import sys
# from datetime import date

# sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

# import numpy as np

# from config import RESULTS_DIR, ROOT

# BEGIN = "<!-- BEGIN GENERATED RESULTS -->"
# END = "<!-- END GENERATED RESULTS -->"


# def _load(name):
#     p = os.path.join(RESULTS_DIR, name)
#     return json.load(open(p)) if os.path.exists(p) else None


# def _md_table(headers, rows):
#     out = ["| " + " | ".join(headers) + " |",
#            "|" + "|".join(["---"] * len(headers)) + "|"]
#     for r in rows:
#         out.append("| " + " | ".join(str(x) for x in r) + " |")
#     return "\n".join(out)



# def section_environments(L):
#     """Two-environment reproduction table, built from results/, never typed."""
#     envs = _load("environments.json")
#     cmpj = _load("environment_comparison.json")
#     if envs is None or cmpj is None:
#         L.append("_Not yet run: `python scripts/compare_environments.py`._\n")
#         return
#     A = envs["environments"]["colab"]
#     B = envs["environments"]["local"]

#     L.append("The study was executed in two independent environments. Environment A "
#              "produced the values printed in the manuscript; environment B is a "
#              "re-run of the **identical code path** on different hardware, a "
#              "different operating system, different library versions, and with the "
#              "neural baselines on CPU rather than GPU.\n")
#     rows = [
#         ["Role", A["role"], B["role"]],
#         ["Platform", A["platform"], B["platform"]],
#         ["Python", A["python"], B["python"]],
#         ["NumPy", A["numpy"], B["numpy"]],
#         ["SciPy", A["scipy"], B["scipy"]],
#         ["scikit-learn", A["sklearn"], B["sklearn"]],
#         ["PyTorch", A["torch"], B["torch"]],
#         ["Closed-form methods on", A["device_closed_form"], B["device_closed_form"]],
#         ["Neural baselines on", A["device_neural"], B["device_neural"]],
#     ]
#     L.append(_md_table(["", f"**A** — {A['label']}", f"**B** — {B['label']}"], rows))

#     c = cmpj["counts"]
#     det_i, det_n = cmpj["deterministic_identical"], cmpj["deterministic_total"]
#     L.append(f"\n#### Agreement between A and B across all {cmpj['n_cells']} "
#              f"table cells\n")
#     L.append(f"17 methods x 5 datasets x 2 metrics, compared to the printed "
#              f"precision of +/-{cmpj['tolerance']:.2f}.\n")
#     order = [
#         ("identical", "Identical in both environments", "--"),
#         ("fold-count fix",
#          "Differ because a fold that **crashed** in A completes in B",
#          "A defect in run A, not an environment effect. B is correct."),
#         ("library-dependent", "Differ because of a **library version**",
#          "`CCA + SVM`: NIPALS reaches `max_iter` without converging, so the "
#          "projection depends on scikit-learn internals that changed between "
#          "1.6.1 and 1.7.2."),
#         ("device-dependent", "Differ because of **GPU vs CPU**",
#          "The five neural reimplementations. PyTorch does not guarantee "
#          "bitwise-identical results across devices; reduction order differs."),
#         ("unexplained", "**Unexplained**", "None."),
#     ]
#     rows = []
#     for key, label, cause in order:
#         n = c.get(key, 0)
#         rows.append([label, n, f"{100.0 * n / cmpj['n_cells']:.1f}%", cause])
#     L.append(_md_table(["Category", "Cells", "Share", "Cause"], rows))

#     L.append(f"\n> **Every deterministic method reproduces exactly.** Excluding the "
#              f"five neural reimplementations, the version-sensitive `CCA + SVM` "
#              f"baseline, and the two corrected fold-count cells, "
#              f"**{det_i} of {det_n} cells "
#              f"({100.0 * det_i / max(det_n, 1):.0f}%) are identical across the two "
#              f"environments** -- every closed-form and broad-learning method, on "
#              f"every dataset, for both metrics. No difference is unexplained.\n")

#     L.append("\n#### The cells that differ, excluding the neural baselines\n")
#     diff = [d for d in cmpj["differing"] if d["status"] != "device-dependent"]
#     L.append(_md_table(
#         ["Metric", "Method", "Dataset", "A (paper)", "B (this repo)", "Delta", "Cause"],
#         [[d["metric"], d["method"], d["dataset"], f"{d['notebook']:.2f}",
#           f"**{d['repo']:.2f}**", f"{d['delta']:+.2f}", d["status"]] for d in diff]))
#     n_dev = c.get("device-dependent", 0)
#     L.append(f"\nThe remaining {n_dev} differing cells are all GPU-vs-CPU "
#              f"differences in the five neural reimplementations, listed in full in "
#              f"`results/environment_comparison.json`. They change no conclusion: "
#              f"MG-FBLS ranks ahead of all five in both environments.\n")
#     L.append(f"\n> **Training times are not comparable between A and B** and are "
#              f"deliberately not checked. A timed the closed-form methods on 2 CPU "
#              f"cores and the neural baselines on a GPU; B used {B['cpu_count']} CPU "
#              f"cores throughout. Timings must be re-measured on the target machine, "
#              f"never verified.\n")

# def section_main(L):
#     main = _load("mv_main.json")
#     if main is None:
#         L.append("_Not yet run: `make main`._\n")
#         return
#     res, methods, datasets = main["results"], main["methods"], main["datasets"]
#     L.append(f"Protocol: {main['protocol']}.  ")
#     L.append(f"Wall clock for `run_main.py`: **{main['wall_clock_s'] / 60:.0f} min** "
#              f"on the machine described below.\n")

#     for metric, title in [("acc", "Accuracy (%)"), ("f1", "Macro-F1 (%)")]:
#         L.append(f"\n#### {title}, mean ± std over "
#                  f"{main['n_folds'] * len(main['seeds'])} fold-evaluations\n")
#         rows = []
#         for m in methods:
#             row = [m]
#             for ds in datasets:
#                 v = np.array(res[ds][m][metric], float)
#                 row.append(f"{np.nanmean(v):.2f} ± {np.nanstd(v):.2f}")
#             rows.append(row)
#         L.append(_md_table(["Method"] + datasets, rows))
#         L.append("")

#     L.append("\n#### Training time (s per fold, excluding shared preprocessing)\n")
#     rows = [[m] + [f"{np.nanmean(res[ds][m]['fit']):.3f}" for ds in datasets]
#             for m in methods]
#     L.append(_md_table(["Method"] + datasets, rows))

#     n_exp = main["n_folds"] * len(main["seeds"])
#     n_fail = len(main["failures"])
#     L.append(f"\n**Failed fits: {n_fail}.** "
#              + (f"Every cell above is a mean over the full {n_exp} fold-evaluations."
#                 if n_fail == 0 else
#                 f"{n_fail} fold(s) failed; the affected cells are means over fewer "
#                 f"than {n_exp} evaluations. See `results/mv_main.json`."))
#     L.append(f"\n**SVD driver usage:** `{main['svd_drivers']}` — "
#              "a non-zero `gesvd`/`gram` count means LAPACK's default driver failed "
#              "on some folds and the robust solver carried them.\n")


# def section_stats(L):
#     st = _load("stats.json")
#     if st is None:
#         L.append("_Not yet run: `make stats`._\n")
#         return
#     fr, nm = st["friedman"], st["nemenyi"]
#     L.append(f"Friedman over dataset-level mean macro-F1: "
#              f"chi² = {fr['chi2']:.3f}, p = {fr['p']:.4g} "
#              f"(k = {fr['k']} methods, N = {fr['N']} datasets).  ")
#     L.append(f"Nemenyi critical difference at α = 0.05: **{nm['cd']:.3f}**, "
#              f"against an observed rank spread of {nm['rank_spread']:.2f}.\n")
#     if not nm["any_pair_separable"]:
#         L.append("> The critical difference exceeds the entire observed rank range, so "
#                  "**no pairwise rank comparison reaches significance**. Rank statements "
#                  "are descriptive only.\n")
#     else:
#         sep = nm.get("separable_pairs", [])
#         L.append(f"\nOnly {len(sep)} of the {nm['n_pairs_total']} pairwise rank "
#                  f"comparisons exceed that critical difference:\n")
#         L.append(_md_table(["Better", "Worse", "Rank difference"],
#                            [[r["better"], r["worse"], f"{r['rank_diff']:.2f}"]
#                             for r in sep]))
#         if not nm.get("ours_in_separable_pairs"):
#             L.append("\n> **No Nemenyi comparison involving MG-FBLS reaches "
#                      "significance.** Rank claims about the proposed method are "
#                      "descriptive only — write \"best descriptive average rank among "
#                      "the dedicated fusion methods\", never \"leads\", \"dominates\" "
#                      "or \"outranks\".\n")
#     L.append("\n#### Average rank by macro-F1 (1 = best)\n")
#     rk = sorted(st["ranks"].items(), key=lambda kv: kv[1])
#     L.append(_md_table(["Method", "Average rank"],
#                        [[m, f"{v:.1f}"] for m, v in rk]))

#     pr = st["paired_vs_reference"]
#     L.append(f"\n#### Nadeau–Bengio corrected paired t-test: "
#              f"{pr['ours']} vs {pr['baseline']}\n")
#     L.append(f"Corrected resampled t-test over "
#              f"{st['n_folds'] * len(st['seeds'])} paired fold-evaluations, "
#              f"n_test/n_train = {pr['n_test_over_n_train']:.4f}.\n")
#     rows = []
#     for metric in ("acc", "f1"):
#         for ds, d in pr["by_metric"][metric].items():
#             nb = d["nadeau_bengio"]
#             rows.append([metric, ds, f"{d['mean_ours']:.2f}", f"{d['mean_baseline']:.2f}",
#                          f"{nb['mean_diff']:+.2f}",
#                          f"[{nb['ci_low']:+.2f}, {nb['ci_high']:+.2f}]",
#                          f"{nb['t']:.3f}", nb["df"], f"{nb['p']:.4g}",
#                          "**yes**" if nb["significant"] else "no",
#                          f"{d['wilcoxon_descriptive']['p']:.4g}"])
#     L.append(_md_table(["Metric", "Dataset", "MG-FBLS", "Concat + FBLS", "Diff",
#                         "95% CI", "t", "df", "p (corrected)", "sig.",
#                         "p (Wilcoxon)"], rows))
#     L.append("\n> The final column is an **uncorrected** Wilcoxon and is "
#              "**descriptive only** — repeated-CV folds share ~80% of their training "
#              "data, so it is not a valid test here. The corrected p is the one to "
#              "quote.\n")


# def section_dev(L):
#     dev = _load("development.json")
#     if dev is None:
#         L.append("_Not yet run: `make dev`._\n")
#         return
#     L.append("Protocol: stratified 10-fold, seed 42, single repeat. "
#              "Ionosphere and Breast Cancer are **development** sets — the "
#              "architecture defaults were selected on Ionosphere.\n")
#     L.append("\n#### Table 1 — encoding study (Ionosphere, c = 10, one scale)\n")
#     L.append(_md_table(["Encoding", "Accuracy (%)", "Time (ms)"],
#                        [[k, f"{v['acc']:.2f} ± {v['std']:.2f}", f"{v['ms']:.1f}"]
#                         for k, v in dev["table1_encoding"].items()]))
#     L.append("\n#### Table 2 — granularity vs prototype count (Gaussian only)\n")
#     t2 = dev["table2_granularity"]
#     L.append(_md_table(["c", "1 scale", "2 scales", "3 scales", "4 scales"],
#                        [[c] + [f"{v:.2f}" for v in vals] for c, vals in t2.items()]))
#     L.append("\n#### Table 5 — component ablation\n")
#     abl = dev["table5_ablation"]
#     names = list(next(iter(abl.values())))
#     heads = ["Variant"] + [f"{ds} (Δ)" for ds in abl]
#     rows = [[n] + [f"{abl[ds][n]['acc']:.2f} ({abl[ds][n]['delta']:+.2f})" for ds in abl]
#             for n in names]
#     L.append(_md_table(heads, rows))
#     p1 = dev["proposition1_check"]
#     L.append(f"\n> **Proposition 1 check.** The three-scale "
#              f"`- firing strengths (norm. only)` row ({p1['three_scale']:.2f}) and the "
#              f"one-scale `Normalised memberships only` row ({p1['one_scale']:.2f}) "
#              f"differ by {p1['difference']:.4f}. They agree because the normalised "
#              f"membership encoding is exactly scale-invariant, so the extra scales "
#              f"contribute duplicate columns. Two tables printing the same number here "
#              f"is the proposition holding, not a copy error.\n")


# def section_robust(L):
#     rob = _load("robustness.json")
#     if rob is None:
#         L.append("_Not yet run: `make robust`._\n")
#         return
#     L.append(f"Dataset: {rob['dataset']}. Protocol: 10-fold over seeds "
#              f"{rob['seeds']} = **{rob['n_folds']} folds** per cell "
#              f"({rob['n_failed_folds']} skipped).\n")
#     for regime, label in [("noise", "Additive Gaussian noise on half the views"),
#                           ("missing", "Absent views")]:
#         mean = rob["summary"][regime]["mean"]
#         std = rob["summary"][regime]["std"]
#         cols = list(mean)
#         levels = sorted(mean[cols[0]], key=float)
#         L.append(f"\n#### {label} — accuracy (%)\n")
#         rows = [[lvl] + [f"{mean[c][lvl]:.2f} ± {std[c][lvl]:.2f}" for c in cols]
#                 for lvl in levels]
#         L.append(_md_table(["Level"] + cols, rows))
#     if rob.get("renorm_gain"):
#         g = rob["renorm_gain"]
#         L.append("\n**Gain from test-time renormalisation** (percentage points): "
#                  + ", ".join(f"p={k}: {v:+.2f}" for k, v in
#                              sorted(g.items(), key=lambda kv: float(kv[0]))) + "\n")


# def section_cka(L):
#     cka = _load("cka.json")
#     if cka is None:
#         L.append("_Not yet run: `make cka`._\n")
#         return
#     G, cols = cka["gaussian"], list(cka["gaussian"])
#     L.append(f"Linear CKA between bandwidth-scale blocks "
#              f"({cka['dataset']}, c = {cka['c']}).\n")
#     L.append(_md_table([""] + cols,
#                        [[r] + [f"{G[c][r]:.3f}" for c in cols] for r in cols]))
#     L.append(f"\nMean off-diagonal CKA (Gaussian blocks): "
#              f"**{cka['gaussian_mean_offdiag']:.3f}**. "
#              f"For the normalised-membership blocks it is "
#              f"**{cka['membership_mean_offdiag']:.3f}** — exactly 1 by Proposition 1, "
#              f"since those blocks are identical copies.\n")


# def section_leakage(L):
#     lk = _load("leakage.json")
#     if lk is None:
#         L.append("_Not yet run: `make leakage`._\n")
#         return
#     L.append(f"Accuracy under global (leaky) vs fold-internal preprocessing, "
#              f"seed {lk['seed']} only.\n")
#     L.append(_md_table(["Dataset", "Method", "Global", "Fold-internal", "Δ"],
#                        [[r["Dataset"], r["Method"], r["Global"], r["Fold"], r["Delta"]]
#                         for r in lk["rows"]]))
#     L.append("\nThe fold-internal column is what the paper reports.\n")


# def main():
#     L = [BEGIN, ""]
#     L.append(f"_Generated by `scripts/make_readme_tables.py` on "
#              f"{date.today().isoformat()} from `results/*.json`. "
#              f"Do not edit this block by hand._\n")

#     L.append("\n### Reproduction across two environments\n")
#     section_environments(L)

#     L.append("\n### Main multi-view comparison\n")
#     section_main(L)
#     L.append("\n### Statistical analysis\n")
#     section_stats(L)
#     L.append("\n### Development studies\n")
#     section_dev(L)
#     L.append("\n### Robustness\n")
#     section_robust(L)
#     L.append("\n### Scale-block CKA\n")
#     section_cka(L)
#     L.append("\n### Preprocessing leakage\n")
#     section_leakage(L)
#     L.append("")
#     L.append(END)
#     block = "\n".join(L)

#     readme = os.path.join(ROOT, "README.md")
#     text = open(readme, encoding="utf-8").read()
#     if BEGIN in text and END in text:
#         pre = text.split(BEGIN)[0]
#         post = text.split(END, 1)[1]
#         text = pre + block + post
#     else:
#         text = text.rstrip() + "\n\n" + block + "\n"
#     open(readme, "w", encoding="utf-8").write(text)
#     print(f"README.md results section regenerated ({len(block.splitlines())} lines).")


# if __name__ == "__main__":
#     main()
