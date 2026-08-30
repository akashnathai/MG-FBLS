
import json
import os
import sys

sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from config import FIGURES_DIR, RESULTS_DIR, ensure_dirs

CAT = ["#0072B2", "#D55E00", "#009E73", "#8E63C8"]
MARKERS = ["o", "s", "^", "D"]
LINESTYLES = ["-", "--", "-.", ":"]
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#d8d8d8"
OURS_COLOUR = "#D55E00"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 300, "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
})


def _save(fig, stem):
    ensure_dirs()
    for ext in ("pdf", "png"):
        path = os.path.join(FIGURES_DIR, f"{stem}.{ext}")
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote figures/{stem}.pdf (+ .png)")


def _load(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        print(f"  SKIP -- missing results/{name}")
        return None
    return json.load(open(path))


def _place_labels(fig, ax, items):

    renderer = fig.canvas.get_renderer()
    candidates = [(7, 4), (7, -9), (-7, 4), (-7, -9), (7, 13), (7, -18),
                  (-7, 13), (-7, -18), (0, 17), (0, -22), (18, 6), (-18, 6),
                  (26, -14), (-26, -14), (0, 30), (0, -34)]
    placed = []
    # place the most crowded points first, so they get the roomy slots
    xs = np.array([np.log10(i[0]) for i in items])
    ys = np.array([i[1] for i in items])
    xr = max(np.ptp(xs), 1e-9)
    yr = max(np.ptp(ys), 1e-9)
    crowding = [((np.abs(xs - xs[k]) / xr < 0.08)
                 & (np.abs(ys - ys[k]) / yr < 0.08)).sum() for k in range(len(items))]
    order = np.argsort(-np.array(crowding))

    for k in order:
        x, y, text, bold = items[k]
        best = None
        for dx, dy in candidates:
            ann = ax.annotate(
                text, (x, y), fontsize=7.2, xytext=(dx, dy),
                textcoords="offset points",
                ha="right" if dx < 0 else "left",
                va="center",
                fontweight="bold" if bold else "normal",
                color=INK if bold else MUTED, zorder=4)
            fig.canvas.draw_idle()
            bb = ann.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(bb.overlaps(p) for p in placed):
                best = (ann, bb, dx, dy)
                break
            ann.remove()
        if best is None:                      # nothing clear: keep the last try
            ann = ax.annotate(
                text, (x, y), fontsize=7.2, xytext=candidates[-1],
                textcoords="offset points", ha="left", va="center",
                fontweight="bold" if bold else "normal",
                color=INK if bold else MUTED, zorder=4)
            best = (ann, ann.get_window_extent(renderer), *candidates[-1])
        ann, bb, dx, dy = best
        placed.append(bb)
        if abs(dx) > 12 or abs(dy) > 14:      # far label: draw a leader
            ann.set_arrowprops = None
            ann.arrow_patch = None
            ann.set_annotation_clip(True)
            ax.annotate("", (x, y), xytext=(dx, dy), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.7,
                                        shrinkA=0, shrinkB=3), zorder=2)


def fig_rank_vs_cost():
    """Average rank by macro-F1 against geometric-mean training cost."""
    main = _load("mv_main.json")
    stats = _load("stats.json")
    if main is None or stats is None:
        return
    res, methods, datasets = main["results"], main["methods"], main["datasets"]
    avg = stats["ranks"]

    fig, ax = plt.subplots(figsize=(9, 6.2))
    items = []
    for m in methods:
        x = np.exp(np.nanmean([np.log(max(np.nanmean(res[d][m]["fit"]), 1e-4))
                               for d in datasets]))
        ours = "MG-FBLS" in m
        ax.scatter(x, avg[m], s=230 if ours else 62,
                   marker="*" if ours else "o",
                   c=OURS_COLOUR if ours else CAT[0],
                   edgecolors="white", linewidths=0.8, zorder=3)
        items.append((x, avg[m], m, ours))

    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("geometric-mean training time per fold (s, log scale)")
    ax.set_ylabel("average rank by macro-F1 (1 = best)")
    ax.set_title("Accuracy-cost trade-off across five multi-view benchmarks",
                 fontsize=10, pad=10)
    ax.grid(alpha=.5, linewidth=.6)
    ax.margins(x=0.22, y=0.10)
    fig.canvas.draw()
    _place_labels(fig, ax, items)
    _save(fig, "fig2_rank_vs_cost")


def _degradation_panel(ax, mean, std, methods, xlabel, title):
    for i, m in enumerate(methods):
        if m not in mean:
            continue
        x = np.array(list(mean.index), float)
        y = mean[m].values
        e = std[m].values if m in std else np.zeros_like(y)
        ax.plot(x, y, color=CAT[i % len(CAT)], marker=MARKERS[i % len(MARKERS)],
                linestyle=LINESTYLES[i % len(LINESTYLES)], linewidth=2,
                markersize=6, markeredgecolor="white", markeredgewidth=0.8,
                label=m, zorder=3)
        ax.fill_between(x, y - e, y + e, color=CAT[i % len(CAT)], alpha=0.12,
                        linewidth=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("accuracy (%)")
    ax.set_title(title, fontsize=10, pad=8)
    ax.grid(alpha=.5, linewidth=.6)
    ax.legend(fontsize=8)


def fig_robustness():
    path = os.path.join(RESULTS_DIR, "robustness.csv")
    if not os.path.exists(path):
        print("  SKIP -- missing results/robustness.csv")
        return
    ROB = pd.read_csv(path)
    for reg, xlabel, title, order, stem in [
        ("noise", "noise level $\\sigma$ (multiples of view std)",
         "Additive Gaussian corruption of half the views",
         ["MG-FBLS", "Concat + SVM-RBF", "Best single view"],
         "fig3_robustness_noise"),
        ("missing", "probability a view is absent",
         "Absent views, with and without test-time renormalisation",
         ["MG-FBLS (no renorm)", "MG-FBLS + renorm", "Concat + SVM-RBF"],
         "fig4_robustness_missing"),
    ]:
        sub = ROB[ROB.regime == reg]
        if sub.empty:
            continue
        mean = sub.pivot_table(index="level", columns="method", values="acc", aggfunc="mean")
        std = sub.pivot_table(index="level", columns="method", values="acc", aggfunc="std")
        order = [m for m in order if m in mean.columns]
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        _degradation_panel(ax, mean, std, order, xlabel, title)
        _save(fig, stem)


def fig_cka():
    cka = _load("cka.json")
    if cka is None:
        return
    # sequential, one hue, light -> dark (magnitude); never a rainbow
    ramp = LinearSegmentedColormap.from_list("seq", ["#eef4fa", "#0072B2", "#053c5e"])
    for key, stem, title in [
        ("gaussian", "fig5_cka_gaussian",
         "Linear CKA between Gaussian bandwidth-scale blocks"),
        ("membership", "fig6_cka_membership",
         "Linear CKA between normalised-membership blocks"),
    ]:
        C = pd.DataFrame(cka[key])
        C = C.loc[list(C.columns), list(C.columns)].astype(float)
        fig, ax = plt.subplots(figsize=(4.3, 3.7))
        im = ax.imshow(C.values, cmap=ramp, vmin=0, vmax=1)
        ax.set_xticks(range(len(C)), C.columns)
        ax.set_yticks(range(len(C)), C.index)
        for i in range(len(C)):
            for j in range(len(C)):
                v = C.values[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.5,
                        color="white" if v > 0.68 else INK)
        ax.set_title(title, fontsize=9.5, pad=9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        fig.colorbar(im, ax=ax, shrink=0.82, label="CKA")
        _save(fig, stem)


def fig_ablation():
    dev = _load("development.json")
    if dev is None:
        return
    abl = dev["table5_ablation"]
    datasets = list(abl)
    names = list(abl[datasets[0]])
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ypos = np.arange(len(names))
    h = 0.38
    for i, ds in enumerate(datasets):
        vals = [abl[ds][n]["delta"] for n in names]
        ax.barh(ypos + (i - 0.5) * h, vals, height=h * 0.92,
                color=CAT[i % len(CAT)], label=ds, zorder=3)
    ax.set_yticks(ypos, names, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("accuracy change vs MG-FBLS (full), percentage points")
    ax.set_title("Component ablation on the development datasets",
                 fontsize=10, pad=9)
    ax.grid(axis="x", alpha=.5, linewidth=.6)
    ax.legend(fontsize=8)
    _save(fig, "fig7_ablation")


def main():
    ensure_dirs()
    print("Building figures from results/ ...")
    fig_rank_vs_cost()
    fig_robustness()
    fig_cka()
    fig_ablation()
    print("done.")


if __name__ == "__main__":
    main()
