
import json
import os
import sys

sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

import numpy as np

from config import RESULTS_DIR, SEED, ensure_dirs
from core import GlobalFCM_MGFBLS, MGFBLS
from data import load_development
from evaluation import sv_eval

SCALESETS = [(1.0,), (0.7, 1.5), (0.5, 1.0, 2.0), (0.35, 0.7, 1.4, 2.8)]
S3 = (0.5, 1.0, 2.0)

ABLATION = {
    "MG-FBLS (full)":
        lambda: MGFBLS(c=10, scales=S3),
    "- multi-granularity (1 scale)":
        lambda: MGFBLS(c=10, scales=(1.0,)),
    "- class-conditional (global FCM)":
        lambda: GlobalFCM_MGFBLS(c=10, scales=S3),
    # Keeps THREE scales.  Because the normalised membership encoding is exactly
    # scale-invariant (Proposition 1), this row is mathematically identical to the
    # one-scale memberships-only row of Table 1 -- the two numbers agreeing is a
    # consequence of the proposition, NOT a copy error between tables.
    "- firing strengths (norm. only)":
        lambda: MGFBLS(c=10, scales=S3, use_gauss=False, use_norm=True),
    # The TRUE adaptive-bandwidth ablation: one shared sigma.
    "- adaptive bandwidth (global sig)":
        lambda: MGFBLS(c=10, scales=S3, global_sigma=True),
    # An eta sensitivity probe -- it keeps per-prototype adaptivity and only
    # rescales it.  Do not label this row "- adaptive bandwidth".
    "  bandwidth scale eta = 3":
        lambda: MGFBLS(c=10, scales=S3, sigma_scale=3.0),
    "+ normalised memberships too":
        lambda: MGFBLS(c=10, scales=S3, use_norm=True),
    "+ enhancement nodes (E=100)":
        lambda: MGFBLS(c=10, scales=S3, n_enh=100),
}


def main():
    ensure_dirs()
    dev = load_development()
    Xi, yi = dev["Ionosphere"]
    out = {}

    # ---------------- Table 1: encoding study ------------------------------
    print("TABLE 1 -- encoding study on Ionosphere (c=10, ONE bandwidth scale)\n")
    t1 = {}
    for name, kw in [("Normalised memberships only", dict(use_gauss=False, use_norm=True)),
                     ("Gaussian firing strengths only", dict(use_gauss=True, use_norm=False)),
                     ("Both", dict(use_gauss=True, use_norm=True))]:
        a, f, t = sv_eval(lambda kw=kw: MGFBLS(c=10, scales=(1.0,), **kw), Xi, yi)
        t1[name] = dict(acc=a.mean(), std=a.std(), f1=f.mean(), ms=t.mean() * 1000)
        print(f"  {name:32s} {a.mean():6.2f} +- {a.std():4.2f}   ({t.mean() * 1000:6.1f} ms)")
    if t1["Both"]["ms"] < t1["Normalised memberships only"]["ms"]:
        print("\n  !! 'Both' timed FASTER than 'memberships only', which is impossible;")
        print("     it computes a strict superset of the work.  Re-time on a quiet machine.")
    out["table1_encoding"] = t1

    # ---------------- Table 2: granularity vs prototype count --------------
    print("\n\nTABLE 2 -- granularity substitutes for prototype count (Gaussian only)\n")
    print(f"  {'':8s}" + "".join(f"{k} scale".rjust(12) for k in (1, 2, 3, 4)))
    t2 = {}
    for c in (5, 10, 25, 40):
        row = [sv_eval(lambda c=c, s=s: MGFBLS(c=c, scales=s, use_norm=False),
                       Xi, yi)[0].mean() for s in SCALESETS]
        t2[c] = row
        print(f"  c={c:<6d}" + "".join(f"{v:11.2f} " for v in row))
    out["table2_granularity"] = {str(k): v for k, v in t2.items()}

    K = len(np.unique(yi))
    w3, w1 = 3 * 10 * K, 1 * 40 * K
    print(f"\n  3 scales @ c=10 -> {t2[10][2]:.2f}   |   1 scale @ c=40 -> {t2[40][0]:.2f}")
    print(f"  prototypes: {10 * K} vs {40 * K}  -> a QUARTER (75% fewer)")
    print(f"  activation width: {w3} vs {w1}  -> {100 * w3 / w1:.0f}% of the width")
    print("  -> State BOTH.  'a quarter of the parameters' is ambiguous and")
    print("     '25% fewer prototypes' is arithmetically wrong (it is 75% fewer).")

    # ---------------- Table 5: component ablation --------------------------
    print("\n\nTABLE 5 -- component ablation on the DEVELOPMENT datasets\n")
    abl = {}
    for dname, (X, y) in dev.items():
        print(f"--- {dname} ---")
        base = None
        abl[dname] = {}
        for name, mk in ABLATION.items():
            a, f, t = sv_eval(mk, X, y)
            if base is None:
                base = a.mean()
            abl[dname][name] = dict(acc=a.mean(), std=a.std(), delta=a.mean() - base,
                                    f1=f.mean())
            print(f"  {name:36s} {a.mean():6.2f} +- {a.std():4.2f}   "
                  f"D={a.mean() - base:+6.2f}")
        print()
    out["table5_ablation"] = abl

    # The Proposition 1 consequence, checked numerically rather than asserted.
    ion = abl["Ionosphere"]
    lhs = ion["- firing strengths (norm. only)"]["acc"]
    rhs = t1["Normalised memberships only"]["acc"]
    print("PROPOSITION 1 CHECK")
    print(f"  Table 5 '- firing strengths (norm. only)', 3 scales : {lhs:.2f}")
    print(f"  Table 1 'Normalised memberships only',    1 scale  : {rhs:.2f}")
    print(f"  difference = {abs(lhs - rhs):.4f}")
    print("  -> These MUST agree.  The normalised membership encoding is exactly")
    print("     invariant to the bandwidth scale, so the extra scales contribute")
    print("     bitwise-identical duplicate columns.  Two tables reporting the same")
    print("     number here is the proposition holding, not a copy error.")
    out["proposition1_check"] = dict(three_scale=lhs, one_scale=rhs,
                                     difference=abs(lhs - rhs))

    with open(os.path.join(RESULTS_DIR, "development.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"\nwrote {RESULTS_DIR}/development.json")


if __name__ == "__main__":
    main()
