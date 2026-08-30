
import json
import os
import sys

sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import RESULTS_DIR, SEED, ensure_dirs
from core import FuzzyPrototypeLayer, _cdist2
from data import load_development

SCALES = (0.5, 1.0, 2.0)


def linear_cka(A, B):
    """Linear centred kernel alignment between two feature blocks."""
    A = A - A.mean(0)
    B = B - B.mean(0)
    num = np.linalg.norm(A.T @ B, "fro") ** 2
    den = np.linalg.norm(A.T @ A, "fro") * np.linalg.norm(B.T @ B, "fro")
    return float(num / max(den, 1e-12))


def main():
    ensure_dirs()
    Xi, yi = load_development()["Ionosphere"]
    Xs = StandardScaler().fit_transform(Xi)
    fp = FuzzyPrototypeLayer(c=10, seed=SEED).fit(Xs, yi)
    D = np.maximum(_cdist2(Xs, fp.C), 1e-12)

    gauss = {f"s={s}": np.exp(-0.5 * D / ((s * fp.sig) ** 2)[None, :]) for s in SCALES}
    C = pd.DataFrame(index=list(gauss), columns=list(gauss), dtype=float)
    for a in gauss:
        for b in gauss:
            C.loc[a, b] = linear_cka(gauss[a], gauss[b])

    print("Linear CKA between GAUSSIAN bandwidth-scale blocks (Ionosphere, c=10)\n")
    print(C.round(3).to_string())
    off = [C.loc[a, b] for i, a in enumerate(gauss) for b in list(gauss)[i + 1:]]
    mean_off = float(np.mean(off))
    print(f"\nmean off-diagonal CKA = {mean_off:.3f}")
    print("-> Low values support 'genuinely complementary'.  Above ~0.9 the word")
    print("   'genuinely' must go and the mechanism needs a different account.")

    # The membership encoding, by contrast, is scale-invariant (Proposition 1),
    # so its blocks are identical and their CKA is exactly 1.
    memb = {}
    for s in SCALES:
        Dz = D / ((s * fp.sig) ** 2)[None, :]
        U = Dz ** (-1.0 / (2.0 - 1.0))
        memb[f"s={s}"] = U / np.maximum(U.sum(1, keepdims=True), 1e-12)
    Cm = pd.DataFrame(index=list(memb), columns=list(memb), dtype=float)
    for a in memb:
        for b in memb:
            Cm.loc[a, b] = linear_cka(memb[a], memb[b])
    off_m = [Cm.loc[a, b] for i, a in enumerate(memb) for b in list(memb)[i + 1:]]
    mean_off_m = float(np.mean(off_m))

    print("\n\nSame table for the NORMALISED MEMBERSHIP blocks\n")
    print(Cm.round(3).to_string())
    print(f"\nmean off-diagonal CKA = {mean_off_m:.3f}")
    print("-> Exactly 1.000 by Proposition 1: the membership encoding is invariant")
    print("   to the bandwidth scale, so these blocks are identical copies and")
    print("   multi-granularity contributes nothing through them.  All of the")
    print("   granularity effect comes from the Gaussian firing strengths.")

    C.to_csv(os.path.join(RESULTS_DIR, "cka_scales.csv"))
    Cm.to_csv(os.path.join(RESULTS_DIR, "cka_scales_membership.csv"))
    with open(os.path.join(RESULTS_DIR, "cka.json"), "w") as f:
        json.dump(dict(scales=list(SCALES), dataset="Ionosphere", c=10,
                       gaussian=C.to_dict(), gaussian_mean_offdiag=mean_off,
                       membership=Cm.to_dict(), membership_mean_offdiag=mean_off_m),
                  f, indent=1)
    print(f"\nwrote {RESULTS_DIR}/cka_scales.csv and cka.json")


if __name__ == "__main__":
    main()
