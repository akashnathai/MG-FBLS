
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, t as student_t, wilcoxon

__all__ = ["Q05", "average_ranks", "friedman", "nemenyi_cd",
           "nadeau_bengio_ttest", "wilcoxon_descriptive"]

# Nemenyi critical values q_alpha at alpha = 0.05, for k = 2..25.
# Source: Demsar (2006), "Statistical Comparisons of Classifiers over Multiple
# Data Sets", JMLR 7:1-30, Table 5, and its standard extension.
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
       9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354,
       15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544,
       21: 3.569, 22: 3.593, 23: 3.616, 24: 3.638, 25: 3.659}


def average_ranks(matrix, datasets, methods):
    # """Average rank per method over dataset-level means (1 = best)."""
    ranks = pd.DataFrame(matrix, index=datasets, columns=methods).rank(
        axis=1, ascending=False)
    return ranks, ranks.mean()


def friedman(matrix):
    """Friedman omnibus test over dataset-level mean scores.

    ``matrix`` is (N datasets) x (k methods).  Note that the chi-square
    approximation is unreliable for small N; with N=5 datasets it should be read
    as indicative only.
    """
    stat, p = friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])
    return float(stat), float(p)


def nemenyi_cd(k, n, alpha=0.05):
    """Nemenyi critical difference: q_alpha * sqrt(k(k+1)/6N).

    Demsar (2006), Table 5.  Two methods differ significantly only if their
    average ranks differ by more than this.
    """
    if alpha != 0.05:
        raise ValueError("only alpha=0.05 is tabulated here")
    q = Q05[min(int(k), 25)]
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def nadeau_bengio_ttest(a, b, n_train, n_test, alpha=0.05):

    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must match: {a.shape} vs {b.shape}")
    mask = np.isfinite(a) & np.isfinite(b)
    n_dropped = int((~mask).sum())
    d = a[mask] - b[mask]
    n = d.size
    if n < 2:
        raise ValueError("need at least 2 paired evaluations")

    mean_d = float(d.mean())
    var_d = float(d.var(ddof=1))
    corr = (1.0 / n) + (float(n_test) / float(n_train))
    se = np.sqrt(corr * var_d)
    df = n - 1
    if se == 0:
        tstat = np.inf if mean_d != 0 else 0.0
        p = 0.0 if mean_d != 0 else 1.0
    else:
        tstat = mean_d / se
        p = float(2 * student_t.sf(abs(tstat), df))
    tcrit = float(student_t.ppf(1 - alpha / 2, df))
    return dict(t=float(tstat), p=float(p), df=int(df), n=int(n),
                mean_diff=mean_d, sd_diff=float(np.sqrt(var_d)),
                se_corrected=float(se),
                ci_low=float(mean_d - tcrit * se),
                ci_high=float(mean_d + tcrit * se),
                alpha=alpha, correction=float(n_test) / float(n_train),
                n_dropped=n_dropped,
                significant=bool(p < alpha))


def wilcoxon_descriptive(a, b):

    a = np.asarray(a, float)
    b = np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    d = a[mask] - b[mask]
    if np.allclose(d, 0):
        return dict(stat=float("nan"), p=1.0, n=int(d.size),
                    note="all differences zero", descriptive_only=True)
    stat, p = wilcoxon(a[mask], b[mask])
    return dict(stat=float(stat), p=float(p), n=int(d.size),
                descriptive_only=True,
                note="NOT VALID for repeated CV (folds are dependent); descriptive only")
