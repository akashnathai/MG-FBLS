
import time

import numpy as np
import scipy.linalg as _sla
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold

from config import FCM_ITERS, FCM_M, FCM_TOL, LAM_GRID, SEED

__all__ = ["_cdist2", "_safe_svd", "svd_driver_counts", "reset_svd_driver_counts",
           "RidgeLOO", "_fcm", "FuzzyPrototypeLayer", "MGFBLS", "MVMGFBLS",
           "GlobalFCM_MGFBLS"]


def _cdist2(A, B):

    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :]
                      - 2.0 * (A @ B.T), 0.0)



_SVD_FALLBACK = {"gesdd": 0, "gesvd": 0, "gram": 0}


def svd_driver_counts():

    return dict(_SVD_FALLBACK)


def reset_svd_driver_counts():
    for k in _SVD_FALLBACK:
        _SVD_FALLBACK[k] = 0


def _safe_svd(A):

    A = np.ascontiguousarray(np.asarray(A, dtype=np.float64))
    if not np.all(np.isfinite(A)):
        A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        out = np.linalg.svd(A, full_matrices=False)
        _SVD_FALLBACK["gesdd"] += 1
        return out
    except np.linalg.LinAlgError:
        pass
    try:
        out = _sla.svd(A, full_matrices=False, lapack_driver="gesvd")
        _SVD_FALLBACK["gesvd"] += 1
        return out
    except Exception:
        pass
    # Last resort: eigendecomposition of the smaller Gram matrix, rank-truncated.
    n, m = A.shape
    _SVD_FALLBACK["gram"] += 1
    if m <= n:
        G = A.T @ A
        G = (G + G.T) / 2.0
        w, V = np.linalg.eigh(G)
        o = np.argsort(w)[::-1]
        w = np.maximum(w[o], 0.0)
        V = V[:, o]
        s = np.sqrt(w)
        keep = s > (max(n, m) * np.finfo(np.float64).eps * (s[0] if s.size else 1.0))
        s, V = s[keep], V[:, keep]
        U = A @ (V / s[None, :])
        return U, s, V.T
    G = A @ A.T
    G = (G + G.T) / 2.0
    w, U = np.linalg.eigh(G)
    o = np.argsort(w)[::-1]
    w = np.maximum(w[o], 0.0)
    U = U[:, o]
    s = np.sqrt(w)
    keep = s > (max(n, m) * np.finfo(np.float64).eps * (s[0] if s.size else 1.0))
    s, U = s[keep], U[:, keep]
    Vt = (U / s[None, :]).T @ A
    return U, s, Vt


class RidgeLOO:

    def __init__(self, lams=None, lev_tol=1e-6, max_bad_frac=0.01):
        self.lams = LAM_GRID if lams is None else np.asarray(lams)
        self.lev_tol, self.max_bad_frac = lev_tol, max_bad_frac

    def fit(self, A, Y):
        U, s, Vt = _safe_svd(A)          # DEFECT (1): robust from the start
        UtY = U.T @ Y
        s2 = s ** 2
        U2 = U ** 2
        best, self.lam_, self.n_invalid_ = np.inf, float(self.lams[-1]), 0
        for lam in self.lams:
            f = s2 / (s2 + lam)
            den = 1.0 - (U2 @ f)
            if (den < self.lev_tol).mean() > self.max_bad_frac:
                self.n_invalid_ += 1
                continue
            r = (Y - U @ (f[:, None] * UtY)) / np.maximum(den, self.lev_tol)[:, None]
            e = float((r ** 2).mean())
            if e < best:
                best, self.lam_ = e, float(lam)
        self.loo_ = best if np.isfinite(best) else np.nan
        self.all_invalid_ = not np.isfinite(best)
        d = s / (s2 + self.lam_)
        self.W = (Vt.T * d[None, :]) @ UtY
        return self


def _fcm(X, c, m=FCM_M, iters=FCM_ITERS, tol=FCM_TOL, seed=0, w=None):

    n, d = X.shape
    c = int(min(c, max(1, n)))
    rng = np.random.RandomState(seed)
    C = np.empty((c, d))
    C[0] = X[rng.randint(n)]
    for k in range(1, c):
        dd = np.min(np.stack([((X - C[j]) ** 2).sum(1) for j in range(k)]), 0)
        t = dd.sum()
        C[k] = X[rng.choice(n, p=dd / t)] if t > 1e-12 else X[rng.randint(n)]
    p = 1.0 / (m - 1.0)
    for _ in range(iters):
        D = np.maximum(_cdist2(X, C), 1e-12)
        U = D ** (-p)
        U /= U.sum(1, keepdims=True)
        Um = U ** m
        if w is not None:
            Um = Um * w[:, None]
        Cn = (Um.T @ X) / np.maximum(Um.sum(0)[:, None], 1e-12)
        if np.abs(Cn - C).max() < tol:
            C = Cn
            break
        C = Cn
    return C


class FuzzyPrototypeLayer:


    def __init__(self, c=10, m=FCM_M, seed=0, sigma_scale=1.0, global_sigma=False):
        self.c, self.m, self.seed = c, m, seed
        self.ss, self.gs = sigma_scale, global_sigma

    def fit(self, X, y, w=None):
        Cs, own = [], []
        for k in np.unique(y):
            idx = np.where(y == k)[0]
            Ck = _fcm(X[idx], int(min(self.c, max(1, len(idx)))), self.m,
                      seed=self.seed + 17 * int(k), w=None if w is None else w[idx])
            Cs.append(Ck)
            own += [k] * len(Ck)
        self.C = np.vstack(Cs)
        self.owner = np.array(own)
        D = np.sqrt(np.maximum(_cdist2(X, self.C), 1e-12))
        q = max(2, int(np.ceil(len(X) / 10)))
        self.sig = np.maximum(self.ss * np.sort(D, axis=0)[:q].mean(0), 1e-6)
        if self.gs:
            self.sig = np.full_like(self.sig, float(self.sig.mean()))
        self.q_ = q
        return self

    @property
    def n_out(self):
        return len(self.C)


class MGFBLS:


    def __init__(self, c=10, scales=(0.5, 1.0, 2.0), m=FCM_M, use_norm=False,
                 use_gauss=True, n_enh=0, sigma_scale=1.0, global_sigma=False,
                 seed=SEED):
        self.c, self.scales, self.m = c, scales, m
        self.use_norm, self.use_gauss = use_norm, use_gauss
        self.n_enh, self.ss, self.gs, self.seed = n_enh, sigma_scale, global_sigma, seed

    def _phi(self, Xs):
        D = np.maximum(_cdist2(Xs, self.fp.C), 1e-12)
        B = []
        for s in self.scales:
            Dz = D / ((s * self.fp.sig) ** 2)[None, :]
            if self.use_gauss:
                B.append(np.exp(-0.5 * Dz))
            if self.use_norm:
                U = Dz ** (-1 / (self.m - 1))
                B.append(U / np.maximum(U.sum(1, keepdims=True), 1e-12))
        H = np.hstack([Xs] + B)
        if self.n_enh:
            H = np.hstack([H, np.tanh(H @ self.We + self.be)])
        return H

    def fit(self, X, y):
        t0 = time.time()
        self.le = LabelEncoder()
        ye = self.le.fit_transform(y)
        self.K = len(np.unique(ye))
        self.sc = StandardScaler()
        Xs = self.sc.fit_transform(X)          # standardise inside fit (fold-internal)
        self.fp = FuzzyPrototypeLayer(self.c, self.m, self.seed, self.ss, self.gs).fit(Xs, ye)
        if self.n_enh:
            nb = (Xs.shape[1] + len(self.scales)
                  * (int(self.use_gauss) + int(self.use_norm)) * self.fp.n_out)
            rs = np.random.RandomState(self.seed + 13)
            self.We = rs.randn(nb, self.n_enh) * np.sqrt(2 / nb)
            self.be = rs.randn(1, self.n_enh) * .01
        H = self._phi(Xs)
        self.r = RidgeLOO().fit(H, np.eye(self.K)[ye])
        self.train_time = time.time() - t0
        self.H_dim, self.lam_ = H.shape[1], self.r.lam_
        self.n_proto_, self.n_invalid_lam_ = self.fp.n_out, self.r.n_invalid_
        return self

    def transform(self, X):
        return self._phi(self.sc.transform(X))

    def decision_function(self, X):
        return self.transform(X) @ self.r.W

    def predict(self, X):
        return self.le.inverse_transform(self.decision_function(X).argmax(1))


class GlobalFCM_MGFBLS(MGFBLS):


    def fit(self, X, y):
        t0 = time.time()
        self.le = LabelEncoder()
        ye = self.le.fit_transform(y)
        self.K = len(np.unique(ye))
        self.sc = StandardScaler()
        Xs = self.sc.fit_transform(X)

        class _P:
            pass

        fp = _P()
        fp.C = _fcm(Xs, self.c * self.K, self.m, seed=self.seed)
        D = np.sqrt(np.maximum(_cdist2(Xs, fp.C), 1e-12))
        q = max(2, int(np.ceil(len(Xs) / 10)))
        fp.sig = np.maximum(np.sort(D, axis=0)[:q].mean(0), 1e-6)
        fp.n_out = len(fp.C)
        self.fp = fp
        H = self._phi(Xs)
        self.r = RidgeLOO().fit(H, np.eye(self.K)[ye])
        self.train_time = time.time() - t0
        self.H_dim = H.shape[1]
        return self


class MVMGFBLS:


    def __init__(self, hp=None, use_stack=False, n_oof=5, seed=SEED,
                 renorm=True, intercept=True):
        self.hp = hp or {}
        self.use_stack = use_stack
        self.n_oof, self.seed = n_oof, seed
        self.renorm, self.intercept = renorm, intercept

    def fit(self, views, y):
        t0 = time.time()
        self.le = LabelEncoder()
        ye = self.le.fit_transform(y)
        K = len(np.unique(ye))
        Y = np.eye(K)[ye]
        n = len(ye)
        self.V = len(views)
        self.models, Hs, Ss = [], [], []
        mn = np.bincount(ye).min()
        nspl = int(min(self.n_oof, mn)) if mn >= 2 else 0
        for v, Xv in enumerate(views):
            m = MGFBLS(seed=self.seed + 100 * v, **self.hp).fit(Xv, ye)
            self.models.append(m)
            Hs.append(m.transform(Xv))
            if self.use_stack and nspl >= 2:
                S = np.zeros((n, K))
                for tr, te in StratifiedKFold(nspl, shuffle=True,
                                              random_state=self.seed).split(Xv, ye):
                    S[te] = MGFBLS(seed=self.seed + 100 * v,
                                   **self.hp).fit(Xv[tr], ye[tr]).decision_function(Xv[te])
                Ss.append(S)
        self.bn = [np.linalg.norm(H) / np.sqrt(H.shape[0]) + 1e-8 for H in Hs]
        blocks = [H / b for H, b in zip(Hs, self.bn)]
        if Ss:
            Soof = np.hstack(Ss)
            Sinf = np.hstack([m.decision_function(Xv)
                              for m, Xv in zip(self.models, views)])
            self.sn_fit = np.linalg.norm(Soof) / np.sqrt(n) + 1e-8
            self.sn_test = np.linalg.norm(Sinf) / np.sqrt(n) + 1e-8
            blocks.append(Soof / self.sn_fit)
        else:
            self.sn_fit = self.sn_test = None
        Hall = np.hstack(blocks)
        if self.intercept:
            Hall = np.hstack([Hall, np.ones((n, 1))])
        self.r = RidgeLOO().fit(Hall, Y)
        self.train_time = time.time() - t0
        self.H_dim, self.n_train_ = Hall.shape[1], n
        self.wide_ = Hall.shape[1] > n
        self.n_invalid_lam_ = self.r.n_invalid_
        return self

    def transform(self, views, mask=None):
        Hs = [self.models[v].transform(Xv) / self.bn[v] for v, Xv in enumerate(views)]
        if mask is not None:
            Hs = [H * mask[:, v:v + 1] for v, H in enumerate(Hs)]
        B = np.hstack(Hs)
        if mask is not None and self.renorm:
            avail = np.maximum(mask.sum(1), 1)
            B = B * np.sqrt(self.V / avail)[:, None]
        if self.sn_test is not None:
            S = np.hstack([self.models[v].decision_function(Xv)
                           for v, Xv in enumerate(views)])
            if mask is not None:
                K = S.shape[1] // self.V
                S = np.hstack([S[:, v * K:(v + 1) * K] * mask[:, v:v + 1]
                               for v in range(self.V)])
            B = np.hstack([B, S / self.sn_test])
        if self.intercept:
            B = np.hstack([B, np.ones((len(B), 1))])   # never rescaled
        return B

    def predict(self, views, mask=None):
        return self.le.inverse_transform((self.transform(views, mask) @ self.r.W).argmax(1))
