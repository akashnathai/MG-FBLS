
import time

import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from config import FCM_M, SEED
from core import RidgeLOO, _cdist2, _fcm

__all__ = ["ConcatWrap", "BestSingleView", "CCASVM", "StandardBLS",
           "FBLS", "EFBLS", "RSMBLS"]


class ConcatWrap:
    """Fit any single-view estimator on the horizontally concatenated views."""

    def __init__(self, mk):
        self.mk = mk

    def fit(self, views, y):
        t0 = time.time()
        self.m = self.mk().fit(np.hstack(views), y)
        self.train_time = time.time() - t0
        return self

    def predict(self, views):
        return self.m.predict(np.hstack(views))


class BestSingleView:


    def __init__(self, cv=3, seed=SEED):
        self.cv, self.seed = cv, seed

    def fit(self, views, y):
        t0 = time.time()
        ye = LabelEncoder().fit_transform(y)
        k = int(max(2, min(self.cv, np.bincount(ye).min())))
        cvs = StratifiedKFold(k, shuffle=True, random_state=self.seed)
        self.scores_ = [cross_val_score(SVC(kernel="rbf", C=10), v, y, cv=cvs).mean()
                        for v in views]
        self.best = int(np.argmax(self.scores_))
        self.m = SVC(kernel="rbf", C=10).fit(views[self.best], y)
        self.train_time = time.time() - t0
        return self

    def predict(self, views):
        return self.m.predict(views[self.best])


class CCASVM:
    """Pairwise CCA projection of consecutive views, then an RBF SVM."""

    def __init__(self, k=20):
        self.k = k

    def _z(self, views, fit=False):
        Z = []
        for i in range(len(views) - 1):
            kk = min(self.k, views[i].shape[1], views[i + 1].shape[1], len(views[i]) - 1)
            if fit:
                self.cs.append(CCA(n_components=kk, max_iter=500).fit(views[i], views[i + 1]))
            a, b = self.cs[i].transform(views[i], views[i + 1])
            Z += [a, b]
        return np.hstack(Z)

    def fit(self, views, y):
        t0 = time.time()
        self.cs = []
        self.clf = SVC(kernel="rbf", C=10).fit(self._z(views, True), y)
        self.train_time = time.time() - t0
        return self

    def predict(self, views):
        return self.clf.predict(self._z(views))


class StandardBLS:


    def __init__(self, n_feat=80, n_enh=150, seed=SEED):
        self.n_feat, self.n_enh, self.seed = n_feat, n_enh, seed

    def _H(self, Xs):
        Zf = np.tanh(Xs @ self.Wf + self.bf)
        return np.hstack([Xs, Zf, np.tanh(Zf @ self.We + self.be)])

    def fit(self, X, y):
        t0 = time.time()
        rs = np.random.RandomState(self.seed)
        self.le = LabelEncoder()
        ye = self.le.fit_transform(y)
        K = len(np.unique(ye))
        self.sc = StandardScaler()
        Xs = self.sc.fit_transform(X)
        self.Wf = rs.randn(Xs.shape[1], self.n_feat) * np.sqrt(2 / Xs.shape[1])
        self.bf = rs.randn(1, self.n_feat) * .01
        self.We = rs.randn(self.n_feat, self.n_enh) * np.sqrt(2 / self.n_feat)
        self.be = rs.randn(1, self.n_enh) * .01
        self.r = RidgeLOO().fit(self._H(Xs), np.eye(K)[ye])
        self.lam_ = self.r.lam_
        self.train_time = time.time() - t0
        return self

    def decision_function(self, X):
        return self._H(self.sc.transform(X)) @ self.r.W

    def predict(self, X):
        return self.le.inverse_transform(self.decision_function(X).argmax(1))


class _FBLSBlock:


    def __init__(self, n_sub=10, n_rule=10, n_enh=150, seed=0):
        self.n_sub, self.n_rule, self.n_enh, self.seed = n_sub, n_rule, n_enh, seed

    def _feat(self, Xs):
        X1 = np.hstack([Xs, np.ones((len(Xs), 1))])
        Z = []
        for C, sig, al in zip(self.C, self.sig, self.al):
            D = _cdist2(Xs, C)
            tau = np.exp(-D / (2 * sig ** 2)[None, :])
            w = tau / np.maximum(tau.sum(1, keepdims=True), 1e-12)
            Z.append(w * (X1 @ al))
        Zf = np.hstack(Z)
        return np.hstack([Zf, np.tanh(Zf @ self.We + self.be)])

    def fit(self, Xs, T):
        rs = np.random.RandomState(self.seed)
        d = Xs.shape[1]
        self.C, self.sig, self.al = [], [], []
        for i in range(self.n_sub):
            C = _fcm(Xs, self.n_rule, FCM_M, seed=self.seed + 31 * i)
            D = _cdist2(Xs, C)
            self.C.append(C)
            self.sig.append(np.maximum(np.sqrt(np.maximum(D.mean(0), 1e-12)), 1e-6))
            self.al.append(rs.randn(d + 1, self.n_rule) * np.sqrt(2 / (d + 1)))
        X1 = np.hstack([Xs, np.ones((len(Xs), 1))])
        Z = []
        for C, sig, al in zip(self.C, self.sig, self.al):
            D = _cdist2(Xs, C)
            tau = np.exp(-D / (2 * sig ** 2)[None, :])
            w = tau / np.maximum(tau.sum(1, keepdims=True), 1e-12)
            Z.append(w * (X1 @ al))
        Zf = np.hstack(Z)
        self.We = rs.randn(Zf.shape[1], self.n_enh) * np.sqrt(2 / Zf.shape[1])
        self.be = rs.randn(1, self.n_enh) * .01
        self.r = RidgeLOO().fit(np.hstack([Zf, np.tanh(Zf @ self.We + self.be)]), T)
        return self

    def out(self, Xs):
        return self._feat(Xs) @ self.r.W


class FBLS:
    """Fuzzy BLS -- the direct predecessor of MG-FBLS."""

    def __init__(self, n_sub=10, n_rule=10, n_enh=150, seed=SEED):
        self.kw = dict(n_sub=n_sub, n_rule=n_rule, n_enh=n_enh, seed=seed)

    def fit(self, X, y):
        t0 = time.time()
        self.le = LabelEncoder()
        ye = self.le.fit_transform(y)
        K = len(np.unique(ye))
        self.sc = StandardScaler()
        Xs = self.sc.fit_transform(X)
        self.b = _FBLSBlock(**self.kw).fit(Xs, np.eye(K)[ye])
        self.train_time = time.time() - t0
        return self

    def decision_function(self, X):
        return self.b.out(self.sc.transform(X))

    def predict(self, X):
        return self.le.inverse_transform(self.decision_function(X).argmax(1))


class EFBLS:


    def __init__(self, n_block=3, n_sub=10, n_rule=10, n_enh=150, seed=SEED):
        self.G = n_block
        self.kw = dict(n_sub=n_sub, n_rule=n_rule, n_enh=n_enh)
        self.seed = seed

    def fit(self, X, y):
        t0 = time.time()
        self.le = LabelEncoder()
        ye = self.le.fit_transform(y)
        K = len(np.unique(ye))
        self.sc = StandardScaler()
        Xs = self.sc.fit_transform(X)
        R = np.eye(K)[ye].astype(float)
        self.blocks = []
        for g in range(self.G):
            b = _FBLSBlock(seed=self.seed + 7 * g, **self.kw).fit(Xs, R)
            R = R - b.out(Xs)
            self.blocks.append(b)
        self.train_time = time.time() - t0
        return self

    def decision_function(self, X):
        Xs = self.sc.transform(X)
        return sum(b.out(Xs) for b in self.blocks)

    def predict(self, X):
        return self.le.inverse_transform(self.decision_function(X).argmax(1))


class RSMBLS:


    def __init__(self, n_sub=10, frac=0.5, seed=SEED):
        self.n_sub, self.frac, self.seed = n_sub, frac, seed

    def fit(self, views, y):
        t0 = time.time()
        X = np.hstack(views)
        d = X.shape[1]
        rs = np.random.RandomState(self.seed)
        self.le = LabelEncoder()
        ye = self.le.fit_transform(y)
        self.idx, self.ms = [], []
        for i in range(self.n_sub):
            ix = rs.choice(d, max(2, int(self.frac * d)), replace=False)
            self.idx.append(ix)
            self.ms.append(StandardBLS(seed=self.seed + i).fit(X[:, ix], ye))
        self.train_time = time.time() - t0
        return self

    def predict(self, views):
        X = np.hstack(views)
        S = sum(m.decision_function(X[:, ix]) for m, ix in zip(self.ms, self.idx))
        return self.le.inverse_transform(S.argmax(1))
