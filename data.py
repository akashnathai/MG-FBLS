
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy.io import mmread
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import LabelEncoder, Normalizer, StandardScaler

from config import DATA_DIR, PCA_DIMS, PREP_MODE, SEED, SVD_DIMS

__all__ = ["load_raw", "load_development", "ViewPrep", "fold_views", "dataset_summary"]

MLG = "http://mlg.ucd.ie/files/datasets"
UCI_MFEAT = "https://archive.ics.uci.edu/static/public/72/multiple+features.zip"
UCI_IONOSPHERE = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
                  "ionosphere/ionosphere.data")


def _dl(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def _clist(path):
    lab = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        c, d = line.split(":", 1)
        for x in d.split(","):
            lab[x.strip()] = c.strip()
    return lab


def _mv(specs, clist):

    lab = _clist(clist)
    mats, nms = [], []
    for m, d in specs:
        mats.append(mmread(m).toarray().T)
        nms.append([l.strip() for l in open(d) if l.strip()])
    com = set(nms[0])
    for n in nms[1:]:
        com &= set(n)
    com = sorted(c for c in com if c in lab)
    vs = []
    for X, n in zip(mats, nms):
        ix = {k: i for i, k in enumerate(n)}
        vs.append(X[[ix[c] for c in com]])
    cls = sorted({lab[c] for c in com})
    return vs, np.array([cls.index(lab[c]) for c in com])


def load_raw(data_dir=DATA_DIR):

    _dl(f"{MLG}/segment.zip", os.path.join(data_dir, "segment.zip"))
    _dl(f"{MLG}/3sources.zip", os.path.join(data_dir, "3sources.zip"))
    for z in ("segment.zip", "3sources.zip"):
        with zipfile.ZipFile(os.path.join(data_dir, z)) as f:
            f.extractall(data_dir)

    D = {}
    b = os.path.join(data_dir, "segment", "bbcsport") + os.sep
    v, y = _mv([(f"{b}bbcsport_seg{i}of2.mtx", f"{b}bbcsport_seg{i}of2.docs")
                for i in (1, 2)], f"{b}bbcsport.clist")
    D["BBCSport"] = (v, y, "text")

    b = os.path.join(data_dir, "segment", "bbc") + os.sep
    v, y = _mv([(f"{b}bbc_seg{i}of2.mtx", f"{b}bbc_seg{i}of2.docs")
                for i in (1, 2)], f"{b}bbc.clist")
    D["BBC"] = (v, y, "text")

    v, y = _mv([(f"{b}bbc_seg{i}of4.mtx", f"{b}bbc_seg{i}of4.docs")
                for i in (1, 2, 3, 4)], f"{b}bbc.clist")
    D["BBC4"] = (v, y, "text")

    s = os.path.join(data_dir, "3sources") + os.sep
    v, y = _mv([(f"{s}3sources_{k}.mtx", f"{s}3sources_{k}.docs")
                for k in ("bbc", "guardian", "reuters")], f"{s}3sources.disjoint.clist")
    D["3Sources"] = (v, y, "text")

    p = _dl(UCI_MFEAT, os.path.join(data_dir, "mfeat.zip"))
    mfeat_dir = os.path.join(data_dir, "mfeat")
    with zipfile.ZipFile(p) as z:
        z.extractall(mfeat_dir)
    r = mfeat_dir
    for rr, _, fs in os.walk(r):
        if "mfeat-fou" in fs:
            r = rr
            break
    D["Handwritten"] = ([np.loadtxt(os.path.join(r, n)) for n in
                         ("mfeat-fou", "mfeat-fac", "mfeat-kar",
                          "mfeat-pix", "mfeat-zer", "mfeat-mor")],
                        np.repeat(np.arange(10), 200), "dense")
    return D


def load_development(data_dir=DATA_DIR):
    from sklearn.datasets import load_breast_cancer

    p = _dl(UCI_IONOSPHERE, os.path.join(data_dir, "ionosphere.data"))
    ion = pd.read_csv(p, header=None)
    Xi = ion.iloc[:, :-1].values.astype(float)
    yi = LabelEncoder().fit_transform(ion.iloc[:, -1].values)
    bc = load_breast_cancer()
    return {"Ionosphere": (Xi, yi), "BreastCancer": (bc.data, bc.target)}


class ViewPrep:

    def __init__(self, kind, seed=SEED, n_svd=SVD_DIMS, n_pca=PCA_DIMS):
        self.kind, self.seed, self.n_svd, self.n_pca = kind, seed, n_svd, n_pca

    def fit(self, views):
        self.t = []
        for X in views:
            X = np.asarray(X, float)
            n, d = X.shape
            if self.kind == "text":
                tf = TfidfTransformer().fit(X)
                k = max(2, min(self.n_svd, d - 1, n - 1))
                sv = TruncatedSVD(k, random_state=self.seed).fit(tf.transform(X))
                self.t.append(("text", tf, sv))
            else:
                sc = StandardScaler().fit(X)
                pca = None
                if d > self.n_pca:
                    k = max(2, min(self.n_pca, d, n - 1))
                    pca = PCA(k, random_state=self.seed).fit(sc.transform(X))
                self.t.append(("dense", sc, pca))
        return self

    def transform(self, views):
        out = []
        for (kind, a, b), X in zip(self.t, views):
            X = np.asarray(X, float)
            if kind == "text":
                Z = b.transform(a.transform(X))
                out.append(Normalizer().transform(Z))   # row-wise, stateless
            else:
                Z = a.transform(X)
                if b is not None:
                    Z = b.transform(Z)
                out.append(Z)
        return out


def fold_views(rawv, kind, tr, te, mode=None):
    mode = mode or PREP_MODE
    if mode == "global":
        pp = ViewPrep(kind).fit(rawv)
        G = pp.transform(rawv)
        return [v[tr] for v in G], [v[te] for v in G]
    pp = ViewPrep(kind).fit([v[tr] for v in rawv])
    return pp.transform([v[tr] for v in rawv]), pp.transform([v[te] for v in rawv])


def dataset_summary(raw):
    return pd.DataFrame(
        [[k, len(y), len(v), len(np.unique(y)), kind, str([x.shape[1] for x in v])]
         for k, (v, y, kind) in raw.items()],
        columns=["Dataset", "n", "Views", "K", "Type", "Raw dims"])
