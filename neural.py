import time

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import SEED

__all__ = ["NEURAL_CFG", "HAVE_TORCH", "DEV", "TMC", "ETMC", "RCML", "QMF",
           "CVANet", "neural_zoo"]

NEURAL_CFG = dict(hidden=128, lr=3e-3, weight_decay=1e-4, max_epochs=500,
                  patience=30, val_frac=0.15, kl_anneal=50, dropout=0.2,
                  optimiser="Adam", schedule="cosine", batching="full-batch")

DISCLOSURE = ("TMC/ETMC/RCML/QMF/CVA-Net are OUR reimplementations, not the "
              "authors' released code. Label them 'reimpl.' in every table.")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    HAVE_TORCH = True
except ImportError:                                    # pragma: no cover
    HAVE_TORCH = False
    DEV = "cpu"


if HAVE_TORCH:

    def _enc(d, h, K, drop=0.2):
        return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop),
                             nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(drop),
                             nn.Linear(h // 2, K))

    def _dir_loss(alpha, Y, lam):
        # """Dirichlet evidential loss: expected cross-entropy + annealed KL."""
        S = alpha.sum(1, keepdim=True)
        ce = (Y * (torch.log(S) - torch.log(alpha))).sum(1).mean()
        ap = Y + (1 - Y) * alpha
        Sp = ap.sum(1, keepdim=True)
        kl = (torch.lgamma(Sp).squeeze(1) - torch.lgamma(ap).sum(1)
              + ((ap - 1) * (torch.digamma(ap) - torch.digamma(Sp))).sum(1)).mean()
        return ce + lam * kl

    def _ds_two(a, b, K):
        # """Dempster-Shafer combination of two Dirichlet opinions."""
        Sa, Sb = a.sum(1, keepdim=True), b.sum(1, keepdim=True)
        ba, bb = (a - 1) / Sa, (b - 1) / Sb
        ua, ub = K / Sa, K / Sb
        C = (ba.sum(1, keepdim=True) * bb.sum(1, keepdim=True)) - (ba * bb).sum(1, keepdim=True)
        den = torch.clamp(1 - C, min=1e-6)
        bn = (ba * bb + ba * ub + bb * ua) / den
        un = (ua * ub) / den
        return bn * (K / torch.clamp(un, min=1e-6)) + 1

    class _TorchMV:
        # """Shared training loop: full-batch Adam, cosine schedule, early stopping."""

        NAME = "torch-mv (reimpl.)"

        def __init__(self, seed=SEED, **kw):
            self.cfg = dict(NEURAL_CFG)
            self.cfg.update(kw)
            self.seed = seed

        def fit(self, views, y):
            t0 = time.time()
            c = self.cfg
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            self.le = LabelEncoder()
            ye = self.le.fit_transform(y)
            self.K = len(np.unique(ye))
            self.scs = [StandardScaler().fit(v) for v in views]
            # inner stratified validation split for early stopping
            mn = np.bincount(ye).min()
            if mn >= 2 and len(ye) >= 20:
                nspl = int(max(2, min(round(1 / c["val_frac"]), mn)))
                tr, va = next(iter(StratifiedKFold(
                    nspl, shuffle=True, random_state=self.seed).split(views[0], ye)))
            else:
                tr = va = np.arange(len(ye))
            Xall = [torch.tensor(s.transform(v), dtype=torch.float32, device=DEV)
                    for s, v in zip(self.scs, views)]
            Yall = torch.tensor(np.eye(self.K)[ye], dtype=torch.float32, device=DEV)
            Xtr = [x[tr] for x in Xall]
            Ytr = Yall[tr]
            Xva = [x[va] for x in Xall]
            yva = torch.tensor(ye[va], device=DEV)
            self._build([v.shape[1] for v in views], self.K)
            self.net.to(DEV)
            opt = torch.optim.Adam(self.net.parameters(), lr=c["lr"],
                                   weight_decay=c["weight_decay"])
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["max_epochs"])
            best, bad, self.best_state, self.epochs_run_ = -1.0, 0, None, 0
            for ep in range(c["max_epochs"]):
                self.net.train()
                opt.zero_grad()
                self._loss(self._forward(Xtr), Ytr, min(1.0, ep / c["kl_anneal"])).backward()
                opt.step()
                sch.step()
                self.net.eval()
                with torch.no_grad():
                    acc = (self._logits(self._forward(Xva)).argmax(1) == yva).float().mean().item()
                if acc > best:
                    best, bad = acc, 0
                    self.best_state = {k: v.detach().clone()
                                       for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= c["patience"]:
                        break
                self.epochs_run_ = ep + 1
            if self.best_state is not None:
                self.net.load_state_dict(self.best_state)
            self.train_time = time.time() - t0
            return self

        def predict(self, views):
            self.net.eval()
            with torch.no_grad():
                Xs = [torch.tensor(s.transform(v), dtype=torch.float32, device=DEV)
                      for s, v in zip(self.scs, views)]
                return self.le.inverse_transform(
                    self._logits(self._forward(Xs)).argmax(1).cpu().numpy())

    class TMC(_TorchMV):
        # """Trusted Multi-view Classification (reimpl.) -- evidential, DS fusion."""

        NAME = "TMC (reimpl.)"

        def _build(self, dims, K):
            self.net = nn.ModuleList([
                nn.Sequential(_enc(d, self.cfg["hidden"], K, self.cfg["dropout"]),
                              nn.Softplus()) for d in dims])

        def _forward(self, Xs):
            return [n(x) + 1 for n, x in zip(self.net, Xs)]

        def _fuse(self, al):
            a = al[0]
            for b in al[1:]:
                a = _ds_two(a, b, self.K)
            return a

        def _loss(self, al, Y, lam):
            return (sum(_dir_loss(a, Y, .1 * lam) for a in al)
                    + _dir_loss(self._fuse(al), Y, .1 * lam))

        def _logits(self, al):
            return self._fuse(al)

    class ETMC(TMC):
        """Enhanced TMC (reimpl.) -- TMC plus a pseudo-view of the concatenation."""

        NAME = "ETMC (reimpl.)"

        def fit(self, views, y):
            return super().fit(list(views) + [np.hstack(views)], y)

        def predict(self, views):
            return super().predict(list(views) + [np.hstack(views)])

    class RCML(_TorchMV):
        # """Reliable Conflictive Multi-view Learning (reimpl.) -- averaged opinions
        # with an explicit inter-view conflict penalty."""

        NAME = "RCML (reimpl.)"

        def _build(self, dims, K):
            self.net = nn.ModuleList([
                nn.Sequential(_enc(d, self.cfg["hidden"], K, self.cfg["dropout"]),
                              nn.Softplus()) for d in dims])

        def _forward(self, Xs):
            return [n(x) + 1 for n, x in zip(self.net, Xs)]

        def _fuse(self, al):
            b = torch.stack([(a - 1) / a.sum(1, keepdim=True) for a in al]).mean(0)
            u = torch.stack([self.K / a.sum(1, keepdim=True) for a in al]).mean(0)
            return b * (self.K / torch.clamp(u, min=1e-6)) + 1

        def _conflict(self, al):
            bs = [(a - 1) / a.sum(1, keepdim=True) for a in al]
            c = 0.
            n = 0
            for i in range(len(bs)):
                for j in range(i + 1, len(bs)):
                    c = c + (1 - (bs[i] * bs[j]).sum(1)
                             / (bs[i].norm(dim=1) * bs[j].norm(dim=1) + 1e-8)).mean()
                    n += 1
            return c / max(n, 1)

        def _loss(self, al, Y, lam):
            return (sum(_dir_loss(a, Y, .1 * lam) for a in al)
                    + _dir_loss(self._fuse(al), Y, .1 * lam)
                    + 0.1 * lam * self._conflict(al))

        def _logits(self, al):
            return self._fuse(al)

    class QMF(_TorchMV):
        # """Quality-aware Multimodal Fusion (reimpl.) -- energy-weighted logits."""

        NAME = "QMF (reimpl.)"

        def _build(self, dims, K):
            self.net = nn.ModuleList([_enc(d, self.cfg["hidden"], K, self.cfg["dropout"])
                                      for d in dims])

        def _forward(self, Xs):
            return [n(x) for n, x in zip(self.net, Xs)]

        def _fuse(self, ls):
            w = torch.softmax(torch.stack([torch.logsumexp(l, dim=1) for l in ls]), dim=0)
            return (torch.stack(ls) * w.unsqueeze(-1)).sum(0)

        def _loss(self, ls, Y, lam):
            t = Y.argmax(1)
            return (sum(Fn.cross_entropy(l, t) for l in ls)
                    + Fn.cross_entropy(self._fuse(ls), t))

        def _logits(self, ls):
            return self._fuse(ls)

    class CVANet(_TorchMV):
        # """Cross-view attention network (reimpl.) -- views as tokens through a
        # transformer encoder, mean-pooled."""

        NAME = "CVA-Net (reimpl.)"

        def __init__(self, dmodel=128, heads=4, layers=2, **kw):
            super().__init__(**kw)
            self.dm, self.hd, self.ly = dmodel, heads, layers

        def _build(self, dims, K):
            self.net = nn.ModuleDict(dict(
                proj=nn.ModuleList([
                    nn.Sequential(nn.Linear(d, self.dm), nn.LayerNorm(self.dm), nn.GELU())
                    for d in dims]),
                enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(
                    self.dm, self.hd, self.dm * 2, dropout=0.1, batch_first=True,
                    norm_first=True), self.ly),
                head=nn.Sequential(nn.LayerNorm(self.dm), nn.Linear(self.dm, K))))

        def _forward(self, Xs):
            T = torch.stack([p(x) for p, x in zip(self.net["proj"], Xs)], 1)
            return self.net["head"](self.net["enc"](T).mean(1))

        def _loss(self, lo, Y, lam):
            return Fn.cross_entropy(lo, Y.argmax(1))

        def _logits(self, lo):
            return lo


def neural_zoo():
    # """``{label: factory}`` for the five reimplemented neural baselines.

    # Empty if PyTorch is unavailable.  Labels always carry ``(reimpl.)``."""
    if not HAVE_TORCH:
        return {}
    return {cls.NAME: (lambda c=cls: c())
            for cls in (TMC, ETMC, RCML, QMF, CVANet)}
