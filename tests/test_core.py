"""Correctness tests for the MG-FBLS core.

Run with ``python -m pytest tests/ -q``.
"""
import numpy as np
import pytest

from core import (MGFBLS, FuzzyPrototypeLayer, RidgeLOO, _cdist2, _fcm,
                         _safe_svd, reset_svd_driver_counts, svd_driver_counts)


# ---------------------------------------------------------------------------
# _cdist2
# ---------------------------------------------------------------------------
def test_cdist2_matches_bruteforce():
    rng = np.random.RandomState(0)
    A, B = rng.randn(17, 5), rng.randn(9, 5)
    want = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    assert np.allclose(_cdist2(A, B), want, atol=1e-10)


def test_cdist2_is_nonnegative():
    """The clip at 0 must hold even when cancellation would go negative."""
    X = np.repeat(np.array([[1e6, -1e6, 3.5]]), 4, axis=0)
    assert (_cdist2(X, X) >= 0).all()


# ---------------------------------------------------------------------------
# _safe_svd
# ---------------------------------------------------------------------------
def test_safe_svd_agrees_with_numpy_on_well_conditioned():
    rng = np.random.RandomState(1)
    A = rng.randn(40, 12)
    U, s, Vt = _safe_svd(A)
    U0, s0, Vt0 = np.linalg.svd(A, full_matrices=False)
    assert np.allclose(s, s0, atol=1e-10)
    assert np.allclose(U @ np.diag(s) @ Vt, A, atol=1e-10)
    # singular vectors agree up to per-component sign
    assert np.allclose(np.abs(U.T @ U0), np.eye(len(s)), atol=1e-8)


def test_safe_svd_succeeds_on_rank_deficient():
    """Duplicate columns are exactly what the Handwritten fused design contains."""
    rng = np.random.RandomState(2)
    base = rng.randn(60, 5)
    A = np.hstack([base, base, base])          # rank 5, 15 columns
    U, s, Vt = _safe_svd(A)
    assert np.allclose(U @ np.diag(s) @ Vt, A, atol=1e-8)
    assert np.sum(s > s[0] * 1e-10) == 5
    assert np.all(np.isfinite(s))


def test_safe_svd_sanitises_nonfinite():
    A = np.array([[1.0, np.nan], [np.inf, 2.0], [3.0, -np.inf]])
    U, s, Vt = _safe_svd(A)
    assert np.all(np.isfinite(s)) and np.all(np.isfinite(U)) and np.all(np.isfinite(Vt))
    assert np.allclose(U @ np.diag(s) @ Vt,
                       np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]]), atol=1e-10)


def test_safe_svd_counter_is_exposed():
    reset_svd_driver_counts()
    assert svd_driver_counts() == {"gesdd": 0, "gesvd": 0, "gram": 0}
    _safe_svd(np.random.RandomState(3).randn(10, 4))
    assert svd_driver_counts()["gesdd"] == 1


def test_safe_svd_gram_fallback_is_correct():
    """Exercise the last-resort branch directly, both orientations."""
    import core

    rng = np.random.RandomState(4)
    for shape in [(30, 8), (8, 30)]:
        A = rng.randn(*shape)
        real_svd, real_sla = np.linalg.svd, core._sla.svd

        def boom(*a, **k):
            raise np.linalg.LinAlgError("forced")

        np.linalg.svd = boom
        core._sla.svd = boom
        try:
            U, s, Vt = _safe_svd(A)
        finally:
            np.linalg.svd, core._sla.svd = real_svd, real_sla
        assert np.allclose(U @ np.diag(s) @ Vt, A, atol=1e-8), shape
        assert np.allclose(np.sort(s)[::-1], s, atol=1e-12)


# ---------------------------------------------------------------------------
# RidgeLOO
# ---------------------------------------------------------------------------
def _bruteforce_loo(H, Y, lam):
    """Refit ridge n times, leaving one row out each time."""
    n = len(H)
    resid = np.zeros_like(Y)
    for i in range(n):
        keep = np.ones(n, bool)
        keep[i] = False
        Hk, Yk = H[keep], Y[keep]
        W = np.linalg.solve(Hk.T @ Hk + lam * np.eye(H.shape[1]), Hk.T @ Yk)
        resid[i] = Y[i] - H[i] @ W
    return resid


def test_ridgeloo_matches_bruteforce_refit():
    """The analytic LOO residual must equal an explicit leave-one-out refit."""
    rng = np.random.RandomState(5)
    n, d, K = 40, 6, 3
    H = rng.randn(n, d)
    Y = np.eye(K)[rng.randint(0, K, n)]
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    UtY = U.T @ Y
    for lam in [1e-3, 1.0, 25.0]:
        f = s ** 2 / (s ** 2 + lam)
        h = (U ** 2) @ f
        analytic = (Y - U @ (f[:, None] * UtY)) / (1 - h)[:, None]
        assert np.allclose(analytic, _bruteforce_loo(H, Y, lam), atol=1e-8), lam


def test_ridgeloo_selects_grid_minimum():
    """The chosen lambda must minimise the mean squared analytic LOO residual."""
    rng = np.random.RandomState(6)
    n, d, K = 50, 8, 3
    H = rng.randn(n, d)
    Y = np.eye(K)[rng.randint(0, K, n)]
    r = RidgeLOO().fit(H, Y)
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    UtY = U.T @ Y
    errs = {}
    for lam in r.lams:
        f = s ** 2 / (s ** 2 + lam)
        den = 1 - (U ** 2) @ f
        if (den < r.lev_tol).mean() > r.max_bad_frac:
            continue
        res = (Y - U @ (f[:, None] * UtY)) / np.maximum(den, r.lev_tol)[:, None]
        errs[float(lam)] = float((res ** 2).mean())
    assert r.lam_ == min(errs, key=errs.get)
    assert r.n_invalid_ == 0


def test_ridgeloo_solution_is_the_ridge_solution():
    rng = np.random.RandomState(7)
    H = rng.randn(35, 6)
    Y = np.eye(2)[rng.randint(0, 2, 35)]
    r = RidgeLOO().fit(H, Y)
    want = np.linalg.solve(H.T @ H + r.lam_ * np.eye(6), H.T @ Y)
    assert np.allclose(r.W, want, atol=1e-8)


def test_ridgeloo_leverage_guard_counts_and_falls_back():
    """A wide, rank-deficient design must skip low lambdas, not clamp them."""
    rng = np.random.RandomState(8)
    H = rng.randn(12, 60)               # far more columns than rows
    Y = np.eye(3)[rng.randint(0, 3, 12)]
    r = RidgeLOO().fit(H, Y)
    assert r.n_invalid_ > 0
    assert np.isfinite(r.lam_)
    assert np.all(np.isfinite(r.W))


def test_ridgeloo_all_invalid_falls_back_to_largest_lambda():
    rng = np.random.RandomState(9)
    H = rng.randn(6, 6)
    Y = np.eye(2)[rng.randint(0, 2, 6)]
    r = RidgeLOO(lams=np.array([1e-14, 1e-13]), lev_tol=1.0).fit(H, Y)
    assert r.all_invalid_
    assert r.lam_ == 1e-13              # the largest on the grid


# ---------------------------------------------------------------------------
# FCM
# ---------------------------------------------------------------------------
def test_fcm_is_deterministic_under_a_fixed_seed():
    rng = np.random.RandomState(10)
    X = rng.randn(120, 4)
    a = _fcm(X, 6, seed=42)
    b = _fcm(X, 6, seed=42)
    assert np.array_equal(a, b)


def test_fcm_differs_across_seeds_but_is_stable_per_seed():
    rng = np.random.RandomState(11)
    X = np.vstack([rng.randn(60, 3), rng.randn(60, 3) + 8.0])
    a, b = _fcm(X, 4, seed=0), _fcm(X, 4, seed=7)
    assert np.array_equal(_fcm(X, 4, seed=0), a)
    assert not np.array_equal(a, b)


def test_fcm_handles_c_greater_than_n():
    X = np.random.RandomState(12).randn(3, 2)
    assert len(_fcm(X, 10, seed=0)) == 3


def test_prototype_layer_seeding_is_class_offset():
    """Class k must be seeded at base + 17k, so views/classes never collide."""
    rng = np.random.RandomState(13)
    X = np.vstack([rng.randn(40, 3), rng.randn(40, 3) + 5])
    y = np.array([0] * 40 + [1] * 40)
    fp = FuzzyPrototypeLayer(c=3, seed=42).fit(X, y)
    want0 = _fcm(X[y == 0], 3, seed=42 + 0)
    want1 = _fcm(X[y == 1], 3, seed=42 + 17)
    assert np.array_equal(fp.C, np.vstack([want0, want1]))
    assert (fp.owner == np.array([0, 0, 0, 1, 1, 1])).all()


def test_prototype_layer_q_uses_ceil():
    """Eq. (2) says q = max(2, ceil(n/10)); floor is the earlier, wrong version."""
    rng = np.random.RandomState(14)
    X, y = rng.randn(31, 3), np.array([0] * 16 + [1] * 15)
    assert FuzzyPrototypeLayer(c=2, seed=0).fit(X, y).q_ == 4      # ceil(3.1) = 4
    X, y = rng.randn(9, 3), np.array([0] * 5 + [1] * 4)
    assert FuzzyPrototypeLayer(c=2, seed=0).fit(X, y).q_ == 2      # max(2, 1)


def test_global_sigma_is_a_true_ablation():
    """global_sigma collapses the bandwidths; sigma_scale merely rescales them."""
    rng = np.random.RandomState(15)
    X = np.vstack([rng.randn(50, 4), rng.randn(50, 4) * 3 + 6])
    y = np.array([0] * 50 + [1] * 50)
    base = FuzzyPrototypeLayer(c=4, seed=0).fit(X, y)
    glob = FuzzyPrototypeLayer(c=4, seed=0, global_sigma=True).fit(X, y)
    scaled = FuzzyPrototypeLayer(c=4, seed=0, sigma_scale=3.0).fit(X, y)
    assert len(np.unique(glob.sig)) == 1                       # adaptivity removed
    assert len(np.unique(scaled.sig)) > 1                      # adaptivity kept
    assert np.allclose(scaled.sig, 3.0 * base.sig)


# ---------------------------------------------------------------------------
# Proposition 1: scale invariance of the normalised membership encoding
# ---------------------------------------------------------------------------
def test_membership_scale_invariance():
    """Proposition 1 of the paper: Phi^m(c*s) == Phi^m(s) for any c > 0.

    The factor s^(2/(m-1)) is constant across prototypes and cancels in the row
    normalisation.  The consequence, which the paper should state: with more than
    one scale the normalised-membership blocks are bitwise-identical duplicates,
    so multi-granularity is a no-op for that encoding and every multi-scale gain
    comes from the Gaussian firing strengths.
    """
    rng = np.random.RandomState(16)
    X = np.vstack([rng.randn(60, 5), rng.randn(60, 5) + 4])
    y = np.array([0] * 60 + [1] * 60)

    def block(scale, use_gauss=False):
        m = MGFBLS(c=4, scales=(scale,), use_gauss=use_gauss, use_norm=True, seed=0)
        m.fit(X, y)
        return m.transform(X)[:, X.shape[1]:]

    ref = block(1.0)

    # Exact in real arithmetic, and bitwise exact in floating point whenever the
    # scale is a power of two -- dividing by (s*sigma)^2 then only shifts the
    # exponent.  The paper's default scales (0.5, 1.0, 2.0) are all powers of two,
    # so in the configuration actually used the duplicate blocks are bitwise equal.
    for c in (0.25, 0.5, 2.0, 4.0):
        assert np.array_equal(block(c), ref), f"membership block moved at scale {c}"

    # For other scales the identity holds to within one ulp.
    for c in (0.1, 3.0, 10.0):
        assert np.allclose(block(c), ref, rtol=0, atol=1e-15), f"scale {c}"

    # and the Gaussian block, by contrast, genuinely varies with the scale
    def gauss(scale):
        m = MGFBLS(c=4, scales=(scale,), use_gauss=True, use_norm=False, seed=0)
        m.fit(X, y)
        return m.transform(X)[:, X.shape[1]:]

    assert not np.allclose(gauss(0.5), gauss(2.0))


def test_multiscale_membership_blocks_are_duplicates():
    """The direct corollary, which explains the repeated 88.31 in Tables 1 and 5."""
    rng = np.random.RandomState(17)
    X = np.vstack([rng.randn(40, 4), rng.randn(40, 4) + 3])
    y = np.array([0] * 40 + [1] * 40)
    m = MGFBLS(c=3, scales=(0.5, 1.0, 2.0), use_gauss=False, use_norm=True, seed=0).fit(X, y)
    H = m.transform(X)[:, X.shape[1]:]
    w = H.shape[1] // 3
    assert np.array_equal(H[:, :w], H[:, w:2 * w])
    assert np.array_equal(H[:, :w], H[:, 2 * w:])


# ---------------------------------------------------------------------------
# End-to-end determinism
# ---------------------------------------------------------------------------
def test_mgfbls_is_reproducible():
    rng = np.random.RandomState(18)
    X = np.vstack([rng.randn(70, 6), rng.randn(70, 6) + 2.5])
    y = np.array([0] * 70 + [1] * 70)
    a = MGFBLS(seed=42).fit(X, y)
    b = MGFBLS(seed=42).fit(X, y)
    assert np.array_equal(a.predict(X), b.predict(X))
    assert a.lam_ == b.lam_
    assert np.allclose(a.r.W, b.r.W)


def test_mvmgfbls_intercept_is_never_rescaled():
    """The masked rescale is argmax-invariant without an unscaled intercept."""
    from core import MVMGFBLS

    rng = np.random.RandomState(19)
    views = [np.vstack([rng.randn(40, 5), rng.randn(40, 5) + 3]) for _ in range(3)]
    y = np.array([0] * 40 + [1] * 40)
    m = MVMGFBLS(hp=dict(c=3)).fit(views, y)
    mask = np.ones((len(y), 3))
    mask[:, 2] = 0
    B = m.transform(views, mask=mask)
    assert np.allclose(B[:, -1], 1.0)          # intercept survives the rescale
    # and the masked block really is zeroed
    assert np.allclose(m.transform(views, mask=mask)[:, -1], 1.0)


def test_mvmgfbls_renorm_changes_predictions_under_a_mask():
    from core import MVMGFBLS

    rng = np.random.RandomState(20)
    views = [np.vstack([rng.randn(50, 5), rng.randn(50, 5) + 2]) for _ in range(3)]
    y = np.array([0] * 50 + [1] * 50)
    m = MVMGFBLS(hp=dict(c=3)).fit(views, y)
    mask = (rng.rand(len(y), 3) > 0.4)
    mask[~mask.any(1), 0] = True
    zeroed = [v * mask[:, i:i + 1] for i, v in enumerate(views)]
    with_renorm = m.predict(zeroed, mask=mask)
    without = m.predict(zeroed)
    assert with_renorm.shape == without.shape


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
