"""Synthetic checks of train/exp/t38/stack.py (no data files):  python -m pytest -q train/exp/t38/test_stack.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import stack as S


def make(n=160, P=6, seed=0):
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(n, P, 4)) * [10, 2, 2, 2] + [60, 280, 0, 0]
    U = G + rng.normal(size=(n, P, 4))
    Z = G + rng.normal(size=(n, P, 4))
    hb = np.arange(n) % 8
    blk = (np.arange(n) * 5) // n
    gid = np.array([0, 0, 0, 1, 1, 1])
    return U.astype(np.float32), Z.astype(np.float32), G.astype(np.float32), hb, blk, gid


def test_huge_penalty_returns_anchor_plus_intercept():
    U, Z, G, hb, blk, gid = make()
    Y = S.anchor(U, Z) + 0.7
    st = S.suff_stats(S.feats(U, Z, G), Y - S.anchor(U, Z), hb, blk, gid, 5)
    c = S.solve(st, 0, 1e12)
    P = S.predict(c, U, Z, G, hb, gid, "free")
    assert np.allclose(P[..., 1:], Y[..., 1:], atol=1e-3)
    P0 = S.predict(c, U, Z, G, hb, gid, "none")
    A = S.anchor(U, Z)
    assert np.allclose(P0[..., 1:], A[..., 1:], atol=1e-3)


def test_ols_recovers_linear_target_per_group_hour():
    U, Z, G, hb, blk, gid = make(n=800)
    Y = 0.2 * U + 0.8 * Z + 0.05 * (G - 1) - 0.3
    st = S.suff_stats(S.feats(U, Z, G), Y - S.anchor(U, Z), hb, blk, gid, 5)
    c = S.solve(st, 0, 0.0)
    P = S.predict(c, U, Z, G, hb, gid, "free")
    assert np.abs(P[..., 1:] - Y[..., 1:]).max() < 1e-2


def test_block_subset_equals_refit_on_subset():
    U, Z, G, hb, blk, gid = make(n=400)
    Y = Z + 0.1 * np.sin(U)
    R = Y - S.anchor(U, Z)
    F = S.feats(U, Z, G)
    st = S.suff_stats(F, R, hb, blk, gid, 5)
    keep = blk != 2
    st2 = S.suff_stats(F[keep], R[keep], hb[keep], np.zeros(keep.sum(), int), gid, 1)
    a, b = S.solve(st, 1.5, 0.1, [0, 1, 3, 4]), S.solve(st2, 1.5, 0.1)
    assert np.allclose(a["beta"], b["beta"]) and np.allclose(a["rbar"], b["rbar"])


def test_hour_weights_circular():
    W = S.hour_weights(1.5)
    assert W[0, 7] == W[0, 1] and W[0, 0] == 1 and W[0, 4] == 0
    assert (S.hour_weights(0) == np.eye(8)).all()


def test_pool_groups_equals_single_group_stats_and_own_features_only():
    U, Z, G, hb, blk, gid = make(n=400)
    Y = 0.3 * U + 0.7 * Z + 0.01 * G
    R = Y - S.anchor(U, Z)
    F = S.feats(U, Z, G)
    st = S.suff_stats(F, R, hb, blk, gid, 5)
    one = S.suff_stats(F, R, hb, blk, np.zeros_like(gid), 5)
    sp = S.pool_groups(st)
    for k in ("n", "f", "ff", "fr", "r"):
        assert np.allclose(sp[k], one[k])
    c = S.solve(sp, 1.5, 0.0, feat="own")
    for v in range(4):
        off = [i for i in range(12) if i not in (v, 4 + v, 8 + v)]
        assert np.all(c["beta"][..., off, v] == 0)
    P = S.predict(c, U, Z, G, hb, S.pooled_gid(gid), "free")
    assert np.abs(P[..., 1:] - Y[..., 1:]).max() < 1e-2
