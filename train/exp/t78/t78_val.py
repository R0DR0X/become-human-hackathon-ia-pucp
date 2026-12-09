"""T78 validation analog (private Kaggle CPU kernel bh-t78-val; T78, S37): V1 / VM gains of the four RH/T-only
candidates vs the C20d analog, per variable.  Information for the parent, not gating (S37; L130: the public board follows
V1 for RH/T only).

Analog = train/exp/t66/t66_val.py "build" (C19 analog: [ens, Da, zoo, LGBr, rollout] with t62_val.weights19, C17b
alphas, U/V distance gate) on the V1 and VM folds with the inputs of train/exp/t62/t62_val.py.
  C20d    : zoo = t66_lib.config_zoo("add_tau10")                      (rollout RH/T 0.15, U 0, V 0.10)
  R20     : C20d with rollout RH/T 0.20 (taken proportionally from the other slots)
  R25     : C20d with rollout RH/T 0.25
  DT20    : C20d with the RH/T channels of the zoo from config_zoo("add_tau20") (U/V zoo = add_tau10)
  R20DT20 : R20 and DT20 together
Checks: the C19 analog must reproduce bh-t62-val (V1 0.497853, VM 0.451038) and C20d - C19 on V1 bh-t66-val's
+0.00048; U and V of every candidate equal the C20d analog exactly.
Reported per fold: score, gain vs the C20d analog, per-variable gain contribution -dr_v / 4 (sums to the gain), dr,
day-bootstrap p5, 5-day block gains.

  OPENBLAS_NUM_THREADS=1 python train/exp/t78/t78_val.py --out DIR --workers 4
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
T58 = os.path.join(HERE, "..", "t58")
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t66"), T58, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."),
                os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t50"),
                os.path.join(HERE, "..", "t43")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
import t66_lib as D6
from common import splits, hours, VARS

FOLDS = ("V1", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = t62_val.BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in FOLDS}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
T62_C19 = {"V1": 0.497852595870631, "VM": 0.4510380767765285}      # bh-t62-val C19 analog
T66_C20D_GAIN_V1 = 0.00048                                         # bh-t66-val add_tau10 V1 gain (rounded)
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
CANDS = {"R20": (np.array([0.20, 0.20, 0.0, 0.10]), "Z10"),
         "R25": (np.array([0.25, 0.25, 0.0, 0.10]), "Z10"),
         "DT20": (W_R19, "ZDT"),
         "R20DT20": (np.array([0.20, 0.20, 0.0, 0.10]), "ZDT")}
NAMES = ["base", "tau10", "tau20"]
CTX, TMP = None, None


def run_task(task):
    fold, name, kind = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    ms = hours(CTX.t[pri]) % 3 == 0
    path = f"{TMP}/{fold}_{name}_{kind}.npz"
    if kind == "b0":
        np.savez(path, b0=L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"])
    else:
        out = D6.member66(CTX, tri, pri, NAMES, **dict(zoo.ZOO[name]))
        np.savez(path, **{k: v[ms] for k, v in out.items()})
    return task, path, round(time.time() - t0, 1)


def weights19(wv):
    """t62_val.weights19: (4, 5) member weights, rollout weight wv taken proportionally from the other slots."""
    W = R.W18.copy()
    for v in range(4):
        W[v] = (1 - wv[v]) * R.W18[v]
        W[v, 4] = wv[v]
    assert np.allclose(W.sum(1), 1)
    return W


def gate(Q, W, alpha, t, days, dg, zc, slot):
    """t62_val.gate (U/V distance gate, U-Net slot -> zoo)."""
    Q = Q.copy()
    di = {x: i for i, x in enumerate(days)}
    drow = np.array([di[s[:8]] for s in t])
    h0 = hours(t) == 0
    delta = KAPPA * np.maximum(0.0, dg - D0)
    for v in GATE_VARS:
        s = np.minimum(delta[drow], W[v, 0] + W[v, 1])
        s = np.where(h0, s * (1 - alpha[v]), s).astype(np.float32)
        Q[..., v] += s[:, None, None] * (zc[..., v] - slot[..., v])
    return Q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t78tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    res = {"smoke_groups": a.smoke, "candidates": {k: {"w_rollout": w.tolist(), "zoo": z} for k, (w, z) in CANDS.items()}}
    dump = lambda: json.dump(res, open(f"{a.out}/t78_val.json", "w"), indent=1, default=float)
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")
    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr

    tasks = [(f, n, "b0") for f in FOLDS for n in D6.Z5] + [(f, n, "m66") for f in FOLDS for n in D6.Z5]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]] * (3 if x[2] == "m66" else 1))
    files = {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for task, path, s in pool.imap_unordered(run_task, tasks):
            files[task] = path
            log(f"fit {task} {s}s [{len(files)}/{len(tasks)}]")

    Xg = ctx.G[:ntr].reshape(ntr, 70, 35, 4)
    hh_tr = hours(d["ttr"])
    li = ctx.lag_rows(A.AR_LAGS)
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    alpha = L.ALPHA17
    W19 = weights19(W_R19)
    res["weights"] = {"C20d": W19.tolist(), **{k: weights19(w).tolist() for k, (w, _) in CANDS.items()}}
    rep, checks = {}, {}
    for f in FOLDS:
        tag = f.lower()
        tr, va = splits(d["ttr"])[f]
        iva = np.flatnonzero(va)
        ms = hh_tr[iva] % 3 == 0
        rs = iva[ms]
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        hv = hours(tv)
        m0, m03 = hv == 0, hv != 0
        ens = None
        for n in BASE[f]:
            x = np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[ms].astype(np.float32)
            ens = x if ens is None else ens + x
        ens /= len(BASE[f])
        lgb = np.load(L.find_input(f"LGBr_{tag}_val.npy", SHA[f"LGBr_{tag}_val.npy"]))[ms].astype(np.float32)
        das = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
               for n in DA[f]]
        da = sum(das) / np.float32(len(das))
        del das
        assert ens.shape == lgb.shape == da.shape == Yv.shape, (ens.shape, lgb.shape, da.shape, Yv.shape)
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zb = [np.load(files[(f, n, "b0")])["b0"] for n in D6.Z5]
        M66 = {n: dict(np.load(files[(f, n, "m66")])) for n in D6.Z5}
        for n in D6.Z5:
            for k, P in M66[n].items():
                assert P.shape == Yv.shape and np.isfinite(P[m03]).all(), (f, n, k, P.shape)
        base = [M66[n]["base"] for n in D6.Z5]
        dry = {x: [M66[n][x] for n in D6.Z5] for x in ("tau10", "tau20")}
        zc = D6.mean_members(zb)                                      # plain zoo5 (rollout fill, as t62_val)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])   # C19 zoo
        Z10 = D6.config_zoo("add_tau10", base, dry, m03, za)
        Z20 = D6.config_zoo("add_tau20", base, dry, m03, za)
        ZDT = Z10.copy()
        ZDT[..., :2] = Z20[..., :2]
        ZOOS = {"Z10": Z10, "ZDT": ZDT}
        chk = np.isin(hv, (9, 12, 15))
        checks[f] = {"a1_09_12_15_vs_b0_max_abs": float(np.abs(za[chk] - zc[chk]).max()),
                     "ZDT_minus_Z10_03_21_mean_abs": np.abs(ZDT[m03] - Z10[m03]).mean((0, 1, 2)).tolist()}
        B, out, info = R.ar_member(ctx, d, Xg, f, mdl, li, H)
        Par, nfill = R.ar_fields(B, out, tv, zc)
        ar = D6.clip_rh(Par)
        del Par, B, out
        ens_c, da_c, lgb_c, h0_c = (D6.clip_rh(x) for x in (ens, da, lgb, h0))
        slot = 0.5 * ens_c + 0.5 * da_c
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        blocks = L.blocks5(days)
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)

        def build(z, W):
            Q = D6.clip_rh(L.materialize([ens_c, da_c, z, lgb_c, ar], h0_c, W, alpha, tv))
            return D6.clip_rh(gate(Q, W, alpha, tv, days, dg, z, slot))

        Q19 = build(za, W19)
        Q20 = build(Z10, W19)
        s19 = L.score_of(*L.day_sse(Q19, Yv, tv)[:2])[0]
        sse0 = L.day_sse(Q20, Yv, tv)[:2]
        nd = sse0[1]
        s0, r0 = L.score_of(*sse0)
        b0s = [L.score_of(sse0[0][i], nd[i])[0] for i in blocks]
        checks[f]["C19_analog"] = s19
        checks[f]["C19_analog_minus_t62"] = s19 - T62_C19[f]
        rep[f] = {"C20d_analog": s0, "C20d_minus_C19": s0 - s19, "r_C20d": r0.round(5).tolist(), "R_lam": info["lam"],
                  "rollout_filled": nfill, "n_days": len(days), "cands": {}}
        log(f, "C19 analog", round(s19, 6), "vs t62", round(s19 - T62_C19[f], 7), "C20d analog", round(s0, 6),
            "C20d - C19", round(s0 - s19, 6))
        for k, (wv, zn) in CANDS.items():
            Q = build(ZOOS[zn], weights19(wv))
            uv_same = bool(np.array_equal(Q[..., 2:], Q20[..., 2:]))
            sse = L.day_sse(Q, Yv, tv)[:2]
            sc, r = L.score_of(*sse)
            bs = [L.score_of(sse[0][i], nd[i])[0] for i in blocks]
            bt = L.boot(sse[0], sse0[0], nd)
            dr = r - r0
            rep[f]["cands"][k] = {"score": sc, "gain": sc - s0, "gain_per_var": dict(zip(VARS, (-dr / 4).round(6).tolist())),
                                  "dr": dr.round(6).tolist(), "p5": bt["p5"], "P>0": bt["P(diff>0)"],
                                  "block_gains": [round(x - y, 5) for x, y in zip(bs, b0s)],
                                  "blocks_positive": int(sum(x > y for x, y in zip(bs, b0s))), "U_V_identical": uv_same}
            log(f, k, json.dumps({x: rep[f]["cands"][k][x] for x in ("gain", "gain_per_var", "p5", "blocks_positive",
                                                                       "U_V_identical")}, default=float))
        res["report"], res["checks"] = rep, checks
        dump()
    for p in files.values():
        os.remove(p)
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("SUMMARY", json.dumps({k: {f: [round(rep[f]["cands"][k]["gain"], 5), rep[f]["cands"][k]["gain_per_var"]]
                                   for f in FOLDS} for k in CANDS}))
    log("DONE")
