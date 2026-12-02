"""T80 evaluation (private Kaggle CPU kernel bh-t80-eval; odd/tasks/model-iteration.md T80, S38; rules in
train/exp/t80/PREREG.md).  Information for the parent; never submits.

Analog = the C20d analog of train/exp/t78/t78_val.py (copied, not imported: t66_val build on the t62_val inputs,
[ens, Da3, zoo add_tau10, LGBr, rollout] with weights19, C17b 00 UTC alphas, U/V distance gate on the U-Net slot) on the
V1 and VM folds.  N = equal-weight float32 mean of the 2 DayNet seeds of the fold (RH clipped).
  (a) third   : slot = (ens + Da3 + N) / 3
  (b) replace : slot = 0.5 ens + 0.5 N          (N replaces Da3)
Checks: C20d analog = bh-t78-val (V1 0.4983326306977176, VM 0.4514645054474772) and C19 analog = bh-t62-val within 1e-6.
Reported: gains vs the C20d analog per variable (-dr_v/4), RH/T and U/V sums, p5, 5-day blocks, per seed; standalone
scored-hour scores of N, its seeds, Da3, Da2 (first two reference Da runs) and ens.
Decision (PREREG): config = larger V1 RH/T gain (ties -> a); promising if that gain >= +0.0005 or N standalone V1 >
Da2 standalone V1; U/V taken from the new slot only if that config's V1 U/V gain > 0.

  OPENBLAS_NUM_THREADS=1 python train/exp/t80/t80_eval.py --out DIR --workers 4 [--self-test] [--smoke N]
--self-test: N := the neutral member (0.5 ens + 0.5 Da3 for a, Da3 for b), so every gain must be ~0 (exit 1 otherwise).
"""
import argparse, glob, hashlib, json, os, sys, time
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
from t80_runs import FOLDS, FOLD_SEEDS, run_name, args_ok

BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = t62_val.BASE (t78_val)
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in FOLDS}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
T62_C19 = {"V1": 0.497852595870631, "VM": 0.4510380767765285}      # bh-t62-val C19 analog
T78_C20D = {"V1": 0.4983326306977176, "VM": 0.4514645054474772}    # bh-t78-val C20d analog
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
CFGS = ("a", "b")
CFG_DESC = {"a": "third: slot = (ens + Da3 + N)/3", "b": "replace: slot = 0.5 ens + 0.5 N"}
BAR_RHT = 0.0005
CTX, TMP = None, None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_task(task):
    """t78_val.run_task with the names t66_val needs (base + tau10)."""
    fold, name, kind = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    ms = hours(CTX.t[pri]) % 3 == 0
    path = f"{TMP}/{fold}_{name}_{kind}.npz"
    if kind == "b0":
        np.savez(path, b0=L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"])
    else:
        out = D6.member66(CTX, tri, pri, ["base", "tau10"], **dict(zoo.ZOO[name]))
        np.savez(path, **{k: v[ms] for k, v in out.items()})
    return task, path, round(time.time() - t0, 1)


def weights19(wv):
    """t62_val.weights19 (as t78_val)."""
    W = R.W18.copy()
    for v in range(4):
        W[v] = (1 - wv[v]) * R.W18[v]
        W[v, 4] = wv[v]
    assert np.allclose(W.sum(1), 1)
    return W


def gate(Q, W, alpha, t, days, dg, zc, slot):
    """t62_val.gate (as t78_val): U/V distance gate, U-Net slot -> zoo."""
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


def decide(rep):
    """PREREG decision from the V1 numbers of the 2-seed member."""
    v1 = {c: rep["V1"]["cfg"][c] for c in CFGS}
    best = max(CFGS, key=lambda c: (round(v1[c]["gain_RHT"], 9), c == "a"))
    g_rht, g_uv = v1[best]["gain_RHT"], v1[best]["gain_UV"]
    alone_n, alone_da2 = rep["V1"]["alone"]["N"], rep["V1"]["alone"]["Da2"]
    prom = bool(g_rht >= BAR_RHT or alone_n > alone_da2)
    return {"config": best, "config_desc": CFG_DESC[best], "V1_gain_RHT": g_rht, "V1_gain_UV": g_uv,
            "V1_alone_N": alone_n, "V1_alone_Da2": alone_da2, "promising": prom,
            "why": {"RHT_gain_ge_0.0005": bool(g_rht >= BAR_RHT), "N_alone_gt_Da2_alone": bool(alone_n > alone_da2)},
            "take_UV": bool(prom and g_uv > 0), "VM_gain": rep["VM"]["cfg"][best]["gain"],
            "VM_gain_RHT": rep["VM"]["cfg"][best]["gain_RHT"], "VM_gain_UV": rep["VM"]["cfg"][best]["gain_UV"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tmp", default="/kaggle/working/t80tmp")
    ap.add_argument("--ver", default="N", choices=["N", "N1"], help="DayNet version (t80_runs.VERSIONS)")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    tag = "t80_eval" + ("" if a.ver == "N" else f"_{a.ver}") + ("_selftest" if a.self_test else "") + ("_smoke" if a.smoke else "")
    res = {"ver": a.ver, "self_test": a.self_test, "smoke_groups": a.smoke, "configs": CFG_DESC, "bar_RHT_V1": BAR_RHT}
    dump = lambda: json.dump(res, open(f"{a.out}/{tag}.json", "w"), indent=1, default=float)
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")
    runs, rinfo = {}, {}
    if not a.self_test:
        for f in FOLDS:
            for s in FOLD_SEEDS:
                n = run_name(f, s, a.ver)
                hits = sorted(glob.glob(f"/kaggle/input/**/{n}_val_scored.npy", recursive=True))
                assert hits, f"missing run {n}"
                j = json.load(open(hits[0].replace("_val_scored.npy", ".json")))
                assert args_ok(j, f, s, a.ver) and j.get("val_finite"), (n, j["args"])
                runs[(f, s)] = hits[0]
                rinfo[n] = {"file": hits[0], "sha256": sha256(hits[0]), "val_score_json": j["val_score"],
                            "params": j["params"], "minutes": j["minutes"], "peak_gpu_mb": j.get("peak_gpu_mb")}
    res["runs"] = rinfo
    dump()
    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr

    tasks = [(f, n, "b0") for f in FOLDS for n in D6.Z5] + [(f, n, "m66") for f in FOLDS for n in D6.Z5]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]] * (2 if x[2] == "m66" else 1))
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
    res["weights_C20d"] = W19.tolist()
    rep, checks = {}, {}
    for f in FOLDS:
        tf = f.lower()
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
        lgb = np.load(L.find_input(f"LGBr_{tf}_val.npy", SHA[f"LGBr_{tf}_val.npy"]))[ms].astype(np.float32)
        das = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
               for n in DA[f]]
        da = sum(das) / np.float32(len(das))
        da2 = D6.clip_rh(sum(das[:2]) / np.float32(2))
        del das
        assert ens.shape == lgb.shape == da.shape == Yv.shape, (ens.shape, lgb.shape, da.shape, Yv.shape)
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zb = [np.load(files[(f, n, "b0")])["b0"] for n in D6.Z5]
        M66 = {n: dict(np.load(files[(f, n, "m66")])) for n in D6.Z5}
        base = [M66[n]["base"] for n in D6.Z5]
        dry = {"tau10": [M66[n]["tau10"] for n in D6.Z5]}
        zc = D6.mean_members(zb)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])   # C19 zoo
        Z10 = D6.config_zoo("add_tau10", base, dry, m03, za)                                       # C20d zoo
        del M66, base, dry, zb
        B, out, info = R.ar_member(ctx, d, Xg, f, mdl, li, H)
        Par, nfill = R.ar_fields(B, out, tv, zc)
        ar = D6.clip_rh(Par)
        del Par, B, out
        ens_c, da_c, lgb_c, h0_c = (D6.clip_rh(x) for x in (ens, da, lgb, h0))
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        blocks = L.blocks5(days)
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)

        def build(z, m0_, m1_):
            slot = 0.5 * m0_ + 0.5 * m1_
            Q = D6.clip_rh(L.materialize([m0_, m1_, z, lgb_c, ar], h0_c, W19, alpha, tv))
            return D6.clip_rh(gate(Q, W19, alpha, tv, days, dg, z, slot))

        def alone(P):
            return L.score_of(*L.day_sse(D6.clip_rh(P), Yv, tv)[:2])[0]

        s19 = L.score_of(*L.day_sse(build(za, ens_c, da_c), Yv, tv)[:2])[0]
        sse0 = L.day_sse(build(Z10, ens_c, da_c), Yv, tv)[:2]
        nd = sse0[1]
        s0, r0 = L.score_of(*sse0)
        b0s = [L.score_of(sse0[0][i], nd[i])[0] for i in blocks]
        checks[f] = {"C19_analog": s19, "C19_minus_t62": s19 - T62_C19[f], "C20d_analog": s0,
                     "C20d_minus_t78": s0 - T78_C20D[f]}
        log(f, "checks", json.dumps(checks[f]))
        if not a.smoke:
            assert abs(checks[f]["C19_minus_t62"]) < 1e-6 and abs(checks[f]["C20d_minus_t78"]) < 1e-6, checks[f]

        def evaluate(m0_, m1_):
            sse = L.day_sse(build(Z10, m0_, m1_), Yv, tv)[:2]
            sc, r = L.score_of(*sse)
            bs = [L.score_of(sse[0][i], nd[i])[0] for i in blocks]
            bt = L.boot(sse[0], sse0[0], nd)
            dr = r - r0
            pv = (-dr / 4)
            return {"score": sc, "gain": sc - s0, "gain_per_var": dict(zip(VARS, pv.round(7).tolist())),
                    "gain_RHT": float(pv[0] + pv[1]), "gain_UV": float(pv[2] + pv[3]), "dr": dr.round(6).tolist(),
                    "p5": bt["p5"], "P>0": bt["P(diff>0)"], "block_gains": [round(x - y, 5) for x, y in zip(bs, b0s)],
                    "blocks_positive": int(sum(x > y for x, y in zip(bs, b0s)))}

        def pair(cfg, X):
            if cfg == "a":
                t3 = ((ens_c + da_c + X) / np.float32(3)).astype(np.float32)
                return t3, t3
            return ens_c, X

        if a.self_test:
            members = {"N": None}
            neutral = {"a": (0.5 * ens_c + 0.5 * da_c).astype(np.float32), "b": da_c}
        else:
            single = [np.load(runs[(f, s)]).astype(np.float32) for s in FOLD_SEEDS]
            for P in single:
                assert P.shape == Yv.shape and np.isfinite(P).all(), (f, P.shape)
            members = {"N": D6.clip_rh(sum(single) / np.float32(len(single)))}
            for s, P in zip(FOLD_SEEDS, single):
                members[f"s{s}"] = D6.clip_rh(P)
            del single
        rf = {"C20d_analog": s0, "r_C20d": r0.round(5).tolist(), "n_days": len(days), "rollout_filled": nfill,
              "R_lam": info["lam"], "alone": {"ens": alone(ens_c), "Da3": alone(da_c), "Da2": alone(da2)}, "cfg": {}}
        for k, X in members.items():
            if X is not None:
                rf["alone"][k] = alone(X)
            for c in CFGS:
                e = evaluate(*pair(c, neutral[c] if X is None else X))
                if k == "N":
                    rf["cfg"][c] = e
                else:
                    rf["cfg"][f"{c}_{k}"] = e
        if a.self_test:
            rf["alone"]["N"] = rf["alone"]["Da2"]
        rep[f] = rf
        log(f, "alone", json.dumps({k: round(v, 5) for k, v in rf["alone"].items()}))
        log(f, json.dumps({c: {x: rf["cfg"][c][x] for x in ("gain", "gain_RHT", "gain_UV", "gain_per_var", "p5",
                                                              "blocks_positive")} for c in rf["cfg"]}, default=float))
        res["report"], res["checks"] = rep, checks
        dump()
    for p in files.values():
        os.remove(p)
    res["decision"] = decide(rep)
    if a.self_test:
        mx = max(abs(rep[f]["cfg"][c]["gain"]) for f in FOLDS for c in CFGS)
        res["self_test_max_abs_gain"] = mx
        res["self_test_pass"] = bool(mx < 1e-6)
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DECISION", json.dumps(res["decision"], default=float))
    if a.self_test:
        log("SELFTEST", "PASS" if res["self_test_pass"] else "FAIL", res["self_test_max_abs_gain"])
        sys.exit(0 if res["self_test_pass"] else 1)
    log("DONE")
