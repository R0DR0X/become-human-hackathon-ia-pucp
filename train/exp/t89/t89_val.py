"""T89 validation (private Kaggle CPU kernel bh-t89-val; odd/tasks/model-iteration.md T89, S41, S42; rules in
train/exp/t89/PREREG.md, written before this kernel ran).

Reference = the C26 analog per fold (t83_val item 1: C20d analog + h00 rh_phys at 00 UTC RH, zoo 0 at 00 UTC RH, alpha_RH
LOBO over V1 u V2, rollout from the rh_phys frame) on V1, V2 (V1-fold slot / LGBr on Jun 16-30) and VM.
  (a) anchor-regression zoo composite ANCH_g (10-day block anchors, g in {0, 3, 10}) added to the zoo at 03-21 UTC (RH/T)
  (b) RH * [es(T_RHw) / es(T_blend)]^kappa, kappa in {0.5, 1}
  (c) level-invariant hour-local ridge (HLd_tau30 design on domain anomalies) at w = 0.15 on RH/T, 03-21 UTC
U/V bit-identical to the C26 analog (asserted).  Verdicts by t89_lib.passes; build arguments in t89_val.json.

  OPENBLAS_NUM_THREADS=1 python train/exp/t89/t89_val.py --out DIR --workers 4 [--smoke N]
"""
import argparse, itertools, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
T58 = os.path.join(HERE, "..", "t58")
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t66"), os.path.join(HERE, "..", "t83"), T58, os.path.join(HERE, ".."),
                os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t25"),
                os.path.join(HERE, "..", "t50")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
import t66_lib as D6
import t83_lib as T83
import t89_lib as K
from common import splits, hours, VARS

FOLDS = ("V1", "V2", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = t62_val.BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in ("V1", "VM")}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
REF_C20D = {"V1": 0.4983326306977176, "VM": 0.4514645054474772, "V2": 0.49813751159975306}   # bh-t78-val, bh-t66-val
REF_C26 = {"V1": 0.4987662849665364, "V2": 0.49848141876422336, "VM": 0.4513530248540273}    # bh-t83-val item1 C26
TOL = 2e-6
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
NAMES = ["base", "tau10"] + [K.anc_name(g) for g in K.GAMMAS]
CTX, ACTX, TMP = None, None, None


def run_task(task):
    fold, name, kind = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    ms = hours(CTX.t[pri]) % 3 == 0
    path = f"{TMP}/{fold}_{name}_{kind}.npz"
    if kind == "b0":
        np.savez(path, b0=L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"])
    elif kind == "li":
        np.savez(path, li=K.li_member(ACTX, tri, pri)[ms])
    else:
        out = K.member89(CTX, tri, pri, NAMES, **dict(zoo.ZOO[name]))
        np.savez(path, **{k: v[ms] for k, v in out.items()})
    return task, path, round(time.time() - t0, 1)


def weights19(wv):
    """t62_val.weights19."""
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


def hour_r(Q, Y, t):
    """(8, 4) RMSE / C per scored hour."""
    hq = hours(t)
    out = np.zeros((8, 4))
    for b in range(8):
        m = hq == 3 * b
        e = Q[m].astype(np.float64) - Y[m].astype(np.float64)
        out[b] = np.sqrt((e ** 2).mean((0, 1, 2))) / L.CNORM
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t89tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    res = {"smoke_groups": a.smoke, "ref_C20d": REF_C20D, "ref_C26": REF_C26, "prereg": "train/exp/t89/PREREG.md",
           "gammas": K.GAMMAS, "kappas": K.KAPPAS, "li_w": K.LI_W, "li_cfg": K.LI_CFG}
    dump = lambda: json.dump(res, open(f"{a.out}/t89_val.json", "w"), indent=1, default=float)
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in ("V1", "VM") for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in ("V1", "VM") for n in DA[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")
    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    ACTX = K.anomaly_ctx(ctx)
    d, ntr = ctx.d, ctx.ntr

    tasks = [(f, n, "b0") for f in FOLDS for n in D6.Z5] + [(f, n, "m89") for f in FOLDS for n in D6.Z5] \
        + [(f, "LI", "li") for f in FOLDS]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6, "LI": 64}
    tasks.sort(key=lambda x: -cost[x[1]] * (len(NAMES) if x[2] == "m89" else 1))
    files = {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for task, path, s in pool.imap_unordered(run_task, tasks):
            files[task] = path
            log(f"fit {task} {s}s [{len(files)}/{len(tasks)}]")
    del ACTX

    Xg = ctx.G[:ntr].reshape(ntr, 70, 35, 4)
    hh_tr = hours(d["ttr"])
    li = ctx.lag_rows(A.AR_LAGS)
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    alpha17 = L.ALPHA17
    W19 = weights19(W_R19)
    W00z = T83.w00_zoo0(W19, zoo_idx=2, slot_idx=(0, 1), v=0)            # [ens, Da, zoo, LGBr, rollout]
    res["weights"] = {"W19": W19.tolist(), "W00_C26": W00z.tolist(), "alpha17": alpha17.tolist()}

    def load_slot(f, ms):
        tag = f.lower()
        ens = None
        for n in BASE[f]:
            x = np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[ms].astype(np.float32)
            ens = x if ens is None else ens + x
        ens /= len(BASE[f])
        lgb = np.load(L.find_input(f"LGBr_{tag}_val.npy", SHA[f"LGBr_{tag}_val.npy"]))[ms].astype(np.float32)
        das = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
               for n in DA[f]]
        return ens, sum(das) / np.float32(len(das)), lgb

    _, va1 = splits(d["ttr"])["V1"]
    iv1 = np.flatnonzero(va1)
    ms1 = hh_tr[iv1] % 3 == 0
    rs1 = iv1[ms1]
    V1IN = load_slot("V1", ms1)

    S, checks = {}, {}
    for f in FOLDS:
        tf = time.time()
        tr, va = splits(d["ttr"])[f]
        iv = np.flatnonzero(va)
        ms = hh_tr[iv] % 3 == 0
        rs = iv[ms]
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        hv = hours(tv)
        m0, m03 = hv == 0, hv != 0
        if f == "V1":
            ens, da, lgb = V1IN
        elif f == "V2":
            sub = np.isin(rs1, rs)
            assert np.array_equal(rs1[sub], rs)
            ens, da, lgb = (x[sub] for x in V1IN)
        else:
            ens, da, lgb = load_slot(f, ms)
        assert ens.shape == lgb.shape == da.shape == Yv.shape, (ens.shape, lgb.shape, da.shape, Yv.shape)
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        mdlp = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=True)
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0p = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        h0p[m0] = L.predict_h00_raw(mdlp, d["Xtr"][rs[m0]], Xg[rs[m0]])
        ck = {"h00_phys_TUV_equal": bool(np.array_equal(h0[m0][..., 1:], h0p[m0][..., 1:]))}
        zb = [np.load(files[(f, n, "b0")])["b0"] for n in D6.Z5]
        M89 = {n: dict(np.load(files[(f, n, "m89")])) for n in D6.Z5}
        for n in D6.Z5:
            for k, P in M89[n].items():
                assert P.shape == Yv.shape and np.isfinite(P[m03]).all(), (f, n, k, P.shape)
        LI = np.load(files[(f, "LI", "li")])["li"]
        assert LI.shape == Yv.shape and np.isfinite(LI[m03]).all(), (f, LI.shape)
        base = [M89[n]["base"] for n in D6.Z5]
        dry = [M89[n]["tau10"] for n in D6.Z5]
        zc = D6.mean_members(zb)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])   # C19 zoo
        Z10 = D6.config_zoo("add_tau10", base, {"tau10": dry}, m03, za)
        ZG = {}
        for g in K.GAMMAS:
            Zx = Z10.copy()
            Zx[m03] = D6.mean_members([P[m03] for P in base] + [D6.mean_members([P[m03] for P in dry]),
                                                                D6.mean_members([M89[n][K.anc_name(g)][m03]
                                                                                 for n in D6.Z5])])
            Zg = Z10.copy()
            Zg[..., :2] = Zx[..., :2]                                    # RH/T only
            ZG[g] = Zg
            ck[f"anc{int(g)}_zoo_RH_T_change_03_21_mean_abs"] = np.abs(Zg[m03][..., :2] - Z10[m03][..., :2]).mean(
                (0, 1, 2)).round(5).tolist()
        del zb, M89, base, dry
        B, out, info = R.ar_member(ctx, d, Xg, f, mdl, li, H)
        ar = D6.clip_rh(R.ar_fields(B, out, tv, zc)[0])
        Bp, outp, infop = T83.ar_member83(ctx, d, Xg, f, mdlp, li, H, rh_phys=True)
        arp = D6.clip_rh(R.ar_fields(Bp, outp, tv, zc)[0])
        ck["rollout_lam"] = {"orig": info["lam"], "phys": infop["lam"]}
        del B, out, Bp, outp
        ens_c, da_c, lgb_c, h0_c, h0p_c = (D6.clip_rh(x) for x in (ens, da, lgb, h0, h0p))
        slot = 0.5 * ens_c + 0.5 * da_c
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)
        ya = Yv[m03][..., :2].astype(np.float64)
        ya = ya - ya.mean((1, 2), keepdims=True)
        ck["LI_anomaly_rmse_RH_T"] = np.sqrt(((LI[m03][..., :2] - ya) ** 2).mean((0, 1, 2))).round(4).tolist()
        S[f] = dict(tv=tv, Yv=Yv, hv=hv, m0=m0, m03=m03, ens=ens_c, da=da_c, lgb=lgb_c, h0=h0_c, h0p=h0p_c, ar=ar,
                    arp=arp, Z10=Z10, ZG=ZG, LI=LI, zc=zc, slot=slot, days=days, dg=dg,
                    drow=np.array([s[:8] for s in tv]))
        checks[f] = ck
        log(f, "members ready", f"{time.time() - tf:.0f}s", json.dumps(ck, default=float))
    for p in files.values():
        os.remove(p)
    res["checks"] = checks
    dump()

    def build(f, Z, W00, h0key, arkey, alpha_rows):
        s = S[f]
        Ps = [s["ens"], s["da"], Z, s["lgb"], s[arkey]]
        Q = D6.clip_rh(T83.materialize83(Ps, s[h0key], W19, W00, alpha_rows, s["m0"]))
        return D6.clip_rh(gate(Q, W19, alpha17, s["tv"], s["days"], s["dg"], Z, s["slot"]))

    def t_rhw(f, Z, alpha_rows):
        """T channel blended with the RH weights (03-21 W19[RH], 00 UTC W00_C26[RH] and alpha_RH) (PREREG b)."""
        s = S[f]
        Ps = [s["ens"], s["da"], Z, s["lgb"], s["arp"]]
        Ar = np.repeat(alpha_rows[:, :1], 4, 1)
        return T83.materialize83(Ps, s["h0p"], K.rh_weights(W19), K.rh_weights(W00z), Ar, s["m0"])[..., 1]

    def arows(f, a_rh=None):
        A_ = np.tile(alpha17, (len(S[f]["tv"]), 1))
        if a_rh is not None:
            A_[:, 0] = a_rh
        return A_

    def evaluate(f, Q, Q0):
        s = S[f]
        assert np.array_equal(Q[..., 2:], Q0[..., 2:]), f"U/V changed on {f}"
        sse = L.day_sse(Q, s["Yv"], s["tv"])[:2]
        sse0 = L.day_sse(Q0, s["Yv"], s["tv"])[:2]
        nd = sse0[1]
        sc, r = L.score_of(*sse)
        s0, r0 = L.score_of(*sse0)
        bl = L.blocks5(s["days"])
        bg = [L.score_of(sse[0][i], nd[i])[0] - L.score_of(sse0[0][i], nd[i])[0] for i in bl]
        bt = L.boot(sse[0], sse0[0], nd)
        gv = -(r - r0) / 4
        e = {"score": sc, "gain": sc - s0, "gain_RH_T": float(gv[0] + gv[1]),
             "gain_per_var": dict(zip(VARS, gv.round(6).tolist())), "dr": (r - r0).round(6).tolist(),
             "p5": bt["p5"], "P>0": bt["P(diff>0)"], "block_gains": [round(x, 6) for x in bg],
             "blocks_positive": int(sum(x > 0 for x in bg))}
        if f in ("V1", "V2"):
            dh = hour_r(Q, s["Yv"], s["tv"]) - hour_r(Q0, s["Yv"], s["tv"])
            e["dr_per_hour_RH_T"] = {str(3 * b): dh[b, :2].round(6).tolist() for b in range(8)}
        return e

    # ---- reference C20d analog (check) and the C26 analog (reference)
    rep = {f: {} for f in FOLDS}
    for f in FOLDS:
        Q20 = build(f, S[f]["Z10"], W19, "h0", "ar", arows(f))
        sc = L.score_of(*L.day_sse(Q20, S[f]["Yv"], S[f]["tv"])[:2])[0]
        rep[f]["C20d_analog"] = {"score": sc, "minus_ref": sc - REF_C20D[f]}
        log(f, "C20d analog", round(sc, 7), "vs ref", round(sc - REF_C20D[f], 8))
        del Q20

    def alpha_sums(f):
        s = S[f]
        m0 = s["m0"]
        Bk = T83.blend00([s["ens"], s["da"], s["Z10"], s["lgb"], s["arp"]], W00z, m0)
        Hk = s["h0p"][m0][..., 0].astype(np.float64)
        Y = s["Yv"][m0][..., 0].astype(np.float64)
        dr = s["drow"][m0]
        e, hb = (Y - Bk).reshape(len(dr), -1), (Hk - Bk).reshape(len(dr), -1)
        return T83.per_day_sums(dr, e, hb)

    sums = {f: alpha_sums(f) for f in ("V1", "V2")}
    pool = [(f, x) for f in ("V1", "V2") for x in sums[f]]
    tot = lambda keep: (sum(sums[f][x][0] for f, x in pool if keep(x)), sum(sums[f][x][1] for f, x in pool if keep(x)))
    n_, d_ = tot(lambda x: True)
    a_build = float(np.clip(n_ / d_, 0, 1))
    a_lobo = {}
    for k in range(6):
        n_, d_ = tot(lambda x: T83.june_block(x) != k)
        a_lobo[k] = float(np.clip(n_ / d_, 0, 1))
    res["alpha_RH"] = {"build": a_build, "lobo_by_block": a_lobo}
    AR = {}
    for f in FOLDS:
        AR[f] = arows(f, a_build) if f == "VM" else arows(f, np.array([a_lobo[T83.june_block(x)] for x in S[f]["drow"]]))
        S[f]["Q26"] = build(f, S[f]["Z10"], W00z, "h0p", "arp", AR[f])
        sc, r = L.score_of(*L.day_sse(S[f]["Q26"], S[f]["Yv"], S[f]["tv"])[:2])
        rep[f]["C26_analog"] = {"score": sc, "minus_ref": sc - REF_C26[f], "r": r.round(5).tolist(),
                                "n_days": len(S[f]["days"])}
        log(f, "C26 analog", round(sc, 7), "vs ref", round(sc - REF_C26[f], 8))
    refs_ok = all(abs(rep[f][k]["minus_ref"]) < TOL for f in FOLDS for k in ("C20d_analog", "C26_analog"))
    res["reference_checks_ok"] = refs_ok
    res["report"] = rep
    dump()
    if not refs_ok:
        log("REFERENCE CHECK FAILED" + (" (smoke: expected)" if a.smoke else ""))
        if not a.smoke:
            res["verdicts"] = {"invalid": "reference check failed: no build"}
            res["build_args"] = None
            dump()
            raise SystemExit(1)

    # ---- variants
    def variant(f, g=None, k=None, w=None):
        """C26 analog with (a) gamma g, (b) kappa k, (c) weight w (None = item off); PREREG order a -> c -> b."""
        s = S[f]
        Z = s["Z10"] if g is None else s["ZG"][g]
        Q = s["Q26"] if g is None else build(f, Z, W00z, "h0p", "arp", AR[f])
        if w is not None:
            Q = K.apply_li(Q, s["LI"], s["m03"], w)
        if k is not None:
            Tr = t_rhw(f, Z, AR[f])
            if w is not None:
                Tr = K.apply_li_T(Tr, s["LI"], s["m03"], w)
            Q = K.vp_factor(Q, Tr, k)
        return Q

    G, R_ = {}, {}

    def run(key, **kw):
        R_[key] = {f: evaluate(f, variant(f, **kw), S[f]["Q26"]) for f in FOLDS}
        G[key] = {f: (R_[key][f]["gain_RH_T"], R_[key][f]["gain"]) for f in FOLDS}
        log(key, json.dumps({f: {"RH_T": round(R_[key][f]["gain_RH_T"], 6), "RH": R_[key][f]["gain_per_var"]["RH"],
                                 "T": R_[key][f]["gain_per_var"]["T"], "p5": round(R_[key][f]["p5"], 6),
                                 "blocks+": R_[key][f]["blocks_positive"]} for f in FOLDS}))
        res["variants"] = R_
        dump()

    for g in K.GAMMAS:
        run(f"a_g{int(g)}", g=g)
    for k in K.KAPPAS:
        run(f"b_k{k}", k=k)
    for w in (K.LI_W,) + K.LI_W_INFO:
        run(f"c_w{w}", w=w)
    # T_RHw - T_blend diagnostic
    res["T_RHw_minus_T_blend"] = {}
    for f in FOLDS:
        dT = t_rhw(f, S[f]["Z10"], AR[f]) - S[f]["Q26"][..., 1]
        res["T_RHw_minus_T_blend"][f] = {"mean": float(dT.mean()), "mean_abs": float(np.abs(dT).mean()),
                                         "p99_abs": float(np.quantile(np.abs(dT), 0.99))}
    mean12 = lambda key: 0.5 * (G[key]["V1"][0] + G[key]["V2"][0])

    def pick(keys):
        ok = [x for x in keys if K.passes(G[x])]
        best = max(ok or keys, key=mean12)
        return best, bool(ok)

    V = {}
    ka, pa = pick([f"a_g{int(g)}" for g in K.GAMMAS])
    kb, pb = pick([f"b_k{k}" for k in K.KAPPAS])
    kc = f"c_w{K.LI_W}"
    V["a"] = {"key": ka, "gamma": float(ka.split("_g")[1]), "pass": pa, "gains": G[ka],
              "all": {x: {"gains": G[x], "pass": K.passes(G[x])} for x in G if x.startswith("a_")}}
    V["b"] = {"key": kb, "kappa": float(kb.split("_k")[1]), "pass": pb, "gains": G[kb],
              "all": {x: {"gains": G[x], "pass": K.passes(G[x])} for x in G if x.startswith("b_")}}
    V["c"] = {"key": kc, "w": K.LI_W, "pass": K.passes(G[kc]), "gains": G[kc]}
    par = {"a": V["a"]["gamma"], "b": V["b"]["kappa"], "c": K.LI_W}
    for r in (2, 3):
        for sub in itertools.combinations("abc", r):
            key = "".join(sub)
            run(f"combo_{key}", g=par["a"] if "a" in sub else None, k=par["b"] if "b" in sub else None,
                w=par["c"] if "c" in sub else None)
            V.setdefault("combinations", {})[key] = {"gains": G[f"combo_{key}"], "pass": K.passes(G[f"combo_{key}"])}
    passing = [x for x in "abc" if V[x]["pass"]]
    build_c = list(passing)
    if len(passing) >= 2:
        u = "".join(passing)
        if V["combinations"][u]["pass"]:
            build_c.append(u)
    res["verdicts"] = V
    res["build_args"] = {"cands": ",".join(build_c) or "none", "gamma": par["a"], "kappa": par["b"], "li_w": par["c"]}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("SUMMARY", json.dumps({x: {f: [round(G[x][f][0], 6), round(G[x][f][1], 6)] for f in FOLDS} for x in G}))
    log("VERDICTS", json.dumps({x: {"key": V[x]["key"], "pass": V[x]["pass"]} for x in "abc"}),
        json.dumps(V["combinations"]))
    log("BUILD_ARGS", json.dumps(res["build_args"]))
    log("DONE")
