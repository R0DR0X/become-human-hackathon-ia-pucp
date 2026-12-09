"""T83 validation (private Kaggle CPU kernel bh-t83-val; T83, S41; rules in train/exp/t83/PREREG.md, fixed before
this kernel ran).

Reference = the C20d analog per fold (t78_val build(Z10, W19); V2 as t66_val: V1-fold slot and LGBr on Jun 16-30, zoo,
00 UTC model, rollout and gate refitted on <= Jun 15).
  Item 1: C26 analog = rh_phys 00 UTC model for RH + zoo weight 0 at 00 UTC RH (to the slot) + alpha_RH refitted on
          V1 u V2 (calendar 5-day blocks, LOBO) + rollout re-run from the rh_phys 00 UTC frame.
  Item 2: lambda . D on the groups RH 00, RH 03-21, V (D = fold-period mean of ZA - SLOT), fitted per fold with LOBO
          over blocks5, pooled lambda_val over V1 u V2; on the C20d base and on the C26 base.
Outputs t83_val.json with the verdicts and the build arguments.  Never builds or submits anything.

  OPENBLAS_NUM_THREADS=1 python train/exp/t83/t83_val.py --out DIR --workers 4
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
import t83_lib as T83
from common import splits, hours, VARS, C as CNORM

FOLDS = ("V1", "V2", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = t62_val.BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in ("V1", "VM")}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
REF_C20D = {"V1": 0.4983326306977176, "VM": 0.4514645054474772, "V2": 0.49813751159975306}   # bh-t78-val, bh-t66-val
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
NAMES = ["base", "tau10"]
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


def r00(Q, Y, m0):
    return float(np.sqrt(((Q[m0][..., 0].astype(np.float64) - Y[m0][..., 0]) ** 2).mean()) / CNORM[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t83tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    res = {"smoke_groups": a.smoke, "ref_C20d": REF_C20D, "prereg": "train/exp/t83/PREREG.md"}
    dump = lambda: json.dump(res, open(f"{a.out}/t83_val.json", "w"), indent=1, default=float)
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in ("V1", "VM") for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in ("V1", "VM") for n in DA[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")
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
    alpha17 = L.ALPHA17
    W19 = weights19(W_R19)
    W00z = T83.w00_zoo0(W19, zoo_idx=2, slot_idx=(0, 1), v=0)            # [ens, Da, zoo, LGBr, rollout]
    res["weights"] = {"W19": W19.tolist(), "W00_item1": W00z.tolist(), "alpha17": alpha17.tolist()}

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

    # V1 scored rows (the V2 slot / LGBr are their Jun 16-30 subset)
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
        M66 = {n: dict(np.load(files[(f, n, "m66")])) for n in D6.Z5}
        for n in D6.Z5:
            for k, P in M66[n].items():
                assert P.shape == Yv.shape and np.isfinite(P[m03]).all(), (f, n, k, P.shape)
        base = [M66[n]["base"] for n in D6.Z5]
        dry = {"tau10": [M66[n]["tau10"] for n in D6.Z5]}
        zc = D6.mean_members(zb)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])   # C19 zoo
        Z10 = D6.config_zoo("add_tau10", base, dry, m03, za)
        del zb, M66, base, dry
        # rollout: T58 (check of the copy) and the rh_phys re-run
        B, out, info = R.ar_member(ctx, d, Xg, f, mdl, li, H)
        ar = D6.clip_rh(R.ar_fields(B, out, tv, zc)[0])
        B2, out2, info2 = T83.ar_member83(ctx, d, Xg, f, mdl, li, H, rh_phys=False)
        ar2 = D6.clip_rh(R.ar_fields(B2, out2, tv, zc)[0])
        ck["ar_member83_equals_t58"] = bool(np.array_equal(ar, ar2))
        Bp, outp, infop = T83.ar_member83(ctx, d, Xg, f, mdlp, li, H, rh_phys=True)
        arp = D6.clip_rh(R.ar_fields(Bp, outp, tv, zc)[0])
        ck["rollout_lam"] = {"orig": info["lam"], "phys": infop["lam"]}
        ck["arp_minus_ar_mean_abs_per_var"] = np.abs(arp - ar).mean((0, 1, 2)).tolist()
        del B, out, B2, out2, Bp, outp, ar2
        ens_c, da_c, lgb_c, h0_c, h0p_c = (D6.clip_rh(x) for x in (ens, da, lgb, h0, h0p))
        slot = 0.5 * ens_c + 0.5 * da_c
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)
        Dm = np.stack([(za[hv == hh].astype(np.float64) - slot[hv == hh].astype(np.float64)).mean(0)
                       for hh in range(0, 24, 3)])
        S[f] = dict(tv=tv, Yv=Yv, hv=hv, m0=m0, ens=ens_c, da=da_c, lgb=lgb_c, h0=h0_c, h0p=h0p_c, ar=ar, arp=arp,
                    Z10=Z10, zc=zc, slot=slot, days=days, dg=dg, Dfull=Dm[hv // 3],
                    drow=np.array([s[:8] for s in tv]))
        checks[f] = ck
        log(f, "members ready", f"{time.time() - tf:.0f}s", json.dumps(ck, default=float))
    for p in files.values():
        os.remove(p)
    res["checks"] = checks
    dump()

    def build(f, W00, h0key, arkey, alpha_rows):
        s = S[f]
        Ps = [s["ens"], s["da"], s["Z10"], s["lgb"], s[arkey]]
        Q = D6.clip_rh(T83.materialize83(Ps, s[h0key], W19, W00, alpha_rows, s["m0"]))
        return D6.clip_rh(gate(Q, W19, alpha17, s["tv"], s["days"], s["dg"], s["Z10"], s["slot"]))

    def arows(f, a_rh=None):
        A_ = np.tile(alpha17, (len(S[f]["tv"]), 1))
        if a_rh is not None:
            A_[:, 0] = a_rh
        return A_

    def evaluate(f, Q, Q0):
        s = S[f]
        sse = L.day_sse(Q, s["Yv"], s["tv"])[:2]
        sse0 = L.day_sse(Q0, s["Yv"], s["tv"])[:2]
        nd = sse0[1]
        sc, r = L.score_of(*sse)
        s0, r0 = L.score_of(*sse0)
        bl = L.blocks5(s["days"])
        bg = [L.score_of(sse[0][i], nd[i])[0] - L.score_of(sse0[0][i], nd[i])[0] for i in bl]
        bt = L.boot(sse[0], sse0[0], nd)
        return {"score": sc, "gain": sc - s0, "gain_per_var": dict(zip(VARS, (-(r - r0) / 4).round(6).tolist())),
                "r00_RH": r00(Q, s["Yv"], s["m0"]), "dr00_RH_improvement": r00(Q0, s["Yv"], s["m0"]) - r00(Q, s["Yv"], s["m0"]),
                "p5": bt["p5"], "P>0": bt["P(diff>0)"], "block_gains": [round(x, 6) for x in bg],
                "blocks_positive": int(sum(x > 0 for x in bg))}

    # ---- reference C20d analog
    REF, rep = {}, {f: {} for f in FOLDS}
    for f in FOLDS:
        REF[f] = build(f, W19, "h0", "ar", arows(f))
        sc, r = L.score_of(*L.day_sse(REF[f], S[f]["Yv"], S[f]["tv"])[:2])
        rep[f]["C20d_analog"] = {"score": sc, "minus_ref": sc - REF_C20D[f], "r": r.round(5).tolist(),
                                 "r00_RH": r00(REF[f], S[f]["Yv"], S[f]["m0"]), "n_days": len(S[f]["days"])}
        log(f, "C20d analog", round(sc, 7), "vs ref", round(sc - REF_C20D[f], 8))
    res["report"] = rep
    dump()
    if not a.smoke:
        assert all(abs(rep[f]["C20d_analog"]["minus_ref"]) < 2e-6 for f in FOLDS), rep

    # ---- item 1: alpha sums per day (00 UTC RH rows), for the variants with / without the rollout re-run
    def alpha_sums(f, arkey):
        s = S[f]
        m0 = s["m0"]
        Bk = T83.blend00([s["ens"], s["da"], s["Z10"], s["lgb"], s[arkey]], W00z, m0)
        Hk = s["h0p"][m0][..., 0].astype(np.float64)
        Y = s["Yv"][m0][..., 0].astype(np.float64)
        dr = s["drow"][m0]
        e, hb = (Y - Bk).reshape(len(dr), -1), (Hk - Bk).reshape(len(dr), -1)
        return T83.per_day_sums(dr, e, hb)

    item1 = {}
    for var_name, arkey in (("C_noroll", "ar"), ("C26", "arp")):
        sums = {f: alpha_sums(f, arkey) for f in ("V1", "V2", "VM")}
        pool = [(f, x) for f in ("V1", "V2") for x in sums[f]]
        tot = lambda keep: (sum(sums[f][x][0] for f, x in pool if keep(x)), sum(sums[f][x][1] for f, x in pool if keep(x)))
        n_, d_ = tot(lambda x: True)
        a_build = float(np.clip(n_ / d_, 0, 1))
        a_lobo = {}
        for k in range(6):
            n_, d_ = tot(lambda x: T83.june_block(x) != k)
            a_lobo[k] = float(np.clip(n_ / d_, 0, 1))
        vert = {f: T83.ratio(sums[f], list(sums[f]), 0, 1)[0] for f in ("V1", "V2", "VM")}
        item1[var_name] = {"alpha_build": a_build, "alpha_lobo_by_block": a_lobo, "alpha_vertex_per_fold": vert}
        for f in FOLDS:
            if f == "VM":
                ar_ = arows(f, a_build)
            else:
                ar_ = arows(f, np.array([a_lobo[T83.june_block(x)] for x in S[f]["drow"]]))
            Q = build(f, W00z, "h0p", arkey, ar_)
            item1[var_name][f] = evaluate(f, Q, REF[f])
            if var_name == "C26":
                S[f]["Q26"] = Q
                if f != "VM":
                    item1["C26_alpha_build_in_sample_" + f] = evaluate(f, build(f, W00z, "h0p", arkey, arows(f, a_build)), REF[f])
        log("item1", var_name, json.dumps({"alpha_build": a_build, **{f: [round(item1[var_name][f]["gain"], 6),
                                           round(item1[var_name][f]["dr00_RH_improvement"], 5)] for f in FOLDS}}))
    for f in FOLDS:                                         # diagnostics (a) and (b) alone, C17b alpha
        item1.setdefault("A_phys_only", {})[f] = evaluate(f, build(f, W19, "h0p", "ar", arows(f)), REF[f])
        item1.setdefault("B_zoo0_only", {})[f] = evaluate(f, build(f, W00z, "h0", "ar", arows(f)), REF[f])
    c = item1["C26"]
    lit_kill = (c["V1"]["dr00_RH_improvement"] < T83.KILL_DR00 and c["V2"]["dr00_RH_improvement"] < T83.KILL_DR00) \
        or c["VM"]["gain"] < T83.KILL_VM
    strict_kill = (c["V1"]["dr00_RH_improvement"] < T83.KILL_DR00 or c["V2"]["dr00_RH_improvement"] < T83.KILL_DR00) \
        or c["VM"]["gain"] < T83.KILL_VM
    item1["verdict"] = {"killed_literal": bool(lit_kill), "killed_strict": bool(strict_kill),
                        "build_C26": not lit_kill, "flag_readings_disagree": bool(lit_kill != strict_kill)}
    res["item1"] = item1
    dump()
    log("item1 verdict", json.dumps(item1["verdict"]))

    # ---- item 2: lambda . D on a base
    def item2(base_key):
        out = {}
        sums = {}
        for f in FOLDS:
            s = S[f]
            Q0 = REF[f] if base_key == "C20d" else s["Q26"]
            sums[f] = T83.lam_sums(Q0, s["Yv"], s["Dfull"], s["hv"], s["drow"])
        lam_val = {g: T83.ratio({**{("V1", x): v for x, v in sums["V1"][g].items()},
                                 **{("V2", x): v for x, v in sums["V2"][g].items()}},
                                [("V1", x) for x in sums["V1"][g]] + [("V2", x) for x in sums["V2"][g]],
                                -T83.LAM_MAX, T83.LAM_MAX)[0] for g in T83.GROUPS2}
        out["lam_val"] = lam_val
        for f in FOLDS:
            s = S[f]
            Q0 = REF[f] if base_key == "C20d" else s["Q26"]
            vert = {g: T83.ratio(sums[f][g], list(sums[f][g]), -T83.LAM_MAX, T83.LAM_MAX)[0] for g in T83.GROUPS2}
            n = len(s["tv"])
            full = {g: np.full(n, vert[g]) for g in T83.GROUPS2}
            o = {"vertex": vert, "in_sample": evaluate(f, T83.apply_lam(Q0, s["Dfull"], s["hv"], full), Q0)}
            o["lam_val_applied"] = evaluate(f, T83.apply_lam(Q0, s["Dfull"], s["hv"],
                                                             {g: np.full(n, lam_val[g]) for g in T83.GROUPS2}), Q0)
            if f != "VM":
                bl = L.blocks5(s["days"])
                rows_l = {g: np.zeros(n) for g in T83.GROUPS2}
                lob = []
                for i in bl:
                    held = [s["days"][j] for j in i]
                    keep = [x for x in s["days"] if x not in held]
                    lb = {g: T83.ratio(sums[f][g], keep, -T83.LAM_MAX, T83.LAM_MAX)[0] for g in T83.GROUPS2}
                    lob.append(lb)
                    r = np.isin(s["drow"], held)
                    for g in T83.GROUPS2:
                        rows_l[g][r] = lb[g]
                o["lobo_lams"] = lob
                o["lobo"] = evaluate(f, T83.apply_lam(Q0, s["Dfull"], s["hv"], rows_l), Q0)
            o["D_stats"] = {"DD_over_N_RH00": float((s["Dfull"][s["m0"]][..., 0] ** 2).mean()),
                            "DD_over_N_RH03": float((s["Dfull"][~s["m0"]][..., 0] ** 2).mean()),
                            "DD_over_N_V": float((s["Dfull"][..., 3] ** 2).mean()),
                            "mean_D_RH00": float(s["Dfull"][s["m0"]][..., 0].mean()),
                            "mean_D_RH03": float(s["Dfull"][~s["m0"]][..., 0].mean()),
                            "mean_D_V": float(s["Dfull"][..., 3].mean())}
            out[f] = o
        signs = lam_val["RH00"] < 0 and lam_val["RH03"] < 0
        gains = out["V1"]["lobo"]["gain"] >= T83.BUILD_GAIN and out["V2"]["lobo"]["gain"] >= T83.BUILD_GAIN
        out["rule"] = {"rh_signs_negative": bool(signs), "lobo_gain_V1_V2_ge_bar": bool(gains),
                       "lobo_gain_V1_ge_bar": bool(out["V1"]["lobo"]["gain"] >= T83.BUILD_GAIN),
                       "pass": bool(signs and gains)}
        return out

    it2 = {"C20d": item2("C20d"), "C26": item2("C26")}
    it2["verdict"] = {"build_C26v": it2["C20d"]["rule"]["pass"],
                      "build_C26b": bool(item1["verdict"]["build_C26"] and it2["C20d"]["rule"]["pass"]
                                         and it2["C26"]["rule"]["pass"])}
    res["item2"] = it2
    for b in ("C20d", "C26"):
        log("item2", b, "lam_val", json.dumps(it2[b]["lam_val"]), json.dumps(
            {f: {"vertex": {g: round(v, 4) for g, v in it2[b][f]["vertex"].items()},
                 "lobo_gain": round(it2[b][f]["lobo"]["gain"], 6) if "lobo" in it2[b][f] else None,
                 "lam_val_gain": round(it2[b][f]["lam_val_applied"]["gain"], 6)} for f in FOLDS}), json.dumps(it2[b]["rule"]))
    log("item2 verdict", json.dumps(it2["verdict"]))
    cands = (["C26", "C26m"] if item1["verdict"]["build_C26"] else []) + (["C26v"] if it2["verdict"]["build_C26v"] else []) \
        + (["C26b"] if it2["verdict"]["build_C26b"] else [])
    fmt = lambda lv: ",".join(f"{g}={lv[g]!r}" for g in T83.GROUPS2)
    res["build_args"] = {"cands": cands, "alpha_rh": item1["C26"]["alpha_build"], "lam_c20d": fmt(it2["C20d"]["lam_val"]),
                         "lam_c26": fmt(it2["C26"]["lam_val"])}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("BUILD_ARGS", json.dumps(res["build_args"]))
    log("DONE")
