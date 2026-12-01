"""T65 validation analog (private Kaggle CPU kernel bh-t65-val; T65, S32; PREREG.md): V1 / VM gain of the C20r analog
(C19 analog with the T58 rollout R replaced by the rollout v2 member R2) vs the C19 analog.  Information only, it does
not gate the build (S32).  Inputs, members, the C19 analog and the gate come from train/exp/t62/t62_val.py (imported:
run_task, gate, weights19, mean_members, clip_rh); the main block below follows t62_val's main.
Reported per fold: score, gain vs the C19 analog, per-variable dr, day-bootstrap p5, 5-day block gains; L94 verdict.
Diagnostics: R / R2 alone, the 6 bag components (alone and inside the analog), ablations tau30 / hl, error correlation.

  OPENBLAS_NUM_THREADS=1 python train/exp/t65/t65_val.py --out DIR --workers 4
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t62"), HERE]
import numpy as np
import t62_val as V                       # sets the t58 / t29 / t25 / t50 / t43 paths and loads the input sha256 maps
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
import t65_lib as T
from common import splits, hours

FOLDS = V.FOLDS
T62_C19_GAIN = {"V1": 0.00057, "VM": 0.00106}        # C19 - C18r analog of bh-t62-val
T54_R_ALONE = {"V1": 0.40670, "VM": 0.35331}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t65tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    V.TMP = a.tmp
    BASE, DA, SHA, SHA_DA = V.BASE, V.DA, V.SHA, V.SHA_DA
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")
    V.CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr

    tasks = [(f, n, "b0") for f in FOLDS for n in L.Z5] + [(f, n, "a1") for f in FOLDS for n in V.HL4]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]])
    files = {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for task, path, s in pool.imap_unordered(V.run_task, tasks):
            files[task] = path
            log(f"fit {task} {s}s [{len(files)}/{len(tasks)}]")

    Xg = ctx.G[:ntr].reshape(ntr, 70, 35, 4)
    hh_tr = hours(d["ttr"])
    S, models = {}, {}
    for fold in FOLDS:
        tag = fold.lower()
        tr, va = splits(d["ttr"])[fold]
        iva = np.flatnonzero(va)
        ms = hh_tr[iva] % 3 == 0
        rs = iva[ms]
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        m0 = hours(tv) == 0
        ens = None
        for n in BASE[fold]:
            x = np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[ms].astype(np.float32)
            ens = x if ens is None else ens + x
        ens /= len(BASE[fold])
        lgb = np.load(L.find_input(f"LGBr_{tag}_val.npy", SHA[f"LGBr_{tag}_val.npy"]))[ms].astype(np.float32)
        das = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
               for n in DA[fold]]
        da = sum(das) / np.float32(len(das))
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        models[fold] = mdl
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zm = [np.load(files[(fold, n, "b0")]) for n in L.Z5]
        za = []
        for n, P in zip(L.Z5, zm):
            if n in V.HL4:
                Pa = np.load(files[(fold, n, "a1")])
                assert Pa.shape == P.shape and np.isfinite(Pa[~m0]).all(), (n, Pa.shape, P.shape)
                P = P.copy()
                P[~m0] = Pa[~m0]
            za.append(P)
        S[fold] = dict(t=tv, Y=Yv, ens_c=V.clip_rh(ens), da_c=V.clip_rh(da), lgb_c=V.clip_rh(lgb), h0_c=V.clip_rh(h0),
                       zc=V.mean_members(zm), za=V.mean_members(za), tr=tr)
        del za, zm
        days = L.day_sse(Yv, Yv, tv)[2]
        S[fold]["days"], S[fold]["blocks"] = days, L.blocks5(days)
        log(fold, "inputs ready", len(tv), "scored rows", len(days), "days")
    for p in files.values():
        os.remove(p)

    # ---- R (T58) and R2 (rollout v2, PREREG) per fold
    li = ctx.lag_rows(A.AR_LAGS)
    res = {"smoke_groups": a.smoke, "R": {}, "R2": {}}
    for f in FOLDS:
        B, out, info = R.ar_member(ctx, d, Xg, f, models[f], li, H)
        Par, _ = R.ar_fields(B, out, S[f]["t"], S[f]["zc"])
        S[f]["ar_c"] = V.clip_rh(Par)
        res["R"][f] = {"lam": info["lam"]}
        _, pri = ctx.rows(f)
        r0 = pri[ctx.hh[pri] == 0]
        F0 = H.predict_h00(models[f], ctx.X[r0], ctx.G[r0].reshape(-1, 70, 35, 4)).reshape(-1, 2450, 4)
        z0f = dict(zip(A.day_of(ctx.t[r0]), F0))
        S[f]["r2"], S[f]["comp"] = {}, None
        for wt in T.WEIGHTINGS:
            tw = time.time()
            P2, comps, inf2 = T.ar2_member(ctx, f, z0f, li, S[f]["t"], S[f]["zc"], weighting=wt)
            S[f]["r2"][wt] = P2
            if wt == "hl_tau30":
                S[f]["comp"] = {f"k{k}_lam{lam}": V.clip_rh(c) for (k, lam), c in comps.items()}
            del comps
            inf2["seconds"] = round(time.time() - tw, 1)
            res["R2"][f"{f}_{wt}"] = inf2
            log("R2", f, wt, inf2["seconds"], "s, filled", inf2["scored_rows_filled"])

    alpha = L.ALPHA17
    Wr = R.weights(V.W_R)
    W19 = V.weights19(V.W_R19)
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    res["gate"] = {}
    rep, alone = {}, {}
    for f in FOLDS:
        s = S[f]
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        trX = np.array([dm[x][list(V.GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(V.GATE_VARS)] for x in s["days"]])
        dg = A.mahalanobis(vX, trX)
        res["gate"][f] = {"n_d_gt_D0": int((dg > V.D0).sum())}
        slot = 0.5 * s["ens_c"] + 0.5 * s["da_c"]
        mat = lambda W, z, ar: V.clip_rh(L.materialize([s["ens_c"], s["da_c"], z, s["lgb_c"], ar], s["h0_c"], W,
                                                       alpha, s["t"]))
        g = lambda Q, W, z: V.clip_rh(V.gate(Q, W, alpha, s["t"], s["days"], dg, z, slot))
        c19 = lambda ar: g(mat(W19, s["za"], ar), W19, s["za"])
        Q = {"C18r": mat(Wr, s["zc"], s["ar_c"]), "C19": c19(s["ar_c"]), "C20r": c19(s["r2"]["hl_tau30"]),
             "C20r_abl_tau30": c19(s["r2"]["tau30"]), "C20r_abl_hl": c19(s["r2"]["hl"])}
        for n, c in s["comp"].items():
            Q[f"C20r_comp_{n}"] = c19(c)
        sse = {n: L.day_sse(q, s["Y"], s["t"])[:2] for n, q in Q.items()}
        nd = sse["C19"][1]
        s19, r19 = L.score_of(*sse["C19"])
        s18 = L.score_of(*sse["C18r"])[0]
        b19 = [L.score_of(sse["C19"][0][i], nd[i])[0] for i in s["blocks"]]
        rep[f] = {"C19_analog": s19, "C18r_analog": s18, "C19_minus_C18r": s19 - s18,
                  "C19_minus_C18r_vs_t62": s19 - s18 - T62_C19_GAIN[f]}
        for n in Q:
            if n in ("C19", "C18r"):
                continue
            sc_, r = L.score_of(*sse[n])
            bs = [L.score_of(sse[n][0][i], nd[i])[0] for i in s["blocks"]]
            bt = L.boot(sse[n][0], sse["C19"][0], nd)
            rep[f][n] = {"score": sc_, "gain": sc_ - s19, "dr": (r - r19).round(5).tolist(), "p5": bt["p5"],
                         "block_gains": [round(x - y, 5) for x, y in zip(bs, b19)]}
        # alone scores and error correlations (diagnostics)
        al = {"R": L.score_of(*L.day_sse(s["ar_c"], s["Y"], s["t"])[:2])[0]}
        for wt, P2 in s["r2"].items():
            al[f"R2_{wt}"] = L.score_of(*L.day_sse(P2, s["Y"], s["t"])[:2])[0]
        for n, c in s["comp"].items():
            al[f"comp_{n}"] = L.score_of(*L.day_sse(c, s["Y"], s["t"])[:2])[0]
        al["R_vs_t54"] = al["R"] - T54_R_ALONE[f]
        al["corr_day_R_vs_C19"] = A.day_err_corr(s["ar_c"], Q["C19"], s["Y"], s["t"])[0]
        al["corr_day_R2_vs_C19"] = A.day_err_corr(s["r2"]["hl_tau30"], Q["C19"], s["Y"], s["t"])[0]
        al["corr_day_R2_vs_R"] = A.day_err_corr(s["r2"]["hl_tau30"], s["ar_c"], s["Y"], s["t"])[0]
        alone[f] = al
        log(f, json.dumps({n: (round(v["gain"], 5), round(v["p5"], 5)) if isinstance(v, dict) else round(v, 6)
                           for n, v in rep[f].items()}))
        log(f, "alone", json.dumps({k: round(v, 5) for k, v in al.items()}))
        del Q
    res["report"] = rep
    res["alone"] = alone
    res["checks"] = {f: {"C19_minus_C18r_vs_t62_within_5e-5": abs(rep[f]["C19_minus_C18r_vs_t62"]) <= 5e-5,
                         "R_alone_vs_t54_within_1e-4": abs(alone[f]["R_vs_t54"]) <= 1e-4} for f in FOLDS}
    names = [n for n in rep["V1"] if isinstance(rep["V1"][n], dict)]
    res["L94"] = {n: A.l94(rep["V1"][n]["gain"], rep["V1"][n]["p5"], rep["V1"][n]["block_gains"], rep["VM"][n]["gain"])
                  for n in names}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(f"{a.out}/t65_val.json", "w"), indent=1, default=float)
    log("CHECKS", json.dumps(res["checks"]))
    log("SUMMARY", json.dumps({n: {f: [round(rep[f][n]["gain"], 5), round(rep[f][n]["p5"], 5),
                                       sum(b > 0 for b in rep[f][n]["block_gains"])] for f in FOLDS} for n in names}))
    log("DONE")
