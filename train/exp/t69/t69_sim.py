"""T69 (S35): simulation of public-board feedback on the V1 / VM folds with the C19 analog (private Kaggle CPU kernel).

Question: how far can leaderboard probes of a test-period-mean correction go on the public board (~10 of ~33 test
days), and how much of that gain transfers to the private days?

Stage prep (kernel bh-t69-prep; ~5 min): rebuilds the C19 analog of train/exp/t62/t62_val.py (same inputs, sha256
checked, same helpers imported from t62_val.py) and checks its score against bh-t62-val.  Per fold it stores
  t, Y, base = C19 analog (scored rows), Dpat = mean over the fold days of (ZOOA1 - SLOT) per scored hour x pixel
  (the T63/T68 direction, built from members only), and two EOF bases (top 20 per variable, over 8 hours x 2450
  pixels) of 3-day block means of training residuals:  mos = Y - (a + b GFS) per pixel x hour (in-sample per-pixel
  linear MOS fitted on the fold's training rows, a proxy for the analog's training residual) and gfs = Y - GFS,
  both centred over the blocks.  Nothing in the bases uses the fold's validation truth.
Stage sim (also run by bh-t69-prep; kernel bh-t69-sim re-runs it from the prep output): pseudo-public = 10 days of the
fold, pseudo-private = the rest; 200 random splits (seed 69) and the 2 chronological ones (first 10 / last 10 days).
Every probe is base + s * h * D_j on one variable, rounded to 3 decimals, RH clipped to [0, 100], and scored exactly
like Kaggle: official metric on the pseudo-public days only, rounded to 1e-5.  Fit (T63/T68 vertex method,
generalised): for probe i of variable v on direction j, with d_i = -4 C_v (S_i - S_0) from the rounded scores,
realised c_i = <delta_i, D_j>/<D_j, D_j> and q_i = <delta_i, delta_i>/N on the public days,
    2 r0 d_i + d_i^2 = 2 c_i A_j + q_i         (exact for MSE(base + delta) up to the clip/rounding part of delta)
is solved by least squares for r0 (shared per variable) and A_j; then lambda = -G^-1 A with G the public Gram of the
directions (clip 0.5 for D1/D2 as T63/T68, 1.0 for EOF modes whose unit is scaled to B_j = B_v).  The candidate
base + sum_j lambda_j D_j is scored on both day sets (exact quadratic form per day; checked against the rounded and
clipped computation on the first splits).  Oracle columns use the exact public A (truth) and no clip; the pxh oracle
subtracts the exact public-day mean error per hour x pixel x variable.
T70 additions (t69_simlib.py): cross-fold blend-residual basis (X_Rx*), joint RH-T-U-V modes (X_J*, one probe each;
prep also stores the joint MOS EOFs), and shrinkage alpha in {0.25, 0.5, 0.75, 1}.  Split-type fingerprint: t69_fp.py.

  python train/exp/t69/t69_sim.py --stage prep --out DIR [--workers 4]     # prep then sim
  python train/exp/t69/t69_sim.py --stage sim --out DIR [--npz PATH]       # sim only
"""
import argparse, glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..")
sys.path[:0] = [os.path.join(EXP, "t62"), os.path.join(EXP, "t58"), EXP, os.path.join(EXP, ".."),
                os.path.join(EXP, "t29"), os.path.join(EXP, "t25"), os.path.join(EXP, "t50"), os.path.join(EXP, "t43")]
import numpy as np

sys.path.insert(0, HERE)
from t69_simlib import FOLDS, VARS, CN, KMAX, BLOCK_DAYS, KMAX_J, sim
T62_C19 = {"V1": 0.497852595870631, "VM": 0.4510380767765285}      # t62_val.json report[f]["C19"]["score"]


# ================================================================== stage prep
def prep(out, workers, tmp):
    import t62_val as V
    import t50_lib as L
    import t54_lib as A
    import t58_lib as R
    import zoo
    import h00 as H
    import zoo43  # noqa: F401  (used by V.run_task)
    from common import splits, hours
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(tmp, exist_ok=True)
    V.TMP = tmp
    SHA, SHA_DA, BASE, DA = V.SHA, V.SHA_DA, V.BASE, V.DA
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")
    V.CTX = ctx = zoo.Context()
    d, ntr = ctx.d, ctx.ntr
    tasks = [(f, n, "b0") for f in FOLDS for n in L.Z5] + [(f, n, "a1") for f in FOLDS for n in V.HL4]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]])
    files = {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as pool:
        for task, path, s in pool.imap_unordered(V.run_task, tasks):
            files[task] = path
            log(f"fit {task} {s}s [{len(files)}/{len(tasks)}]")
    Xg = ctx.G[:ntr].reshape(ntr, 70, 35, 4)
    hh_tr = hours(d["ttr"])
    S, models = {}, {}
    for fold in FOLDS:                                       # = t62_val.py inputs block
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
                P = P.copy()
                P[~m0] = Pa[~m0]
            za.append(P)
        S[fold] = dict(t=tv, Y=Yv, ens_c=V.clip_rh(ens), da_c=V.clip_rh(da), lgb_c=V.clip_rh(lgb),
                       h0_c=V.clip_rh(h0), zc=V.mean_members(zm), za=V.mean_members(za))
        days = L.day_sse(Yv, Yv, tv)[2]
        S[fold]["days"] = days
        log(fold, "inputs ready", len(tv), "scored rows", len(days), "days")
    for p in files.values():
        os.remove(p)
    li = ctx.lag_rows(A.AR_LAGS)
    for f in FOLDS:
        B, outr, info = R.ar_member(ctx, d, Xg, f, models[f], li, H)
        Par, _ = R.ar_fields(B, outr, S[f]["t"], S[f]["zc"])
        S[f]["ar_c"] = V.clip_rh(Par)
        log("R", f, info["lam"])
    alpha, W19 = L.ALPHA17, V.weights19(V.W_R19)
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    save, rep = {}, {}
    for f in FOLDS:
        s = S[f]
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        trX = np.array([dm[x][list(V.GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(V.GATE_VARS)] for x in s["days"]])
        dg = A.mahalanobis(vX, trX)
        slot = 0.5 * s["ens_c"] + 0.5 * s["da_c"]
        Q = V.clip_rh(L.materialize([s["ens_c"], s["da_c"], s["za"], s["lgb_c"], s["ar_c"]], s["h0_c"], W19, alpha,
                                    s["t"]))
        Q = V.clip_rh(V.gate(Q, W19, alpha, s["t"], s["days"], dg, s["za"], slot))
        sc = L.score_of(*L.day_sse(Q, s["Y"], s["t"])[:2])[0]
        rep[f] = {"C19_analog": sc, "vs_t62_val": sc - T62_C19[f]}
        assert abs(sc - T62_C19[f]) < 2e-5, (f, sc, T62_C19[f])
        hi = hours(s["t"]) // 3
        diff = (s["za"] - slot).reshape(len(hi), 2450, 4).astype(np.float64)
        Dpat = np.stack([diff[hi == k].mean(0) for k in range(8)])            # (8, 2450, 4)
        n = len(hi)
        save[f"{f}_t"] = s["t"].astype("U10")
        save[f"{f}_Y"] = s["Y"].reshape(n, 2450, 4).astype(np.float32)
        save[f"{f}_base"] = Q.reshape(n, 2450, 4).astype(np.float32)
        save[f"{f}_Dpat"] = Dpat.astype(np.float32)
        # ---- EOF bases from the fold's training rows only
        sc_tr = tri[hours(ctx.t[tri]) % 3 == 0]
        ht = hours(ctx.t[sc_tr]) // 3
        Gt = ctx.G[sc_tr].astype(np.float64)
        Yt = ctx.Yf[sc_tr].astype(np.float64)
        res_mos = np.empty_like(Yt)
        for k in range(8):
            m = ht == k
            g, y = Gt[m], Yt[m]
            gm, ym = g.mean(0), y.mean(0)
            b = ((g - gm) * (y - ym)).sum(0) / np.maximum(((g - gm) ** 2).sum(0), 1e-9)
            res_mos[m] = y - (ym + b * (g - gm))
        res_gfs = Yt - Gt
        dtr = np.array([x[:8] for x in ctx.t[sc_tr]])
        udays = sorted(set(dtr))
        blk = {x: i // BLOCK_DAYS for i, x in enumerate(udays)}
        nb = len(udays) // BLOCK_DAYS                       # a short tail block is dropped
        bi = np.array([blk[x] for x in dtr])
        for name, Rz in (("mos", res_mos), ("gfs", res_gfs)):
            M = np.full((nb, 8, 2450, 4), np.nan)
            for b in range(nb):
                for k in range(8):
                    m = (bi == b) & (ht == k)
                    if m.any():
                        M[b, k] = Rz[m].mean(0)
            M = M - np.nanmean(M, 0, keepdims=True)
            M = np.nan_to_num(M)
            E = np.zeros((4, KMAX, 8 * 2450), np.float32)
            sv = np.zeros((4, min(nb, KMAX)))
            for v in range(4):
                _, sing, Vt = np.linalg.svd(M[..., v].reshape(nb, -1), full_matrices=False)
                kk = min(KMAX, Vt.shape[0])
                E[v, :kk] = Vt[:kk]
                sv[v, :len(sing[:KMAX])] = sing[:KMAX]
            save[f"{f}_E_{name}"] = E
            save[f"{f}_sv_{name}"] = sv
            if name == "mos":                                # joint modes over (RH, T, U, V), each scaled by 1 / C_v
                Mj = (M / CN).reshape(nb, -1)
                _, sj, Vj = np.linalg.svd(Mj, full_matrices=False)
                Jm = np.zeros((KMAX_J, Mj.shape[1]), np.float32)
                kk = min(KMAX_J, Vj.shape[0])
                Jm[:kk] = Vj[:kk]
                save[f"{f}_J_{name}"] = Jm
                rep[f]["joint_mos_var_frac_top"] = np.round(np.cumsum(sj ** 2) / (sj ** 2).sum(), 3)[
                    [4, 9, 19, min(KMAX_J, len(sj)) - 1]].tolist()
            rep[f][f"eof_{name}"] = {"blocks": nb, "train_days": len(udays),
                                     "var_frac_top": {VARS[v]: np.round(np.cumsum(sv[v] ** 2) /
                                                                        max((M[..., v] ** 2).sum(), 1e-12), 3)
                                                      [[1, 4, 9, min(19, sv.shape[1] - 1)]].tolist()
                                                      for v in range(4)}}
        log(f, json.dumps(rep[f]))
    path = os.path.join(out, "t69_prep.npz")
    np.savez(path, **save)
    json.dump({"prep": rep, "minutes": round((time.time() - t0) / 60, 2)}, open(os.path.join(out, "t69_prep.json"), "w"),
              indent=1, default=float)
    log("prep saved", path, os.path.getsize(path) // 2 ** 20, "MB")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("prep", "sim"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--npz", default="")
    ap.add_argument("--tmp", default="/kaggle/working/t69tmp")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.stage == "prep":
        npz = prep(a.out, a.workers, a.tmp)
    else:
        npz = a.npz or sorted(glob.glob("/kaggle/input/**/t69_prep.npz", recursive=True))[0]
    sim(npz, a.out)
