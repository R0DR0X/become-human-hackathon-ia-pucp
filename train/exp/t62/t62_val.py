"""T62 validation analog (private Kaggle CPU kernel bh-t62-val; T62, S32): V1 / VM gain of C19 vs the C18r analog, for
information only (it does not gate the build, S32).  Inputs, members and checks of train/exp/t60/t60_val.py (copy);
fixed pre-registered settings, no weight choice:
  C18r : [ens, Da, zoo5, LGBr, R] = t58_lib.weights({RH_T: 0.15, U_V: 0.10}), C17b alphas
  noU  : C18r with the rollout weight for U = 0 (U = C18a weights)
  a1   : C18r with zoo5 a1 (train/exp/t43/zoo43.member43 mode a1 for HLc5, HLd_tau30, HLg_lag6, HLf_lag0 at 03..21 UTC;
         00 UTC rows and GLtau30 as zoo5)
  gate : C18r + the T54b U/V gate (kappa 0.12, D0 1.5; d = Mahalanobis distance of the day's domain-mean interpolated
         GFS (U, V) from the fold's training days; U-Net slot weight moved to zoo5, at 00 UTC scaled by 1 - alpha)
  C19  : all three together (= t62_build.py C19)
Reported per fold: score, gain vs the C18r analog, per-variable dr, day-bootstrap p5, 5-day block gains; plus A.l94.

  OPENBLAS_NUM_THREADS=1 python train/exp/t62/t62_val.py --out DIR --workers 4
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
T58 = os.path.join(HERE, "..", "t58")
sys.path[:0] = [T58, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t50")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
from common import splits, hours
sys.path.insert(0, os.path.join(HERE, "..", "t43"))
import zoo43

FOLDS = ("V1", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = train/exp/t8_eval.BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in FOLDS}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
T58_C18A = {"V1": 0.49613, "VM": 0.44805}             # C18a analog of bh-t58-val
T60_C18R_GAIN = {"V1": 0.00115, "VM": 0.00193}       # C18r - C18a analog of bh-t60-val
W_R = {"RH_T": 0.15, "U_V": 0.10}
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
HL4 = ["HLc5", "HLd_tau30", "HLg_lag6", "HLf_lag0"]
CTX, TMP = None, None


def run_task(task):
    fold, name, kind = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    if kind == "b0":
        P = L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"]
    else:                                                   # a1: all rows of pri, NaN outside 03..21 UTC
        P = zoo43.member43(CTX, tri, pri, ("a1",), **dict(zoo.ZOO[name]))[0]["a1"]
        P = P[hours(CTX.t[pri]) % 3 == 0]
    path = f"{TMP}/{fold}_{name}_{kind}.npy"
    np.save(path, P)
    return task, path, round(time.time() - t0, 1)


def clip_rh(P):
    P = P.copy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def mean_members(Ps):
    return clip_rh(sum(clip_rh(P).astype(np.float32) for P in Ps) / np.float32(len(Ps)))


def weights19(wv):
    """(4, 5) member weights with a per-variable rollout weight wv (taken proportionally from the other slots)."""
    W = R.W18.copy()
    for v in range(4):
        W[v] = (1 - wv[v]) * R.W18[v]
        W[v, 4] = wv[v]
    assert np.allclose(W.sum(1), 1)
    return W


def gate(Q, W, alpha, t, days, dg, zc, slot):
    """t54_lib.gate_coef on the U-Net slot (ens + Da) -> zoo5 for U and V: per day shift min(w0_slot, kappa max(0,
    d - D0)); at 00 UTC scaled by 1 - alpha."""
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
    ap.add_argument("--tmp", default="/kaggle/working/t62tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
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

    tasks = [(f, n, "b0") for f in FOLDS for n in L.Z5] + [(f, n, "a1") for f in FOLDS for n in HL4]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]])
    files = {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for task, path, s in pool.imap_unordered(run_task, tasks):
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
            if n in HL4:
                Pa = np.load(files[(fold, n, "a1")])
                assert Pa.shape == P.shape and np.isfinite(Pa[~m0]).all(), (n, Pa.shape, P.shape)
                P = P.copy()
                P[~m0] = Pa[~m0]
            za.append(P)
        S[fold] = dict(t=tv, Y=Yv, ens_c=clip_rh(ens), da_c=clip_rh(da), lgb_c=clip_rh(lgb), h0_c=clip_rh(h0),
                       zc=mean_members(zm), za=mean_members(za), tr=tr)
        chk = np.isin(hours(tv), (9, 12, 15))
        S[fold]["a1_check_09_12_15"] = float(np.abs(S[fold]["za"][chk] - S[fold]["zc"][chk]).max())
        del za
        days = L.day_sse(Yv, Yv, tv)[2]
        S[fold]["days"], S[fold]["blocks"] = days, L.blocks5(days)
        log(fold, "inputs ready", len(tv), "scored rows", len(days), "days")
    for p in files.values():
        os.remove(p)

    li = ctx.lag_rows(A.AR_LAGS)
    res = {"smoke_groups": a.smoke, "R": {}}
    for f in FOLDS:
        B, out, info = R.ar_member(ctx, d, Xg, f, models[f], li, H)
        Par, _ = R.ar_fields(B, out, S[f]["t"], S[f]["zc"])
        S[f]["ar_c"] = clip_rh(Par)
        res["R"][f] = {"lam": info["lam"]}
        log("R", f, info["lam"])

    alpha = L.ALPHA17
    W18 = R.W18
    Wr = R.weights(W_R)
    W19 = weights19(W_R19)
    assert np.allclose(Wr, weights19(np.array([0.15, 0.15, 0.10, 0.10])))
    res["weights"] = {"C18a": W18.tolist(), "C18r": Wr.tolist(), "C19": W19.tolist()}
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    res["gate"] = {}
    rep = {}
    NAMES = ("C18a", "noU", "a1", "gate", "C19")
    for f in FOLDS:
        s = S[f]
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in s["days"]])
        dg = A.mahalanobis(vX, trX)
        res["gate"][f] = {"n_d_gt_D0": int((dg > D0).sum()), "d": dg.round(3).tolist()}
        slot = 0.5 * s["ens_c"] + 0.5 * s["da_c"]
        mat = lambda W, z: clip_rh(L.materialize([s["ens_c"], s["da_c"], z, s["lgb_c"], s["ar_c"]], s["h0_c"], W,
                                                 alpha, s["t"]))
        g = lambda Q, W, z: clip_rh(gate(Q, W, alpha, s["t"], s["days"], dg, z, slot))
        Q = {"C18r": mat(Wr, s["zc"]), "C18a": mat(W18, s["zc"]), "noU": mat(W19, s["zc"]), "a1": mat(Wr, s["za"])}
        Q["gate"] = g(Q["C18r"], Wr, s["zc"])
        Q["C19"] = g(mat(W19, s["za"]), W19, s["za"])
        sse = {n: L.day_sse(q, s["Y"], s["t"])[:2] for n, q in Q.items()}
        nd = sse["C18r"][1]
        sr, rr = L.score_of(*sse["C18r"])
        sa = L.score_of(*sse["C18a"])[0]
        br = [L.score_of(sse["C18r"][0][i], nd[i])[0] for i in s["blocks"]]
        rep[f] = {"C18r_analog": sr, "C18a_analog": sa, "C18r_minus_C18a": sr - sa,
                  "C18r_minus_C18a_vs_t60": sr - sa - T60_C18R_GAIN[f], "C18a_vs_t58": sa - T58_C18A[f],
                  "a1_check_09_12_15_max_abs": s["a1_check_09_12_15"]}
        for n in NAMES[1:]:
            sc, r = L.score_of(*sse[n])
            bs = [L.score_of(sse[n][0][i], nd[i])[0] for i in s["blocks"]]
            bt = L.boot(sse[n][0], sse["C18r"][0], nd)
            rep[f][n] = {"score": sc, "gain": sc - sr, "dr": (r - rr).round(5).tolist(), "p5": bt["p5"],
                         "block_gains": [round(x - y, 5) for x, y in zip(bs, br)]}
        log(f, json.dumps({n: (round(v["gain"], 5), round(v["p5"], 5)) if isinstance(v, dict) else v
                           for n, v in rep[f].items()}))
    res["report"] = rep
    res["L94"] = {n: A.l94(rep["V1"][n]["gain"], rep["V1"][n]["p5"], rep["V1"][n]["block_gains"], rep["VM"][n]["gain"])
                  for n in NAMES[1:]}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(f"{a.out}/t62_val.json", "w"), indent=1, default=float)
    log("SUMMARY", json.dumps({n: {f: [round(rep[f][n]["gain"], 5), round(rep[f][n]["p5"], 5)] for f in FOLDS}
                               for n in NAMES[1:]}))
    log("DONE")
