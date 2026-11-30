"""T60 validation analogs (private Kaggle CPU kernel bh-t60-val; T60, S32): V1 / VM gains of the four T60 variants vs
the C18a analog, for information only (they do not gate the build, S32).  Same inputs, members and checks as
train/exp/t58/t58_val.py (U-Net V1/VM files, LGBr, 3 Da seeds, zoo5 and the 00 UTC model refitted here, the T58
rollout R); fixed weights, no weight choice:
  C18a   : [ens, Da, zoo5, LGBr, R] = t58_lib.W18 (slot 0.5 ens + 0.5 Da), C17b alphas
  C18r   : t58_lib.weights({RH_T: 0.15, U_V: 0.10})          (= the T58 LOBO choice on every block)
  C18w7  : slot 0.3 ens + 0.7 Da
  C18w10 : slot Da only
  C18p   : C18a analog, then the PCA k=75 projection (per variable, per-pixel centre; basis on the fold's training WRF
           rows, as T12 fitted C10's basis on all training WRF), then RH clipped
Reported per fold: score, gain vs the C18a analog, per-variable dr, day-bootstrap p5, 5-day block gains; plus A.l94.

  OPENBLAS_NUM_THREADS=1 python train/exp/t60/t60_val.py --out DIR --workers 4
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

FOLDS = ("V1", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = train/exp/t8_eval.BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in FOLDS}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
T58_C18A = {"V1": 0.49613, "VM": 0.44805}             # C18a analog of bh-t58-val
W_R = {"RH_T": 0.15, "U_V": 0.10}
K_PCA = 75
CTX, TMP = None, None


def run_task(task):
    fold, name = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    P = L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"]
    path = f"{TMP}/{fold}_{name}.npy"
    np.save(path, P)
    return task, path, round(time.time() - t0, 1)


def clip_rh(P):
    P = P.copy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def mean_members(Ps):
    return clip_rh(sum(clip_rh(P).astype(np.float32) for P in Ps) / np.float32(len(Ps)))


def pca_basis(Y, k):
    """t12_pca.Proj(space raw, center pixel): per-pixel mean and the top-k eigenvectors of A^T A per variable."""
    mu = Y.mean(0, dtype=np.float64).astype(np.float32)
    n = Y.shape[0]
    V = []
    for v in range(4):
        a = (Y[..., v] - mu[..., v]).reshape(n, -1).astype(np.float64)
        w, U = np.linalg.eigh(a.T @ a)
        V.append(U[:, ::-1][:, :k].astype(np.float32))
    return mu, V


def pca_apply(P, mu, V):
    """t12_pca.Proj.apply (raw, pixel): mu + (P - mu) V V^T per variable, then RH clipped."""
    out = P.copy()
    n = P.shape[0]
    for v in range(4):
        a = (P[..., v] - mu[..., v]).reshape(n, -1)
        out[..., v] = ((a @ V[v]) @ V[v].T + mu[..., v].reshape(1, -1)).reshape(P.shape[:3])
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t60tmp")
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

    tasks = [(f, n) for f in FOLDS for n in L.Z5]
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
        zm = [np.load(files[(fold, n)]) for n in L.Z5]
        S[fold] = dict(t=tv, Y=Yv, ens_c=clip_rh(ens), da_c=clip_rh(da), lgb_c=clip_rh(lgb), h0_c=clip_rh(h0),
                       zc=mean_members(zm), tr=tr)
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
    W7, W10 = W18.copy(), W18.copy()
    W7[:, 0], W7[:, 1] = 0.3 * R.W17[:, 0], 0.7 * R.W17[:, 0]
    W10[:, 0], W10[:, 1] = 0.0, R.W17[:, 0]
    for W in (W7, W10):
        assert np.allclose(W.sum(1), 1)
    res["weights"] = {"C18a": W18.tolist(), "C18r": Wr.tolist(), "C18w7": W7.tolist(), "C18w10": W10.tolist()}
    rep = {}
    for f in FOLDS:
        s = S[f]
        Ps = [s["ens_c"], s["da_c"], s["zc"], s["lgb_c"], s["ar_c"]]
        Q = {n: clip_rh(L.materialize(Ps, s["h0_c"], W, alpha, s["t"]))
             for n, W in (("C18a", W18), ("C18r", Wr), ("C18w7", W7), ("C18w10", W10))}
        mu, V = pca_basis(d["Ytr"][s["tr"]], K_PCA)
        Q["C18p"] = pca_apply(Q["C18a"], mu, V)
        del mu, V
        sse = {n: L.day_sse(q, s["Y"], s["t"])[:2] for n, q in Q.items()}
        nd = sse["C18a"][1]
        sr, rr = L.score_of(*sse["C18a"])
        br = [L.score_of(sse["C18a"][0][i], nd[i])[0] for i in s["blocks"]]
        rep[f] = {"C18a_analog": sr, "C18a_vs_t58": sr - T58_C18A[f]}
        for n in ("C18r", "C18w7", "C18w10", "C18p"):
            sc, r = L.score_of(*sse[n])
            bs = [L.score_of(sse[n][0][i], nd[i])[0] for i in s["blocks"]]
            bt = L.boot(sse[n][0], sse["C18a"][0], nd)
            rep[f][n] = {"score": sc, "gain": sc - sr, "dr": (r - rr).round(5).tolist(), "p5": bt["p5"],
                         "block_gains": [round(x - y, 5) for x, y in zip(bs, br)]}
        log(f, json.dumps({n: (round(v["gain"], 5), round(v["p5"], 5)) if isinstance(v, dict) else v
                           for n, v in rep[f].items()}))
    res["report"] = rep
    res["L94"] = {n: A.l94(rep["V1"][n]["gain"], rep["V1"][n]["p5"], rep["V1"][n]["block_gains"], rep["VM"][n]["gain"])
                  for n in ("C18r", "C18w7", "C18w10", "C18p")}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(f"{a.out}/t60_val.json", "w"), indent=1, default=float)
    log("SUMMARY", json.dumps({n: {f: [round(rep[f][n]["gain"], 5), round(rep[f][n]["p5"], 5)] for f in FOLDS}
                               for n in ("C18r", "C18w7", "C18w10", "C18p")}))
    log("DONE")
