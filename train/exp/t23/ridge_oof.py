"""T23: out-of-fold FBn3 ridge predictions, used as extra U-Net input channels (unet.py --extra-input).

FBn3 = train/exp/fam2/fam_b.py with --lags=-2,-1,0,1,2 --nbr=-1,0,1 --harm 3 --nsize 3 (joint multivariate per-pixel
ridge on the bilinear GFS lags + the raw 3x3 GFS neighbourhood + hour harmonics; target Y - GFS(lag 0); features
standardized with the fit rows; unpenalized intercept; penalty lambda/n x n_fit per variable).  The per-variable
lambda of each context is read from the T13 run of that context (train/exp/out/fam2/FBn3_{v1,vm,full}.json, chosen
there on an inner time split inside the context's training hours), so nothing here looks at a held-out label.

Contexts (one output file each, rows = all training + test hours in the order unet.py uses):
  V1   : training rows = before June.  Every training row is predicted by a ridge fitted on the OTHER K contiguous
         date blocks of those rows (out-of-fold); June and the test rows by the ridge fitted on all of them
         (the June rows equal T13's FBn3_v1_val.npy).
  VM   : same with training rows = before May; May, June and test by the fold-trained ridge.
  full : training rows = every training hour, out-of-fold by K blocks; test rows by the ridge fitted on all of them
         (= T13's FBn3_full_test.npy).
The ridge is solved from per-block sufficient statistics (sums of x, x x^T, x r^T, r), which gives the same
coefficients as fam_b.py's per-fit standardization + eigendecomposition; --check compares against the T13 files.

  python train/exp/t23/ridge_oof.py --contexts V1 VM full --out train/exp/out/t23 --check
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import numpy as np
from common import load, score, splits, hours, gfs_to_wrf, lag_index, VARS

p = argparse.ArgumentParser()
p.add_argument("--contexts", nargs="+", default=["V1", "VM", "full"], choices=["V1", "VM", "full"])
p.add_argument("--k", type=int, default=5, help="number of contiguous date blocks for the out-of-fold predictions")
p.add_argument("--mem-mb", type=float, default=120, help="target size of one float64 feature chunk")
p.add_argument("--fam2", default=os.path.join(HERE, "..", "out", "fam2"), help="dir with the T13 FBn3 json/npy files")
p.add_argument("--out", default=os.path.join(HERE, "..", "out", "t23"))
p.add_argument("--check", action="store_true", help="compare the fold/full fits with T13's FBn3 val/test files")
a = p.parse_args()
assert a.k >= 5, "T23 asks for >= 5 date blocks"
t0 = time.time()
os.makedirs(a.out, exist_ok=True)
LAGS, NBR, HARM, NSIZE = [-2, -1, 0, 1, 2], [-1, 0, 1], 3, 3
TAG = {"V1": "v1", "VM": "vm", "full": "full"}
lam = {}
for c in a.contexts:
    j = json.load(open(f"{a.fam2}/FBn3_{TAG[c]}.json"))
    ar = j["args"]
    assert (ar["lags"], ar["nbr"], ar["harm"], ar.get("nsize", 3), ar.get("inter", False)) == \
        ("-2,-1,0,1,2", "-1,0,1", 3, 3, False), ar
    lam[c] = [float(j["lambda_over_n"][v]) for v in VARS]

d = load()
Xall = np.concatenate([d["Xtr"], d["Xte"]])
tall = np.concatenate([d["ttr"], d["tte"]])
ntr, N = len(d["ttr"]), len(tall)
NP = 70 * 35
G = gfs_to_wrf(Xall, d).reshape(N, NP, 4)
Y = d["Ytr"].reshape(ntr, NP, 4)
idx = np.concatenate([lag_index(d["ttr"], LAGS), lag_index(d["tte"], LAGS) + ntr])
idxn = np.concatenate([lag_index(d["ttr"], NBR), lag_index(d["tte"], NBR) + ntr])
ang = 2 * np.pi * hours(tall) / 24
harm = np.stack([f(k * ang) for k in range(1, HARM + 1) for f in (np.sin, np.cos)], 1).astype(np.float32)
gi = np.abs(d["wlat"][:, None] - d["glat"][None]).argmin(1)
gj = np.abs(d["wlon"][:, None] - d["glon"][None]).argmin(1)
PI, PJ = np.meshgrid(gi, gj, indexing="ij")
PI, PJ = PI.ravel(), PJ.ravel()
OFF = range(-(NSIZE // 2), NSIZE // 2 + 1)
NF = 4 * len(LAGS) + 2 * HARM + 4 * NSIZE ** 2 * len(NBR)
ALL = np.arange(N)


def features(pix, rows):
    """(len(rows), len(pix), NF) float64, column order as fam_b.features."""
    parts = [G[np.ix_(idx[rows, j], pix)] for j in range(len(LAGS))]
    for j in range(len(NBR)):
        Xl = Xall[idxn[rows, j]]
        for di in OFF:
            for dj in OFF:
                parts.append(Xl[:, np.clip(PI[pix] + di, 0, 16), np.clip(PJ[pix] + dj, 0, 12)])
    parts.append(np.broadcast_to(harm[rows][:, None], (len(rows), len(pix), harm.shape[1])))
    return np.concatenate(parts, -1).astype(np.float64)


# fits: per context, K out-of-fold fits (fit = train rows minus block b, predict block b) and one fit on all train
# rows predicting every other row (the fold's held-out hours and the test hours)
ctx = {}
days = np.array([k[:8] for k in d["ttr"]])
for c in a.contexts:
    trm = np.ones(ntr, bool) if c == "full" else splits(d["ttr"])[c][0]
    tr_rows = np.where(trm)[0]
    blk = np.full(ntr, -1, np.int64)
    for b, chunk in enumerate(np.array_split(np.unique(days[tr_rows]), a.k)):
        blk[trm & np.isin(days, chunk)] = b
    fits = [(np.where(blk == b)[0], np.where(blk == b)[0]) for b in range(a.k)]      # (excluded rows, predicted rows)
    fits.append((np.array([], np.int64), np.setdiff1d(ALL, tr_rows)))
    ctx[c] = {"tr": tr_rows, "blk": blk, "fits": fits, "P": np.empty((N, NP, 4), np.float32),
              "blocks": [[str(sorted(days[blk == b])[0]), str(sorted(days[blk == b])[-1]), int((blk == b).sum())] for b in range(a.k)]}
    print(c, "train rows", len(tr_rows), "blocks", ctx[c]["blocks"], "lambda/n", dict(zip(VARS, lam[c])), flush=True)

chunk = max(20, int(a.mem_mb * 1e6 / (8 * N * NF)))
for s0 in range(0, NP, chunk):
    pix = np.arange(s0, min(s0 + chunk, NP))
    A = features(pix, ALL).transpose(1, 0, 2).copy()                     # (c,N,F)
    A -= A[:, :ntr].mean(1, keepdims=True)                               # shift only (precision); refit re-centres
    R = (Y[:, pix] - G[:ntr, pix]).astype(np.float64).transpose(1, 0, 2)  # (c,ntr,4) residual target
    for c, cx in ctx.items():
        tr_rows = cx["tr"]
        # per-block sufficient statistics over the context's training rows
        st = []
        for b in range(a.k):
            r = np.where(cx["blk"] == b)[0]
            Ab, Rb = A[:, r], R[:, r]
            st.append((len(r), Ab.sum(1), Ab.transpose(0, 2, 1) @ Ab, Ab.transpose(0, 2, 1) @ Rb, Rb.sum(1)))
        tot = [sum(x[i] for x in st) for i in range(5)]
        for fi, (excl, pred) in enumerate(cx["fits"]):
            sub = st[fi] if fi < a.k else (0, 0, 0, 0, 0)
            n, sA, SAA, SAR, sR = (tot[i] - sub[i] for i in range(5))
            mu, rm = sA / n, sR / n                                        # (c,F), (c,4)
            cov = SAA - n * mu[:, :, None] * mu[:, None, :]
            sd = np.sqrt(np.maximum(np.einsum("cff->cf", cov) / n, 0)) + 1e-6
            Gm = cov / sd[:, :, None] / sd[:, None, :]
            QB = (SAR - n * mu[:, :, None] * rm[:, None, :]) / sd[:, :, None]
            Z = (A[:, pred] - mu[:, None]) / sd[:, None]                    # (c,m,F)
            out = np.empty((len(pix), len(pred), 4))
            for lv in sorted(set(lam[c])):
                vs = [v for v in range(4) if lam[c][v] == lv]
                coef = np.linalg.solve(Gm + lv * n * np.eye(NF)[None], QB[..., vs])
                out[..., vs] = Z @ coef + rm[:, None, vs]
            cx["P"][np.ix_(pred, pix)] = out.transpose(1, 0, 2) + G[np.ix_(pred, pix)]
    del A, R
    print(f"pixels {pix[-1] + 1}/{NP}  {(time.time() - t0) / 60:.1f} min", flush=True)

res = {"k": a.k, "minutes": None, "contexts": {}}
for c, cx in ctx.items():
    P = cx["P"].reshape(N, 70, 35, 4)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    P16 = P.astype(np.float16)
    tr_rows = cx["tr"]
    info = {"train_rows": len(tr_rows), "blocks_first_last_day_rows": cx["blocks"], "lambda_over_n": dict(zip(VARS, lam[c])),
            "sha256_P16": hashlib.sha256(P16.tobytes()).hexdigest(),
            "sum_P16_per_var": P16.astype(np.float64).sum((0, 1, 2)).round(3).tolist()}
    info["oof_train_score"], r = score(P[tr_rows], d["Ytr"][tr_rows], d["ttr"][tr_rows])
    info["oof_train_rmse"] = {k: float(v) for k, v in r.items()}
    if c != "full":
        va = splits(d["ttr"])[c][1]
        info["heldout_score"], r = score(P[:ntr][va], d["Ytr"][va], d["ttr"][va])
        info["heldout_rmse"] = {k: float(v) for k, v in r.items()}
    if a.check:
        ref = np.load(f"{a.fam2}/FBn3_{TAG[c]}_{'test' if c == 'full' else 'val'}.npy").astype(np.float32)
        rows = np.arange(ntr, N) if c == "full" else np.where(splits(d["ttr"])[c][1])[0]
        dif = np.abs(P16[rows].astype(np.float32) - ref)
        info["check_vs_T13"] = {"file": f"FBn3_{TAG[c]}_{'test' if c == 'full' else 'val'}.npy",
                                "max_abs_diff": dif.max((0, 1, 2)).round(4).tolist(),
                                "mean_abs_diff": dif.mean((0, 1, 2)).round(6).tolist()}
    np.savez(f"{a.out}/FBn3oof_{TAG[c]}.npz", P=P16, t=tall, split=c, k=a.k)
    res["contexts"][c] = info
    print(c, json.dumps(info), flush=True)
res["minutes"] = (time.time() - t0) / 60
tagj = "_".join(TAG[c] for c in a.contexts)
json.dump(res, open(f"{a.out}/ridge_oof_{tagj}.json", "w"), indent=1, default=float)
print("DONE", f"{res['minutes']:.1f} min", flush=True)
