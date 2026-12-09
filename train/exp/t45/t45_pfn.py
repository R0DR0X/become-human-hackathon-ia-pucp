"""T45 member (b): TabPFN (public pretrained weights, Bases rule 7a) per (terrain zone x scored hour) on Y - zoo5.

Zones: KMeans (14 clusters, random_state 0, n_init 10) on the standardised static terrain of the WRF pixels (DEM,
HDIFF, slope, aspect sin/cos, TPI 3 / 9 km, lat, lon); fixed, the same for every context.
For each context, scored hour h in 03..21 UTC, zone z and variable v (RH and T by default):
  context table : (row, pixel) pairs of the context's causal out-of-fold rows (t45_base.py blocks >= 1) at hour h in
                  zone z; --n-ctx pairs drawn without replacement with probability proportional to the recency weight
                  max(0.2, exp(-age / 50 d)) (seed 0), so recent days dominate; features t45_feats.PFN_FEATURES (27),
                  target Y - zoo5.
  prediction    : the held-out month (V1 / VM) or the test (full) at hour h in zone z; 00 UTC and the variables not
                  modelled get residual 0 (member = zoo5 there).
Output <out>/PFN_<ctx>.npz: R (n_pred_scored, 70, 35, 4) float16, t, rows, zones; <out>/PFN_<ctx>.json (versions, model
path, timings, in-kernel scores).

  python train/exp/t45/t45_pfn.py --ctx V1 --base DIR/zoo5base_v1.npz --out OUT [--vars RH T] [--n-ctx 6000]
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..")]
import numpy as np
from common import load, splits, score, VARS
import t45_feats as TF

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", required=True, choices=["V1", "VM", "full"])
ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--vars", nargs="+", default=["RH", "T"])
ap.add_argument("--n-ctx", type=int, default=6000)
ap.add_argument("--zones", type=int, default=14)
ap.add_argument("--n-estimators", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--smoke", type=int, default=0, help="test only: first N (hour, zone) tables")
a = ap.parse_args()
import torch
from sklearn.cluster import KMeans
from tabpfn import TabPFNRegressor
import tabpfn

t0 = time.time()
log = lambda *s: print(f"[{(time.time() - t0) / 60:6.1f} min]", *s, flush=True)
os.makedirs(a.out, exist_ok=True)
TAG = {"V1": "v1", "VM": "vm", "full": "full"}[a.ctx]
npz_path, js_path = f"{a.out}/PFN_{TAG}.npz", f"{a.out}/PFN_{TAG}.json"
assert not os.path.exists(npz_path), f"{npz_path} exists"
dev = "cuda" if torch.cuda.is_available() else "cpu"
d = load()
F = TF.Feats(d, a.base, log=log)
assert F.split == a.ctx
ntr = F.ntr
trm = np.ones(ntr, bool) if a.ctx == "full" else splits(d["ttr"])[a.ctx][0]
t_last = F.tsd[:ntr][trm].max()
LAT, LON = np.meshgrid(d["wlat"], d["wlon"], indexing="ij")
S = np.c_[F.static, LAT.ravel(), LON.ravel()].astype(np.float64)
S = (S - S.mean(0)) / S.std(0)
zone = KMeans(a.zones, random_state=0, n_init=10).fit_predict(S)
log("zones sizes", np.bincount(zone).tolist(), "device", dev, "tabpfn", getattr(tabpfn, "__version__", "?"))
Yf = d["Ytr"].reshape(ntr, TF.NP, 4)
oof = F.brows[(F.bblk >= 1) & (F.hh[F.brows] % 3 == 0)]
prow = np.arange(ntr, F.N) if a.ctx == "full" else np.flatnonzero(splits(d["ttr"])[a.ctx][1])
prow = prow[F.hh[prow] % 3 == 0]
R = np.zeros((len(prow), TF.NP, 4), np.float32)
rng = np.random.default_rng(a.seed)
secs, k_tab = [], 0
for h in range(3, 24, 3):
    rh, ph = oof[F.hh[oof] == h], prow[F.hh[prow] == h]
    for z in range(a.zones):
        if a.smoke and k_tab >= a.smoke:
            break
        k_tab += 1
        t1 = time.time()
        pix = np.flatnonzero(zone == z)
        si, pi = np.repeat(rh, len(pix)), np.tile(pix, len(rh))
        w = F.recency(si, t_last).astype(np.float64)
        n = min(a.n_ctx, len(si))
        sel = np.sort(rng.choice(len(si), n, replace=False, p=w / w.sum()))
        si, pi = si[sel], pi[sel]
        Xc = F.feats(si, pi, TF.PFN_FEATURES)
        Rc = Yf[si, pi] - F.zoo5(si, pi)
        qi, qp = np.repeat(ph, len(pix)), np.tile(pix, len(ph))
        Xq = F.feats(qi, qp, TF.PFN_FEATURES)
        for v in a.vars:
            k = VARS.index(v)
            m = TabPFNRegressor(n_estimators=a.n_estimators, random_state=a.seed, device=dev,
                                ignore_pretraining_limits=True)
            m.fit(Xc, Rc[:, k])
            pr = np.concatenate([m.predict(Xq[i:i + 8000]) for i in range(0, len(Xq), 8000)])
            R[np.searchsorted(prow, qi), qp, k] = pr
        secs.append(round(time.time() - t1, 1))
        log(f"h {h:02d} zone {z:2d} pix {len(pix)} ctx {n} query {len(Xq)} {secs[-1]}s")
res = {"ctx": a.ctx, "args": vars(a), "tabpfn": getattr(tabpfn, "__version__", "?"), "torch": torch.__version__,
       "device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "features": TF.PFN_FEATURES,
       "zone_sizes": np.bincount(zone).tolist(), "seconds_per_table": secs, "n_pred_scored": int(len(prow))}
if a.ctx != "full":
    allp = np.arange(TF.NP)
    Yv = d["Ytr"][prow]
    Z = F.zoo5(np.repeat(prow, TF.NP), np.tile(allp, len(prow))).reshape(len(prow), 70, 35, 4)
    Z[..., 0] = np.clip(Z[..., 0], 0, 100)
    M = Z + R.reshape(Z.shape)
    M[..., 0] = np.clip(M[..., 0], 0, 100)
    for nm, P in (("zoo5_kernel", Z), ("PFN_member", M)):
        s, r = score(P, Yv)
        res[f"val_{nm}"] = {"score": s, "rmse": {k_: float(x) for k_, x in r.items()}}
    log("VAL zoo5", res["val_zoo5_kernel"], "member", res["val_PFN_member"])
np.savez_compressed(npz_path, R=R.reshape(len(prow), 70, 35, 4).astype(np.float16), t=F.t[prow], rows=prow,
                    zones=zone)
res["minutes"] = (time.time() - t0) / 60
json.dump(res, open(js_path, "w"), indent=1, default=float)
print("RESULT", json.dumps({k: res.get(k) for k in ("ctx", "val_zoo5_kernel", "val_PFN_member", "minutes")},
                           default=float), flush=True)
