"""T45 member (a): CatBoost per variable on Y - zoo5 with the T45 physics features (t45_feats.py).

Context rows come from the causal out-of-fold zoo5 file of the context (t45_base.py):
  residual training set : the context's training rows of blocks >= 1 (block 0 has no causal base), scored hours
                          03..21 UTC, every WRF pixel (subsampled uniformly to --max-rows if larger), target Y - zoo5,
                          sample weight max(0.2, exp(-age / 50 d)) with age vs the context's last training time.
  early stopping        : only inside the training rows: inner fit on the rows before the last --es-days days,
                          eval on those last days (weighted); then a refit on the whole residual training set with
                          the best iteration count (fixed seed).
  prediction            : V1 / VM -> the held-out month (base = zoo5 fitted on all the context's training rows);
                          full -> the test.  Scored hours 03..21 get the CatBoost residual; 00 UTC gets 0 (the member
                          equals zoo5 there; the T25 00 UTC model handles that hour in the blend).
Output <out>/CB_<ctx>.npz: R (n_pred_scored, 70, 35, 4) float16 residual (member = zoo5 + R, RH clipped), t (times of
those rows), rows; <out>/CB_<ctx>.json: params, best iterations, inner-ES RMSE, importances, in-kernel scores.

  python train/exp/t45/t45_cb.py --ctx V1 --base DIR/zoo5base_v1.npz --out OUT [--threads 4]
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
ap.add_argument("--max-rows", type=int, default=1_600_000)
ap.add_argument("--es-days", type=int, default=10)
ap.add_argument("--iters", type=int, default=1500)
ap.add_argument("--lr", type=float, default=0.08)
ap.add_argument("--depth", type=int, default=6)
ap.add_argument("--l2", type=float, default=20.0)
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--vars", nargs="+", default=VARS)
ap.add_argument("--smoke-rows", type=int, default=0, help="test only: tiny sample and few iterations")
a = ap.parse_args()
from catboost import CatBoostRegressor, Pool
import catboost

t0 = time.time()
log = lambda *s: print(f"[{(time.time() - t0) / 60:6.1f} min]", *s, flush=True)
os.makedirs(a.out, exist_ok=True)
TAG = {"V1": "v1", "VM": "vm", "full": "full"}[a.ctx]
npz_path, js_path = f"{a.out}/CB_{TAG}.npz", f"{a.out}/CB_{TAG}.json"
assert not os.path.exists(npz_path), f"{npz_path} exists"
rng = np.random.default_rng(a.seed)
d = load()
F = TF.Feats(d, a.base, log=log)
assert F.split == a.ctx
ntr = F.ntr
trm = np.ones(ntr, bool) if a.ctx == "full" else splits(d["ttr"])[a.ctx][0]
t_last = F.tsd[:ntr][trm].max()
oof = F.brows[(F.bblk >= 1) & (F.hh[F.brows] % 3 == 0) & (F.hh[F.brows] != 0)]
assert trm[oof].all()
cut = F.tsd[oof].max() - a.es_days
inner = oof[np.floor(F.tsd[oof]) <= np.floor(cut)]
es = oof[np.floor(F.tsd[oof]) > np.floor(cut)]
Yf = d["Ytr"].reshape(ntr, TF.NP, 4)


def pairs(rows, nmax):
    n = len(rows) * TF.NP
    k = np.arange(n) if n <= nmax else np.sort(rng.choice(n, nmax, replace=False))
    return rows[k // TF.NP], k % TF.NP


mr = a.smoke_rows or a.max_rows
s_all = pairs(oof, mr)
s_in = pairs(inner, mr)
s_es = pairs(es, max(mr // 4, 1))
log(f"{a.ctx}: oof rows {len(oof)} (inner {len(inner)}, es {len(es)} = last {a.es_days} days), pairs all "
    f"{len(s_all[0])} inner {len(s_in[0])} es {len(s_es[0])}")
X_all, X_in, X_es = (F.feats(*s) for s in (s_all, s_in, s_es))
w_all, w_in, w_es = (F.recency(s[0], t_last) for s in (s_all, s_in, s_es))
R_all, R_in, R_es = ((Yf[s[0], s[1]] - F.zoo5(*s)) for s in (s_all, s_in, s_es))
log("features built", X_all.shape, f"{X_all.nbytes / 1e9:.2f} GB")
params = dict(loss_function="RMSE", depth=a.depth, l2_leaf_reg=a.l2, learning_rate=a.lr, border_count=128,
              rsm=0.5, random_seed=a.seed, thread_count=a.threads, verbose=0, allow_writing_files=False)
its = 30 if a.smoke_rows else a.iters
models, info = {}, {}
for v in a.vars:
    k = VARS.index(v)
    p_in = Pool(X_in, R_in[:, k], weight=w_in, feature_names=TF.NAMES)
    p_es = Pool(X_es, R_es[:, k], weight=w_es, feature_names=TF.NAMES)
    m = CatBoostRegressor(iterations=its, od_type="Iter", od_wait=100, use_best_model=True, **params)
    m.fit(p_in, eval_set=p_es)
    bi = max(int(m.get_best_iteration()) + 1, 50 if not a.smoke_rows else 5)
    ev = m.get_evals_result()["validation"]["RMSE"]
    es0 = float(np.sqrt((w_es * R_es[:, k] ** 2).sum() / w_es.sum()))
    del p_in
    mf = CatBoostRegressor(iterations=bi, **params)
    mf.fit(Pool(X_all, R_all[:, k], weight=w_all, feature_names=TF.NAMES))
    imp = mf.get_feature_importance()
    top = np.argsort(-imp)[:20]
    info[v] = {"best_iter": bi, "es_wrmse_zoo5": es0, "es_wrmse_cb": float(ev[bi - 1]),
               "top_importance": {TF.NAMES[i]: round(float(imp[i]), 2) for i in top}}
    models[v] = mf
    log(v, "best_iter", bi, f"inner-ES wRMSE zoo5 {es0:.4f} -> cb {ev[bi - 1]:.4f}")
del X_all, X_in, X_es

if a.ctx == "full":
    prow = np.arange(ntr, F.N)
else:
    prow = np.flatnonzero(splits(d["ttr"])[a.ctx][1])
prow = prow[F.hh[prow] % 3 == 0]
R = np.zeros((len(prow), TF.NP, 4), np.float32)
allp = np.arange(TF.NP)
for s0 in range(0, len(prow), 16):
    rr = prow[s0:s0 + 16]
    rr = rr[F.hh[rr] != 0]
    if not len(rr):
        continue
    si, pi = np.repeat(rr, TF.NP), np.tile(allp, len(rr))
    X = F.feats(si, pi)
    out = np.zeros((len(si), 4), np.float32)
    for v, m in models.items():
        out[:, VARS.index(v)] = m.predict(X, thread_count=a.threads)
    R[np.searchsorted(prow, rr)] = out.reshape(len(rr), TF.NP, 4)
res = {"ctx": a.ctx, "args": vars(a), "catboost": catboost.__version__, "features": TF.NAMES, "params": params,
       "n_oof_rows": int(len(oof)), "n_pairs_all": int(len(s_all[0])), "info": info, "n_pred_scored": int(len(prow))}
if a.ctx != "full":
    Yv = d["Ytr"][prow]
    Z = F.zoo5(np.repeat(prow, TF.NP), np.tile(allp, len(prow))).reshape(len(prow), 70, 35, 4)
    Z[..., 0] = np.clip(Z[..., 0], 0, 100)
    M = Z + R.reshape(Z.shape)
    M[..., 0] = np.clip(M[..., 0], 0, 100)
    for nm, P in (("zoo5_kernel", Z), ("CB_member", M)):
        s, r = score(P, Yv)
        res[f"val_{nm}"] = {"score": s, "rmse": {k_: float(x) for k_, x in r.items()}}
    log("VAL zoo5", res["val_zoo5_kernel"], "member", res["val_CB_member"])
np.savez_compressed(npz_path, R=R.reshape(len(prow), 70, 35, 4).astype(np.float16), t=F.t[prow], rows=prow)
res["minutes"] = (time.time() - t0) / 60
json.dump(res, open(js_path, "w"), indent=1, default=float)
print("RESULT", json.dumps({k: res.get(k) for k in ("ctx", "val_zoo5_kernel", "val_CB_member", "minutes")},
                           default=float), flush=True)
