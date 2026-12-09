"""T45: causal (expanding-window) out-of-fold zoo5 base for one context (V1, VM, full).

zoo5 = equal mean of the hour-local ridges HLc5, HLd_tau30, HLg_lag6, GLtau30, HLf_lag0 of train/exp/t29/zoo.py
(`zoo.member`, unchanged code, float32 members), RH clipped to [0, 100] (as train/exp/t41/zoo5_full.py).

Blocks (pre-registered): the context's training days in time order; block 0 = the first FIRST_DAYS (24) days, the
remaining days split into contiguous blocks of about BLOCK_DAYS (14) days (np.array_split into ceil(rest / 14)).
  block b >= 1 : zoo5 fitted ONLY on the rows of blocks 0..b-1 (strictly earlier days) predicts block b's rows
  block 0      : no base (dropped from the residual training set)
  every other row (the held-out month, later months, the test) : zoo5 fitted on ALL the context's training rows
                 (= out/t29/m_*_{V1,VM}.npy for V1 / VM, = out/t41/zoo5_full_scored.npy for full; checked locally).
Recency members (tau 30 d) weight by age vs the last fitting time, as zoo.member, so every block's base is an
extrapolation forward in time, like the held-out month.  Only the scored hours (00, 03, ..., 21 UTC) are predicted.
Nothing fitted for a context sees a held-out row's WRF (fit rows are always earlier training rows of the context).

Output (np.savez_compressed) <out>/zoo5base_<ctx>.npz:
  rows (R,) indices into the concatenated train + test rows (common.load order) of every predicted scored-hour row,
  D (R, 70, 35, 4) float16 = zoo5 - gfs_to_wrf(X)  (the residual keeps ~1e-2 precision in float16),
  blk (R,) block id (-1 = not a training row), t (all rows), split, blocks [first day, last day, n rows].
Plus <out>/zoo5base_<ctx>.json: blocks, per-block OOF scores, held-out score, scored-row sums for the local check.

  OPENBLAS_NUM_THREADS=1 python train/exp/t45/t45_base.py --ctx V1 --out DIR --workers 4 [--smoke 2]
"""
import argparse, hashlib, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "..")]
import numpy as np
import zoo
from common import splits, score

TAG = {"V1": "v1", "VM": "vm", "full": "full"}
Z5 = ["HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"]
FIRST_DAYS, BLOCK_DAYS = 24, 14
COST = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
CTX = None


def causal_blocks(ttr, name):
    """(training-row mask, block id per training row (-1 elsewhere), [[first day, last day, rows]])."""
    trm = np.ones(len(ttr), bool) if name == "full" else splits(ttr)[name][0]
    days = np.array([s[:8] for s in ttr])
    ud = np.unique(days[trm])
    chunks = [ud[:FIRST_DAYS]] + list(np.array_split(ud[FIRST_DAYS:], math.ceil((len(ud) - FIRST_DAYS) / BLOCK_DAYS)))
    blk = np.full(len(ttr), -1, np.int64)
    for b, ch in enumerate(chunks):
        blk[trm & np.isin(days, ch)] = b
    info = [[str(ch[0]), str(ch[-1]), int((blk == b).sum())] for b, ch in enumerate(chunks)]
    return trm, blk, info


def fits_of(N, trm, blk):
    """[(fit rows, predicted rows)]: block b <- blocks < b (b >= 1); last: all training rows -> every other row."""
    tr_rows = np.flatnonzero(trm)
    nb = blk.max() + 1
    out = [(tr_rows[blk[tr_rows] < b], tr_rows[blk[tr_rows] == b]) for b in range(1, nb)]
    out.append((tr_rows, np.setdiff1d(np.arange(N), tr_rows)))
    return out


def run_task(args):
    fi, name, tri, pri, tmp = args
    t0 = time.time()
    P = zoo.member(CTX, tri, pri, **zoo.ZOO[name])
    path = f"{tmp}/f{fi}_{name}.npy"
    np.save(path, P)
    return fi, name, path, round(time.time() - t0, 1)


def sha_rows(Z):
    return hashlib.sha256(np.ascontiguousarray(Z, np.float32).tobytes()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", required=True, choices=["V1", "VM", "full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tmp", default="/tmp/t45_base_tmp")
    ap.add_argument("--smoke", type=int, default=0, help="test only: keep the first N GFS groups (other pixels = GFS)")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    tag = TAG[a.ctx]
    npz_path, rep_path = f"{a.out}/zoo5base_{tag}.npz", f"{a.out}/zoo5base_{tag}.json"
    assert not os.path.exists(npz_path) and not os.path.exists(rep_path), f"{npz_path} exists"
    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, N, ntr = ctx.d, len(ctx.t), ctx.ntr
    trm, blk, binfo = causal_blocks(d["ttr"], a.ctx)
    fits = fits_of(N, trm, blk)
    for fi, (tri, pri) in enumerate(fits[:-1]):                       # causality: fit days < predicted days
        assert ctx.t[tri].astype(np.int64).max() < ctx.t[pri].astype(np.int64).min(), fi
    tasks = sorted([(fi, n, tri, pri, a.tmp) for fi, (tri, pri) in enumerate(fits) for n in Z5],
                   key=lambda x: -COST[x[1]] * len(x[2]))
    print(a.ctx, "blocks", binfo, "fits", len(fits), "tasks", len(tasks), "workers", a.workers, flush=True)
    done, secs = {}, {}
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool:
            for fi, n, path, s in pool.imap_unordered(run_task, tasks):
                done[(fi, n)], secs[f"f{fi}_{n}"] = path, s
                print(f"fit {fi} {n} {s}s [{len(done)}/{len(tasks)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    else:
        for tk in tasks:
            fi, n, path, s = run_task(tk)
            done[(fi, n)], secs[f"f{fi}_{n}"] = path, s
            print(f"fit {fi} {n} {s}s [{len(done)}/{len(tasks)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    sc = ctx.hh % 3 == 0
    rows = np.sort(np.concatenate([pri[sc[pri]] for _, pri in fits]))
    pos = {r: i for i, r in enumerate(rows)}
    D = np.zeros((len(rows), 70, 35, 4), np.float16)
    Zc = {}
    for fi, (tri, pri) in enumerate(fits):
        P = sum(np.load(done[(fi, n)]).astype(np.float32) for n in Z5) / np.float32(5)
        P[..., 0] = np.clip(P[..., 0], 0, 100)
        ps = pri[sc[pri]]
        Zs = P[sc[pri]]
        assert np.isfinite(Zs).all(), fi
        D[[pos[r] for r in ps]] = (Zs - ctx.G[ps].reshape(-1, 70, 35, 4)).astype(np.float16)
        Zc[fi] = (ps, Zs)
        for n in Z5:
            os.remove(done[(fi, n)])
        del P
    rep = {"ctx": a.ctx, "first_days": FIRST_DAYS, "block_days": BLOCK_DAYS, "blocks_first_last_day_rows": binfo,
           "n_train_rows": int(trm.sum()), "n_rows_saved": int(len(rows)), "smoke_groups": a.smoke,
           "seconds_per_task": secs, "workers": a.workers,
           "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
           "oof_block_scores": {}}
    for fi in range(len(fits) - 1):
        ps, Zs = Zc[fi]
        s, r = score(Zs, d["Ytr"][ps])
        G0 = ctx.G[ps].reshape(-1, 70, 35, 4)
        sg, _ = score(G0, d["Ytr"][ps])
        rep["oof_block_scores"][f"block{fi + 1}"] = {"zoo5": s, "rmse": {k: float(v) for k, v in r.items()}, "gfs": sg}
    ps, Zs = Zc[len(fits) - 1]
    if a.ctx != "full":
        va = np.flatnonzero(splits(d["ttr"])[a.ctx][1])
        m = np.isin(ps, va)
        s, r = score(Zs[m], d["Ytr"][ps[m]])
        rep["heldout_score_scored"], rep["heldout_rmse_scored"] = s, {k: float(v) for k, v in r.items()}
        chk = ps[m]
    else:
        m = ps >= ntr
        chk = ps[m]
    rep["check_rows"] = "val rows (scored)" if a.ctx != "full" else "test rows (scored)"
    rep["check_n"] = int(m.sum())
    rep["check_sum_per_var"] = Zs[m].astype(np.float64).sum((0, 1, 2)).round(3).tolist()
    rep["check_sha256_f32"] = sha_rows(Zs[m])
    np.savez_compressed(npz_path, rows=rows, D=D, blk=np.where(rows < ntr, blk[np.minimum(rows, ntr - 1)], -1),
                        t=ctx.t, split=a.ctx, blocks=np.array(binfo))
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["max_rss_mb_parent"] = round(zoo.rss_mb())
    json.dump(rep, open(rep_path, "w"), indent=1, default=float)
    print("DONE", json.dumps({k: v for k, v in rep.items() if k != "seconds_per_task"}, default=float), flush=True)
