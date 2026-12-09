"""T31: out-of-fold zoo8 for EVERY hour (0..23 UTC), as the base the U-Net corrects (unet.py --base-npz).

zoo8 = equal mean of the 7 hour-local / global ridges of train/exp/t29/zoo.py (ZOO, `member`, unchanged code) and FBn3.
Those members only predict the scored hours (00, 03, ..., 21 UTC); the U-Net trains on all 24 hours, so here every
hour-local member is fitted at EVERY hour h = 0..23 (zoo.SCORED is set to range(24) before calling zoo.member: the
same fit, weights exp(-0.5 (dh / sig)^2) around h, just evaluated at the 16 extra hours; the global GLtau30 member is
one fit applied to every hour).  At the scored hours this is the T29 fit itself, so the held-out zoo8 of a context
equals out/t29/zoo8_{V1,VM}.npy / zoo8_full_test.npy (checked by sha256 of the scored rows).

FBn3 comes from train/exp/t23/ridge_oof.py (FBn3oof_<ctx>.npz: same 5 contiguous date blocks, out-of-fold on the
context's training rows, fold-trained elsewhere).  The blocks here are built exactly as there (np.array_split of the
context's training days into K pieces), so a training row's zoo members and its FBn3 never saw its block.

Contexts (rows = all training + test hours in unet.py order, i.e. common.load() train then test):
  V1   : training rows = before June.  Block b's rows <- zoo fitted on the other K-1 blocks;
         every other row (June, test) <- zoo fitted on all the training rows (= T29's fold zoo).
  VM   : training rows = before May; May, June and test <- the fold-trained zoo.  June is never used by a VM run.
  full : all training hours out-of-fold; test <- zoo fitted on every training hour (= zoo8_full_test).
Nothing fitted for a context sees a held-out hour's WRF (fit rows are always a subset of the context's training rows).
Recency members (tau 30 d) weight by age vs the last fitting time, as in zoo.member; for an inner block that is the
context's last training time (an interpolation rather than the held-out extrapolation; documented, not corrected).

Output (np.savez_compressed): D = zoo8 - gfs_to_wrf(X) as float16 (residual vs the interpolated GFS, so float16 keeps
~1e-2 K precision; unet.py adds it back to its own float32 gfs_to_wrf), t (all hours), split, k, blocks.  Plus a json
with timings, the OOF / held-out scores and the scored-row sha256 checks.

  OPENBLAS_NUM_THREADS=1 python train/exp/t31/zoo_oof.py --ctx V1 --fbn3oof /tmp/t23/FBn3oof_v1.npz --out DIR --workers 4
"""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "..")]
import numpy as np
import zoo
from common import splits, score

TAG = {"V1": "v1", "VM": "vm", "full": "full"}
ALL_HOURS = tuple(range(24))
# rough relative cost of each member (T29 V1 seconds), to schedule the slowest tasks first
COST = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "HLa": 49, "HLb": 43, "GLtau30": 19, "HLf_lag0": 6}
CTX = None


def blocks(ctx, name, k):
    """(training rows, block id per training row (-1 elsewhere), [first day, last day, rows] per block), as ridge_oof."""
    d = ctx.d
    ntr = ctx.ntr
    trm = np.ones(ntr, bool) if name == "full" else splits(d["ttr"])[name][0]
    tr_rows = np.flatnonzero(trm)
    days = np.array([s[:8] for s in d["ttr"]])
    blk = np.full(ntr, -1, np.int64)
    for b, chunk in enumerate(np.array_split(np.unique(days[tr_rows]), k)):
        blk[trm & np.isin(days, chunk)] = b
    info = [[str(sorted(days[blk == b])[0]), str(sorted(days[blk == b])[-1]), int((blk == b).sum())] for b in range(k)]
    return tr_rows, blk, info


def fits_of(ctx, tr_rows, blk, k):
    """[(fit rows, predicted rows)]: K out-of-fold fits, then the fit on all training rows predicting every other row."""
    out = [(tr_rows[blk[tr_rows] != b], tr_rows[blk[tr_rows] == b]) for b in range(k)]
    out.append((tr_rows, np.setdiff1d(np.arange(len(ctx.t)), tr_rows)))
    return out


def run_task(args):
    """Worker: one zoo member on one fit -> saves float32 predictions to tmp, returns (fit, name, path, seconds)."""
    fi, name, tri, pri, tmp = args
    zoo.SCORED = ALL_HOURS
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
    ap.add_argument("--fbn3oof", required=True, help="FBn3oof_<ctx>.npz from train/exp/t23/ridge_oof.py (same k)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tmp", default="/tmp/t31_zoo_tmp")
    ap.add_argument("--smoke", type=int, default=0, help="test only: keep the first N GFS groups (other pixels = GFS)")
    a = ap.parse_args()
    assert a.k >= 5, "T31 asks for >= 5 date blocks"
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    tag = TAG[a.ctx]
    npz_path, rep_path = f"{a.out}/zoo8oof_{tag}.npz", f"{a.out}/zoo8oof_{tag}.json"
    assert not os.path.exists(npz_path) and not os.path.exists(rep_path), f"{npz_path} exists"
    zoo.SCORED = ALL_HOURS
    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    N = len(ctx.t)
    tr_rows, blk, binfo = blocks(ctx, a.ctx, a.k)
    F = np.load(a.fbn3oof)
    assert str(F["split"]) == a.ctx and int(F["k"]) == a.k and (F["t"].astype(str) == ctx.t).all(), "FBn3oof mismatch"
    FB = F["P"]                                                            # (N,70,35,4) float16
    fits = fits_of(ctx, tr_rows, blk, a.k)
    tasks = sorted([(fi, n, tri, pri, a.tmp) for fi, (tri, pri) in enumerate(fits) for n in zoo.ZOO],
                   key=lambda x: -COST[x[1]] * len(x[2]))
    print(a.ctx, "train rows", len(tr_rows), "blocks", binfo, "tasks", len(tasks), "workers", a.workers, flush=True)
    done, secs = {}, {}
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool:          # fork: workers share ctx copy-on-write
            for fi, n, path, s in pool.imap_unordered(run_task, tasks):
                done[(fi, n)], secs[f"f{fi}_{n}"] = path, s
                print(f"fit {fi} {n} {s}s  [{len(done)}/{len(tasks)}]  {(time.time() - t0) / 60:.1f} min", flush=True)
    else:
        for tk in tasks:
            fi, n, path, s = run_task(tk)
            done[(fi, n)], secs[f"f{fi}_{n}"] = path, s
            print(f"fit {fi} {n} {s}s  [{len(done)}/{len(tasks)}]  {(time.time() - t0) / 60:.1f} min", flush=True)
    Z = np.full((N, 70, 35, 4), np.nan, np.float32)
    for fi, (tri, pri) in enumerate(fits):
        Ms = [np.load(done[(fi, n)]) for n in zoo.ZOO]                     # ZOO order, as zoo.fit_zoo / zoo.zoo8
        fb = FB[pri].astype(np.float32)
        fb[..., 0] = np.clip(fb[..., 0], 0, 100)                           # as zoo.load_fbn3
        Z[pri] = zoo.zoo8(Ms, fb)
        for n in zoo.ZOO:
            os.remove(done[(fi, n)])
        del Ms, fb
    assert np.isfinite(Z).all(), "zoo8 has non-finite values"
    d = ctx.d
    ntr = ctx.ntr
    sc = ctx.hh % 3 == 0                                                   # scored hours (00, 03, ..., 21 UTC)
    rep = {"ctx": a.ctx, "k": a.k, "blocks_first_last_day_rows": binfo, "n_train_rows": int(len(tr_rows)),
           "hours": "0..23 (every hour-local member fitted at every hour)", "smoke_groups": a.smoke,
           "seconds_per_task": secs, "workers": a.workers,
           "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    s, r = score(Z[tr_rows], d["Ytr"][tr_rows])
    rep["oof_train_score_all_hours"], rep["oof_train_rmse_all_hours"] = s, {k: float(v) for k, v in r.items()}
    s, r = score(Z[tr_rows], d["Ytr"][tr_rows], d["ttr"][tr_rows])
    rep["oof_train_score_scored"], rep["oof_train_rmse_scored"] = s, {k: float(v) for k, v in r.items()}
    if a.ctx == "full":
        rows = np.arange(ntr, N)
    else:
        va = np.flatnonzero(splits(d["ttr"])[a.ctx][1])
        rows = va
        s, r = score(Z[va], d["Ytr"][va], d["ttr"][va])
        rep["heldout_score_scored"], rep["heldout_rmse_scored"] = s, {k: float(v) for k, v in r.items()}
        s, r = score(Z[va], d["Ytr"][va])
        rep["heldout_score_all_hours"] = s
    # check rows: the T29 file holds exactly these rows (val rows of the fold / the test), NaN at unscored hours
    rep["check_rows"] = "val rows" if a.ctx != "full" else "test rows"
    rep["sha256_scored_heldout_zoo8_f32"] = sha_rows(Z[rows][sc[rows]])
    rep["sum_scored_heldout_per_var"] = Z[rows][sc[rows]].astype(np.float64).sum((0, 1, 2)).round(4).tolist()
    D = (Z - ctx.G.reshape(N, 70, 35, 4)).astype(np.float16)
    rep["D_absmax_per_var"] = np.abs(D.astype(np.float32)).max((0, 1, 2)).round(3).tolist()
    rep["sha256_D16"] = hashlib.sha256(D.tobytes()).hexdigest()
    np.savez_compressed(npz_path, D=D, t=ctx.t, split=a.ctx, k=a.k, blocks=np.array(binfo))
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["max_rss_mb_parent"] = round(zoo.rss_mb())
    json.dump(rep, open(rep_path, "w"), indent=1, default=float)
    print("DONE", json.dumps({k: v for k, v in rep.items() if k != "seconds_per_task"}, default=float), flush=True)
