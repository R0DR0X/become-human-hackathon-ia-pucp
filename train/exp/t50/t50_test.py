"""T50 test components (private Kaggle CPU kernel bh-t50-test), computed in parallel with bh-t50-val: everything the
candidate build needs, on the scored test hours only, saved to <out>/comp/*.npy (stays on Kaggle).

  ens_r          ens20 = equal mean of the 20 fp16 U-Nets of the private dataset bh-weights (bh_repro.predict_member,
                 the notebook's predict path), not clipped
  zr_<s>, zc_<s> zoo5 refitted on all training hours with unsmoothed (b0) and smoothed (SMOOTH) slopes: raw mean of the
                 unclipped members, and RH-clipped mean of RH-clipped members (= C17b's zoo5 for b0)
  rff_r, rff_c   the 3 T39 random-feature members (R1-R3), raw / clipped means
  lgb            LGBr_full_test.npy of the private kernel bh-t22b-full (sha256-checked)
  pfn_R          TabPFN residual of bh-t45-pfn-full (RH, T; 0 elsewhere), member = zoo5 (b0) + pfn_R
  h0_r           00 UTC model (bh-weights h00_full.npz) without its RH clip, NaN at the other hours
  s              sigma base (8, 70, 35) of lever (a) from bh-t45-base-full (causal OOF zoo5 RH residuals)
  t              the scored test times

  OPENBLAS_NUM_THREADS=1 python train/exp/t50/t50_test.py --out DIR --workers 4 [--smoke 3]
"""
import argparse, gc, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "..", "nb")]
import numpy as np
import t50_lib as L
import zoo
import h00 as H
from common import hours, gfs_to_wrf

SHA = json.load(open(os.path.join(HERE, "inputs_sha256.json")))
CTX, KERN, TMP = None, None, None


def run_task(name):
    t0 = time.time()
    tri, pri = CTX.rows("full")
    cfg = dict(zoo.ZOO[name]) if name in zoo.ZOO else dict(L.RFF[name])
    out = L.member50(CTX, tri, pri, kernels=KERN if name in L.Z5 else None, **cfg)
    paths = {}
    for s, P in out.items():
        paths[s] = f"{TMP}/full_{name}_{s}.npy"
        np.save(paths[s], P)
    return name, paths, round(time.time() - t0, 1)


def clip_rh(P):
    P = P.copy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def mean_members(Ps, clip_each):
    Q = sum((clip_rh(P) if clip_each else P).astype(np.float32) for P in Ps) / np.float32(len(Ps))
    return clip_rh(Q) if clip_each else Q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--tmp", default="/kaggle/working/t50tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    C = f"{a.out}/comp"
    os.makedirs(C, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr
    KERN = {s: L.group_kernels(ctx, d["dem"], c) for s, c in L.SMOOTH.items()}
    tte = d["tte"]
    hte = hours(tte)
    ms = hte % 3 == 0
    ts = tte[ms]
    rep = {"smoke_groups": a.smoke, "n_scored": int(ms.sum())}
    names = sorted(L.Z5 + list(L.RFF), key=lambda n: -{"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64}.get(n, 150))
    files, secs = {}, {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for name, paths, s in pool.imap_unordered(run_task, names):
            files[name], secs[name] = paths, s
            log(f"fit full {name} {s}s [{len(files)}/{len(names)}] rss {L.rss_mb():.0f} MB")
    rep["fit_seconds"] = secs
    for s in ["b0"] + list(L.SMOOTH):
        zm = [np.load(files[n][s]) for n in L.Z5]
        np.save(f"{C}/zr_{s}.npy", mean_members(zm, False))
        np.save(f"{C}/zc_{s}.npy", mean_members(zm, True))
        del zm
    rf = [np.load(files[n]["b0"]) for n in L.RFF]
    np.save(f"{C}/rff_r.npy", mean_members(rf, False))
    np.save(f"{C}/rff_c.npy", mean_members(rf, True))
    del rf
    for n in files:
        for p in files[n].values():
            os.remove(p)
    np.save(f"{C}/t.npy", ts)

    # inputs from private kernel outputs
    p = L.find_input("LGBr_full_test.npy", SHA["LGBr_full_test.npy"])
    np.save(f"{C}/lgb.npy", np.load(p)[ms].astype(np.float32))
    p = L.find_input("PFN_full.npz", SHA["PFN_full.npz"])
    z = np.load(p)
    R = np.zeros((len(ts), 70, 35, 4), np.float32)
    pos = {k: i for i, k in enumerate(ts)}
    R[[pos[k] for k in z["t"].astype(str)]] = z["R"].astype(np.float32)
    np.save(f"{C}/pfn_R.npy", R)
    del R
    p = L.find_input("zoo5base_full.npz")
    s_rh, s_info = L.sigma_from_base(p, d["Ytr"], ctx.G.reshape(-1, 70, 35, 4), ntr)
    np.save(f"{C}/s.npy", s_rh)
    rep["sigma"] = s_info
    m00 = hours(ts) == 0
    import bh_repro as BR
    root = BR.find_root()
    models = BR.find_models(root, weights=True)
    mdl = H.load_h00(os.path.join(models, "h00_full.npz"))
    Xg = gfs_to_wrf(d["Xte"], d)
    h0 = np.full((len(ts), 70, 35, 4), np.nan, np.float32)
    h0[m00] = L.predict_h00_raw(mdl, d["Xte"][ms][m00], Xg[ms][m00])
    np.save(f"{C}/h0_r.npy", h0)
    rep["h00_vs_refit"] = BR.h00_agreement(mdl, BR.fit_h00(d))
    del ctx, Xg
    gc.collect()
    log("ridges, LGBr, PFN, sigma, h00 saved; U-Nets next")

    # ens20 from the private weights dataset (the notebook's predict path)
    import torch
    torch.set_num_threads(os.cpu_count())
    manifest = BR.load_manifest(models)
    norm = np.load(os.path.join(models, "norm_stats.npz"))
    members = manifest["members"][:1] if a.smoke else manifest["members"]
    S = None
    os.makedirs("/kaggle/working/unet_tmp", exist_ok=True)
    for k, m in enumerate(members):
        path = os.path.join(models, m["file"])
        assert BR.sha256(path) == m["sha256"], m["name"]
        ref = {key: norm[f"{m['variant']}/{key}"] for key in BR.NORM_KEYS}
        x, _ = BR.predict_member(root, m["args"], path, "/kaggle/working/unet_tmp", ref_norm=ref)
        x = x[ms]
        S = x if S is None else S + x
        log(f"U-Net {k + 1}/{len(members)} {m['name']}")
        gc.collect()
    np.save(f"{C}/ens_r.npy", S / len(members))
    rep["n_unets"] = len(members)
    rep["ens_means"] = dict(zip(["RH", "T", "U", "V"], (S / len(members)).mean((0, 1, 2)).round(4).tolist()))
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["files"] = sorted(os.listdir(C))
    json.dump(rep, open(f"{a.out}/t50_test.json", "w"), indent=1, default=float)
    log("DONE", json.dumps({k: v for k, v in rep.items() if k != "sigma"}, default=float))
