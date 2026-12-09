"""T38: one out-of-fold U-Net training (default unet.py, unchanged) for the stacker.

Context ctx in {V1, VM, full}: the context's training days are split into K contiguous date blocks exactly as
train/exp/t23/ridge_oof.py and train/exp/t31/zoo_oof.py do (np.array_split of the unique training days), so block b
here is block b of T31's out-of-fold zoo8.  Model b trains on the other K-1 blocks and predicts
  block b's rows                        (out-of-fold rows for the stacker fit)
  + the context's held-out month        (V1: June, VM: May; the 5 block models are averaged there)
  (full: block b only; the test is not predicted, the stacker is applied there with ens20).
Nothing in the run sees a row of block b or of the held-out month during training: unet.py derives its bias
channel, input normalisation and training rows from `tr` only (tr = context training rows minus block b), and it has
no early stopping (the val scores it prints every 5 epochs are only logged).

How the split reaches unet.py without editing it: common.splits is wrapped so that its "V1" entry returns
(tr, va) = (training rows of the other blocks, block b + held-out month); unet.py runs in this process with
`--split V1` via runpy.  Its own float16 val file is kept, and from its globals (float32 predictions `Pva`, the
interpolated GFS `Gall`) this script stores, at the SCORED hours only, D = P - gfs_to_wrf(X) as float16 (so T keeps
~1e-2 K precision instead of the 0.25 K float16 step of a raw 280 K value):
  <out>/<name>_oof.npz : D (n, 70, 35, 4) float16, rows (n,) index into the training rows, t, ctx, block, k,
                         is_block (n,) bool (True = out-of-fold block row, False = held-out month row), blocks info

  python train/exp/t38/unet_oof.py --ctx V1 --block 0 --name T38_v1_b0 --out out/t38 -- \
      --lags=-2,-1,0,1,2 --target bias --width 64 --lr 1e-3 --seed 0
"""
import argparse, hashlib, json, os, runpy, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, TRAIN)
import numpy as np
import common


def blocks(ttr, ctx, k):
    """(training-row mask, block id per training row (-1 elsewhere), [first day, last day, rows] per block)."""
    trm = np.ones(len(ttr), bool) if ctx == "full" else common.splits(ttr)[ctx][0]
    days = np.array([s[:8] for s in ttr])
    blk = np.full(len(ttr), -1, np.int64)
    for b, chunk in enumerate(np.array_split(np.unique(days[trm]), k)):
        blk[trm & np.isin(days, chunk)] = b
    info = [[str(sorted(days[blk == b])[0]), str(sorted(days[blk == b])[-1]), int((blk == b).sum())] for b in range(k)]
    return trm, blk, info


def masks(ttr, ctx, b, k):
    trm, blk, info = blocks(ttr, ctx, k)
    tr = trm & (blk != b)
    va = blk == b
    if ctx != "full":
        va = va | common.splits(ttr)[ctx][1]
    assert not (tr & va).any() and tr.sum() > 0
    return tr, va, blk, info


if __name__ == "__main__":
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", required=True, choices=["V1", "VM", "full"])
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv[:cut])
    rest = argv[cut + 1:]
    assert not any(x.startswith(("--split", "--name", "--out", "--pseudo", "--extra-input", "--base-npz"))
                   for x in rest), "split / name / out are set here; no other inputs"
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    ttr = np.load(common.find("train.npz"))["times"].astype(str)
    tr, va, blk, info = masks(ttr, a.ctx, a.block, a.k)
    _orig = common.splits

    def splits(t):
        out = dict(_orig(t))
        assert len(t) == len(ttr) and (np.asarray(t) == ttr).all(), "splits() called on other rows"
        out["V1"] = (tr.copy(), va.copy())
        return out

    common.splits = splits
    print("T38 ctx", a.ctx, "block", a.block, "blocks", info, "train rows", int(tr.sum()), "predicted rows",
          int(va.sum()), flush=True)
    sys.argv = ["unet.py", "--name", a.name, "--out", a.out, "--split", "V1", "--light"] + rest
    g = runpy.run_path(os.path.join(TRAIN, "exp", "unet.py"), run_name="__main__")
    common.splits = _orig
    va_i = g["va_i"]
    assert (va_i == np.flatnonzero(va)).all()
    P, Gall = g["Pva"], g["Gall"]
    sc = common.scored(ttr[va_i])
    rows = va_i[sc]
    D = (P[sc] - Gall[rows]).astype(np.float16)
    assert np.isfinite(D.astype(np.float32)).all()
    is_block = blk[rows] == a.block
    rep = {"ctx": a.ctx, "block": a.block, "k": a.k, "blocks_first_last_day_rows": info, "unet_args": rest,
           "n_train_rows": int(tr.sum()), "n_pred_rows_scored": int(len(rows)), "n_block_rows_scored": int(is_block.sum()),
           "sha256_D16": hashlib.sha256(D.tobytes()).hexdigest(), "minutes": (time.time() - t0) / 60}
    for tag, m in (("block", is_block), ("heldout", ~is_block)):
        if m.any():
            s, r = common.score(P[sc][m], g["Ytr"][rows[m]])
            rep[f"{tag}_score_scored"], rep[f"{tag}_rmse_scored"] = s, {k: float(v) for k, v in r.items()}
    np.savez(f"{a.out}/{a.name}_oof.npz", D=D, rows=rows, t=ttr[rows], ctx=a.ctx, block=a.block, k=a.k,
             is_block=is_block, blocks=np.array(info))
    json.dump(rep, open(f"{a.out}/{a.name}_oof.json", "w"), indent=1, default=float)
    print("T38DONE", json.dumps(rep, default=float), flush=True)
