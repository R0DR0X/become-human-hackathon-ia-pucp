"""T38: out-of-fold zoo8 at the scored hours, extracted from T31's 24-hour out-of-fold bases.

T31 (train/exp/t31/zoo_oof.py) stored, per context, D = zoo8 - gfs_to_wrf(X) (float16) for every training + test
hour as outputs of the private Kaggle CPU kernels bh-t31-zoo-{v1,vm,full}: training rows out of fold by the same 5
contiguous date blocks as train/exp/t38/unet_oof.py (checked here against the json block table), every other row from
the zoo fitted on all the context's training rows.  This script downloads one npz at a time into a temporary
directory (removed on exit), checks the blocks and the held-out rows against T29's files, and keeps ONLY the scored
hours of the context's training rows:
  train/exp/out/t38/zoo8oof_<ctx>_scored.npz : D (n, 70, 35, 4) float16, rows (index into the training rows), t, blk
The held-out month (V1: June, VM: May) and the test use T29's own zoo8 files (out/t29/zoo8_{V1,VM}.npy,
zoo8_full_test.npy), the members of the references.

  python train/exp/t38/zoo_extract.py --ctx V1 VM full
"""
import argparse, json, os, subprocess, sys, tempfile, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..")]
import numpy as np
from common import load, gfs_to_wrf, scored, splits
from unet_oof import blocks

OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
TAG = {"V1": "v1", "VM": "vm", "full": "full"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", nargs="+", default=["V1", "VM", "full"])
    ap.add_argument("--user", default="rodrigopiantoanton")
    a = ap.parse_args()
    os.makedirs(f"{OUT}/t38", exist_ok=True)
    d = load()
    ttr, ntr = d["ttr"], len(d["ttr"])
    tall = np.concatenate([ttr, d["tte"]])
    G = gfs_to_wrf(np.concatenate([d["Xtr"], d["Xte"]]), d)
    rep = {}
    for c in a.ctx:
        tag = TAG[c]
        dst = f"{OUT}/t38/zoo8oof_{tag}_scored.npz"
        assert not os.path.exists(dst), dst
        trm, blk, info = blocks(ttr, c, 5)
        assert info == json.load(open(f"{OUT}/t31/zoo8oof_{tag}.json"))["blocks_first_last_day_rows"], c
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["kaggle", "kernels", "output", f"{a.user}/bh-t31-zoo-{tag}", "-p", tmp, "-q",
                            "--file-pattern", f"zoo8oof_{tag}\\.npz"], check=True)
            f = glob.glob(f"{tmp}/**/zoo8oof_{tag}.npz", recursive=True)
            assert len(f) == 1, f
            z = np.load(f[0])
            assert str(z["split"]) == c and int(z["k"]) == 5 and (z["t"].astype(str) == tall).all()
            D = z["D"]
            rows = np.flatnonzero(trm & scored(ttr))
            Dk = np.ascontiguousarray(D[rows])
            r = {"rows": int(len(rows))}
            # held-out rows vs T29 (the reference members): G + D (float16 D) vs the float32 T29 file
            if c == "full":
                ref, hr = np.load(f"{OUT}/t29/zoo8_full_test.npy"), np.arange(ntr, len(tall))
            else:
                ref, hr = np.load(f"{OUT}/t29/zoo8_{c}.npy"), np.flatnonzero(splits(ttr)[c][1])
            m = scored(tall[hr])
            Zh = G[hr][m] + D[hr][m].astype(np.float32)
            Zh[..., 0] = np.clip(Zh[..., 0], 0, 100)
            r["heldout_vs_t29_max_abs"] = np.abs(Zh - ref[m]).max((0, 1, 2)).round(4).tolist()
            del z, D
        np.savez(dst, D=Dk, rows=rows, t=ttr[rows], blk=blk[rows], ctx=c, blocks=np.array(info))
        rep[c] = r
        print(c, json.dumps(r), flush=True)
    json.dump(rep, open(f"{OUT}/t38/zoo_extract_{'_'.join(TAG[c] for c in a.ctx)}.json", "w"), indent=1)
