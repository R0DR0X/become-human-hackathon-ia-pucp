"""T55: package the FIXED members of the C17b analog for the remote evaluation (no scoring, no training here).

Identical averaging to train/exp/t51/pack_eval.py (which is T47's eval averaging): float32 sum / n, RH clipped, scored
validation rows only.  Differences: no copy of the T47 Da runs (T55 trains its own matched Da on Kaggle under the same
seeds) and np.savez_compressed (the upload link is slow).
  ens  = mean of t8_eval.BASE[fold] (*_val.npy)     z5 = mean of the 5 zoo5 members     lg = LGBr_<fold>_val.npy
  h00  = the 00 UTC model at the 00 UTC rows        a13 = C13h 00 UTC alphas            t = scored validation times
  python train/exp/t55/pack_eval.py --out <dir>     (dir must not exist; the caller deletes it after the upload)
"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
import numpy as np
from common import splits, hours, find
from t8_eval import BASE

OUTD = os.path.normpath(os.path.join(HERE, "..", "out"))
Z5 = ["HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"]
T41 = {"V1": 0.49442, "VM": 0.44690}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out)
    t = np.load(find("train.npz"))["times"].astype(str)
    A13 = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    for fold in ("V1", "VM"):
        _, va = splits(t)[fold]
        tv_all = t[va]
        ms = hours(tv_all) % 3 == 0
        tv = tv_all[ms]
        m0 = hours(tv) == 0
        ens = sum(np.load(f"{OUTD}/{n}_val.npy", mmap_mode="r")[ms].astype(np.float32) for n in BASE[fold]) / len(BASE[fold])
        ens[..., 0] = np.clip(ens[..., 0], 0, 100)
        z5 = sum(np.load(f"{OUTD}/t29/m_{n}_{fold}.npy", mmap_mode="r")[ms].astype(np.float32) for n in Z5) / np.float32(5)
        z5[..., 0] = np.clip(z5[..., 0], 0, 100)
        lg = np.load(f"{OUTD}/t22b/LGBr_{fold.lower()}_val.npy", mmap_mode="r")[ms]
        assert lg.dtype == np.float16
        lg = np.ascontiguousarray(lg)
        lg[..., 0] = np.clip(lg[..., 0], 0, 100)
        h00 = np.load(f"{OUTD}/t25/H00_{fold}_val.npy", mmap_mode="r")[ms][m0].astype(np.float32)
        for P in (ens, z5, lg, h00):
            assert np.isfinite(P).all()
        np.savez_compressed(f"{a.out}/pack_{fold}.npz", ens=ens, z5=z5, lg=lg, h00=h00, a13=A13, t=tv, t41=T41[fold],
                            n_ens=len(BASE[fold]))
        print(fold, "rows", len(tv), "00 UTC rows", int(m0.sum()), "ens members", len(BASE[fold]), flush=True)
    print("packed", sorted(os.listdir(a.out)), flush=True)
