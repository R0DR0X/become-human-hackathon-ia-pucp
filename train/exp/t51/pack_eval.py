"""T51: package the FIXED members of the C17b analog for the remote evaluation (no scoring, no training here).

The evaluation (t51_eval.py) runs on the Colab VM (S25).  It needs, per fold, the scored validation rows of the members
that are fixed for every comparison; they live only on this PC, and the raw files (15 + 6 U-Nets, 5 zoo members, LGBr,
the 00 UTC model, ~400 MB) are too large for this link.  This script does exactly the member averaging of
train/exp/t46/t47_eval.py (float32 sum / n, RH clipped) and slices the scored rows; the scores are computed remotely.
  ens  = mean of t8_eval.BASE[fold] (*_val.npy), RH clipped          z5 = mean of the 5 zoo5 members, RH clipped
  lg   = LGBr_<fold>_val.npy (RH clipped)                             h00 = the 00 UTC model at the 00 UTC rows only
  a13  = C13h 00 UTC alphas (t25_eval_v2_coef.npz)                    t = the scored validation times (alignment check)
Also copies the T47 Da runs (seeds 0, 1) that the matched baseline reuses: out/t46/T47Da_<fold>_s{0,1}{.json,
_val_scored.npy}.
  python train/exp/t51/pack_eval.py --out <dir>        (dir must not exist; the caller deletes it after the upload)
"""
import argparse, os, shutil, sys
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
        np.savez(f"{a.out}/pack_{fold}.npz", ens=ens, z5=z5, lg=lg, h00=h00, a13=A13, t=tv, t41=T41[fold],
                 n_ens=len(BASE[fold]))
        print(fold, "rows", len(tv), "00 UTC rows", int(m0.sum()), "ens members", len(BASE[fold]), flush=True)
    os.makedirs(f"{a.out}/t46")
    for fold in ("v1", "vm"):
        for k in (0, 1):
            for ext in (".json", "_val_scored.npy"):
                shutil.copy(f"{OUTD}/t46/T47Da_{fold}_s{k}{ext}", f"{a.out}/t46/")
    print("packed", sorted(os.listdir(a.out)), flush=True)
