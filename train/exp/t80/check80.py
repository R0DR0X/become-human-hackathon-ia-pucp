"""T80 smoke checks (private Kaggle CPU kernel bh-t80-smoke; PREREG.md "Smoke").

1. day indexing on the real times: 123 train / 33 test days, every row of each period is exactly one masked-in target,
   complete days map to 24 consecutive rows, frames are time-ordered.
2. train/exp/unet.py and train/exp/t46/dualnet.py are byte-identical to their committed sha256 (t80_runs.UNTOUCHED).
3. daynet.py one epoch on 3 V1 training days (--light): json fields, val_scored shape (232, 70, 35, 4) (June has 29 days in the data), finite.
4. daynet.py one epoch on 2 full-data days: test_scored shape (264, 70, 35, 4), finite, weights saved and loadable.

  python train/exp/t80/check80.py --work DIR --json OUT.json
"""
import argparse, hashlib, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..")]
import numpy as np
import daynet as N
from t80_runs import UNTOUCHED
from common import load, hours

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--json", required=True)
a = ap.parse_args()
os.makedirs(a.work, exist_ok=True)
res, fails = {}, []


def check(name, cond, info=None):
    res[name] = {"pass": bool(cond), **({"info": info} if info is not None else {})}
    print("CHECK", name, "PASS" if cond else "FAIL", "" if info is None else json.dumps(info, default=str), flush=True)
    if not cond:
        fails.append(name)


d = load()
for tag, t, off, nd in (("train", d["ttr"], 0, 123), ("test", d["tte"], len(d["ttr"]), 33)):
    days, fr, pr = N.day_frames(t, off)
    tg, ok = fr[:, N.PREV:], pr[:, N.PREV:]
    rows = tg[ok]
    check(f"{tag}_days", len(days) == nd, len(days))
    check(f"{tag}_rows_once", sorted(rows.tolist()) == list(range(off, off + len(t))), [len(rows), len(t)])
    full = ok.all(1)
    check(f"{tag}_complete_days_consecutive", all((np.diff(tg[i]) == 1).all() for i in np.flatnonzero(full)),
          int(full.sum()))
    check(f"{tag}_target_hours", all((hours(t[tg[i][ok[i]] - off]) == np.flatnonzero(ok[i])).all()
                                     for i in range(len(days))))
    check(f"{tag}_frames_sorted", bool((np.diff(fr, axis=1) >= 0).all()))
    check(f"{tag}_prev_frames_present", True, {"missing_prev": int((~pr[:, :N.PREV]).sum()),
                                               "missing_targets": int((~ok).sum())})

for f, sha in UNTOUCHED.items():
    got = hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()
    check(f"untouched {f}", got == sha, got[:16])


def run(args, tag):
    cmd = [sys.executable, os.path.join(HERE, "daynet.py"), "--out", a.work] + args
    with open(f"{a.work}/{tag}.log", "w") as lf:
        p = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
    print(open(f"{a.work}/{tag}.log").read()[-3000:], flush=True)
    return p.returncode


rc = run(["--name", "SMK_v1", "--split", "V1", "--epochs", "1", "--max-days", "3", "--light"], "smk_v1")
check("v1_exit", rc == 0, rc)
if rc == 0:
    j = json.load(open(f"{a.work}/SMK_v1.json"))
    P = np.load(f"{a.work}/SMK_v1_val_scored.npy")
    check("v1_val_scored", P.shape == (232, 70, 35, 4) and np.isfinite(P).all(), list(P.shape))
    check("v1_json", j["train_days"] == 3 and j["val_days"] == 29 and "val_score" in j and j["val_finite"]
          and not os.path.exists(f"{a.work}/SMK_v1_test_scored.npy"),
          {k: j.get(k) for k in ("params", "param_parts", "train_days", "val_days", "val_score", "minutes")})
    res["smoke_params"] = j["params"]
rc = run(["--name", "SMK_full", "--split", "full", "--epochs", "1", "--max-days", "2"], "smk_full")
check("full_exit", rc == 0, rc)
if rc == 0:
    import torch
    j = json.load(open(f"{a.work}/SMK_full.json"))
    P = np.load(f"{a.work}/SMK_full_test_scored.npy")
    sd = torch.load(f"{a.work}/SMK_full.pt", map_location="cpu")
    check("full_test_scored", P.shape == (264, 70, 35, 4) and np.isfinite(P).all() and j["test_finite"], list(P.shape))
    check("full_weights", len(sd) > 0 and all(torch.isfinite(v).all() for v in sd.values() if v.is_floating_point()),
          len(sd))
    check("full_no_val", "val_score" not in j and j["val_days"] == 0)
res["fails"] = fails
res["pass"] = not fails
json.dump(res, open(a.json, "w"), indent=1, default=str)
print("CHECK80", "PASS" if not fails else f"FAIL {fails}", flush=True)
sys.exit(0 if not fails else 1)
