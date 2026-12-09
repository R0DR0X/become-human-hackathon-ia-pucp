"""T56 check (runs on CPU in the private Kaggle smoke kernel, S25): dualnet56.py preserves dualnet.py.

Tiny CPU runs (seed 0, --single-head, --max-train 64, --epochs 1), deterministic on CPU at a fixed thread count (4):
  ref  = train/exp/t46/dualnet.py                      new  = train/exp/t56/dualnet56.py (no --ema-extra)
  snap = dualnet56.py --ema-extra 0.998,0.9995
Pass conditions:
  V1 (--light): ref, new and snap write byte-identical <name>_val_scored.npy and <name>_val_base00.npy, the same
                val_score / val_rmse / hist; snap also writes <name>_snap_val_scored.npy (same shape, finite, RH in
                [0, 100]) and snap_val_score / ema_extra_val_score in its json; the ref json has no T56 field.
  full:         ref and snap write byte-identical <name>_test_scored.npy and equal .pt state dicts; snap also writes
                <name>_snap_test_scored.npy (same shape, finite) and <name>_ema0.998.pt, <name>_ema0.9995.pt.
  python train/exp/t56/check56.py --work <empty dir> --json <out json>
"""
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
REF = os.path.join(ROOT, "train", "exp", "t46", "dualnet.py")
NEW = os.path.join(HERE, "dualnet56.py")
TINY = ["--single-head", "--seed", "0", "--max-train", "64", "--epochs", "1"]
XTRA = ["--ema-extra", "0.998,0.9995"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(script, out, split, extra):
    name = f"C56_{split.lower()}"
    cmd = [sys.executable, script, "--name", name, "--split", split, "--out", out] + TINY + extra
    cmd += ["--light"] if split != "full" else []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    t = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    print("###", os.path.basename(script), split, extra, "exit", p.returncode, f"{time.time() - t:.0f}s", flush=True)
    print(p.stdout[-1500:], p.stderr[-3000:], flush=True)
    assert p.returncode == 0, cmd
    return f"{out}/{name}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    os.makedirs(a.work)
    res, ok = {"dualnet_sha256": sha(REF), "dualnet56_sha256": sha(NEW)}, []

    def check(name, cond):
        res[name] = bool(cond)
        ok.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name, flush=True)

    R = {k: run(s, f"{a.work}/{k}", "V1", x) for k, s, x in (("ref", REF, []), ("new", NEW, []), ("snap", NEW, XTRA))}
    J = {k: json.load(open(p + ".json")) for k, p in R.items()}
    for k in ("new", "snap"):
        for suf in ("_val_scored.npy", "_val_base00.npy"):
            check(f"V1 {k}{suf} == ref", sha(R[k] + suf) == sha(R["ref"] + suf))
        for f in ("val_score", "val_rmse", "hist", "loss_rows", "params"):
            check(f"V1 {k} json {f} == ref", J[k][f] == J["ref"][f])
    check("V1 ref/new json without T56 fields", not any(f in J[x] for x in ("ref", "new")
                                                         for f in ("snap_val_score", "snap_decays", "ema_extra_val_score")))
    check("V1 new args == ref args", J["new"]["args"] | {"name": 0, "out": 0} == J["ref"]["args"] | {"name": 0, "out": 0})
    S = np.load(R["snap"] + "_snap_val_scored.npy").astype(np.float32)
    D = np.load(R["snap"] + "_val_scored.npy").astype(np.float32)
    check("V1 snap file shape/dtype", S.shape == D.shape and np.load(R["snap"] + "_snap_val_scored.npy").dtype == np.float16)
    check("V1 snap finite, RH in [0,100]", np.isfinite(S).all() and S[..., 0].min() >= 0 and S[..., 0].max() <= 100)
    check("V1 snap json fields", J["snap"]["snap_decays"] == [0.999, 0.998, 0.9995]
          and set(J["snap"]["ema_extra_val_score"]) == {"0.998", "0.9995"} and np.isfinite(J["snap"]["snap_val_score"]))
    res["V1_snap_minus_da_mean_abs"] = float(np.abs(S - D).mean())
    res["V1_scores"] = {"da": J["snap"]["val_score"], "snap": J["snap"]["snap_val_score"],
                        "extra": J["snap"]["ema_extra_val_score"]}

    F = {k: run(s, f"{a.work}/{k}_full", "full", x) for k, s, x in (("ref", REF, []), ("snap", NEW, XTRA))}
    check("full test_scored == ref", sha(F["snap"] + "_test_scored.npy") == sha(F["ref"] + "_test_scored.npy"))
    import torch
    s1, s2 = torch.load(F["ref"] + ".pt"), torch.load(F["snap"] + ".pt")
    check("full .pt state dict == ref", s1.keys() == s2.keys() and all(torch.equal(s1[k], s2[k]) for k in s1))
    T = np.load(F["snap"] + "_snap_test_scored.npy").astype(np.float32)
    check("full snap test shape, finite", T.shape == np.load(F["snap"] + "_test_scored.npy").shape and np.isfinite(T).all())
    check("full extra EMA weights saved", all(os.path.exists(F["snap"] + f"_ema{x}.pt") for x in ("0.998", "0.9995")))
    res["all_pass"] = all(ok)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("CHECK56", "PASS" if all(ok) else "FAIL", f"{sum(ok)}/{len(ok)}", flush=True)
    sys.exit(0 if all(ok) else 1)
