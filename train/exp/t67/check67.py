"""T67 check (CPU, private Kaggle smoke kernel bh-t67-smoke, S25): dualnet67.py preserves dualnet.py and every variant
of t67_variants.py runs and writes well-formed files.

Tiny CPU runs (seed 0, --single-head, --max-train 64, --epochs 1), deterministic on CPU at a fixed thread count (4):
  ref = train/exp/t46/dualnet.py       new = train/exp/t67/dualnet67.py without the T67 flags
Pass conditions:
  identity  V1 (--light): ref and new write byte-identical <name>_val_scored.npy and <name>_val_base00.npy and the same
            val_score / val_rmse / hist / loss_rows / params; the same json args; no T67 arg in the new json.
  variants  V1 (--light), each variant: exit 0, val_scored has the Da shape, finite, RH in [0, 100], differs from the
            default file (the flag acts), its own args in the json (and --thermo prints "thermo base applied").
  full      L4 and DO with --split full: test_scored with the Da test shape, finite; the .pt saved.
  python train/exp/t67/check67.py --work <empty dir> --json <out json>
"""
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from t67_variants import VARIANTS, DA_FLAGS

ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
REF = os.path.join(ROOT, "train", "exp", "t46", "dualnet.py")
NEW = os.path.join(HERE, "dualnet67.py")
TINY = DA_FLAGS + ["--seed", "0", "--max-train", "64", "--epochs", "1"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(script, out, split, extra, tag):
    name = f"C67_{tag}_{split.lower()}"
    cmd = [sys.executable, script, "--name", name, "--split", split, "--out", out] + TINY + extra
    cmd += ["--light"] if split != "full" else []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    t = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    print("###", os.path.basename(script), tag, split, extra, "exit", p.returncode, f"{time.time() - t:.0f}s", flush=True)
    print(p.stdout[-1200:], p.stderr[-3000:], flush=True)
    return f"{out}/{name}", p.returncode, p.stdout


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    os.makedirs(a.work)
    res, ok = {"dualnet_sha256": sha(REF), "dualnet67_sha256": sha(NEW)}, []

    def check(name, cond):
        res[name] = bool(cond)
        ok.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name, flush=True)

    R = {}
    for k, s in (("ref", REF), ("new", NEW)):
        R[k], rc, _ = run(s, f"{a.work}/{k}", "V1", [], k)
        check(f"V1 {k} exit 0", rc == 0)
    J = {k: json.load(open(p + ".json")) for k, p in R.items()}
    for suf in ("_val_scored.npy", "_val_base00.npy"):
        check(f"V1 new{suf} == ref", sha(R["new"] + suf) == sha(R["ref"] + suf))
    for f in ("val_score", "val_rmse", "hist", "loss_rows", "params"):
        check(f"V1 new json {f} == ref", J["new"][f] == J["ref"][f])
    check("V1 new args == ref args", J["new"]["args"] | {"name": 0, "out": 0} == J["ref"]["args"] | {"name": 0, "out": 0})
    check("V1 new json without T67 args", not any(f in J["new"]["args"] for f in ("thermo", "hdiff", "doury")))
    D = np.load(R["ref"] + "_val_scored.npy")
    res["variants"] = {}
    for v, flags in VARIANTS.items():
        p, rc, out = run(NEW, f"{a.work}/{v}", "V1", flags, v)
        check(f"V1 {v} exit 0", rc == 0)
        if rc != 0:
            continue
        P = np.load(p + "_val_scored.npy")
        jv = json.load(open(p + ".json"))
        Pf = P.astype(np.float32)
        check(f"V1 {v} shape/dtype", P.shape == D.shape and P.dtype == np.float16)
        check(f"V1 {v} finite, RH in [0,100]", np.isfinite(Pf).all() and Pf[..., 0].min() >= 0 and Pf[..., 0].max() <= 100)
        check(f"V1 {v} differs from the default", sha(p + "_val_scored.npy") != sha(R["ref"] + "_val_scored.npy"))
        if v in ("TH", "HD", "DO"):
            key = {"TH": "thermo", "HD": "hdiff", "DO": "doury"}[v]
            check(f"V1 {v} json arg {key}", jv["args"].get(key) is True)
        else:
            key = {"L1": "lags", "L4": "lags", "W96": "width"}[v]
            want = flags[0].split("=", 1)[1] if "=" in flags[0] else flags[1]
            check(f"V1 {v} json arg {key}", str(jv["args"][key]) == want)
        if v == "TH":
            check("V1 TH prints thermo base applied", "thermo base applied" in out)
        res["variants"][v] = {"params": jv["params"], "val_score": jv["val_score"],
                              "mean_abs_vs_default": float(np.abs(Pf - D.astype(np.float32)).mean())}
    for v in ("L4", "DO"):
        p, rc, _ = run(NEW, f"{a.work}/{v}_full", "full", VARIANTS[v], v)
        check(f"full {v} exit 0", rc == 0)
        if rc != 0:
            continue
        T = np.load(p + "_test_scored.npy")
        check(f"full {v} test shape, finite", T.ndim == 4 and T.shape[1:] == (70, 35, 4) and np.isfinite(T.astype(np.float32)).all())
        check(f"full {v} .pt saved", os.path.exists(p + ".pt"))
        res[f"full_{v}_test_shape"] = list(T.shape)
    res["all_pass"] = all(ok)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("CHECK67", "PASS" if all(ok) else "FAIL", f"{sum(ok)}/{len(ok)}", flush=True)
    sys.exit(0 if all(ok) else 1)
