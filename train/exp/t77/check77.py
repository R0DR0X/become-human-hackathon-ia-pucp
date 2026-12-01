"""T77 check (CPU, private Kaggle smoke kernel bh-t77-smoke, S25): dualnet77.py preserves dualnet.py, and the T77
options act as pre-registered (train/exp/t77/PREREG.md).

Tiny CPU runs (--single-head, seed 0), deterministic on CPU at a fixed thread count (4):
  ref = train/exp/t46/dualnet.py       new = train/exp/t77/dualnet77.py
Pass conditions:
  identity  V1 --light --max-train 64 --epochs 1: ref and new (no T77 option) write byte-identical _val_scored.npy and
            _val_base00.npy and the same val_score / val_rmse / hist / loss_rows / params / args; no dry_weight in the
            new json.
  neutral   new --dry-weight w3 on the same 64 rows (all before the onset, so every weight is 1): byte-identical to ref
            (the weighted loss reduces exactly to the default one).
  weights   dualnet77.dry_weights on fixed timestamps equals the PREREG formulas.
  V2        new --split V2 --epochs 1 (all loss rows) for Da, w3, tau10: exit 0; val_scored has the V2 scored rows of
            common.splits, finite, RH in [0, 100]; w3 and tau10 differ from Da; json dry_weight records the PREREG
            share (w3: 3 n_dry / (3 n_dry + n_other)); last training row 2024061523.
  full      new --split full --dry-weight tau10 --max-train 64 --epochs 1: test_scored with the test shape, .pt saved.
  python train/exp/t77/check77.py --work <empty dir> --json <out json>
"""
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "train")]
from t77_runs import CONFIGS, DA_FLAGS

REF = os.path.join(ROOT, "train", "exp", "t46", "dualnet.py")
NEW = os.path.join(HERE, "dualnet77.py")
TINY = ["--max-train", "64", "--epochs", "1"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(script, out, split, extra, tag, size):
    name = f"C77_{tag}_{split.lower()}"
    cmd = [sys.executable, script, "--name", name, "--split", split, "--out", out, "--seed", "0"] + DA_FLAGS + size + extra
    cmd += ["--light"] if split != "full" else []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    t = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    print("###", os.path.basename(script), tag, split, extra, size, "exit", p.returncode, f"{time.time() - t:.0f}s",
          flush=True)
    print(p.stdout[-1500:], p.stderr[-3000:], flush=True)
    return f"{out}/{name}", p.returncode, p.stdout


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    os.makedirs(a.work)
    res, ok = {"dualnet_sha256": sha(REF), "dualnet77_sha256": sha(NEW)}, []

    def check(name, cond):
        res[name] = bool(cond)
        ok.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name, flush=True)

    # ---- weights (pure function)
    import dualnet77 as N
    t = np.array(["2024052523", "2024052600", "2024051600", "2024060100", "2024021800"])
    w3, tau = N.dry_weights(t, "w3"), N.dry_weights(t, "tau10")
    check("weights w3", np.allclose(w3, [1, 3, 1, 3, 1]))
    check("weights tau10", np.allclose(tau, [np.exp(-1 / 240), 1, np.exp(-1.0), 1, np.exp(-98 / 10)]))

    # ---- identity and neutral weights
    R = {}
    for k, s, extra in (("ref", REF, []), ("new", NEW, []), ("neutral", NEW, CONFIGS["w3"])):
        R[k], rc, _ = run(s, f"{a.work}/{k}", "V1", extra, k, TINY)
        check(f"V1 {k} exit 0", rc == 0)
    J = {k: json.load(open(p + ".json")) for k, p in R.items()}
    for suf in ("_val_scored.npy", "_val_base00.npy"):
        check(f"V1 new{suf} == ref", sha(R["new"] + suf) == sha(R["ref"] + suf))
        check(f"V1 neutral w3{suf} == ref", sha(R["neutral"] + suf) == sha(R["ref"] + suf))
    for f in ("val_score", "val_rmse", "hist", "loss_rows", "params", "model"):
        check(f"V1 new json {f} == ref", J["new"][f] == J["ref"][f])
    check("V1 new args == ref args", J["new"]["args"] | {"name": 0, "out": 0} == J["ref"]["args"] | {"name": 0, "out": 0})
    check("V1 new json without dry_weight", "dry_weight" not in J["new"]["args"] and "dry_weight" not in J["new"])
    check("V1 neutral: all 64 rows before the onset", J["neutral"]["dry_weight"]["n_dry_rows"] == 0
          and J["neutral"]["dry_weight"]["w_min"] == J["neutral"]["dry_weight"]["w_max"] == 1.0)

    # ---- V2 fold, all loss rows, one epoch
    from common import load, splits, hours
    d = load()
    tr2, va2 = splits(d["ttr"])["V2"]
    n_sc = int((va2 & (hours(d["ttr"]) % 3 == 0)).sum())
    res["V2_scored_rows"] = n_sc
    res["V2_last_train"] = str(d["ttr"][np.flatnonzero(tr2)[-1]])
    check("V2 last training row 2024061523", res["V2_last_train"] == "2024061523")
    V = {}
    for cfg, extra in CONFIGS.items():
        p, rc, _ = run(NEW, f"{a.work}/v2_{cfg}", "V2", extra, cfg, ["--epochs", "1"])
        check(f"V2 {cfg} exit 0", rc == 0)
        if rc:
            continue
        P = np.load(p + "_val_scored.npy")
        Pf = P.astype(np.float32)
        j = json.load(open(p + ".json"))
        V[cfg] = (p, j)
        check(f"V2 {cfg} shape", P.shape == (n_sc, 70, 35, 4) and P.dtype == np.float16)
        check(f"V2 {cfg} finite, RH in [0,100]", np.isfinite(Pf).all() and Pf[..., 0].min() >= 0 and Pf[..., 0].max() <= 100)
        check(f"V2 {cfg} json split V2", j["args"]["split"] == "V2")
        if cfg != "Da":
            dw = j["dry_weight"]
            check(f"V2 {cfg} json args dry_weight", j["args"].get("dry_weight") == cfg)
            if cfg == "w3":
                nd, n = dw["n_dry_rows"], dw["n_rows"]
                check("V2 w3 dry share", abs(dw["weight_share_dry"] - 3 * nd / (3 * nd + n - nd)) < 1e-6)
            res[f"V2_{cfg}_dry_weight"] = dw
        res[f"V2_{cfg}_val_score"] = j["val_score"]
    for cfg in ("w3", "tau10"):
        if "Da" in V and cfg in V:
            check(f"V2 {cfg} differs from Da", sha(V[cfg][0] + "_val_scored.npy") != sha(V["Da"][0] + "_val_scored.npy"))
            check(f"V2 {cfg} same loss rows as Da", V[cfg][1]["loss_rows"] == V["Da"][1]["loss_rows"])

    # ---- full data
    p, rc, _ = run(NEW, f"{a.work}/full", "full", CONFIGS["tau10"], "tau10", TINY)
    check("full tau10 exit 0", rc == 0)
    if rc == 0:
        T = np.load(p + "_test_scored.npy")
        check("full tau10 test shape, finite", T.ndim == 4 and T.shape[1:] == (70, 35, 4)
              and np.isfinite(T.astype(np.float32)).all())
        check("full tau10 .pt saved", os.path.exists(p + ".pt"))
        res["full_test_shape"] = list(T.shape)
    res["all_pass"] = all(ok)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("CHECK77", "PASS" if all(ok) else "FAIL", f"{sum(ok)}/{len(ok)}", flush=True)
    sys.exit(0 if all(ok) else 1)
