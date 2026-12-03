"""T87 check (CPU, private Kaggle smoke kernel bh-t87-smoke, S25): dualnet87.py preserves dualnet.py, and the T87
options act as pre-registered (train/exp/t87/PREREG.md).

Tiny CPU runs (--single-head, seed 0), deterministic on CPU at a fixed thread count (4):
  ref = train/exp/t46/dualnet.py       new = train/exp/t87/dualnet87.py
Pass conditions:
  identity  V1 --light --max-train 64 --epochs 1: ref and new (no T87 option) write byte-identical _val_scored.npy and
            _val_base00.npy and the same val_score / val_rmse / hist / loss_rows / params / model / args; no T87 key in
            the new json.
  neutral   new + --ft z:<V1 window> --ft-lr-frac 0 --ft-epochs 1 --ft-max-rows 64: the base outputs are byte-identical
            to ref (the fine-tune runs after them), and z_val_scored equals the base val_scored byte for byte (lr 0
            leaves the weights unchanged).
  active    the same with --ft-lr-frac 0.15: base outputs still byte-identical to ref, z_val_scored differs, json ft
            record has 64 rows inside the window, 2 steps, lr 1.5e-4.
  windows   for every fold window of t87_runs.WINDOWS: rows inside the fold's training range, first/last rows and the
            day count recorded (V2 ft = Jun 1-15 15 days, V1 ft = May 1-31 31 days, VM ft = Apr 1-30, full = Jun 1-30).
  init      new --split full --max-train 64 --epochs 1 writes .pt + test_scored; new --split full --init <that .pt>
            --ft z:<full window> --ft-max-rows 32 --ft-epochs 1: base test_scored byte-identical to the first run's, no
            base .pt written, z_test_scored (test shape, finite) and z.pt written, json init sha256 = the .pt's.
  python train/exp/t87/check87.py --work <empty dir> --json <out json>
"""
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "train")]
from t87_runs import DA_FLAGS, WINDOWS, FOLDS

REF = os.path.join(ROOT, "train", "exp", "t46", "dualnet.py")
NEW = os.path.join(HERE, "dualnet87.py")
TINY = ["--max-train", "64", "--epochs", "1"]
T87KEYS = ("init", "ft", "ft_epochs", "ft_lr_frac", "ft_max_rows")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(script, out, split, extra, tag, size, light=True):
    name = f"C87_{tag}_{split.lower()}"
    cmd = [sys.executable, script, "--name", name, "--split", split, "--out", out, "--seed", "0"] + DA_FLAGS + size + extra
    cmd += ["--light"] if light and split != "full" else []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    t = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    print("###", os.path.basename(script), tag, split, extra, size, "exit", p.returncode, f"{time.time() - t:.0f}s",
          flush=True)
    print(p.stdout[-1500:], p.stderr[-3000:], flush=True)
    return f"{out}/{name}", p.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    os.makedirs(a.work)
    res, ok = {"dualnet_sha256": sha(REF), "dualnet87_sha256": sha(NEW)}, []

    def check(name, cond):
        res[name] = bool(cond)
        ok.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name, flush=True)

    # ---- windows (pure data check)
    from common import load, splits
    d = load()
    t = np.asarray(d["ttr"])
    sp = splits(d["ttr"])
    res["train_last"] = str(max(t))
    expect_days = {("V2", "ft"): 15, ("V2", "ft30"): 30, ("V1", "ft"): 31, ("V1", "fth"): 17, ("VM", "ft"): 30,
                   ("full", "ft"): 30}
    for f, wins in WINDOWS.items():
        tr = np.ones(len(t), bool) if f == "full" else sp[f][0]
        for tag, (w0, w1) in wins.items():
            m = (t >= w0) & (t <= w1)
            days = sorted({s[:8] for s in t[m]})
            res[f"window_{f}_{tag}"] = {"rows": int(m.sum()), "first": str(min(t[m])), "last": str(max(t[m])),
                                        "n_days": len(days)}
            check(f"window {f} {tag} inside the training range", m.any() and bool(tr[m].all()))
            res[f"window_{f}_{tag}"]["calendar_days"] = expect_days[(f, tag)]      # recorded (data gaps allowed)
            check(f"window {f} {tag} first/last day", days[0] == w0[:8] and days[-1] == w1[:8])
    check("full window ends at the last training row", res["window_full_ft"]["last"] == res["train_last"])
    del d

    # ---- identity, neutral fine-tune, active fine-tune (V1, tiny)
    wv1 = "z:" + ":".join(WINDOWS["V1"]["ft"])
    ftn = ["--ft", wv1, "--ft-epochs", "1", "--ft-max-rows", "64"]
    R = {}
    for k, s, extra in (("ref", REF, []), ("new", NEW, []), ("neutral", NEW, ftn + ["--ft-lr-frac", "0"]),
                        ("active", NEW, ftn + ["--ft-lr-frac", "0.15"])):
        R[k], rc = run(s, f"{a.work}/{k}", "V1", extra, k, TINY)
        check(f"V1 {k} exit 0", rc == 0)
    J = {k: json.load(open(p + ".json")) for k, p in R.items()}
    for k in ("new", "neutral", "active"):
        for suf in ("_val_scored.npy", "_val_base00.npy"):
            check(f"V1 {k} base{suf} == ref", sha(R[k] + suf) == sha(R["ref"] + suf))
    for f in ("val_score", "val_rmse", "hist", "loss_rows", "params", "model"):
        check(f"V1 new json {f} == ref", J["new"][f] == J["ref"][f])
    check("V1 new args == ref args", J["new"]["args"] | {"name": 0, "out": 0} == J["ref"]["args"] | {"name": 0, "out": 0})
    check("V1 new json without T87 keys", not any(k in J["new"]["args"] for k in T87KEYS)
          and "ft" not in J["new"] and "init" not in J["new"])
    check("V1 neutral z_val_scored == base", sha(R["neutral"] + "_z_val_scored.npy") == sha(R["ref"] + "_val_scored.npy"))
    check("V1 active z_val_scored differs from base",
          sha(R["active"] + "_z_val_scored.npy") != sha(R["ref"] + "_val_scored.npy"))
    fa = J["active"].get("ft", {}).get("z", {})
    res["V1_active_ft"] = fa
    w0, w1 = WINDOWS["V1"]["ft"]
    check("V1 active ft record", fa.get("rows") == 64 and fa.get("steps") == 2 and abs(fa.get("lr", 0) - 1.5e-4) < 1e-12
          and w0 <= fa.get("first_row", "") and fa.get("last_row", "") <= w1 and fa.get("val_score") is not None)
    check("V1 active json args", J["active"]["args"].get("ft") == wv1 and J["active"]["args"].get("ft_lr_frac") == 0.15)
    va = np.load(R["active"] + "_z_val_scored.npy").astype(np.float32)
    check("V1 active z_val finite, RH in [0,100]", np.isfinite(va).all() and va[..., 0].min() >= 0 and va[..., 0].max() <= 100)

    # ---- init (full data)
    p0, rc = run(NEW, f"{a.work}/full0", "full", [], "full0", TINY)
    check("full base exit 0", rc == 0)
    if rc == 0:
        wf = "z:" + ":".join(WINDOWS["full"]["ft"])
        p1, rc1 = run(NEW, f"{a.work}/full1", "full", ["--init", p0 + ".pt", "--ft", wf, "--ft-epochs", "1",
                                                       "--ft-max-rows", "32"], "full1", [])
        check("full init exit 0", rc1 == 0)
        if rc1 == 0:
            j1 = json.load(open(p1 + ".json"))
            check("full init: base test_scored == the saved run's",
                  sha(p1 + "_test_scored.npy") == sha(p0 + "_test_scored.npy"))
            check("full init: no base .pt", not os.path.exists(p1 + ".pt"))
            check("full init: json init sha256", j1.get("init", {}).get("sha256") == sha(p0 + ".pt"))
            check("full init: no training epochs", j1["hist"] == [])
            T0 = np.load(p0 + "_test_scored.npy")
            Tz = np.load(p1 + "_z_test_scored.npy")
            check("full init: z_test_scored shape, finite, differs",
                  Tz.shape == T0.shape and np.isfinite(Tz.astype(np.float32)).all() and not np.array_equal(Tz, T0))
            check("full init: z.pt written", os.path.exists(p1 + "_z.pt"))
            check("full init: ft rows inside Jun 1-30", j1["ft"]["z"]["rows"] == 32
                  and j1["ft"]["z"]["first_row"] >= WINDOWS["full"]["ft"][0])
            res["full_test_shape"] = list(T0.shape)
    res["all_pass"] = all(ok)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("CHECK87", "PASS" if all(ok) else "FAIL", f"{sum(ok)}/{len(ok)}", flush=True)
    sys.exit(0 if all(ok) else 1)
