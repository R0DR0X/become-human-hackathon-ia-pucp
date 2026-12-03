"""T92 check (CPU, private Kaggle smoke kernel bh-t92-smoke, S25): unet92.py preserves unet.py, and --l1-epochs acts
as pre-registered (train/exp/t92/PREREG.md).

Tiny CPU runs (the T92 flags with --width 16, seed 0), deterministic on CPU at a fixed thread count (4):
  ref = train/exp/unet.py       new = train/exp/t92/unet92.py
Pass conditions:
  identity  V1 --light --epochs 1: ref, new (no option) and new --l1-epochs 0 write byte-identical _val.npy and the
            same val_score / val_rmse / hist / params / args (name, out aside); no l1_epochs key and no loss_kind.
            full --epochs 1 (test path): ref and new write byte-identical _test.npy and equal state_dict tensors.
  l1        V1 --light --epochs 2 --l1-epochs 1 vs ref --epochs 2: hist loss_kind == [l1, mse], json args l1_epochs 1,
            outputs differ, epoch-1 loss differs; --l1-epochs 2 (L1 only): loss_kind [l1, l1].
  guard     --l1-epochs 3 --epochs 2 exits non-zero (assert).
  python train/exp/t92/check92.py --work <empty dir> --json <out json>
"""
import argparse, hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE]
from t92_runs import UNET_FLAGS

REF = os.path.join(ROOT, "train", "exp", "unet.py")
NEW = os.path.join(HERE, "unet92.py")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def flags(size):
    f = list(UNET_FLAGS)
    i = f.index("--width")
    f[i + 1] = "16"                                   # tiny net: the check is about the code path
    i = f.index("--epochs")
    del f[i:i + 2]
    return f + size


def run(script, out, extra, tag, size, split="V1"):
    name = f"C92_{tag}"
    cmd = [sys.executable, script, "--name", name, "--split", split, "--out", out, "--seed", "0"] \
        + (["--light"] if split != "full" else []) + flags(size) + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    t = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    print("###", os.path.basename(script), tag, extra, size, split, "exit", p.returncode, f"{time.time() - t:.0f}s",
          flush=True)
    print(p.stdout[-1500:], p.stderr[-3000:], flush=True)
    return f"{out}/{name}", p.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    os.makedirs(a.work)
    res, ok = {"unet_sha256": sha(REF), "unet92_sha256": sha(NEW)}, []

    def check(name, cond):
        res[name] = bool(cond)
        ok.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name, flush=True)

    E1, E2 = ["--epochs", "1"], ["--epochs", "2"]
    plan = (("ref", REF, [], E1, "V1"), ("new", NEW, [], E1, "V1"), ("zero", NEW, ["--l1-epochs", "0"], E1, "V1"),
            ("reff", REF, [], E1, "full"), ("newf", NEW, [], E1, "full"),
            ("ref2", REF, [], E2, "V1"), ("l1", NEW, ["--l1-epochs", "1"], E2, "V1"),
            ("l1all", NEW, ["--l1-epochs", "2"], E2, "V1"))
    R = {}
    for k, s, extra, size, split in plan:
        R[k], rc = run(s, f"{a.work}/{k}", extra, k, size, split)
        check(f"{k} exit 0", rc == 0)
    _, rc = run(NEW, f"{a.work}/guard", ["--l1-epochs", "3"], "guard", E2)
    check("guard --l1-epochs > --epochs exits non-zero", rc != 0)
    J = {k: json.load(open(p + ".json")) for k, p in R.items() if os.path.exists(p + ".json")}
    strip = lambda g: g | {"name": 0, "out": 0}

    # ---- identity (validation path)
    for k in ("new", "zero"):
        check(f"{k} _val.npy == ref", sha(R[k] + "_val.npy") == sha(R["ref"] + "_val.npy"))
        for f in ("val_score", "val_rmse", "hist", "params"):
            check(f"{k} json {f} == ref", J[k][f] == J["ref"][f])
        check(f"{k} args == ref args", strip(J[k]["args"]) == strip(J["ref"]["args"]))
        check(f"{k} json without l1_epochs / loss_kind", "l1_epochs" not in J[k]["args"]
              and all("loss_kind" not in h for h in J[k]["hist"]))
        check(f"{k} json keys == ref", list(J[k]) == list(J["ref"]))
    # ---- identity (test path, full split)
    check("newf _test.npy == reff", sha(R["newf"] + "_test.npy") == sha(R["reff"] + "_test.npy"))
    import torch
    sa, sb = torch.load(R["reff"] + ".pt", map_location="cpu"), torch.load(R["newf"] + ".pt", map_location="cpu")
    check("newf state_dict == reff", list(sa) == list(sb) and all(torch.equal(sa[x], sb[x]) for x in sa))
    check("newf json hist / params / args == reff", J["newf"]["hist"] == J["reff"]["hist"]
          and J["newf"]["params"] == J["reff"]["params"] and strip(J["newf"]["args"]) == strip(J["reff"]["args"]))

    # ---- l1
    check("l1 loss_kind [l1, mse]", [h.get("loss_kind") for h in J["l1"]["hist"]] == ["l1", "mse"])
    check("l1all loss_kind [l1, l1]", [h.get("loss_kind") for h in J["l1all"]["hist"]] == ["l1", "l1"])
    check("l1 args", J["l1"]["args"].get("l1_epochs") == 1 and strip(J["l1"]["args"]) | {"l1_epochs": 0}
          == strip(J["ref2"]["args"]) | {"l1_epochs": 0})
    check("l1 outputs differ from ref2", sha(R["l1"] + "_val.npy") != sha(R["ref2"] + "_val.npy"))
    check("l1 epoch-1 loss differs from ref2 (L1 vs MSE)", J["l1"]["hist"][0]["loss"] != J["ref2"]["hist"][0]["loss"])
    check("l1all differs from l1 (epoch 2 MSE vs L1)", sha(R["l1all"] + "_val.npy") != sha(R["l1"] + "_val.npy"))
    check("l1 epoch-1 loss == l1all epoch-1 loss (same L1 stage)",
          J["l1"]["hist"][0]["loss"] == J["l1all"]["hist"][0]["loss"])
    check("ref2 hist has no loss_kind", all("loss_kind" not in h for h in J["ref2"]["hist"]))

    res["all_pass"] = all(ok)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("CHECK92", "PASS" if all(ok) else "FAIL", f"{sum(ok)}/{len(ok)}", flush=True)
    sys.exit(0 if all(ok) else 1)
