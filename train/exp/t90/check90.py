"""T90 check (CPU, private Kaggle smoke kernel bh-t90-smoke, S25): dualnet90.py preserves dualnet.py, and the T90
options act as pre-registered (train/exp/t90/PREREG.md).

Tiny CPU runs (--single-head, seed 0, V1 --light), deterministic on CPU at a fixed thread count (4):
  ref = train/exp/t46/dualnet.py       new = train/exp/t90/dualnet90.py
Pass conditions:
  identity  --max-train 64 --epochs 1: ref and new (no T90 option), and new with --cmix 0 --l1-epochs 0, write
            byte-identical _val_scored.npy and _val_base00.npy and the same val_score / val_rmse / hist / loss_rows /
            params / model / args; no T90 key in the new json.
  l1        --max-train 64 --epochs 2 --l1-epochs 1 vs ref --epochs 2: hist loss_kind == [l1, mse], outputs differ,
            json args l1_epochs 1; --l1-epochs 2 (L1 only): loss_kind [l1, l1].
  cmix      --max-train 512 --epochs 1 --cmix 0.5: json cmix record with hour_mismatch 0, self_partner 0, mixed share
            in [0.35, 0.65], lam mean in [0.35, 0.65], lam_abs_dev_mean > 0.3 (Beta(0.2, 0.2) is U-shaped), every loss
            row of an hour with >= 2 rows mixable; outputs differ from ref --max-train 512 --epochs 1.
  tables    unit test of cmix_tables on the V1 loss rows: rows of the cumulative tables are non-decreasing and end at 1,
            candidates are only same-hour rows, self has zero probability (< 1e-12: the cumulative row ends at a forced
            1.0, so the last row of an hour keeps a float-rounding residue; v1 of this check demanded exactly 0), the nearest key gets the largest
            probability, and 2e5 searchsorted draws reproduce the probabilities of one row (max |diff| < 0.01);
            >= 80 rows per hour and a mean effective partner count >= 5 at bw 0.5 (the minimum is reported).
  python train/exp/t90/check90.py --work <empty dir> --json <out json>
"""
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "train")]
from t90_runs import DA_FLAGS

REF = os.path.join(ROOT, "train", "exp", "t46", "dualnet.py")
NEW = os.path.join(HERE, "dualnet90.py")
T90KEYS = ("cmix", "cmix_bw", "cmix_alpha", "l1_epochs")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(script, out, extra, tag, size):
    name = f"C90_{tag}"
    cmd = [sys.executable, script, "--name", name, "--split", "V1", "--out", out, "--seed", "0", "--light"] \
        + DA_FLAGS + size + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    t = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    print("###", os.path.basename(script), tag, extra, size, "exit", p.returncode, f"{time.time() - t:.0f}s", flush=True)
    print(p.stdout[-1500:], p.stderr[-3000:], flush=True)
    return f"{out}/{name}", p.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    os.makedirs(a.work)
    res, ok = {"dualnet_sha256": sha(REF), "dualnet90_sha256": sha(NEW)}, []

    def check(name, cond):
        res[name] = bool(cond)
        ok.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name, flush=True)

    T64, T64e2, T512 = ["--max-train", "64", "--epochs", "1"], ["--max-train", "64", "--epochs", "2"], \
        ["--max-train", "512", "--epochs", "1"]
    plan = (("ref", REF, [], T64), ("new", NEW, [], T64), ("zero", NEW, ["--cmix", "0", "--l1-epochs", "0"], T64),
            ("ref2", REF, [], T64e2), ("l1", NEW, ["--l1-epochs", "1"], T64e2), ("l1all", NEW, ["--l1-epochs", "2"], T64e2),
            ("ref512", REF, [], T512), ("cmix", NEW, ["--cmix", "0.5", "--cmix-bw", "0.5", "--cmix-alpha", "0.2"], T512))
    R = {}
    for k, s, extra, size in plan:
        R[k], rc = run(s, f"{a.work}/{k}", extra, k, size)
        check(f"{k} exit 0", rc == 0)
    J = {k: json.load(open(p + ".json")) for k, p in R.items() if os.path.exists(p + ".json")}

    # ---- identity
    for k in ("new", "zero"):
        for suf in ("_val_scored.npy", "_val_base00.npy"):
            check(f"{k} {suf} == ref", sha(R[k] + suf) == sha(R["ref"] + suf))
        for f in ("val_score", "val_rmse", "hist", "loss_rows", "params", "model"):
            check(f"{k} json {f} == ref", J[k][f] == J["ref"][f])
        check(f"{k} args == ref args", J[k]["args"] | {"name": 0, "out": 0} == J["ref"]["args"] | {"name": 0, "out": 0})
        check(f"{k} json without T90 keys", not any(x in J[k]["args"] for x in T90KEYS) and "cmix" not in J[k])

    # ---- l1
    check("l1 loss_kind [l1, mse]", [h.get("loss_kind") for h in J["l1"]["hist"]] == ["l1", "mse"])
    check("l1all loss_kind [l1, l1]", [h.get("loss_kind") for h in J["l1all"]["hist"]] == ["l1", "l1"])
    check("l1 args", J["l1"]["args"].get("l1_epochs") == 1 and "cmix" not in J["l1"]["args"])
    check("l1 outputs differ from ref2", sha(R["l1"] + "_val_scored.npy") != sha(R["ref2"] + "_val_scored.npy"))
    check("l1 epoch-1 loss differs from ref2 (L1 vs MSE)", J["l1"]["hist"][0]["loss"] != J["ref2"]["hist"][0]["loss"])
    check("ref2 hist has no loss_kind", all("loss_kind" not in h for h in J["ref2"]["hist"]))

    # ---- cmix
    cm = J["cmix"].get("cmix", {})
    res["cmix_record"] = cm
    check("cmix hour_mismatch 0 and self_partner 0", cm.get("hour_mismatch") == 0 and cm.get("self_partner") == 0)
    check("cmix mixed share in [0.35, 0.65]", 0.35 <= cm.get("mixed_share", -1) <= 0.65)
    check("cmix lam mean in [0.35, 0.65]", 0.35 <= cm.get("lam_mean", -1) <= 0.65)
    check("cmix lam U-shaped (mean |lam - 0.5| > 0.3)", cm.get("lam_abs_dev_mean", 0) > 0.3)
    check("cmix all loss rows mixable", cm.get("mixable_rows") == cm.get("rows") == J["cmix"]["loss_rows"])
    check("cmix args", J["cmix"]["args"].get("cmix") == 0.5 and J["cmix"]["args"].get("cmix_bw") == 0.5
          and J["cmix"]["args"].get("cmix_alpha") == 0.2 and "l1_epochs" not in J["cmix"]["args"])
    check("cmix outputs differ from ref512", sha(R["cmix"] + "_val_scored.npy") != sha(R["ref512"] + "_val_scored.npy"))
    check("cmix loss_rows == ref512", J["cmix"]["loss_rows"] == J["ref512"]["loss_rows"])

    # ---- tables (unit test on the real V1 loss rows)
    sys.path.insert(0, HERE)
    import dualnet90 as N
    from common import load, splits, hours
    d = load()
    tr, _ = splits(d["ttr"])["V1"]
    hall = hours(d["ttr"])
    tr_i = N.train_rows(tr, hall, ())
    key = np.stack([d["Ytr"][tr_i][..., 0].mean((1, 2)), d["Ytr"][tr_i][..., 1].mean((1, 2))], 1)
    tab, info = N.cmix_tables(tr_i, hall[tr_i], key, 0.5)
    res["tables_info"] = info
    mono = all(np.all(np.diff(c) >= -1e-15) and c[-1] == 1.0 for _, c in tab.values())
    same = all(np.all(hall[r] == hall[row]) for row, (r, _) in tab.items())
    selfp, nearest = [], []
    for row, (r, c) in tab.items():
        p = np.diff(np.concatenate([[0.0], c]))
        i = int(np.flatnonzero(r == row)[0])
        selfp.append(p[i])
        m = hall[r] == hall[row]
        k = key[np.searchsorted(tr_i, r)]
        st = (k - k.mean(0)) / k.std(0)
        dist = ((st - st[i]) ** 2).sum(1)
        dist[i] = np.inf
        nearest.append(int(np.argmax(p)) == int(np.argmin(dist)))
    check("tables cumulative rows monotone, end at 1", mono)
    check("tables candidates same hour", same)
    res["tables_self_prob_max"] = float(max(selfp))     # the last row of an hour: 1.0 - c[-2] (float rounding only)
    check("tables self probability 0 (< 1e-12: the forced c[-1] = 1)", max(selfp) < 1e-12)
    check("tables nearest key has the largest probability (>= 99 % of rows)", np.mean(nearest) >= 0.99)
    res["tables_nearest_share"] = float(np.mean(nearest))
    row0 = int(tr_i[len(tr_i) // 2])
    r, c = tab[row0]
    p = np.diff(np.concatenate([[0.0], c]))
    rs = np.random.RandomState(0)
    draws = np.minimum(np.searchsorted(c, rs.rand(200000), side="right"), len(r) - 1)
    emp = np.bincount(draws, minlength=len(r)) / 200000
    res["tables_draw_max_abs"] = float(np.abs(emp - p).max())
    check("tables draws reproduce the probabilities", res["tables_draw_max_abs"] < 0.01)
    check("tables V1 rows per hour >= 80 and mean eff partners >= 5",
          min(info["rows_per_hour"].values()) >= 80 and info["eff_partners_mean"] >= 5)

    res["all_pass"] = all(ok)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("CHECK90", "PASS" if all(ok) else "FAIL", f"{sum(ok)}/{len(ok)}", flush=True)
    sys.exit(0 if all(ok) else 1)
