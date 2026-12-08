"""Fetch the small outputs (json, log, txt) of a private T93 Kaggle kernel into train/exp/t93/out/<slug>/.

  .venv/bin/python train/exp/t93/fetch.py bh-t93-c29um2-cpu ['.*(\\.json|\\.log|\\.txt)$']

Same as train/exp/t64/fetch.py with the T93 destination.  The download goes to a Python temporary directory (removed
on exit; /tmp is RAM-backed); the shipped code copy (bh/), csv and npy files are not kept.
"""
import os, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
slug = sys.argv[1]
pat = sys.argv[2] if len(sys.argv) > 2 else r".*(\.json|\.log|\.txt)$"
kaggle = os.path.join(os.path.dirname(sys.executable), "kaggle")
user = next(l.split()[-1] for l in subprocess.run([kaggle, "config", "view"], capture_output=True, text=True).stdout.splitlines()
            if "username" in l)
dest = os.path.join(ROOT, "train", "exp", "t93", "out", slug)
with tempfile.TemporaryDirectory(prefix="bh_t93_") as tmp:
    for i in range(3):
        r = subprocess.run([kaggle, "kernels", "output", f"{user}/{slug}", "-p", tmp, "--file-pattern", pat],
                           capture_output=True, text=True, timeout=500)
        if r.returncode == 0:
            break
        time.sleep(20)
    print("kaggle exit", r.returncode, r.stderr[-500:])
    for dp, _, fs in os.walk(tmp):
        rel = os.path.relpath(dp, tmp)
        if rel.split(os.sep)[0] == "bh":
            continue
        for f in fs:
            if f.endswith(".csv") or f.endswith(".npy"):
                continue
            os.makedirs(os.path.join(dest, rel), exist_ok=True)
            shutil.copy2(os.path.join(dp, f), os.path.join(dest, rel, f))
            print("saved", os.path.join(dest, rel, f), os.path.getsize(os.path.join(dp, f)))
