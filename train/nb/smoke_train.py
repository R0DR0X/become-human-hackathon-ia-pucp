"""Smoke test of the notebook's train mode (1 member, 1 epoch) in a self-cleaning temporary directory.

  .venv/bin/python train/nb/smoke_train.py          # run from the repository root
Prints the executed notebook's outputs; exits non-zero if the notebook or the submission checks fail.
"""
import json, os, subprocess, sys, tempfile
import nbformat

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
jupyter = os.path.join(os.path.dirname(sys.executable), "jupyter")
with tempfile.TemporaryDirectory(prefix="bh_smoke_") as tmp:
    env = dict(os.environ, BH_MODE="train", BH_SMOKE="1", BH_OUT=tmp)
    rc = subprocess.run([jupyter, "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=-1",
                         os.path.join(ROOT, "train", "submission_notebook.ipynb"), "--output-dir", tmp,
                         "--output", "executed"], cwd=ROOT, env=env).returncode
    path = os.path.join(tmp, "executed.ipynb")
    if os.path.exists(path):
        for c in nbformat.read(path, 4).cells:
            for o in c.get("outputs", []) if c.cell_type == "code" else []:
                print(str(o.get("text") or o.get("data", {}).get("text/plain", "") or o.get("evalue", ""))[:1500])
    files = sorted(os.path.relpath(os.path.join(dp, f), tmp) for dp, _, fs in os.walk(tmp) for f in fs)
    print("FILES", json.dumps(files))
    log = os.path.join(tmp, "train_out", "B_lag5_bias_full.log")
    if os.path.exists(log):
        print("UNET LOG TAIL", open(log).read()[-600:])
print("NBCONVERT EXIT", rc)
sys.exit(rc)
