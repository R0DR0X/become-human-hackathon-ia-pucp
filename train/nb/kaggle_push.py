"""Push train/submission_notebook.ipynb as a PRIVATE Kaggle notebook (GPU T4 x2) in train mode.

The pushed copy gets one extra first code cell that writes the repository code it needs (train/common.py,
train/exp/unet.py, train/exp/t8_eval.py, train/nb/bh_repro.py, models/manifest.json) into /kaggle/working/bh,
so the notebook's own root detection finds it; the data comes from the competition input. It never submits.

  .venv/bin/python train/nb/kaggle_push.py [--slug bh-t6-notebook] [--smoke]
"""
import argparse, base64, json, os, subprocess, sys, tempfile
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILES = ["train/common.py", "train/exp/unet.py", "train/exp/t8_eval.py", "train/nb/bh_repro.py", "models/manifest.json"]
p = argparse.ArgumentParser()
p.add_argument("--slug", default="bh-t6-notebook")
p.add_argument("--smoke", action="store_true")
a = p.parse_args()

kaggle = os.path.join(os.path.dirname(sys.executable), "kaggle")
user = next(l.split()[-1] for l in subprocess.run([kaggle, "config", "view"], capture_output=True, text=True).stdout.splitlines()
            if "username" in l)
blobs = {f: base64.b64encode(open(os.path.join(ROOT, f), "rb").read()).decode() for f in FILES}
boot = f"""# Kaggle bootstrap (added by train/nb/kaggle_push.py): repository code into /kaggle/working/bh
import base64, os
os.environ["BH_MODE"] = "train"
os.environ["BH_SMOKE"] = "{int(a.smoke)}"
for _f, _b in {blobs!r}.items():
    _p = os.path.join("/kaggle/working/bh", _f)
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    open(_p, "wb").write(base64.b64decode(_b))
os.chdir("/kaggle/working")
"""
nb = nbf.read(os.path.join(ROOT, "train", "submission_notebook.ipynb"), 4)
nb.cells.insert(1, nbf.v4.new_code_cell(boot))
with tempfile.TemporaryDirectory(prefix="bh_push_") as tmp:
    nbf.write(nb, os.path.join(tmp, "submission_notebook.ipynb"))
    json.dump({"id": f"{user}/{a.slug}", "title": a.slug, "code_file": "submission_notebook.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": False,
               "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": [], "kernel_sources": []},
              open(os.path.join(tmp, "kernel-metadata.json"), "w"))
    rc = subprocess.run([kaggle, "kernels", "push", "-p", tmp, "--accelerator", "NvidiaTeslaT4"]).returncode
print("pushed", f"{user}/{a.slug}", "exit", rc)
sys.exit(rc)
