"""Push train/submission_notebook.ipynb as a PRIVATE Kaggle notebook (GPU T4 x2) in train or predict mode.

The pushed copy gets one extra first code cell that writes the repository code it needs (train/common.py,
train/exp/unet.py, train/exp/t8_eval.py, train/exp/t12_pca.py, train/exp/fam2/fam_b.py, train/exp/t29/zoo.py,
train/exp/t25/h00.py, train/exp/t41/zoo5_full.py, train/exp/t22b/t22b_lgb.py, train/exp/t23/ridge_oof.py,
train/nb/bh_repro.py, train/exp/t46/dualnet.py, train/nb/da_repro.py, train/nb/c19_repro.py, train/nb/c19/*.py,
train/nb/c20d_repro.py, train/nb/c20d/*.py, train/nb/c20dm_repro.py, train/nb/c26_repro.py, train/nb/c26/*.py,
train/nb/c28l_repro.py, train/nb/c28l/*.py, train/nb/c29u_repro.py, train/nb/c29u/*.py, models/manifest.json) into
/kaggle/working/bh,
so the notebook's own root detection finds it; the data comes from the competition input. In predict mode the
private weights dataset is attached as an input and the notebook finds it under /kaggle/input; for C17b and C18a the
private kernel output with the LGBr boosters (rodrigopiantoanton/bh-t22b-full) is attached too, as a kernel source,
and for C18a, C19, C20d, C20dm, C26, C26m2, C28l, C28lm2, C29u and C29um2 also the private kernel output with the 3
Da nets (rodrigopiantoanton/bh-t52-da), and for C28l, C28lm2, C29u and C29um2 the private kernel output with the 3
L1 -> MSE Da nets (rodrigopiantoanton/bh-t90-full); for C29u and C29um2 the private dataset with the 6 L1 -> MSE U-Nets
(rodrigopiantoanton/bh-t92-cfull) is attached as a dataset source too.  It never submits.

  .venv/bin/python train/nb/kaggle_push.py [--slug bh-t6-notebook] [--smoke]                       # train mode
  .venv/bin/python train/nb/kaggle_push.py --mode predict --slug bh-t59-c18a-cpu --cpu \
      [--target C29u|C29um2|C28l|C28lm2|C26|C26m2|C20d|C20dm|C19|C18a|C17b|C15a|C10|C1] [--kernel-source rodrigopiantoanton/bh-t22b-full] \
      [--extra-dataset rodrigopiantoanton/bh-t59-ref]

--cpu pushes without a GPU (predict mode runs fine on CPU and does not wait in the T4 queue).
--kernel-source attaches a kernel output as an input (repeatable); in predict mode it defaults to
rodrigopiantoanton/bh-t22b-full (the LGBr boosters) for C17b, to it plus rodrigopiantoanton/bh-t52-da (the Da
nets) for C18a, C19, C20d, C20dm, C26 and C26m2, and to those plus rodrigopiantoanton/bh-t90-full (the L1 -> MSE Da
nets) for C28l, C28lm2, C29u and C29um2 (for the C19 comparison also attach rodrigopiantoanton/bh-t62-build,
whose output holds C19.zip, for C20d and C20dm rodrigopiantoanton/bh-t66-build, whose output holds C20d.zip and
C20dm.zip, for C26 and C26m2 rodrigopiantoanton/bh-t83-build, whose output holds C26.zip and C26m2.zip, for C28l and
C28lm2 rodrigopiantoanton/bh-t90-build, whose output holds C28l.zip and C28lm2.zip, and for C29u and C29um2
rodrigopiantoanton/bh-t92-build, whose output holds C29u.zip and C29um2.zip;
passing --kernel-source replaces the defaults, so list all of them).
--extra-dataset attaches another private dataset (repeatable), e.g. the reference submissions for section 11; in
predict mode rodrigopiantoanton/bh-t92-cfull (the UL nets) is added for C29u and C29um2.
"""
import argparse, base64, json, os, subprocess, sys, tempfile
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILES = ["train/common.py", "train/exp/unet.py", "train/exp/t8_eval.py", "train/exp/t12_pca.py",
         "train/exp/fam2/fam_b.py", "train/exp/t29/zoo.py", "train/exp/t25/h00.py", "train/exp/t41/zoo5_full.py",
         "train/exp/t22b/t22b_lgb.py", "train/exp/t23/ridge_oof.py", "train/nb/bh_repro.py", "train/exp/t46/dualnet.py",
         "train/nb/da_repro.py", "train/nb/c19_repro.py", "train/nb/c19/t54_lib.py", "train/nb/c19/t58_lib.py",
         "train/nb/c19/zoo43.py", "train/nb/c20d_repro.py", "train/nb/c20d/t66_lib.py", "train/nb/c20dm_repro.py",
         "train/nb/c26_repro.py", "train/nb/c26/t83_lib.py", "train/nb/c28l_repro.py", "train/nb/c28l/dualnet90.py",
         "train/nb/c29u_repro.py", "train/nb/c29u/unet92.py", "models/manifest.json"]
LGBR_KERNEL = "rodrigopiantoanton/bh-t22b-full"
DA_KERNEL = "rodrigopiantoanton/bh-t52-da"
L1_KERNEL = "rodrigopiantoanton/bh-t90-full"
UL_DATASET = "rodrigopiantoanton/bh-t92-cfull"
p = argparse.ArgumentParser()
p.add_argument("--slug", default="bh-t6-notebook")
p.add_argument("--smoke", action="store_true")
p.add_argument("--mode", choices=["train", "predict"], default="train")
p.add_argument("--target", choices=["C29u", "C29um2", "C28l", "C28lm2", "C26", "C26m2", "C20d", "C20dm", "C19", "C18a",
                                    "C17b", "C15a", "C10", "C1"],
               default="C29u")
p.add_argument("--dataset", default="rodrigopiantoanton/bh-weights", help="weights dataset attached in predict mode")
p.add_argument("--cpu", action="store_true", help="no GPU: skip the T4 queue (predict mode)")
p.add_argument("--kernel-source", action="append", default=None,
               help=f"kernel output attached as an input (repeatable; predict defaults: C17b {LGBR_KERNEL}, "
                    f"C18a, C19, C20d, C20dm, C26 and C26m2 {LGBR_KERNEL} and {DA_KERNEL}; C28l, C28lm2, C29u and C29um2 "
                    f"also {L1_KERNEL})")
p.add_argument("--extra-dataset", action="append", default=[], help="another private dataset attached (repeatable)")
a = p.parse_args()
if a.kernel_source is None:
    a.kernel_source = ({"C17b": [LGBR_KERNEL], "C18a": [LGBR_KERNEL, DA_KERNEL], "C19": [LGBR_KERNEL, DA_KERNEL],
                        "C20d": [LGBR_KERNEL, DA_KERNEL], "C20dm": [LGBR_KERNEL, DA_KERNEL],
                        "C26": [LGBR_KERNEL, DA_KERNEL], "C26m2": [LGBR_KERNEL, DA_KERNEL],
                        "C28l": [LGBR_KERNEL, DA_KERNEL, L1_KERNEL], "C28lm2": [LGBR_KERNEL, DA_KERNEL, L1_KERNEL],
                        "C29u": [LGBR_KERNEL, DA_KERNEL, L1_KERNEL], "C29um2": [LGBR_KERNEL, DA_KERNEL, L1_KERNEL]}.get(a.target, [])
                       if a.mode == "predict" else [])
if a.mode == "predict" and a.target in ("C29u", "C29um2") and UL_DATASET not in a.extra_dataset:
    a.extra_dataset.append(UL_DATASET)                     # the 6 UL nets (private dataset)

kaggle = os.path.join(os.path.dirname(sys.executable), "kaggle")
user = next(l.split()[-1] for l in subprocess.run([kaggle, "config", "view"], capture_output=True, text=True).stdout.splitlines()
            if "username" in l)
blobs = {f: base64.b64encode(open(os.path.join(ROOT, f), "rb").read()).decode() for f in FILES}
boot = f"""# Kaggle bootstrap (added by train/nb/kaggle_push.py): repository code into /kaggle/working/bh
import base64, os
os.environ["BH_MODE"] = "{a.mode}"
os.environ["BH_TARGET"] = "{a.target}"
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
               "kernel_type": "notebook", "is_private": True, "enable_gpu": not a.cpu, "enable_internet": False,
               "competition_sources": ["hackathon-ia-pucp-2026"], "dataset_sources": ([a.dataset] if a.mode == "predict" else []) + a.extra_dataset, "kernel_sources": a.kernel_source},
              open(os.path.join(tmp, "kernel-metadata.json"), "w"))
    rc = subprocess.run([kaggle, "kernels", "push", "-p", tmp] + ([] if a.cpu else ["--accelerator", "NvidiaTeslaT4"])).returncode
print("pushed", f"{user}/{a.slug}", a.mode, a.target, "kernel sources", a.kernel_source, "exit", rc)
sys.exit(rc)
