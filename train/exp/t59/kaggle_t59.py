"""T59: verify train/submission_notebook.ipynb TARGET C18a (and C15a) on PRIVATE Kaggle CPU kernels (S25).  This PC only
pushes kernels, creates one small private dataset and fetches small files; nothing is ever submitted or made public.
Temporary directories are Python tempfile directories, removed on exit (/tmp is RAM-backed).

  .venv/bin/python train/exp/t59/kaggle_t59.py ref                    # private dataset bh-t59-ref: C18a.zip + C15a.zip
  .venv/bin/python train/exp/t59/kaggle_t59.py push c18a-smoke        # bh-t59-c18a-smoke-cpu (BH_SMOKE=1, code path)
  .venv/bin/python train/exp/t59/kaggle_t59.py push c18a              # bh-t59-c18a-cpu  (TARGET C18a, predict, CPU)
  .venv/bin/python train/exp/t59/kaggle_t59.py push c15a              # bh-t59-c15a-cpu  (TARGET C15a, predict, CPU)
  .venv/bin/python train/exp/t59/kaggle_t59.py status <slug>
  .venv/bin/python train/exp/t59/kaggle_t59.py fetch <slug> [regex]   # into train/exp/t59/out/<slug>/ (json/log/txt)

The kernels attach: the competition data, the private dataset bh-weights (20 U-Net members, h00), the private kernel
outputs bh-t22b-full (LGBr boosters, C18a only) and bh-t52-da (the 3 Da nets, C18a only), and bh-t59-ref (the
reference submissions; the notebook's section 11 checks their sha256 against models/manifest.json and writes
compare_<TARGET>.json).
"""
import json, os, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PY = os.path.join(ROOT, ".venv", "bin", "python")
KAGGLE = os.path.join(ROOT, ".venv", "bin", "kaggle")
OUTDIR = os.path.join(ROOT, "train", "exp", "t59", "out")
REF = "bh-t59-ref"
RUNS = {"c18a-smoke": ("bh-t59-c18a-smoke-cpu", "C18a", True, False),
        "c18a": ("bh-t59-c18a-cpu", "C18a", False, True),
        "c15a": ("bh-t59-c15a-cpu", "C15a", False, True)}


def user():
    for _ in range(3):                                   # `kaggle config view` occasionally prints nothing
        out = subprocess.run([KAGGLE, "config", "view"], capture_output=True, text=True).stdout
        hit = [l.split()[-1] for l in out.splitlines() if "username" in l]
        if hit:
            return hit[0]
    raise SystemExit("kaggle config view: no username")


def main():
    mode, *rest = sys.argv[1:]
    u = user()
    if mode == "ref":
        with tempfile.TemporaryDirectory(prefix="bh_t59_ref_") as w:
            for f in ("C18a.zip", "C15a.zip"):
                shutil.copy(os.path.join(ROOT, "train", "exp", "out", "cands", f), w)
            json.dump({"title": REF, "id": f"{u}/{REF}", "licenses": [{"name": "unknown"}], "isPrivate": True},
                      open(os.path.join(w, "dataset-metadata.json"), "w"))
            rc = subprocess.run([KAGGLE, "datasets", "create", "-p", w], timeout=1800).returncode
        print("created", f"{u}/{REF}", "exit", rc)
        sys.exit(rc)
    if mode == "push":
        slug, target, smoke, ref = RUNS[rest[0]]
        cmd = [PY, os.path.join(ROOT, "train", "nb", "kaggle_push.py"), "--mode", "predict", "--slug", slug, "--cpu",
               "--target", target] + (["--smoke"] if smoke else []) + (["--extra-dataset", f"{u}/{REF}"] if ref else [])
        sys.exit(subprocess.run(cmd, timeout=1800).returncode)
    if mode == "status":
        r = subprocess.run([KAGGLE, "kernels", "status", f"{u}/{rest[0]}"], capture_output=True, text=True, timeout=300)
        print((r.stdout + r.stderr).strip().splitlines()[-1])
        return
    if mode == "fetch":
        slug = rest[0]
        pat = rest[1] if len(rest) > 1 else r".*(\.json|\.log|\.txt)$"
        dest = os.path.join(OUTDIR, slug)
        with tempfile.TemporaryDirectory(prefix="bh_t59_fetch_") as w:
            r = subprocess.run([KAGGLE, "kernels", "output", f"{u}/{slug}", "-p", w, "--file-pattern", pat],
                               capture_output=True, text=True, timeout=600)
            print("exit", r.returncode, r.stderr[-300:])
            for dp, _, fs in os.walk(w):
                for f in fs:
                    src = os.path.join(dp, f)
                    if os.path.getsize(src) > 20_000_000:
                        print("skip (too large)", os.path.relpath(src, w))
                        continue
                    dst = os.path.join(dest, os.path.relpath(src, w))
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy(src, dst)
                    print(os.path.relpath(dst, ROOT), os.path.getsize(dst))
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
