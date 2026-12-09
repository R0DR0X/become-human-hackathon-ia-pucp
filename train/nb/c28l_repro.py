"""C28l and C28lm2 for TARGET C28l / C28lm2 of train/submission_notebook.ipynb (T91): C26 / C26m2 with the Da half of
the U-Net slot from the two-stage-loss Da (L1 for epochs 1-30, then MSE for 31-40), as train/exp/t90/t90_build.py
built them (amendment A1 of train/exp/t90/PREREG.md, `--items L1:item`).

  C28l   = C26 (train/nb/c26_repro.py) with SLOT = 0.5 ens20 + 0.5 DAL for all variables, DAL = float32 mean of the
           3 full-data L1 -> MSE Da seeds' float16 test predictions (RH clipped per seed); everything else as C26 (00 UTC
           RH rebuild, alpha_RH 0.7049, rollout, coefficients; the U/V gate acts on the new slot)
  C28lm2 = C28l + the C26m2 shift (RH -0.2534 D_RH at 03-21 UTC only, V +0.1102 D_V), rounded to 3 decimals, RH
           clipped; D is the C26m2 D, i.e. computed from the C19 members (ZOOA1 - (0.5 ens20 + 0.5 Da)), not from
           the new slot (t90_build.py `shifted_m2` uses the stored C19 SLOT)

The L1 -> MSE Da nets were trained by train/exp/t90/dualnet90.py --single-head --split full --l1-epochs 30 (seeds 0,
1, 2) on the private Kaggle GPU kernel rodrigopiantoanton/bh-t90-full.  --l1-epochs only changes the training loss:
the data preparation, make_batch, predict() and the network classes of dualnet90.py are those of
train/exp/t46/dualnet.py (same_inference_code checks it on the source text), so the test prediction is the Da
inference path of train/nb/da_repro.py (prepare / predict_da) with the L1 weights; the notebook reuses the prepared
Da inputs.  train/nb/c28l/dualnet90.py is a byte copy of train/exp/t90/dualnet90.py (sha256 checked against the
"c28l" entry of models/manifest.json); it is the train-mode script and the source of the check.

Weights: T90L1_full_s{0,1,2}.pt (fp32 EMA state dicts, 35,122,887 bytes each) in the private kernel output
rodrigopiantoanton/bh-t90-full (attached as a kernel source), each checked against its sha256 in the "c28l" entry.
The same output holds each seed's GPU test prediction (<name>_test_scored.npy, float16), which the notebook uses only
as a check of the CPU inference.
"""
import ast, glob, os

DUALNET90 = os.path.join("train", "nb", "c28l", "dualnet90.py")      # byte copy of train/exp/t90/dualnet90.py
DUALNET = os.path.join("train", "exp", "t46", "dualnet.py")
SHARED = ("head_index", "loss_skip_hours", "head_of_hour", "train_rows", "derived_fields", "make_grid", "Block",
          "CoarseEncoder", "DualNet", "dig")


def l1_name(seed):
    return f"T90L1_full_s{seed}"


def _top_level(path):
    src = open(path).read()
    tree = ast.parse(src)
    defs = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    consts = {ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.Assign)}
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    inner = {n.name: ast.get_source_segment(src, n) for n in ast.walk(main) if isinstance(n, ast.FunctionDef)}
    return defs, consts, inner


def same_inference_code(root):
    """The inference code of dualnet90.py equals dualnet.py's: every top-level function and class of dualnet.py (the
    network DualNet, CoarseEncoder, Block, derived_fields, make_grid, head_of_hour, ...) and its module constants
    appear verbatim in dualnet90.py, and so do main()'s make_batch and predict.  Returns the checked names."""
    a, ca, ia = _top_level(os.path.join(root, DUALNET))
    b, cb, ib = _top_level(os.path.join(root, DUALNET90))
    assert set(a) - {"main"} == set(SHARED), sorted(a)
    for k in SHARED:
        assert a[k] == b.get(k), f"{k} differs between dualnet.py and dualnet90.py"
    assert ca <= cb, ca - cb
    for k in ("make_batch", "predict"):
        assert ia[k] == ib.get(k), f"main().{k} differs between dualnet.py and dualnet90.py"
    return list(SHARED) + ["main().make_batch", "main().predict"]


def find_l1(root, models_dir, files):
    """Paths {file name: path} of the L1 -> MSE Da weights, each checked against its sha256 in `files`: first
    models_dir, then the repository's models/, then $BH_DA_L1, then any Kaggle input (the private kernel output
    rodrigopiantoanton/bh-t90-full attached as a kernel source)."""
    from bh_repro import sha256
    cands = [models_dir, os.path.join(root, "models")] + ([os.environ["BH_DA_L1"]] if os.environ.get("BH_DA_L1") else [])
    first = next(iter(files))
    cands += sorted(os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{first}", recursive=True))
    for c in cands:
        if all(os.path.isfile(os.path.join(c, f)) for f in files):
            for f, sha in files.items():
                assert sha256(os.path.join(c, f)) == sha, f"{c}/{f}: sha256 mismatch"
            return {f: os.path.join(c, f) for f in files}
    raise FileNotFoundError("L1 -> MSE Da weights " + ", ".join(files) + " not found (on Kaggle attach the private "
                            "kernel output rodrigopiantoanton/bh-t90-full as an input)")


def train_l1(root, args, seeds, out_dir, smoke=False, log=print):
    """Train mode: train/nb/c28l/dualnet90.py --split full --single-head --l1-epochs 30 with the stored args and fixed
    seeds (one process per seed, one queue per GPU, as da_repro.train_da; ~16 min per seed on a T4, T90).  smoke: 1
    epoch on 64 loss rows (and --l1-epochs 1).  Returns {<name>.pt: path} in seed order."""
    import bh_repro as R
    members = []
    for s in seeds:
        a = dict(args, name=l1_name(s), seed=s)
        if smoke:
            a.update(epochs=1, max_train=64, l1_epochs=1)
        members.append({"name": l1_name(s), "args": a, "minutes_t4": 16})
    codes = R.train_members(root, members, out_dir, script=DUALNET90, log=log)
    assert all(c == 0 for c in codes.values()), codes
    return {f"{l1_name(s)}.pt": os.path.join(out_dir, f"{l1_name(s)}.pt") for s in seeds}
