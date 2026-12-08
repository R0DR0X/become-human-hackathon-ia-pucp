"""C29u and C29um2 for TARGET C29u / C29um2 of train/submission_notebook.ipynb (T93): C28l / C28lm2 with the ens20 half
of the U-Net slot = 0.5 ens20 + 0.5 UL6, as train/exp/t92/t92_build.py built them (step 4, `--uv item`).

  C29u   = C28l (train/nb/c28l_repro.py) with SLOT = 0.5 ENSu + 0.5 DAL, ENSu = 0.5 ens20 + 0.5 UL6 for all variables,
           UL6 = float32 mean of the 6 full-data L1 -> MSE W64 U-Nets' float16 test predictions on the scored hours;
           everything else as C28l / C26 (00 UTC RH rebuild, alpha_RH 0.7049, rollout, coefficients; the U/V gate acts
           on the new slot)
  C29um2 = C29u + the C26m2 shift (RH -0.2534 D_RH at 03-21 UTC only, V +0.1102 D_V), rounded to 3 decimals, RH
           clipped; D is the C26m2 D, i.e. computed from the C19 members (ZOOA1 - (0.5 ens20 + 0.5 Da)), not from the
           new slot (t92_build.py `shifted_m2` uses the stored C19 SLOT)

The UL nets are the plain F64 member of ens20 (unet.py --lags=-2,-1,0,1,2 --target bias --width 64 --epochs 35, lr 2e-3)
trained by train/exp/t92/unet92.py --split full --l1-epochs 26 (seeds 0-5; L1 for epochs 1-26, then MSE for 27-35) on a
private Colab T4 and relayed as the private Kaggle dataset rodrigopiantoanton/bh-t92-cfull.  --l1-epochs only changes
the training loss: unet92.py is unet.py plus exactly the T92 hunks listed in T92_HUNKS (same_inference_code checks it on
the source text), and none of them touches the setup part of unet.py that bh_repro.predict_member executes (inputs,
normalisation, network, predict), so each UL net is predicted with the ens20 inference path (bh_repro.predict_member on
train/exp/unet.py).  train/nb/c29u/unet92.py is a byte copy of train/exp/t92/unet92.py (sha256 checked against the
"c29u" entry of models/manifest.json); it is the train-mode script and the source of the check.

Weights: T92UL_full_s{0..5}.pt (fp32 EMA state dicts, 32,910,726 bytes each) in the private dataset
rodrigopiantoanton/bh-t92-cfull (attached as a dataset source), each checked against its sha256 in the "c29u" entry.
The same dataset holds each seed's GPU test prediction (<name>_test.npy, float16, all test hours), which the notebook
uses only as a check of the CPU inference.
"""
import glob, os

UNET92 = os.path.join("train", "nb", "c29u", "unet92.py")          # byte copy of train/exp/t92/unet92.py
UNET = os.path.join("train", "exp", "unet.py")
DOC92 = '"""T92 copy of train/exp/unet.py'
DOC = '"""Residual U-Net downscaling experiment'
# (unet92.py text, unet.py text, where): every difference between the two files besides the docstring prefix
T92_HUNKS = (
    ('sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # T92: train/ (common.py)\n',
     'sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))\n',
     "setup: the same train/ directory on sys.path from the copy's location"),
    ('p.add_argument("--l1-epochs", type=int, default=0, help="T92: L1 loss for the first N epochs, then the default MSE "\n'
     '               "(0 = off: unet.py behaviour)")\n',
     '',
     "setup: the option (default 0)"),
    ('assert 0 <= a.l1_epochs <= a.epochs, "--l1-epochs must be in [0, --epochs]"\n'
     'assert not (a.l1_epochs and (a.metricloss or a.swa)), "T92: --l1-epochs runs without --metricloss and --swa"\n',
     '',
     "setup: validation of the option only"),
    ('        if a.l1_epochs and ep < a.l1_epochs:      # T92 (opt-in): L1 stage, same weights and averaging as the MSE\n'
     '            se = (to_uv(model(fine, coarse, hr=h_t[b]), b) - target).abs().mean((2, 3))\n'
     '        else:\n'
     '            se = ((to_uv(model(fine, coarse, hr=h_t[b]), b) - target) ** 2).mean((2, 3))   # (B,4), already divided by C\n',
     '        se = ((to_uv(model(fine, coarse, hr=h_t[b]), b) - target) ** 2).mean((2, 3))   # (B,4), already divided by C\n',
     "training loop: the loss"),
    ('    if a.l1_epochs:                                # T92 (opt-in)\n'
     '        row["loss_kind"] = "l1" if ep < a.l1_epochs else "mse"\n',
     '',
     "training loop: the history row"),
    ('_args = vars(a).copy()\n'
     'if not a.l1_epochs:                                # T92: the option enters the json only when used\n'
     '    _args.pop("l1_epochs")\n'
     'res = {"name": a.name, "args": _args, ',
     'res = {"name": a.name, "args": vars(a), ',
     "after training: the json args"),
)
TRAIN_LOOP = "\nfor ep in range(a.epochs):"                   # the first line after the setup that predict_member runs


def ul_name(seed):
    return f"T92UL_full_s{seed}"


def same_inference_code(root):
    """unet92.py = unet.py + exactly the T92 hunks: undoing the docstring prefix and each hunk (each must occur once)
    gives unet.py byte for byte.  The hunks in the setup part (before the training loop, the part of unet.py that
    bh_repro.predict_member executes) only add the --l1-epochs option and its validation and set the same sys.path
    entry; the loss and history hunks lie inside the training loop and the json hunk after it.  Returns the hunk
    descriptions."""
    src = open(os.path.join(root, UNET)).read()
    s92 = open(os.path.join(root, UNET92)).read()
    assert s92.startswith(DOC92) and src.startswith(DOC), "docstrings changed"
    i = s92.index(DOC[3:])
    assert s92[:i].count('"""') == 1 and s92[:i].endswith("\n\n"), "the T92 docstring prefix holds code"
    rev = '"""' + s92[i:]
    loop = rev.index(TRAIN_LOOP)
    for new, old, where in T92_HUNKS:
        assert rev.count(new) == 1, f"T92 hunk not found exactly once: {where}"
        assert (rev.index(new) < loop) == where.startswith("setup"), f"T92 hunk on the wrong side of the loop: {where}"
        rev = rev.replace(new, old)
        loop = rev.index(TRAIN_LOOP)
    assert rev == src, "unet92.py differs from unet.py beyond the T92 hunks"
    return [w for _, _, w in T92_HUNKS]


def find_ul(root, models_dir, files):
    """Paths {file name: path} of the UL weights, each checked against its sha256 in `files`: first models_dir, then
    the repository's models/, then $BH_UL, then any Kaggle input (the private dataset rodrigopiantoanton/bh-t92-cfull
    attached as a dataset source)."""
    from bh_repro import sha256
    cands = [models_dir, os.path.join(root, "models")] + ([os.environ["BH_UL"]] if os.environ.get("BH_UL") else [])
    first = next(iter(files))
    cands += sorted(os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{first}", recursive=True))
    for c in cands:
        if all(os.path.isfile(os.path.join(c, f)) for f in files):
            for f, sha in files.items():
                assert sha256(os.path.join(c, f)) == sha, f"{c}/{f}: sha256 mismatch"
            return {f: os.path.join(c, f) for f in files}
    raise FileNotFoundError("UL weights " + ", ".join(files) + " not found (on Kaggle attach the private dataset "
                            "rodrigopiantoanton/bh-t92-cfull as an input)")


def train_ul(root, args, seeds, out_dir, smoke=False, log=print):
    """Train mode: train/nb/c29u/unet92.py --split full --l1-epochs 26 with the stored args (the F64 member of ens20)
    and fixed seeds 0-5 (one process per seed, one queue per GPU, as the ens20 members; ~14 min per seed on a T4,
    T92).  smoke: 1 epoch (and --l1-epochs 1).  Returns {<name>.pt: path} in seed order; each run also writes
    <name>_test.npy (float16, all test hours), which the notebook uses as the member's test prediction."""
    import bh_repro as R
    members = []
    for s in seeds:
        a = dict(args, name=ul_name(s), seed=s)
        if smoke:
            a.update(epochs=1, l1_epochs=1)
        members.append({"name": ul_name(s), "args": a, "minutes_t4": 14})
    codes = R.train_members(root, members, out_dir, script=UNET92, log=log)
    assert all(c == 0 for c in codes.values()), codes
    return {f"{ul_name(s)}.pt": os.path.join(out_dir, f"{ul_name(s)}.pt") for s in seeds}
