"""T87 runs (odd/tasks/model-iteration.md T87, S41/S42; PREREG.md): one source of truth for the GPU runner, check87.py,
t87_eval.py and t87_build.py.

Every run = the Da settings of T47/T52 (train/exp/t87/dualnet87.py --single-head, W64, lags -2..+2, 40 epochs, lr 1e-3,
EMA 0.999 readout) plus the T87 fine-tune (Da-FT: 4 epochs, lr 0.15 x 1e-3 cosine to 0, from the EMA readout, readout =
final weights) on the windows below.  Fold runs train plain Da and then fine-tune (paired by seed); full-data runs load
the bh-t52-da weights (--init) and fine-tune on Jun 1-30.
"""
DA_FLAGS = ["--single-head"]
FT_FLAGS = ["--ft-epochs", "4", "--ft-lr-frac", "0.15"]
SEEDS = (0, 1, 2)
FOLDS = ("V2", "V1", "VM")
PRIMARY = "ft"                                  # the window that decides (PREREG)
WINDOWS = {                                     # fold -> {tag: (start, end)} inclusive YYYYMMDDHH
    "V2": {"ft": ("2024060100", "2024061523"), "ft30": ("2024051700", "2024061523")},
    "V1": {"ft": ("2024050100", "2024053123"), "fth": ("2024051500", "2024053123")},
    "VM": {"ft": ("2024040100", "2024043023")},
    "full": {"ft": ("2024060100", "2024063023")},
}
# T52 full-data Da EMA state dicts (models/manifest.json "c18a" files)
T52_PT_SHA = {0: "ed594e73a16539883c4f4fab0471036b680f74fc58affa83f8fd211e46ead7be",
              1: "bf5f29922b5e18516ea641bdd27468e62fea703b1a34cb773bc8ed7fe830dd56",
              2: "d0a3764ac36e6d58c40800f41c03f70e760a5308831b80cad236cab20035d0a1"}


def run_name(split, seed):
    return f"T87Da_{split.lower()}_s{seed}"


def ft_arg(split):
    return ",".join(f"{t}:{w0}:{w1}" for t, (w0, w1) in WINDOWS[split].items())


def args_ok(j, split, seed):
    """The run json must be the pre-registered configuration."""
    g = j["args"]
    ok = (g["split"] == split and g.get("single_head") and g["seed"] == seed and g["epochs"] == 40 and g["lr"] == 1e-3
          and g["width"] == 64 and g["ema"] == 0.999 and g["lags"] == "-2,-1,0,1,2" and g.get("ft") == ft_arg(split)
          and g.get("ft_epochs") == 4 and g.get("ft_lr_frac") == 0.15 and not g.get("ft_max_rows")
          and not g.get("dry_weight"))
    ok = ok and set(j.get("ft", {})) == set(WINDOWS[split])
    if split == "full":
        ok = ok and j.get("init", {}).get("sha256") == T52_PT_SHA[seed]
    else:
        ok = ok and not g.get("init") and g.get("light")
    return bool(ok)
