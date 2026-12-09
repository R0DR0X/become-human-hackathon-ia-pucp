"""T80 runs (odd/tasks/model-iteration.md T80, S38; PREREG.md): one source of truth for the GPU runner, check80.py,
t80_eval.py and t80_build.py.  Every run = train/exp/t80/daynet.py defaults (PREREG sizes) with a fold and a seed."""
FOLD_SEEDS = (0, 1)
FULL_SEEDS = (0, 1, 2)
FOLDS = ("V1", "VM")
EXPECT = {"model": "T80 DayNet", "epochs": 40, "bs": 2, "width": 48, "dmodel": 96, "wc": 48, "cc": 48, "heads": 4,
          "nblocks": 3, "lr": 1e-3, "wd": 1e-2, "drop": 0.1, "noise": 0.05, "ema": 0.999, "scoredw": 2.0, "max_days": 0}
# sha256 of the committed default paths that T80 must leave untouched (git HEAD at T80 start)
UNTOUCHED = {"train/exp/unet.py": "adf0ee7d7e2fc666a79ac8002954cca6bfec76db2d615ae3b603e045c67bf5e1",
             "train/exp/t46/dualnet.py": "21fbdd4acbaa6000a5e77e7af933417446508c2e4d54de2c6f7da13b99fbf72b"}


# Versions (PREREG.md and its amendment): N = the pre-registered batch of 2 days; N1 = batch of 1 day (amendment A1:
# with 2-day batches the EMA 0.999 readout keeps 0.999^steps of the zero-initialised weights, 15 % on V1, 28 % on VM).
VERSIONS = {"N": {"bs": 2}, "N1": {"bs": 1}}


def run_name(split, seed, ver="N"):
    return f"T80{ver}_{split.lower()}_s{seed}"


def jobs():
    """Fold twins first (they decide), then the full-data seeds (used only if the PREREG rule passes)."""
    return [(f, s) for f in FOLDS for s in FOLD_SEEDS] + [("full", s) for s in FULL_SEEDS]


def args_ok(j, split, seed, ver="N"):
    """The run json must be the pre-registered configuration of the version."""
    g = j["args"]
    exp = dict(EXPECT, **VERSIONS[ver])
    ok = j.get("model") == exp["model"] and g["split"] == split and g["seed"] == seed
    return bool(ok and all(g.get(k) == v for k, v in exp.items() if k != "model"))
