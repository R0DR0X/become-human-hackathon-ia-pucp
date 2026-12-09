"""T77 runs (odd/tasks/model-iteration.md T77, S37; PREREG.md): one source of truth for the GPU runner, check77.py,
t77_eval.py and t77_build.py.

Every config = the Da settings of T47/T52 (train/exp/t77/dualnet77.py --single-head, W64, lags -2..+2, 40 epochs,
lr 1e-3, EMA 0.999 readout) plus the T77 loss weight.  Seeds are shared across configs, so the three configs of one
seed have the same initialisation and the same batch order (the weights consume no RNG): paired by seed.
"""
CONFIGS = {
    "Da": [],                                   # plain Da (the reference, trained in the same kernel)
    "w3": ["--dry-weight", "w3"],               # x3 on t >= 2024-05-26
    "tau10": ["--dry-weight", "tau10"],         # exp(-(onset - t) / 10 d) before the onset
}
DRY = ("w3", "tau10")
DA_FLAGS = ["--single-head"]
SEEDS = (0, 1, 2)
FOLDS = ("V2", "V1")


def run_name(cfg, split, seed):
    return f"T77{cfg}_{split.lower()}_s{seed}"
