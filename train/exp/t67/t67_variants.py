"""T67 Da config variants (odd/tasks/model-iteration.md T67, S32; T61 option 5): one source of truth for the GPU runner,
check67.py, t67_eval.py and t67_build.py.

Every variant = the Da settings (train/exp/t67/dualnet67.py --single-head, W64, lags -2..+2, 40 epochs, lr 1e-3,
EMA 0.999) plus ONE change.  "--lags=..." keeps argparse from reading "-1,0,1" as an option (bh-t67-smoke v1).  thermo / hdiff / doury follow unet.py's flags (L10, sweep 7 / L15).
"""
VARIANTS = {
    "TH": ["--thermo"],                                     # dew-point RH/T adjusted to the DEM height
    "HD": ["--hdiff"],                                      # DEM - GFS-box-mean DEM static channel
    "DO": ["--doury"],                                      # two-step fine input standardisation
    "L1": ["--lags=-1,0,1"],                                    # lag window +-1 h (Da: -2..+2)
    "L4": ["--lags=-4,-3,-2,-1,0,1,2,3,4"],              # lag window +-4 h
    "W96": ["--width", "96"],                               # width x1.5 (Da: 64)
}
DA_FLAGS = ["--single-head"]
SEEDS = (0, 1)
FOLDS = ("V1", "VM")


def run_name(v, split, seed):
    return f"T67{v}_{split.lower()}_s{seed}"
