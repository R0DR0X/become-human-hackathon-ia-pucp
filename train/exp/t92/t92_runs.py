"""T92 runs (odd/tasks/model-iteration.md T92, S41/S42; PREREG.md): one source of truth for the GPU runner, check92.py,
t92_eval.py and t92_build.py.

Every run = the plain F64 member of ens20 (models/manifest.json F64_s0..4: train/exp/t92/unet92.py --lags=-2,-1,0,1,2
--target bias --width 64 --epochs 35, lr 2e-3, wd 1e-2, dropout 0.1, noise 0.05, batch 32, EMA 0.999 readout) plus:
  P   plain W64 (the paired reference, retrained in the same kernel under the same seeds)
  UL  two-stage loss: --l1-epochs 26 (L1 for epochs 1-26, MSE for 27-35; 26 = round(3/4 x 35))
"""
UNET_FLAGS = ["--lags=-2,-1,0,1,2", "--target", "bias", "--width", "64", "--epochs", "35"]
EPOCHS, L1_EPOCHS = 35, 26
CONFIGS = {"P": [], "UL": ["--l1-epochs", str(L1_EPOCHS)]}
ITEM = "UL"                                     # the pre-registered item; P is the paired reference
CAND = ("C29u", "C29um2")                        # (on C28l, on C28lm2)
SEEDS = (0, 1, 2)                               # V1 / VM pairs
FULL_SEEDS = (0, 1, 2, 3, 4, 5)                 # full-data UL members (only if the item passes)
FOLDS = ("V1", "VM")

# every other unet.py option stays at its default (the plain F64 member)
DEFAULTS = {"target": "bias", "bs": 32, "lr": 2e-3, "wd": 1e-2, "drop": 0.1, "noise": 0.05, "ema": 0.999, "pseudo": "",
            "pseudo_weight": 1.0, "daily": False, "shiftw": 0, "shiftbias": False, "rotframe": False,
            "metricloss": False, "scoredw": 1.0, "mos_lam": 10.0, "thermo": False, "hdiff": False, "doury": False,
            "nolearned": False, "clstm": 0, "runctx": False, "wind": False, "swa": 0, "swa_lr": 0.25, "ema_extra": "",
            "hourembed": 0, "xbias": 0, "extra_input": "", "base_npz": "", "recency_tau": 0, "recency_floor": 0.15,
            "skip_hours": "", "var_weights": ""}


def run_name(cfg, split, seed):
    return f"T92{cfg}_{split.lower()}_s{seed}"


def args_ok(j, cfg, split, seed):
    """The run json must be the pre-registered configuration."""
    g = j["args"]
    ok = (g["split"] == split and g["seed"] == seed and g["epochs"] == EPOCHS and g["width"] == 64
          and g["lags"] == "-2,-1,0,1,2" and all(g.get(k) == v for k, v in DEFAULTS.items()))
    kinds = [h.get("loss_kind") for h in j["hist"]]
    if cfg == "UL":
        ok = ok and g.get("l1_epochs") == L1_EPOCHS and kinds == ["l1"] * L1_EPOCHS + ["mse"] * (EPOCHS - L1_EPOCHS)
    else:
        ok = ok and "l1_epochs" not in g and kinds == [None] * EPOCHS
    ok = ok and (bool(g.get("light")) if split != "full" else not g.get("light"))
    return bool(ok)
