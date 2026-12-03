"""T90 runs (odd/tasks/model-iteration.md T90, S41/S42; PREREG.md): one source of truth for the GPU runner, check90.py,
t90_eval.py and t90_build.py.

Every run = the Da settings of T47/T52 (train/exp/t90/dualnet90.py --single-head, W64, lags -2..+2, 40 epochs, lr 1e-3,
wd 1e-2, dropout 0.1, noise 0.05, batch 32, EMA 0.999 readout) plus the item's flags:
  DA  plain Da (the paired reference, retrained in the same kernel under the same seeds)
  CM  item (a) C-Mixup: --cmix 0.5 --cmix-bw 0.5 --cmix-alpha 0.2
  L1  item (b) two-stage loss: --l1-epochs 30 (L1 for epochs 1-30, MSE for 31-40)
"""
DA_FLAGS = ["--single-head"]
CONFIGS = {"DA": [], "CM": ["--cmix", "0.5", "--cmix-bw", "0.5", "--cmix-alpha", "0.2"], "L1": ["--l1-epochs", "30"]}
ITEMS = {"CM": "a", "L1": "b"}                  # the two pre-registered items; DA is the reference
CAND = {"CM": ("C28m", "C28mm2"), "L1": ("C28l", "C28lm2")}   # (on C26, on C26m2)
SEEDS = (0, 1, 2)
FOLDS = ("V1", "VM")


def run_name(cfg, split, seed):
    return f"T90{cfg}_{split.lower()}_s{seed}"


def args_ok(j, cfg, split, seed):
    """The run json must be the pre-registered configuration."""
    g = j["args"]
    ok = (g["split"] == split and g.get("single_head") and g["seed"] == seed and g["epochs"] == 40 and g["lr"] == 1e-3
          and g["width"] == 64 and g["ema"] == 0.999 and g["lags"] == "-2,-1,0,1,2" and g["bs"] == 32
          and g["wd"] == 1e-2 and g["drop"] == 0.1 and g["noise"] == 0.05 and not g.get("max_train")
          and not g.get("dry_weight") and not g.get("ft") and not g.get("init"))
    if cfg == "CM":
        ok = ok and g.get("cmix") == 0.5 and g.get("cmix_bw") == 0.5 and g.get("cmix_alpha") == 0.2 \
            and "l1_epochs" not in g and j.get("cmix", {}).get("hour_mismatch") == 0
    elif cfg == "L1":
        ok = ok and g.get("l1_epochs") == 30 and "cmix" not in g \
            and [h.get("loss_kind") for h in j["hist"]] == ["l1"] * 30 + ["mse"] * 10
    else:
        ok = ok and "cmix" not in g and "l1_epochs" not in g
    ok = ok and (bool(g.get("light")) if split != "full" else not g.get("light"))
    return bool(ok)
