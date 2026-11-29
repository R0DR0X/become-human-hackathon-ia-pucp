# T38: stacking on out-of-fold U-Nets + zoo8 (Fable lever 4)

Result: **no pass, so no C18.** The stacker wins +0.006 in the inner block CV on the out-of-fold training rows. On the
held-out months it loses on V1 (June) and gains less than the bar on VM (May). The C18 recipe analog (stacker on
ens20 + zoo8, then 0.90 stack + 0.10 LGBr + 00 UTC model) scores **−0.0037 on V1** (p5 −0.0049, all six 5-day blocks
negative) and **+0.0020 on VM** (p5 +0.0011) against the C15c analog. The bar was ≥ +0.003 on both folds with p5 > 0.

## Pipeline

```
python train/exp/t38/zoo_extract.py                         # OOF zoo8 at scored hours from T31's Kaggle outputs
bash train/exp/t38/colab_t38.sh train/exp/t38/t38.txt       # 15 OOF U-Nets on a Colab T4 (STREAMS=3 used)
python train/exp/t38/t38_eval.py --json train/exp/out/t38/t38_eval.json
python train/exp/t38/t38_build.py --eval-json ...           # C18 only if the eval passes (it refuses otherwise; not run)
python -m pytest -q train/exp/t38/test_stack.py             # synthetic checks of stack.py (5 tests)
```

- **Out-of-fold U-Nets** (`unet_oof.py`): this uses the default `unet.py`, unchanged: `--lags=-2..2 --target bias
  --width 64 --lr 1e-3`, 40 epochs, with seed = block.
  - It runs in-process through `runpy`, with `common.splits` wrapped so that `--split V1` returns
    (context training rows minus block b, block b + the held-out month).
  - The 5 contiguous date blocks are built exactly as in T23/T31. The tables are equal to the `zoo8oof_*.json`
    tables, asserted.
  - Output: `D = P − GFS` as float16 at the scored hours only.
  - The held-out month gets the mean of the 5 block models (U5).
- **Out-of-fold zoo8** (`zoo_extract.py`): T31's private kernel outputs `bh-t31-zoo-{v1,vm,full}`, scored training
  rows only. They are downloaded into a temporary dir that is removed afterwards.
  - The held-out rows reproduce T29's `zoo8_*` files within the float16 step (max 0.03 RH, 0.005 T, 0.008 wind).
  - The held-out rows themselves use T29's files.
- **Stacker** (`stack.py`):
  - Prediction: anchor B = 0.60 U + 0.40 Z, plus a ridge on the features [U − G, Z − G, G] with target Y − B. The
    penalty pulls toward the fixed blend.
  - Fit: separate per scored hour, with Gaussian hour weights.
  - Grid: groups {cell, pool} × features {all, own} × sig {0, 1.5} × lam {0.001…10} × intercept {free, none}.
  - Choice: the inner 5-block CV on the OOF rows picks one config. No held-out month is used.
  - The pool/own variants and the wider lam range were added after a 3-block look at V1's OOF rows only.

## Scores

### Out of fold (training rows, scored hours)

| | U-Net OOF | zoo8 OOF | anchor 0.6 / 0.4 | best stacker (inner CV) |
|---|---|---|---|---|
| V1 context | 0.4935 | 0.4676 | 0.5079 | **0.5142** (pool, own, sig 0, lam 0.003, no intercept) |
| VM context | 0.4932 | 0.4568 | 0.5042 | **0.5104** (pool, own, sig 0, lam 0.01, no intercept) |

- **Every per-GFS-cell ("cell") stacker lost to the anchor** in the inner CV.
- **Learning a group-hour intercept lost too** (cell 0.5026 / 0.4978, pool 0.5068 / 0.5022, both below the anchor).

### Held out

Fixed weights, then the 00 UTC model with the C13h alphas. Each cell gives the gain, with the paired 10-day
bootstrap p5 in brackets.

| Row (V1 / VM score) | vs (b) C15c analog, V1 | vs (b), VM | vs matched fixed blend, V1 | vs matched, VM |
|---|---|---|---|---|
| (b) refB_C15c: 0.55 ens + 0.35 zoo8 + 0.10 LGBr (0.49301 / 0.44332) | | | | |
| (a) refA_U5: 0.60 U5 + 0.40 zoo8 (0.49096 / 0.43642) | −0.0021 | −0.0069 | | |
| ST_U5: stacker(U5) (0.49024 / 0.43971) | −0.0028 (−0.0055) | −0.0036 (−0.0051) | −0.0007 (−0.0028) vs (a) | **+0.0033** (+0.0022) vs (a) |
| ST_U5_L: 0.9 stack + 0.1 LGBr | −0.0028 | −0.0018 | −0.0012 | +0.0033 |
| ST_ens: stacker(ens20 analog) | −0.0037 (−0.0052) | +0.0005 (−0.0003) | −0.0037 vs C15a analog | +0.0019 |
| **ST_ens_L (C18 recipe)** (0.48936 / 0.44532) | **−0.0037 (−0.0049)** | **+0.0020 (+0.0011)** | | |
| ST_UB_L (stacker on T31's full-fold 2-seed U-Net) | −0.0054 | +0.0027 (+0.0014) | −0.0028 vs refA_UB_L | +0.0018 |

- **5-day blocks of ST_ens_L vs (b):** V1 −0.0044 −0.0031 −0.0033 −0.0045 −0.0022 −0.0043; VM +0.0008 +0.0006 +0.0008
  +0.0010 +0.0029 +0.0046.
- **Gram check:** the materialized ST_ens_L equals the Gram score within 2e-6 on both folds.
- **Full table:** `out/t38/t38_eval.json`, including RMSE / C per variable, every bootstrap and every block.

## Why it fails

- **What the chosen stacker learned:**
  - At 00 UTC it drops zoo8 for RH and T and moves U/V weight to GFS. The 00 UTC model then overrides most of this
    (alpha 0.97 for T/U/V, 0.56 for RH).
  - At the other hours it moves RH and T weight from the U-Net to zoo8 (V1: wU 0.34–0.49 instead of 0.60). Wind
    weights stay near 0.6 / 0.4.
  - This is a per-hour × variable reweighting, the same scheme whose cross-fitted weights already failed to transfer
    (L57).
- **The single out-of-fold U-Net is weaker relative to zoo8 than ens20 is**, so the learned weights under-weight
  ens20. ST_ens loses −0.0037 against the C15a analog on V1.
- **The out-of-fold rows interpolate between dates; the held-out month extrapolates** (as in T31). U-Net OOF scores
  0.49 on training rows against 0.46 (V1) / 0.40 (VM) held out.
- **The block 4 models** (trained without the block nearest the held-out month) **are poor on that month**: 0.380 on
  V1 and 0.383 on VM, against 0.45–0.46 / 0.40–0.41 for the others. The most recent data matters a lot, which also
  makes U5 weaker than T31's full-fold U-Net (0.4639 vs 0.4669 V1, 0.4039 vs 0.4175 VM).
- **How it would transfer to ens20:** the C18 recipe analog already uses the ens20 analog (V1: 15 members, VM: 6) as
  the stacker's U-Net input, so it is the transfer test itself. VM's +0.0020 is inflated by the weak 6-member VM
  ensemble, the same effect L62 notes for zoo8. V1, with the stronger ensemble, is negative.

## Compute

- **Colab T4:** one session, 01:50–02:51 UTC (about 1.0 GPU-hour).
  - 10 V1/VM runs plus 1 full-context run (`T38_full_b1`) finished, 3 in parallel (about 16 min each for V1, 11 min
    for VM).
  - The other 4 full-context runs were stopped once V1 had failed, because they were needed only for C18.
- **Kaggle:** no new kernels. 3 output downloads from T31's existing private kernels.
- **Local CPU:** 2 BLAS threads.
  - Zoo extraction: 86 s, 0.56 GB.
  - Eval: 4.5 min, 0.79 GB peak RSS.

## Files

- **Code:** `train/exp/t38/{unet_oof.py, colab_t38.sh, colab_runner.sh, t38.txt, zoo_extract.py, stack.py,
  test_stack.py, t38_eval.py, t38_build.py, README.md}`.
- **Outputs** (`train/exp/out/t38/`, git-ignored, 114 MB):
  - `T38_{v1,vm}_b{0..4}{.json,_oof.json,_oof.npz}` and `T38_full_b1*`
  - `zoo8oof_{v1,vm,full}_scored.npz`, `zoo_extract_v1_vm_full.json`
  - `t38_eval.{json,log}`, `t38_eval_coef.npz`
  - `t38_eval_v1only.json` (the same V1 numbers, run while VM trained)
  - `colab_sweep_log_partial.txt`
