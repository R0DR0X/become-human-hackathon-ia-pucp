# T55: perfect-framework pretraining and per-variable group fine-tune on the Da net (S29, L97)

**Result: no pass for either lever.** Two implementations of each lever were run. Each was judged by the L94 rule
against a matched Da baseline trained in the same kernel with the same seeds (0, 1).

- Lever (a), perfect-framework pretraining: −0.0010 V1 (first version, a1) and −0.0020 V1 (corrected version, a2).
- Lever (b), per-variable group fine-tune: −0.0015 V1 (b1) and +0.00002 V1 (b2).

No full-data members and no candidate were built.

## Rule and protocol

- **Eval** (`t55_eval.py`). The T47/T51 protocol: the C17b analog at equal member count. The U-Net slot is
  0.5 ens + 0.5 (2-seed mean of the lever), with T41's per-variable weights and the C13h 00 UTC alphas. The matched
  baseline puts the 2-seed Da mean in the same slot.
- **L94 rule** on C17b_lever − C17b_Da. It passes when all of these hold:
  - V1 gain ≥ +0.0015;
  - V1 paired day-bootstrap p5 > 0 (10 days, 1e4 draws, seed 0);
  - at least 5 of the 6 V1 five-day blocks are positive;
  - VM gain is not below −0.0015 (VM is only a veto).
- **Checks** (in each kernel):
  - C17b reproduces T41: −2.9e-6 on V1, +3.9e-6 on VM.
  - The Gram-based and direct blend scores agree within 1e-8.
  - The self-test (every lever slot set to Da) gives every gain exactly 0.
- **Matched Da reproduces T47.**
  - Plain V1 0.4652 / 0.4692 and VM 0.4137 / 0.4133 in bh-t55, against T47's 0.4630 / 0.4694 and 0.4140 / 0.4139.
  - C17b_Da − C17b is +0.00160 on V1 and +0.00082 on VM, against T51's 3-seed +0.00170 / +0.00113.

## Results (gain vs matched Da in the C17b analog, 2-seed mean; blocks in 1e-4)

| Lever | V1 gain | V1 p5 | V1 blocks + | VM gain | per seed V1 | per seed VM | L94 |
|---|---|---|---|---|---|---|---|
| a1 PF (bh-t55) | −0.00100 | −0.00336 | 1/6 | −0.00315 | −0.00043, −0.00123 | −0.00329, −0.00299 | fail |
| **a2 PF, fresh EMA (bh-t55b)** | **−0.00202** | −0.00379 | 1/6 | +0.00361 | −0.00236, −0.00198 | +0.00356, +0.00311 | fail |
| b1 G, restart EMA 0.99 (bh-t55) | −0.00146 | −0.00294 | 1/6 | +0.00522 | −0.00214, −0.00175 | +0.00442, +0.00476 | fail |
| **b2 G, continue Da's tail (bh-t55b)** | **+0.00002** | +0.00001 | 5/6 (all ~1e-5) | −0.00000 | +0.00002, +0.00003 | −0.00001, +0.00001 | fail |
| J control b1 / b2 (diagnostic) | −0.00168 / −0.00000 | | | +0.00487 / −0.00001 | | | — |

Blocks:
- a2: V1 +5 −32 −48 −32 −5 −5; VM +34 +16 +54 +36 +22 +47.
- b1: V1 −4 −10 −31 −32 +8 −17.

Blended scores (2-seed):

| Blend | V1 | VM |
|---|---|---|
| C17b | 0.49442 | 0.44690 |
| C17b_Da (bh-t55b) | 0.49604 | 0.44770 |
| C17b_G b2 | 0.49606 | 0.44770 |
| C17b_PF a2 | 0.49401 | 0.45131 |
| C17b_Da (bh-t55) | 0.49602 | 0.44773 |
| C17b_G b1 | 0.49456 | 0.45294 |
| C17b_PF a1 | 0.49502 | 0.44458 |

Plain scores alone, 2 seeds, scored hours:

| Model | V1 | VM | RMSE V1 (RH, T, U, V) |
|---|---|---|---|
| Da (bh-t55b) | 0.4649, 0.4679 | 0.4133, 0.4125 | 9.17, 0.915, 1.63, 1.52 |
| PF a2 | 0.4516, 0.4525 | 0.4218, 0.4189 | 9.74, 0.922, 1.67, 1.55 |
| PF a1 | 0.4483, 0.4513 | 0.3947, 0.3920 | |
| G b1 | 0.4435, 0.4482 | 0.4151, 0.4162 | |
| G b2 | 0.4649, 0.4680 | 0.4133, 0.4125 | |

### Oracle (lever a)

The pretrained net was fed the **true, clean coarse WRF**. These are dualnet55 val scores over all validation hours.

| Kernel | V1 | VM | RMSE V1 (RH, T, U, V) |
|---|---|---|---|
| a2 | **0.5714, 0.5675** | 0.5289, 0.5288 | 6.58, 0.78, 1.35, 1.20 |
| a1 | 0.5714, 0.5670 | 0.5288, 0.5251 | |

For comparison:
- Da on GFS scores 0.465–0.469.
- The same pretrained net fed GFS (zero shot) scores 0.30–0.34, the GFS + bias level.
- A barely trained net (smoke run, 96 rows, 1 epoch) on true coarse WRF already scores 0.485.

So perfect 25 km information is worth about **+0.10** over Da. The remaining error is the coarse-scale error of GFS
against WRF, not the downscaling step. The pretraining learns the downscaling well but does not transfer through the
GFS → WRF coarse-scale mismatch.

## Reading

- **(a) Perfect-framework pretraining**
  - Pretrained on coarse WRF and fine-tuned on GFS, the net is worse alone on June (V1 −0.012 to −0.020). The losses
    are RH +0.56, U and V.
  - It is better on May (a2 alone VM +0.011, RH −0.7, T −0.08). This is the same month split as T45, T46 and T51.
  - In a2 the fine-tune val (logged only, never used to choose anything) peaks around fine-tune epoch 10 (0.461) and
    then falls to 0.452. The 18 + 22 epochs overfit the training months more than Da's 40 epochs from scratch.
  - The a1 failure was partly an EMA artefact: 21–35 % of the pretrained-only weights were still in the 0.999 EMA
    readout. a2 removed that (a bias-corrected fresh EMA). It fixes May but not June.
- **(b) Per-variable group fine-tune with the difference loss**
  - b1 restarted from the epoch-35 EMA at lr 1e-4 with EMA 0.99. Every clone, including the joint control J, lost
    ~0.02 alone on V1. The weakly averaged readout overfits, as with the EMA findings in L33.
  - Specialization itself added about 0 (G vs J: −0.0001 / +0.0014 alone).
  - b2 continues Da's own epoch-35 state (raw weights, EMA 0.999, AdamW state, OneCycle tail ~5e-5 → 0). Here the
    specialists differ from Da only in the loss of the last 5 epochs. The effect is 1e-5, which is noise-free but
    zero: the 0.999 EMA moves only ~30 % in 350 steps, and the tail lr is tiny.
  - The lever as specified has no lever arm on this net.
- **No full-data members are justified for either lever.**

## Compute (private Kaggle kernels only; nothing trained or scored locally)

| Kernel | Type | Content | Wall | GPU |
|---|---|---|---|---|
| bh-t55-smoke | CPU | 4 tiny runs, eval self-test, eval --smoke | 22 min | — |
| bh-t55 | GPU, T4 ×2 | a1, b1, matched Da, 8 runs in 4 streams, eval | 32 min | ~0.55 session-h (1.1 T4-h) |
| bh-t55b | GPU, T4 ×2 | a2, b2, matched Da, 8 runs, eval | 31 min | ~0.52 session-h (1.0 T4-h) |

Run minutes, 2 processes per T4:
- spec V1 19–20, spec VM 9–10;
- pf V1 17, pf VM 11–11.5.

Total is about **1.1 Kaggle GPU session-hours (2.1 T4-hours)**.

Private dataset **bh-t55-pack**: the fixed C17b-analog members, 35 MB compressed, built by `pack_eval.py`
(averaging only).

## Files

- **`dualnet55.py`**: a copy of `train/exp/t46/dualnet.py` restricted to the Da settings, which is not edited.
  - `--mode spec`: lever b, with the matched Da and the J control.
  - `--mode pf`: lever a, with the oracle and the zero-shot score.
  - `--spec-continue` (b2) and `--pf-ema-fresh` (a2) select the corrected variants.
- **`t55_eval.py`**: the L94 eval, run in the kernel.
- **`pack_eval.py`** and **`upload_pack.sh`**: build and upload the private eval pack.
- **`kaggle_t55.sh`**: `smoke | gpu | gpu2 | eval | status | fetch`.
- **`out/`** (fetched json and logs only): `bh-t55{,b}/out/t55_eval{,_selftest}.{json,log}`, per-run json, run logs.
  The npy predictions stay in the kernel outputs.

```
bash train/exp/t55/kaggle_t55.sh gpu2      # then: status bh-t55b / fetch bh-t55b
```
