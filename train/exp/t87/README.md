# T87: Da fine-tuned on the latest days (S41, S42)

**Result: no pass, no candidate.**

- Da-FT gains on V2 overall (+0.00127, 3/3 blocks), but its RH+T part is only +0.00037, below the +0.0005 bar.
- On V1 it loses RH+T −0.00099 (1/6 blocks), which breaks the −0.0005 veto.
- Following `PREREG.md` (written before any run), the 3 full-data Da-FT seeds are not used and C27f / C27fm are not
  built.
- Everything ran on private Kaggle kernels (S25). Nothing was submitted or made public.

## What was tested

`dualnet87.py` is a copy of `t77/dualnet77.py`; neither `t77/dualnet77.py` nor `t46/dualnet.py` is edited. It adds three
opt-in options:

- `--init PT`: load an EMA state dict instead of training.
- `--ft TAG:START:END[,...]`: fine-tune from the base EMA readout after the base outputs are written.
- `--ft-epochs`, `--ft-lr-frac`.

The single pre-registered Da-FT setting:

- 4 epochs, fresh AdamW (wd 1e-2);
- lr 1.5e-4 (15 % of 1e-3), cosine-annealed to 0 per step;
- noise 0.05, dropout 0.1, grad clip 1;
- readout = the final weights;
- normalisation, bias base and statics kept from the base range.

| Fold | Trained on | `ft` window (decides) | rows / steps | Secondary | Scored |
|---|---|---|---|---|---|
| V2 | ≤ Jun 15 | Jun 1-15 | 360 / 48 | `ft30` May 17-Jun 15 (695 / 88) | Jun 16-30 |
| V1 | ≤ May 31 | May 1-31 (data end May 30) | 719 / 92 | `fth` May 15-31 (383 / 48) | June |
| VM | ≤ Apr 30 | Apr 1-30 (26 days in the data) | 617 / 80 | — | May |
| full | ≤ Jun 30 (bh-t52-da weights) | Jun 1-30 (29 days) | 696 / 88 | — | test |

The training data has no rows on 2024-05-31, Jun 30 is the last training row, and April has 26 days of data.

T77's V2/V1 runs were `--light` and saved no weights, so every fold run retrains plain Da (the base) and then
fine-tunes it in the same process. Base and Da-FT are therefore paired by seed.

## Checks

**`check87.py`** (bh-t87-smoke v2): 43/45 passed.

- The default path is byte-identical to `t46/dualnet.py`: val outputs, json and args.
- The base outputs are byte-identical with `--ft`.
- `--ft-lr-frac 0` reproduces the base byte for byte.
- `--init` reproduces the saved run's test predictions, and `z.pt` / `z_test_scored` are written.
- The 2 failures are a check-design error, not a code error. The checks "V1 ft/fth first/last day" expected the
  2024-05-31 rows, which do not exist in the data (all rows inside every window are in the fold's training range).

**Eval self-test** (Da3ref as both base and FT): every gain is exactly 0. The C20d and C19 reference analogs reproduce
T66/T78/T62 with Δ 0.0 on V2, V1 and VM.

**Build self-test** (`--uv base`): C27f equals C20d and C27fm equals C20dm. C19, C20d and C20dm are rebuilt
csv-identical.

**GPU init check:** the three T52 `.pt` files (manifest sha256) reproduce `T52Da_full_s{k}_test_scored.npy` with
max |Δ| 0.0.

## Analogs (`out/bh-t87-eval/out/t87_eval.json`, C20d analog, 3-seed means vs the paired plain Da)

| Fold / window | gain | RH | T | U | V | RH+T | U+V | p5 | blocks + |
|---|---|---|---|---|---|---|---|---|---|
| **V2 ft** | +0.00127 | −0.00009 | +0.00046 | +0.00054 | +0.00036 | **+0.00037** | +0.00090 | +0.00081 | 3/3 |
| V2 ft30 | +0.00112 | −0.00004 | +0.00043 | +0.00042 | +0.00031 | +0.00040 | +0.00073 | +0.00064 | 3/3 |
| **V1 ft** | −0.00160 | −0.00095 | −0.00004 | −0.00026 | −0.00035 | **−0.00099** | **−0.00061** | −0.00290 | 1/6 |
| V1 fth | −0.00136 | −0.00080 | −0.00005 | −0.00021 | −0.00029 | −0.00085 | −0.00050 | −0.00264 | 1/6 |
| **VM ft** | +0.00474 | +0.00267 | +0.00175 | −0.00006 | +0.00037 | +0.00442 | **+0.00032** | +0.00296 | 6/6 |

**Per-seed paired RH+T gains (ft window):**

| Fold | s0 | s1 | s2 |
|---|---|---|---|
| V2 | +0.00018 | +0.00034 | +0.00020 |
| V1 | −0.00138 | −0.00093 | −0.00118 |
| VM | +0.00417 | +0.00407 | +0.00434 |

**Base analogs (plain Da retrained here):**

| Fold | Base analog | T77 / T47 reference |
|---|---|---|
| V2 | 0.505676 | T77 0.505825 |
| V1 | 0.498477 | T47 Da3 0.498333 |
| VM | 0.451450 | T47 Da3 0.451465 |

**Standalone scored-hour scores** (3-seed mean). Da-FT is worse alone on every fold:

| Fold | Base | Da-FT |
|---|---|---|
| V2 | 0.49491 | 0.48749 |
| V1 | 0.47743 | 0.46161 |
| VM | 0.41807 | 0.42784 |

VM is the exception: Da-FT is better alone there. Every single fine-tuned seed is worse alone than its base on V2 and V1
(about −0.015 and −0.025). The blend gains on V2/VM come from shifting the slot mean toward the recent regime, not from a
better net.

## Decision (PREREG)

| Rule | Value | Threshold | Result |
|---|---|---|---|
| gain_RHT(V2, ft) | +0.00037 | ≥ +0.0005 | **fails** |
| gain_RHT(V1, ft) | −0.00099 | ≥ −0.0005 | **fails** |
| take_UV, V1 U+V | −0.00061 | ≥ 0 | fails |
| take_UV, VM U+V | +0.00032 | ≥ 0 | holds |

The result is `pass = false` and `build_uv = null`. The full-data Da-FT outputs (`T87Da_full_s{0,1,2}_ft_test_scored.npy`
and `_ft.pt` in the kernel output bh-t87) stay unused, and no C27f / C27fm was built.

**Reading.** The pattern matches L94/L130: a large VM gain, a small V2 gain and a V1 loss. The May fold rewards anything
that tracks the wet-to-dry shift, while June (V1) is hurt by fitting May. A short fine-tune on the last month moves Da
toward that month's mean state and forgets the rest, so each net gets worse. The T77 side finding (more recent days help)
comes from training on them within the full schedule, not from a post-hoc pass over them.

## Compute

| Kernel | Type | What | Wall |
|---|---|---|---|
| bh-t87 v1 | GPU T4 ×2 | replaced after ~10 min (`np.min` on a unicode array in the ft record; the smoke caught it) | ~10 min |
| bh-t87 v2 | GPU T4 ×2 | 3 full-data init + FT (1.4 min each), 9 fold runs base + FT (4.5-14.7 min each) | 29.1 min |
| bh-t87-smoke v1/v2 | CPU | check87, eval self-test, build self-test | 8.6 / ~27 min |
| bh-t87-eval | CPU | V2 / V1 / VM analogs and the decision | 6.6 min |

GPU total is about 0.65 session-h, about 1.3 T4-h. There was no queue wait (the kernel started at once).

## Files

`PREREG.md`, `dualnet87.py`, `t87_runs.py`, `check87.py`, `t87_eval.py`, `t87_build.py` (proven by its self-test, not
run for real), and `kaggle_t87.sh` (`smoke | gpu | eval | build | status | fetch`). The fetched json and log files are in
`out/`.
