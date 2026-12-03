# T92: L1 → MSE W64 U-Nets in the ens20 half of the slot (S41, S42)

**Result: pass under the PREREG rule** (V1 RH+T +0.000317 ≥ +0.0003, VM +0.00033, take_UV). Six full-data UL seeds
were trained and C29u (on C28l) and C29um2 (on C28lm2) were built. Nothing was submitted; the parent decides.

- The rules are in `PREREG.md`, written before any run.
- Everything ran on private compute (S25): Kaggle CPU kernels for checks, eval and build; the GPU runs on a Colab T4
  (see "Where the GPU runs ran"). Nothing was made public.

## What was tested

`unet92.py` is a copy of `train/exp/unet.py` (not edited) with one opt-in option, `--l1-epochs N`: L1 for epochs 1..N,
then the default MSE (OneCycle, EMA 0.999 and the readout unchanged).

Every run is the plain F64 member of ens20 (`--lags=-2,-1,0,1,2 --target bias --width 64 --epochs 35`, lr 2e-3).

- `UL`: `--l1-epochs 26` (round(3/4 × 35)): L1 for epochs 1-26, MSE for 27-35.
- `P`: plain W64, the paired reference, retrained under the same seed side by side with UL.

3 seeds × V1 and VM. In the C28l analog the ens20 half of the slot becomes 0.5 · ens20 + 0.5 · mean3(UL), compared
with the same construction using mean3(P), so the comparison isolates the loss.

## Where the GPU runs ran

- Kaggle GPU kernel `bh-t92` (12 runs) was pushed at 13:19 UTC and was **still QUEUED at 17:13 UTC** (> 3 h, never
  started). Per the parent's instruction it was not cancelled.
- The parent then authorised Colab. **The Colab T4 set finished first** and is the set used:
  - 12 V1/VM runs in 2 streams (P and UL of the same seed side by side), 15:02-16:00 UTC, ~11 min per V1 pair and ~8 min
    per VM pair;
  - 6 full-data UL seeds in 2 streams, 16:17-16:59 UTC, ~13.8 min per pair.
- The run files were relayed as private Kaggle datasets (byte copies, sha256 in `out/colab-*/bh-t92-c*_sha256.json`):
  `bh-t92-cval` (12 `_val.npy` + json) for the eval and `bh-t92-cfull` (6 `_test.npy`, `.pt`, json) for the build.
  The Kaggle eval / build use them with `RUNSRC=colab` / `FULLSRC=colab`.

## Checks

**`check92.py`** (bh-t92-smoke, CPU, W16 tiny runs): **36/36 passed**.

- The default path and `--l1-epochs 0` are byte-identical to `unet.py`: `_val.npy`, val_score, val_rmse, hist, params,
  args and json keys; on the full split `_test.npy` is byte-identical and the state_dict tensors are equal.
- `--l1-epochs 1 --epochs 2` logs `loss_kind` [l1, mse], `--l1-epochs 2` [l1, l1]; outputs and epoch-1 loss differ from
  the MSE run; `--l1-epochs 3 --epochs 2` is rejected.

**Eval self-test** (UL = P = 3 existing ens20 validation members): every gain exactly 0.

**Reference analogs** reproduce exactly (Δ 0.0) on both folds, in the self-test and in the real eval:

| Analog | V1 | VM |
|---|---|---|
| C26 (T47/T51 Da3) | 0.49878281981442474 | 0.4513530248540273 |
| C28l (T90 L1 Da) | 0.49934343378488755 | 0.4517243400987019 |

**Build self-test** (UL6 = ENS): C29u == C28l and C29um2 == C28lm2 (max |Δ| 0.0, csv sha256 53b205f4… / 04e32fd8…).

## Analogs (`out/bh-t92-eval/out/t92_eval.json`, C28l analog, UL construction vs the paired P construction)

| Fold | P constr. | UL constr. | gain | RH | T | U | V | **RH+T** | **U+V** | p5 | blocks + |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V1 | 0.499516 | 0.499862 | +0.00035 | +0.00024 | +0.00008 | +0.00005 | −0.00002 | **+0.000317** | +0.00003 | +0.00005 | 5/6 |
| VM | 0.451050 | 0.451383 | +0.00033 | +0.00010 | +0.00010 | +0.00008 | +0.00006 | +0.00020 | **+0.00013** | +0.00020 | 5/6 |

V1 blocks: +0.00079, +0.00061, +0.00017, −0.00034, +0.00046, +0.00062. VM blocks: −0.00007, +0.00044, +0.00030,
+0.00023, +0.00039, +0.00067. The RH/T-only mix: V1 +0.000317, VM +0.00020.

**Per-seed paired gains**, gain (RH+T / U+V):

| Fold | s0 | s1 | s2 |
|---|---|---|---|
| V1 | +0.00013 (+0.00014 / −0.00002) | +0.00034 (+0.00041 / −0.00007) | +0.00058 (+0.00041 / +0.00017) |
| VM | +0.00005 (−0.00002 / +0.00007) | +0.00021 (+0.00030 / −0.00009) | +0.00075 (+0.00033 / +0.00042) |

**Standalone scored-hour scores:**

| Fold | P seeds | UL seeds | P mean3 | UL mean3 | 0.5 ens + 0.5 P | 0.5 ens + 0.5 UL | ens |
|---|---|---|---|---|---|---|---|
| V1 | 0.46299 / 0.46314 / 0.46000 | 0.46347 / 0.46436 / 0.46225 | 0.46964 | 0.47061 | 0.47363 | 0.47488 | 0.47416 |
| VM | 0.40263 / 0.40318 / 0.40011 | 0.40291 / 0.40738 / 0.40796 | 0.40490 | 0.40867 | 0.41205 | 0.41401 | 0.41669 |

UL beats P standalone on every seed of both folds.

**Information only** (not in the decision): vs the plain C28l analog (ens20 half = ens only),

| Construction | V1 gain (RH+T / U+V, blocks +) | VM gain (RH+T / U+V, blocks +) |
|---|---|---|
| 0.5 ens + 0.5 P | +0.00017 (+0.00004 / +0.00014, 3/6) | −0.00068 (−0.00058 / −0.00009, 0/6) |
| 0.5 ens + 0.5 UL (= what C29u adds to C28l) | +0.00052 (+0.00036 / +0.00016, 6/6, p5 +0.00017) | −0.00034 (−0.00038 / +0.00004, 1/6) |

So the candidate's own V1 effect vs C28l is +0.00052 (6/6 blocks), with VM −0.00034. On VM, the analog ens has only
6 members and giving half its weight to 3 W64 seeds costs May RH/T, and L1 → MSE recovers half of that cost.

## Decision (PREREG)

| V1 RH+T (≥ +0.0003) | VM all (≥ −0.0015) | take_UV (U+V ≥ 0 on V1 and VM) | VM of the built variant | Verdict |
|---|---|---|---|---|
| +0.000317 | +0.00033 | yes (+0.00003 / +0.00013) | +0.00033 | **pass**, build U/V from the item |

By L94 (public ≈ 0.85 × V1), the expected public effect of C29u vs C28l is about +0.0003 to +0.0004 (V1 vs C28l
+0.00052), within seed noise of the 10-day public split.

## Full-data seeds and the build

**Full-data seeds** (Colab T4, 2 streams): `T92UL_full_s{0..5}`, all exit 0, 13.8-13.9 min each, `args_ok` (26 L1
epochs, then 9 MSE epochs). UL6 − ENS (the ens20 test mean): mean RH +0.101, T −0.023, U −0.001, V −0.007; mean |Δ|
RH 1.08, T 0.111, U 0.169, V 0.150.

**Build** `bh-t92-build` (Kaggle CPU, 3.2 min), `--uv item` with `FULLSRC=colab`. Rebuild checks, all exact:

- C20d csv sha256 16bc8762…; C26 3ef9a888…; C26m2 f806af19…;
- **C28l 53b205f4…; C28lm2 04e32fd8…**;
- rollout re-run = stored AR (max |Δ| 0.0); ENS recovery residual 0.0.

All sanity checks pass (columns, ids, 646800 rows, finite, no NaN, RH in [0, 100]).

**Candidates:**

| Zip (`out/bh-t92-build/out/`) | zip sha256 | csv sha256 | Base | mean \|Δ\| vs base RH / T / U / V |
|---|---|---|---|---|
| `C29u.zip` | 82667ac3cbb714fe645930883a2cc66f57e3a7edd1530f01809350dcdf78bdc2 | 23d3c81ac230fff840e5e412673a13d4dfa3f475d8e241e585eb985ff64ccecd | C28l | 0.1207 / 0.0087 / 0.0188 / 0.0150 |
| `C29um2.zip` | 16e6c9d4c013015e1bc2aa7efedb2ebbaef6a628394d91f827553e3672a096f6 | ae07df04c14923f53c74a0fb9aa32e59ad78a1e4cfe753487d9dc101b577749c | C28lm2 | 0.1207 / 0.0087 / 0.0188 / 0.0150 |

- **C29u** is C28l with the ens20 half of the U-Net slot replaced by 0.5 · ens20 + 0.5 · mean of the 6 full-data
  L1 → MSE W64 seeds, for all variables. The Da half stays the 3 T90 L1 → MSE Da seeds. Everything else is as in C28l /
  C26: the 00 UTC RH rebuild, α_RH 0.7049, and the gate acting on the new slot.
- **C29um2** is C29u plus the C26m2 shift: RH −0.2534·D_RH at 03-21 UTC only and V +0.1102·D_V. 259 RH values were
  clipped.
- The mean Δ vs the base is RH +0.010, T −0.002, U −0.001 and V −0.001.

## Compute

| Where | What | Wall |
|---|---|---|
| Kaggle CPU bh-t92-smoke v1 | check92, eval self-test, build self-test | 21.9 min |
| Kaggle GPU bh-t92 v1 | 12 runs; queued 13:19 → still queued at 17:13 UTC, never ran | 0 |
| Colab T4 session `t92` | 12 V1/VM runs (58 min) + 6 full-data runs (42 min), setup and fetches | ≈ 2.1 h session (≈ 1.7 h of training) |
| Kaggle CPU bh-t92-eval v1 | C28l analogs and the decision (Colab runs, dataset bh-t92-cval) | 5.4 min |
| Kaggle CPU bh-t92-build v1 | rebuild checks, C29u / C29um2 (dataset bh-t92-cfull) | 3.2 min |

Kaggle GPU: 0 h. Colab GPU: one T4 for about 2.1 h (1.7 h of training).

## Files

| File | What it does |
|---|---|
| `PREREG.md` | The pre-registered rules. |
| `unet92.py` | The unet.py copy with `--l1-epochs`. |
| `t92_runs.py` | Configurations, run names and the args check. |
| `check92.py` | Proves the default path and the option. |
| `t92_eval.py` | The C28l analog and the decision. |
| `t92_build.py` | Copy of t90_build.py with the C28l / C28lm2 rebuild and the C29u / C29um2 step. |
| `kaggle_t92.sh` | `smoke \| gpu \| eval \| full \| build \| status \| fetch` (`RUNSRC` / `FULLSRC=colab`). |
| `colab_t92.sh`, `vm_t92.sh` | Colab T4 runs (`start \| launch \| poll \| fetch \| stop`), the VM-side pipeline. |

The fetched json, log and txt files and the two candidate zips are in `out/`.
