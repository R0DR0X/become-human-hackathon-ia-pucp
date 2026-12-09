# T90: C-Mixup Da and two-stage-loss Da on the C26 base (S41, S42)

**Result: no pass on either item under the PREREG rule.** The parent then waived the bar for item (b) L1 → MSE only
(amendment A1 in `PREREG.md`, recorded in the Log). C28l and C28lm2 were built from 3 full-data L1 seeds; see
"Amendment A1" below. C-Mixup stays rejected.

- The rules are in `PREREG.md`, which was written before any run.
- Everything ran on private Kaggle kernels (S25). Nothing was submitted or made public.

## What was tested

`dualnet90.py` is a copy of `t87/dualnet87.py`. None of `t87/dualnet87.py`, `t77/dualnet77.py` or `t46/dualnet.py` is
edited. It adds two opt-in options:

- `--cmix P --cmix-bw 0.5 --cmix-alpha 0.2` (item a, C-Mixup, arXiv 2210.05775):
  - each row is mixed with probability P with a partner of the same UTC hour;
  - partners are drawn with a Gaussian kernel on the per-hour standardised (domain-mean WRF RH, T), bandwidth 0.5 sd;
  - λ ~ Beta(0.2, 0.2);
  - inputs and the residual target are mixed.
- `--l1-epochs 30` (item b): L1 for epochs 1-30, then MSE for 31-40.

Both run on plain Da (`--single-head`, T47 settings). Each item has 3 seeds on V1 and on VM. Each seed is paired with a
plain-Da retrain (DA) under the same seed in the same kernel.

## Checks

**`check90.py`** (bh-t90-smoke v2): 48/48 passed.

- The default path, and `--cmix 0 --l1-epochs 0`, are byte-identical to `t46/dualnet.py`: val outputs, json and args.
- The L1 stage switches as `loss_kind` [l1, mse].
- C-Mixup:
  - every partner has the same hour, and no row is its own partner;
  - the mixed share is 0.54 and λ is U-shaped;
  - the partner tables are same-hour only, and the nearest key gets the highest probability;
  - 2e5 draws reproduce the probabilities (max |Δ| 0.0009).
- Smoke v1 scored 47/48. The failure was a check-design error: "self probability exactly 0". The cumulative table ends
  at a forced 1.0, which leaves a float residue of 7.8e-16 on the last row of each hour. Check v2 uses < 1e-12. No run
  ever drew itself (`self_partner` 0 in every run json).

**Eval self-test** (Da3 ref in every config): every gain is exactly 0.

The C20d and C26 analogs reproduce exactly (Δ 0.0) on both folds:

| Analog | V1 | VM |
|---|---|---|
| C20d | 0.4983326 | 0.4514645 |
| C26 (α_build 0.7049) | 0.4987828 | 0.4513530 |

**Build self-test** (DAx = DA3, both items):

- C20d is rebuilt with csv sha256 16bc8762….
- C26 is rebuilt with csv sha256 3ef9a888…. C26m2 is rebuilt with csv sha256 f806af19….
- C28x equals C26 and C28xm2 equals C26m2, with max |Δ| 0.0.
- The rollout re-run equals the stored AR (max |Δ| 0.0).

## Analogs (`out/bh-t90-eval/out/t90_eval.json`, C26 analog, 3-seed means vs the paired plain Da)

**DA reference:**

- V1: analog 0.498877, standalone 0.47742. That is +0.00009 vs the T47 Da3 analog.
- VM: analog 0.451232, standalone 0.41763. That is −0.00012.

**Gains:**

| Item / fold | gain | RH | T | U | V | **RH+T** | **U+V** | p5 | blocks + |
|---|---|---|---|---|---|---|---|---|---|
| (a) CM, V1 | +0.00022 | −0.00006 | +0.00009 | +0.00007 | +0.00013 | **+0.00003** | +0.00020 | −0.00051 | 4/6 |
| (a) CM, VM | −0.00060 | −0.00010 | −0.00011 | −0.00016 | −0.00024 | −0.00020 | **−0.00040** | −0.00091 | 0/6 |
| (b) L1, V1 | +0.00047 | +0.00031 | +0.00007 | −0.00006 | +0.00015 | **+0.00038** | +0.00009 | −0.00015 | 5/6 |
| (b) L1, VM | +0.00049 | +0.00022 | −0.00007 | +0.00031 | +0.00003 | +0.00015 | **+0.00034** | −0.00002 | 5/6 |

**Per-seed paired gains**, gain (RH+T / U+V):

| Item / fold | s0 | s1 | s2 |
|---|---|---|---|
| CM, V1 | +0.00130 (+0.00027 / +0.00103) | −0.00035 (−0.00010 / −0.00024) | −0.00004 (−0.00004 / −0.00000) |
| CM, VM | −0.00139 (−0.00075 / −0.00065) | −0.00008 (+0.00010 / −0.00018) | −0.00021 (+0.00005 / −0.00026) |
| L1, V1 | +0.00112 (+0.00081 / +0.00031) | +0.00024 (+0.00013 / +0.00011) | +0.00019 (+0.00022 / −0.00003) |
| L1, VM | −0.00012 (−0.00026 / +0.00015) | +0.00131 (+0.00054 / +0.00076) | +0.00033 (+0.00018 / +0.00016) |

**Standalone scored-hour scores** (3-seed mean):

| Fold | DA | CM | L1 |
|---|---|---|---|
| V1 | 0.47742 | 0.47954 | 0.47797 |
| VM | 0.41763 | 0.41510 | 0.41962 |

## Decision (PREREG)

| Item | V1 RH+T (≥ +0.0004) | VM all (≥ −0.0015) | take_UV (U+V ≥ 0 on V1 and VM) | Verdict |
|---|---|---|---|---|
| (a) C-Mixup | +0.000026 | −0.00060 | no (VM −0.00040) | **no pass** |
| (b) L1 → MSE | +0.000377 | +0.00049 | yes | **no pass** (0.000023 short of the bar) |

**Reading.**

- C-Mixup improves Da standalone on V1 (+0.0021) but not in the blend: RH+T +0.00003. It hurts May on every block.
  This is the familiar pattern of a better net that adds nothing to the blend.
- The two-stage loss is the most consistent Da change seen in a while:
  - every V1 seed is positive on RH+T;
  - 5/6 blocks are positive on both folds;
  - U/V does not worsen on either fold.
- But its V1 RH+T, +0.00038, falls just below the pre-registered +0.0004. By L94 (public ≈ 0.85 × V1), its expected
  public effect is ≈ +0.0003, inside seed noise. By the rule, no full-data seeds were trained and C28l / C28lm2 were not
  built.

## Amendment A1: full-data L1 seeds and the C28l / C28lm2 build

**Full-data seeds.** bh-t90-full (GPU T4 ×2, 16.2 min wall) trained `T90L1_full_s{0,1,2}`, all exit 0:

- 2935 loss rows each;
- 30 L1 epochs, then 10 MSE epochs;
- final losses 0.0606, 0.0616 and 0.0612.

The full-data L1 Da differs from the T52 Da3 test mean by mean |Δ| RH 1.63, T 0.159, U 0.259 and V 0.233.

**Build.** bh-t90-build (CPU, 2.8 min), run with `--items L1:item`, so U/V come from the variant (take_UV holds).

Rebuild checks:

- C20d csv sha256 is 16bc8762…;
- C26 csv sha256 is 3ef9a888…;
- C26m2 csv sha256 is f806af19…;
- the rollout re-run equals the stored AR (max |Δ| 0.0);
- the ENS recovery residual is 0.0.

All sanity checks pass (columns, ids, 646800 rows, finite values, no NaN, RH in [0, 100]).

**Candidates:**

| Zip (`out/bh-t90-build/out/`) | zip sha256 | csv sha256 | Base | mean \|Δ\| vs base RH / T / U / V |
|---|---|---|---|---|
| `C28l.zip` | 5c4ee1ecedea5b07bb29f37fc2b479f48fb950b8842069b9be8ba5f598396f66 | 53b205f4c420998fb499ab33012d86ad01294e51efdd44e7cb5a9692fe513b68 | C26 | 0.3682 / 0.0252 / 0.0584 / 0.0474 |
| `C28lm2.zip` | 937f6a39a46aedfef37cd9405a8559ad17b10cae7f8790ade272bec65ebfa9a7 | 04e32fd8b4d43a591e23178bc5e612495461e2f3cddf8cee8b6fbee125c32f87 | C26m2 | 0.3681 / 0.0252 / 0.0584 / 0.0474 |

- **C28l** is C26 with the Da half of the U-Net slot replaced by the mean of the 3 full-data L1 → MSE Da seeds, for all
  variables. Everything else is as in C26: the 00 UTC RH rebuild, α_RH 0.7049, and the gate acting on the new slot.
- **C28lm2** is C28l plus the C26m2 shift: RH −0.2534·D_RH at 03-21 UTC only and V +0.1102·D_V. 254 RH values were
  clipped.
- The mean Δ vs the base is RH −0.028, T −0.002, U +0.0002 and V +0.0002.

## Compute

| Kernel | Type | What | Wall |
|---|---|---|---|
| bh-t90 v1 | GPU T4 ×2 | 18 runs (V1/VM × DA/CM/L1 × 3 seeds), all exit 0. It started at once, with no queue. | 47.3 min |
| bh-t90-smoke v1 / v2 | CPU | check90, eval self-test, build self-test | 27.1 / 27.5 min |
| bh-t90-eval v1 | CPU | C26 analogs and the decision | 6.0 min |
| bh-t90-full v1 | GPU T4 ×2 | 3 full-data L1 seeds (amendment A1) | 16.2 min |
| bh-t90-build v1 | CPU | rebuild checks, C28l / C28lm2 | 2.8 min |

GPU total is about 1.05 session-h (47.3 + 16.2 min), about 2.1 T4-h.

## Files

| File | What it does |
|---|---|
| `PREREG.md` | The pre-registered rules. |
| `dualnet90.py` | The Da copy with the two opt-in options. |
| `t90_runs.py` | Configurations, run names and the args check. |
| `check90.py` | Proves the default path and the two options. |
| `t90_eval.py` | The C26 analog and the decision. |
| `t90_build.py` | Proven by its self-test, then run for real under amendment A1. |
| `kaggle_t90.sh` | `smoke \| gpu \| full \| eval \| build \| status \| fetch`. |

The fetched json and log files are in `out/`.
