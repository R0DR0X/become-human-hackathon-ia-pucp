# T71: hour-head dual-grid net D in the C19 slot (S35)

**Result (reported, not gating per S32):** by the pre-registered rule (`PREREG.md`) the choice is **(b) D3 only**:
it has the larger V1 gain (+0.00072 vs +0.00052), and its VM loss (−0.00146) is just inside the −0.0015 veto. Neither
option passes the L94 rule: both V1 gains are below +0.0015. C22 and C22dm are built with (b).

Everything ran on private Kaggle kernels (S25). This PC only edited code, pushed kernels, relayed the 4 T46 validation
files into a private dataset and fetched json, log and zip files. Nothing was submitted or made public.

## D runs

D is `train/exp/t46/dualnet.py` in its default mode, shipped byte for byte (sha256 21fbdd4a…, never edited). It has
7 hour heads, and 00/01 UTC are out of the loss. At 00 UTC its output is GFS + 00 UTC bias.

Plain scored-hour scores:

| Fold | s0 | s1 | s2 | D3 (mean) | Da3 (mean) |
|---|---|---|---|---|---|
| V1 | 0.46745 (T46, Colab) | 0.46716 (T46, Colab) | 0.46817 (T71, Kaggle) | 0.47606 | 0.47677 |
| VM | 0.40408 (T46, Colab) | 0.40507 (T46, Colab) | 0.40673 (T71, Kaggle) | 0.40819 | 0.41782 |

The full-data runs T71D_full_s{0,1,2} trained on 2,689 loss rows and wrote `*_test_scored.npy`.

## Analog vs the C19 analog (`out/bh-t71-eval/out/t71_eval.json`)

**Check:** the C19 analog reproduces bh-t62-val exactly: V1 0.497853 and VM 0.451038, Δ 0.0.

Each row replaces only the Da member of the slot. The gate acts on the new slot. dr is the change in r = RMSE / C,
listed as RH, T, U, V.

| Y (Da half of the slot) | V1 gain | p5 | blk+ | V1 dr (×1e-4) | VM gain | p5 | blk+ | VM dr (×1e-4) |
|---|---|---|---|---|---|---|---|---|
| **(a) mean(Da3, D3)** | +0.00052 | +0.00021 | 6/6 | −0.3 −1.4 −8.6 −10.8 | −0.00067 | −0.00086 | 0/6 | +13.0 +7.5 +2.9 +3.3 |
| **(b) D3** ← choice | **+0.00072** | +0.00010 | 5/6 | +2.8 −1.3 −12.3 −17.9 | **−0.00146** | −0.00184 | 0/6 | +26.9 +15.6 +7.7 +8.2 |

Diagnostics:

| Y | V1 gain (p5, blk+) | VM gain (p5, blk+) |
|---|---|---|
| a_s0 = mean(Da3 + D s0) | +0.00019 (−0.00001, 4/6) | −0.00039 (−0.00052, 0/6) |
| a_s1 | +0.00035 (+0.00010, 6/6) | −0.00030 (−0.00045, 1/6) |
| a_s2 (Kaggle seed) | +0.00028 (+0.00009, 6/6) | −0.00029 (−0.00041, 0/6) |
| b_s0 = D s0 alone | −0.00003 (−0.00086, 2/6) | −0.00189 (−0.00240, 0/6) |
| b_s1 | +0.00046 (−0.00052, 5/6) | −0.00151 (−0.00212, 0/6) |
| b_s2 (Kaggle seed) | +0.00035 (−0.00043, 4/6) | −0.00149 (−0.00196, 0/6) |
| a2 (T46 seeds only) | +0.00042 (+0.00015, 6/6) | −0.00056 (−0.00074, 0/6) |
| b2 (T46 seeds only) | +0.00056 (−0.00009, 4/6) | −0.00158 (−0.00202, 0/6) |

**Reading:**
- In the C19 blend, D keeps T46's pattern:
  - June (V1): a wind gain (U and V dr −0.0012 / −0.0018 for (b)).
  - May (VM): a loss in all four variables, mostly RH and T.
- The gain is much smaller than T46's +0.00307 on the C17b analog. C19 already holds the Da half, the rollout and the
  gate, so most of D's June wind signal is already in the blend.
- With the L94 regression (public ≈ 0.85 × V1 gain), the expected public effect of (b) is about +0.0006, and of (a)
  about +0.0004. Seed noise is about the same size: single-seed b_s V1 runs from −0.00003 to +0.00046.

## Candidates (`out/bh-t71-build/out/`, kernel bh-t71-build, choice b)

**Rebuild checks** (same kernel; inputs sha256-checked):
- **C19** rebuilt from the bh-t62-build members. Its csv sha256 is b84a3320…, equal to the csv in
  `train/exp/t62/out/bh-t62-build/out/C19.zip` (zip sha256 9852fa6e… on input). Max |Δ| is 0 on every variable.
- **C20dm** rebuilt from the members, the bh-t66-build v2 zoo slot ZN (t66_zoo.npz, fa618eee…) and the C19m shift:
  - Intermediate C20d csv: 16bc8762… = T66's.
  - C20dm csv: fa50f3cb…, equal to the csv in `train/exp/t66/out/bh-t66-build-add_tau10/out/C20dm.zip`
    (zip sha256 b917e806… on input). Max |Δ| is 0 on every variable, with 240 RH values clipped, as in T66.
- ENS is recovered as 2·SLOT − DA3. The SLOT residual is 0.0.

**C22.zip**, sha256 `9a29afe9d647d30c9c11de8b08cdb65dad160b0734b76ef7f43b389c3d2ad543` (csv 6b6e961f…):
- What it is: C19, with the Da half of the U-Net slot replaced by D3, the mean of the 3 full-data D seeds.
- Mean |Δ vs C19|: RH 0.397, T 0.024, U 0.058, V 0.046.
- Sanity checks pass.

**C22dm.zip**, sha256 `b9ddd1aa4b5482106552f94d57e1ccc0d68fa83e44c301396e40676160ba10d7` (csv 83949081…):
- What it is: C20dm with the same slot change. The add_tau10 dry zoo member and the C19m shift are kept.
- Mean |Δ vs C20dm|: RH 0.397, T 0.024, U 0.058, V 0.046.
- 222 RH values clipped. Sanity checks pass.

**Slot detail:**
- Mean |D3 − DA3| is RH 1.95, T 0.171, U 0.274, V 0.236. At 00 UTC alone it is RH 3.66, because D's 00 UTC output is
  GFS + bias.
- The D seeds differ pairwise by RH ≈ 2.4.

## Compute (private Kaggle kernels)

| Kernel / dataset | Type | What | Wall |
|---|---|---|---|
| dataset `bh-t71-dval` | private | the 4 T46 D validation runs, byte relay (sha256 in `dval_sha256.json`) | — |
| `bh-t71-d` | GPU T4×2 | T71D_v1_s2, T71D_vm_s2 (`--light`), T71D_full_s{0,1,2}; 4 processes on 2 GPUs | 16.9 min |
| `bh-t71-smoke` | CPU | eval self-test (max \|gain\| 7e-14; C19 analog Δ 0) + build self-tests a/b (C22 = C19, C22dm = C20dm, max \|Δ\| 0) | 8.4 min |
| `bh-t71-eval` | CPU | the C19 analog with (a), (b) and the diagnostics | 4.4 min |
| `bh-t71-build` | CPU | C19 / C20dm rebuild checks, C22, C22dm (choice b) | 1.1 min |

GPU total: 0.28 session-h on T4×2, about 0.56 T4-h. The kernel was never queued.

```
bash train/exp/t71/kaggle_t71.sh dval | gpu | smoke | eval
CHOICE=b bash train/exp/t71/kaggle_t71.sh build
bash train/exp/t71/kaggle_t71.sh status <slug>
bash train/exp/t71/kaggle_t71.sh fetch <slug> ['.*(\.json|\.log|\.txt|\.zip)$']
```

## Files

- `PREREG.md`: the pre-registration.
- `t71_eval.py`: the evaluation, with `--self-test`.
- `t71_build.py`: the build, with `--self-test`.
- `kaggle_t71.sh`: the kernel launcher.
- `dval_sha256.json`: sha256 of the 4 relayed T46 files.
- `out/` (git-ignored): the fetched json, logs and zips.
