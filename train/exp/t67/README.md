# T67: Da config diversity in the C19 slot (S32; T61 option 5)

**Result:** config diversity does **not** beat the same-config seeds. Per the pre-registered rule (`PREREG.md`), the build
uses set **A** (all six variants). C20v and C20v+m are built. The analog numbers below are reported only; per S32 they
do not gate the build.

Everything ran on private Kaggle kernels (S25). This PC only edited code, pushed kernels, relayed one private dataset and
fetched JSON, log and zip files. Nothing was submitted or made public.

## Variants

`dualnet67.py` is a copy of `t56/dualnet56.py`, which is a copy of `t46/dualnet.py`. Neither original is edited. It adds
three opt-in flags ported verbatim from `unet.py`: `--thermo`, `--hdiff` and `--doury`. Each variant is Da
(`--single-head`) with one change:

| Key | Change |
|---|---|
| TH | `--thermo` |
| HD | `--hdiff` |
| DO | `--doury` |
| L1 | lags ±1 |
| L4 | lags ±4 |
| W96 | width 96 (×1.5) |

Each variant has seeds 0 and 1, run as V1/VM twins, plus the same two seeds on full data.

## Analog vs the C19 analog (`out/bh-t67-eval/out/t67_eval.json`)

**Check:** the C19 analog (Da3) reproduces bh-t62-val exactly, with V1 0.497853 and VM 0.451038 (Δ 0.0).

Each row replaces only the Da member by the equal-weight per-run mean shown. Gains are vs the C19 analog; p5 is the
paired day-bootstrap p5; blk is the number of positive 5-day blocks.

| Y | runs | V1 gain | V1 p5 | blk | VM gain | VM p5 | blk |
|---|---|---|---|---|---|---|---|
| add TH | 5 | +0.00021 | −0.00007 | 5/6 | +0.00005 | −0.00005 | 3/6 |
| add HD | 5 | +0.00005 | −0.00020 | 2/6 | −0.00001 | −0.00017 | 3/6 |
| add DO | 5 | −0.00007 | −0.00041 | 2/6 | −0.00002 | −0.00019 | 3/6 |
| add L1 | 5 | −0.00020 | −0.00052 | 2/6 | +0.00003 | −0.00014 | 3/6 |
| add L4 | 5 | +0.00018 | −0.00012 | 3/6 | +0.00019 | −0.00005 | 4/6 |
| add W96 | 5 | −0.00002 | −0.00030 | 3/6 | +0.00032 | +0.00019 | 6/6 |
| **A** (Da3 + all variants) | 15 | **+0.00006** | −0.00036 | 4/6 | **+0.00020** | −0.00001 | 4/6 |
| **B** (Da3 + TH + L4) | 7 | +0.00029 | −0.00003 | 4/6 | +0.00017 | −0.00005 | 4/6 |
| Ctl5 (Da3 + T56 Da s3–4) | 5 | +0.00006 | −0.00021 | 3/6 | +0.00029 | +0.00016 | 6/6 |
| Ctl7 (Da3 + T56 Da s3–6) | 7 | +0.00012 | −0.00019 | 4/6 | +0.00036 | +0.00021 | 6/6 |
| Ctl13 (Da3 + T56 Da s0–9) | 13 | +0.00022 | −0.00011 | 4/6 | +0.00027 | +0.00015 | 6/6 |

**Choice (PREREG):** A. B wins on V1 (+0.00029 vs +0.00006) but not on VM (+0.00017 vs +0.00020), so the default A
holds.

**Plain scored-hour scores of the 2-seed means (V1 / VM):**

| Mean | V1 | VM |
|---|---|---|
| Da3 (3 runs) | 0.47677 | 0.41782 |
| TH | 0.47391 | 0.41657 |
| HD | 0.47359 | 0.41571 |
| DO | 0.47062 | 0.41593 |
| L1 | 0.46998 | 0.41638 |
| L4 | 0.47331 | 0.41874 |
| W96 | 0.47370 | 0.42079 |

Single runs score 0.461–0.468 on V1 (the Da seeds score 0.463–0.469). Swapping a variant in for Da3 loses on V1 for
every variant except TH (+0.00008). For W96 the swap is −0.00045 on V1 but +0.00062 on VM.

**Reading:**

- On the C19 blend, no variant adds more than the same-config Da seeds do. A (15 runs) is below Ctl13 (13 same-config
  runs) on both folds.
- The L15 effect (diversity > seeds on the U-Nets) does not carry over to Da inside the C19 blend.
- The expected public effect of A, using the L94 regression (≈ 0.85 × V1 gain), is ≈ 0. W96 is the only VM-positive
  config, the same May-leaning pattern as the T56 snapshot.

## Candidates (`out/bh-t67-build/out/`, kernel bh-t67-build)

- **C19 rebuild check:** C19 is rebuilt from the `bh-t62-build` members and is byte-identical to
  `train/exp/t62/out/bh-t62-build/out/C19.zip`. The csv sha256 is b84a3320…, the max |Δ| is 0 on every variable, and
  the zip sha256 9852fa6e… was checked on input.
- **C20v.zip**, sha256 `8a5f635a436b7160337978e0bb721115a380c2a188b026e83cb0aeaa9e614c2b`:
  - What it is: C19, with the Da half of the U-Net slot replaced by the equal-weight mean of 15 full-data runs (the
    3 T52 Da seeds plus 2 seeds of each of TH, HD, DO, L1, L4 and W96).
  - Mean |Δ vs C19|: RH 0.225, T 0.015, U 0.035, V 0.029.
  - Sanity checks pass.
- **C20vm.zip** (C20v+m), sha256 `329c8f9e77461e911567e51eefd7acfadcf260ba1ebdcdc206f6e847dd8ed158`:
  - What it is: C20v plus the C19m period-mean shift (λ RH −0.2534, V +0.1102), with D_v taken from the C19 members.
  - Mean |Δ vs C19m|: RH 0.225, T 0.015, U 0.035, V 0.029.
  - 221 RH values clipped. Sanity checks pass.
  - (C20v+m − C20v) differs from (C19m − C19) by at most 0.23 in RH. That comes from the clip and the rounding; V
    differs by 0.
- **Slot detail:** ENS is recovered as 2·SLOT − DA3. The SLOT residual is 0.0. Mean |DAv − DA3| is RH 1.01, T 0.097,
  U 0.154, V 0.142.

## Compute (private Kaggle kernels)

| Kernel | Type | What | Wall |
|---|---|---|---|
| `bh-t67-smoke` v1 | CPU | check67: L1/L4 failed on argparse (`--lags -1,0,1`) | ~25 min |
| `bh-t67-smoke` v2 | CPU | check67 48/48 PASS; eval self-test max \|gain\| 1.7e-9; build self-test (C20v_selftest = C19 csv, C20vm_selftest = C19m csv, by sha256) | 24.6 min |
| `bh-t67` | GPU T4×2 | 16 V1/VM runs (TH, HD, DO, W96; the 8 L1/L4 runs exited on argparse, hence ERROR) | 51.8 min |
| `bh-t67-full` | GPU T4×2 | 8 full-data runs (TH, HD, DO, W96; L1/L4 as above, ERROR) | 38.6 min |
| `bh-t67-lags` | GPU T4×2 | L1 and L4: 8 V1/VM runs + 4 full-data runs | 39.3 min |
| dataset `bh-t67-runs` | private | byte relay of the finished `bh-t67` / `bh-t67-full` runs, because Kaggle does not mount the output of a failed kernel version (sha256 list in `out/bh-t67-runs_sha256.txt`) | — |
| `bh-t67-eval` | CPU | eval (v1 failed: the bh-t67 output was not mounted) | 6.7 min |
| `bh-t67-build` | CPU | C19 check, C20v, C20vm | 1.1 min |

GPU total: 2.16 session-h ≈ 4.3 T4-h.

## Files

- `t67_variants.py`: the variant flags, seeds and run names.
- `dualnet67.py`: the network script.
- `check67.py`: proves dualnet67 = dualnet.py without the flags, and that every variant runs.
- `t67_eval.py`: the evaluation, with `--self-test`.
- `t67_build.py`: the build, with `--self-test`.
- `kaggle_t67.sh`: `smoke | gpu | full | lags | relay | eval | build | status | fetch`.
- `PREREG.md`: the pre-registration.
