# T57: C18b (Da for RH/T, Db for U/V in the half U-Net slot) — offline check (S29, S30)

**Status: partial.** The pre-registered check (3 Db seeds per fold) could not run. The GPU kernel `bh-t57-db`, which
trains the missing Db seed 2 on V1 and VM, stayed **QUEUED from 13:20 to 17:40 UTC** (version 1 pushed at 13:20,
version 2 at 15:08). No other kernel of the account was running after ~14:39. As the parent instructed, this
README reports a **preliminary** 2-seed diagnostic instead. That diagnostic is **not** the L94 verdict.

- Nothing was trained or built for the full-data step. Step 2 runs only if the L94 rule passes.
- Nothing was submitted.

## Definitions

**C18a analog.** This is T51's construction (L94/L98):
- C17b with its U-Net slot replaced by 0.5 ens + 0.5 Da.
- Da is the 3-seed mean of `T47Da_<fold>_s{0,1}` and `T51Da_<fold>_s2` (`dualnet.py --single-head --light`).
- It reproduces T51 exactly: V1 0.49611 and VM 0.44803 (`C18a_vs_T51` = 0.0).

**C18b analog (pre-registered).**
- RH and T use the same slot as C18a.
- U and V use 0.5 ens + 0.5 Db.
- Db is the 3-seed mean of `T47Db_<fold>_s{0,1}` and `T57Db_<fold>_s2` (`dualnet.py --keep-hours 0,1 --light`).

**Protocol.** Everything else follows the T47/T51/T55 protocol:
- The members `bh-t55-pack` (ens, zoo5, LGBr, h00).
- T41's per-variable weights.
- The C13h 00 UTC alphas.
- The L94 rule: V1 gain ≥ +0.0015, V1 day-bootstrap p5 > 0, at least 5 of 6 V1 blocks positive, and VM only as a veto
  below −0.0015.

The score is separable by variable, so the RH and T gains are exactly 0 by construction.

## Preliminary result (`bh-t57-prelim`, `--db-seeds 0,1`: the 2-seed T47 Db against the 3-seed Da)

| C18b(2-seed Db) − C18a | gain | p5 | blocks (1e-4) | U | V |
|---|---|---|---|---|---|
| V1 | **+0.00065** | +0.00002 | −2.5 +18.8 +7.2 +14.7 −3.5 +3.5 (4/6 positive) | +0.00023 | +0.00043 |
| VM | −0.00034 | −0.00060 | −7.7 −4.5 −2.6 +1.6 −2.4 −5.4 (1/6 positive) | −0.00013 | −0.00020 |

- **L94 applied to the preliminary numbers: it would fail.** V1 +0.00065 is below +0.0015, and only 4 of 6 blocks are
  positive. The VM loss is not a veto.
- **Per seed** (Db_sk against Da_sk, with U and V only):
  - s0: V1 +0.00174, VM +0.00002;
  - s1: V1 −0.00025, VM −0.00034.
  - The seed noise is about as large as the effect.
- **Diagnostics:**
  - Db in all four variables against C18a: V1 +0.00045, VM −0.00060.
  - Db alone against Da alone: V1 −0.00097 and VM −0.00381. Db is better on V1 wind, but worse on RH/T and on all of
    May.

## Kernels and compute

| Kernel | Type | What | Wall |
|---|---|---|---|
| dataset `bh-t57-dadb` | private | T47Da/T47Db s0, s1 + T51Da s2 validation files (46 MB) | — |
| `bh-t57-evalcheck` | CPU | `t57_eval.py --self-test` (every Db := Da, so every gain is 0). PASS; C18a analog = T51 exactly | < 5 min |
| `bh-t57-prelim` | CPU | preliminary 2-seed eval | < 5 min |
| `bh-t57-db` | GPU T4×2 | `T57Db_{v1,vm}_s2`, then self-test + eval | **never started (QUEUED)**: 0 GPU-h |

If `bh-t57-db` runs later:
- Its eval is inside the kernel. Fetch it with `bash train/exp/t57/kaggle_t57.sh fetch bh-t57-db`.
- Alternatively, run `kaggle_t57.sh eval`. That is a CPU re-run on its outputs, with the current `t57_eval.py`.
- The version-2 kernel embeds the earlier `t57_eval.py`, which has no `--db-seeds`. Its default path computes the same
  quantities.

## Step 2 (prepared, not run; only if the L94 rule passes)

- `kaggle_t57.sh dbfull`: GPU kernel `bh-t57-dbfull` runs `dualnet.py --keep-hours 0,1 --split full` for seeds 0, 1
  and 2. The T47 `dualnet.py` (sha256 21fbdd4a…) is uploaded byte for byte.
- `kaggle_t57.sh build`: CPU kernel `bh-t57-build` runs `t57_build.py`.
  - It imports `train/exp/t52/t52_build.py`'s helpers and notebook path, and does not edit them.
  - It rebuilds C17b and checks it against `C17b.csv`.
  - It rebuilds C18a from `bh-t52-da` and checks it against T52's `C18a.zip` (kernel output `bh-t52-build`,
    sha256 7af9ef78…).
  - It builds C18b, asserting that RH and T are byte-equal to C18a.
  - It writes `C18b.zip`, `.txt` and `.json` with the sha256 and a description.
  - The `VAL` string in `t57_build.py` must be filled with the final gains before the build.

## Files

- `kaggle_t57.sh`: the modes `ds`, `evalcheck`, `prelim`, `gpu`, `eval`, `dbfull`, `build`, `status` and `fetch`.
- `t57_eval.py`: the eval and the L94 verdict.
- `t57_build.py`: the C18b build.
- `out/` (git-ignored): the fetched json and logs.
