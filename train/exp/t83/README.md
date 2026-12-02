# T83: 00 UTC RH rebuild and validation-fitted λ·D (S41, T82 levers 1-2)

The rules are in `PREREG.md`, written before any scoring.

| File | What it does |
|---|---|
| `t83_lib.py` | `ar_member83` (the T58 rollout with the inner 00 UTC model's `rh_phys` as a parameter; with `rh_phys=False` it equals `t58_lib.ar_member`, checked on every fold), `materialize83` (separate 00 UTC weights, per-row alphas), and the closed-form α / λ fits. |
| `t83_val.py` | Kernel `bh-t83-val`. Builds the C20d analog on V1, V2 and VM, then scores item 1 (C26 analog) and item 2 (λ·D on the C20d and C26 bases). Writes the verdicts and the build arguments. |
| `t83_build.py` | Kernel `bh-t83-build`. Rebuilds C20d and C20dm, both csv-identical to bh-t66-build. Then it builds the candidates that passed, each with sanity checks and sha256. |
| `kaggle_t83.sh` | Pushes the kernels (`val`, `BUILD_ARGS=... build`), plus `status <slug>` and `fetch <slug> [pattern]`. |

## Results (bh-t83-val 8.9 min, bh-t83-build 2.6 min, Kaggle CPU)

The C20d analog reproduces V1 0.4983326, V2 0.4981375 and VM 0.4514645 exactly.

**Item 1 (C26 analog vs the C20d analog, LOBO α):**

| Fold | 00 UTC RH r: C20d → C26 | Δr00 | Gain | p05 | Positive blocks |
|---|---|---|---|---|---|
| V1 | 0.20871 → 0.19239 | +0.0163 | +0.00043 | +0.00030 | 6/6 |
| V2 | 0.18157 → 0.16830 | +0.0133 | +0.00034 | +0.00026 | 3/3 |
| VM (uses α_build) | 0.15984 → 0.15857 | +0.0013 | −0.00011 | −0.00032 | 3/6 |

- α_build is 0.7049. The C17b α was 0.5615.
- Read literally, the kill rule does not kill C26, because Δr00 on V1 ≥ 0.015. Under the strict reading it is killed, because Δr00 on V2 is below 0.015. The two readings disagree, so C26 was built and flagged.

**Item 2 (λ·D, C20d base):**

- The pooled vertex λ_val is RH00 −0.119, RH03 −0.265 and V +0.039. RH03 is close to the public −0.2534.
- V1 vertex: RH03 −0.354. LOBO gain +0.00042, with p05 −0.00088 and 3/6 blocks positive.
- V2 vertex: RH03 +0.084. LOBO gain −0.00076, with 0/3 blocks positive.
- VM vertex: RH03 +0.5, clipped.
- The build rule needs ≥ +0.0003 on V1 **and** V2, so it fails and C26v is not built.
- On the C26 base, λ_RH00 → +0.04 (≈ 0). After item 1, the 00 UTC part of the public RH direction is gone. C26b is not built.

**Candidates:** `out/bh-t83-build/out/C26.zip`, `C26m.zip` and `C26m2.zip` (sha256 in the `.txt` files and in
`t83_build.json`).

- C26m2 was added by a parent decision after the validation run. It is C26 plus the C19m shift without its 00 UTC RH
  part: RH gets −0.2534·D_RH at 03-21 UTC only, and V gets +0.1102·D_V at all hours.
- bh-t83-build v2 rebuilt C26 and C26m csv-identical to v1. Their zip sha256 changed only because zip timestamps
  differ.
