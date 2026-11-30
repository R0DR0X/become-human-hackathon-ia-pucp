# T60: quick submitted runs on top of C18a (S32)

Four candidates were built on top of C18a from members that already exist. All four zips passed the sanity checks.
Nothing was submitted; the parent submits. All computation ran in private Kaggle CPU kernels (S25).

| Kernel | What it did | Wall time |
|---|---|---|
| `bh-t60-build` | Ran the notebook pipeline (TARGET C17b, predict) as in `t58_build.py` and rebuilt C18a. Then it wrote C18w7, C18w10 and C18p, and C18r last | 31.5 min |
| `bh-t60-val` | V1/VM analogs vs the C18a analog, using the `t58_val.py` inputs and fixed weights. For information only; it does not gate the build | 3.8 min |

**C18a rebuild.** The rebuilt CSV is byte-identical to `train/exp/out/cands/C18a.zip` (csv sha256 d679ae6d…). Max |Δ| is
0 for every variable.

| Candidate | Description | mean \|Δ\| vs C18a RH / T / U / V | V1 gain (p5) | VM gain (p5) |
|---|---|---|---|---|
| C18r | C18a + the T58 rollout slot (RH/T 0.15, U/V 0.10) | 0.788 / 0.0664 / 0.0630 / 0.0546 | +0.00115 (−0.00048) | +0.00193 (+0.00051) |
| C18w7 | U-Net slot 0.3 ens20 + 0.7 Da | 0.180 / 0.0119 / 0.0269 / 0.0250 | +0.00016 (−0.00028) | +0.00016 (−0.00022) |
| C18w10 | U-Net slot = Da only | 0.450 / 0.0296 / 0.0673 / 0.0624 | −0.00014 (−0.00124) | +0.00010 (−0.00084) |
| C18p | C18a, then PCA k=75 (C10 basis), then the RH clip | 1.058 / 0.117 / 0.223 / 0.204 | −0.00129 (−0.00217) | −0.00072 (−0.00110) |

- **Analog C18a:** V1 0.49613, VM 0.44805. This is bh-t58-val to within 3e-6.
- **C18p analog:** its PCA basis is fitted on each fold's training WRF rows.
- **L94 rule:** none of the four passes (information only).
- **Test rollout:** λ 0.03 was chosen on the last 14 training days. The validation folds chose 0.1 (V1) and 0.3 (VM).
  - No day was missing its 00 UTC frame.
  - No scored rows were filled with zoo5.
  - Mean |R − C18a|: RH 5.31, T 0.456, U 0.652, V 0.565.

Zips are in `out/bh-t60-build/out/`. Each one holds `<name>.csv` and has a sidecar `<name>.json` and `<name>.txt`.

```
bash train/exp/t60/kaggle_t60.sh build | val
bash train/exp/t60/kaggle_t60.sh status <slug>
bash train/exp/t60/kaggle_t60.sh fetch <slug> ['.*(\.json|\.log|\.txt|\.zip)$']
```
