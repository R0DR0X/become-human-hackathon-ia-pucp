# T74: cycle seams, scale-separated weights, dry-tail RH rule (S36)

The rules are in `PREREG.md`. It was written after the GFS-only probe and before any scoring. The reference is the
C19 analog of `t71_eval.py`, which `bh-t74-val` reproduces exactly (V1 0.497853, VM 0.451038). The build gate is
V1 ≥ +0.0005 and VM ≥ −0.0015.

| File | What it does |
|---|---|
| `t74_lib.py` | Shared code: the seam basis (J_c, PCs, cumulated K_h), the GCV ridge, `member74` (zoo a1 member with extra columns; with no extra columns it is identical to a1, checked max \|Δ\| = 0), the 30 × 21 km block split, and the dry-tail fold. |
| `t74_probe.py` | Kernel `bh-t74-probe` (GFS only, 0.5 min). Seam RMS by hour, daily domain-mean RH, dry-tail membership and the V2-collapse check. |
| `t74_val.py` | Kernel `bh-t74-val` (8.9 min). C19 analog on V1, VM and DT, then items (a), (b) and (c). |
| `t74_build.py` | Kernel `bh-t74-build`. Rebuilds C20d and C20dm with csv sha256 checks, plus candidates C24b*/C24c* for the passing items. |
| `kaggle_t74.sh` | `probe`, `val`, `ITEMS=... build`, `status <slug>`, `fetch <slug> [pattern]`. |

## Results (bh-t74-val; gains vs the C19 analog; p05 = paired day bootstrap; blocks = 5-day blocks)

| Item | V1 | VM | Verdict |
|---|---|---|---|
| (a) kill test: expanding ridge on 30 km block-mean residual at 09-21 UTC | explained fraction **−2.0 %** (RH +0.3, T −1.6, U −1.9, V −3.3 %); blend **−0.00117** (p05 −0.00267, 2/6) | — | **killed** (needs ≥ 3 % and ≥ +0.0005) |
| (a) stage 2, SEAM zoo member (diagnostic) | +0.00010 (p05 −0.00018, 3/6) | −0.00037 | would not pass either |
| (b) scale-separated zoo weight, LBO (every block chose RH/T +0.15, U/V 0) | **−0.00093** (p05 −0.00147, 0/6) | +0.00148 (6/6) | **no pass** (May-only) |
| (c) dry-tail RH rule, κ = +0.05 chosen on DT | **−0.00024** (p05 −0.00066) | −0.00062 | **no pass** |

- (a) Diagnostics. The VM-only expanding window (May basis, 5 warm-up days) explains 10.5 % and gains +0.0079 inside
  May. The expanding mean alone explains −19.7 % on V1. So what the features pick up in May is the May drift (L94),
  and it does not carry into June. The probe shows no seam at 06 UTC (ratio ≈ 1.0). The 12/13 and 23 UTC peaks in
  RH/T sit at sunrise and sunset, and U/V show none.
- (b) Grid on V1: every option loses (RH/T −0.15 −0.00079, +0.15 −0.00093; U/V −0.15 −0.00139, +0.15 −0.00046).
- (c) The fold does not collapse to V2: only 26 % of its 19 days are in Jun 16-30. DT C19 analog 0.51152 on
  16 scored days. DT in-sample gain +0.00013. Leave-one-block-out on DT gives −0.00686, and the block κs are
  0.15, −0.10 and 0, which is unstable. The V1 gain on the 15 June days outside DT is +0.00011. The κ curves point
  opposite ways: V1 peaks at 0, VM prefers κ < 0 (toward the zoo, −0.30 gives +0.00198) and DT is flat.

No item passes, so no candidate was built. `bh-t74-build` was run with `ITEMS=none`, which only does the rebuild
checks (0.4 min). Both rebuilds matched their stored csv by sha256:

- C20d csv `16bc8762…`, max |Δ| 0.
- C20dm csv `fa50f3cb…`, which is the csv inside `train/exp/t66/out/bh-t66-build-add_tau10/out/C20dm.zip`
  (240 RH values clipped).

The candidate paths of the build were never run, since no item passed. `out/bh-t74-val-smoke/` is a 2-group smoke
run whose scores are meaningless.
