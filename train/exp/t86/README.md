# T86: zoo fixes from the Opus audit and Sonnet (S41, S42; L138)

Rules are fixed in `PREREG.md`, which was written before any scoring. Only the RH and T channels change. U and V are
bit-identical to C20d in every variant, every analog and every zip.

| Item | Change |
|---|---|
| (a) | Boundary-bias diagnostic: the in-sample mean residual at exactly hour h, from the V1 fits. If it triggers, the hour-local zoo fits get the columns hour offset d and d², unpenalised (local-linear in hour) |
| (b) | DRY_tau10 refitted with the penalty λ · n_eff(base) / n_eff(variant), where n_eff = (Σw)²/Σw² |
| (c) | c-sat: the zoo GFS inputs are soft-saturated beyond the per-hour training p0.5 / p99.5. c-clip: the final RH and T are clipped per pixel × hour to [min − m·sd, max + m·sd], with m in {0.5, 1} |

| File | What it does |
|---|---|
| `t86_lib.py` | `member86`. This is t66 `member66` (zoo43 a1 / zoo global fit, dry weights) with per-variant LL, n_eff and saturation switches and the in-sample diagnostic. It also holds the range clip and the pass rule. |
| `t86_val.py` | Kernel `bh-t86-val`. Builds the C20d analog on V1, VM, V2 (the t66 construction) and DT (the t74 dry-tail fold), runs the diagnostic, then scores all 8 zoo-level subsets of {a, b, c-sat} × {no clip, m 0.5, m 1}. Output: verdicts and `build_cands`. |
| `t86_build.py` | Kernel `bh-t86-build`. Rebuilds C20d and C20dm (checked by csv sha256), refits the zoo on all training days, and writes `C27z<name>.zip` (on C20d) and `C27zm<name>.zip` (on C20dm). |
| `kaggle_t86.sh` | Push (`val`, `SMOKE=N val`, `CANDS=... build`), `status <slug>`, `fetch <slug> [pattern]`. |

Results go to `out/<kernel>/` (git-ignored).

## Results (bh-t86-val, 10.7 min; all reference analogs reproduced exactly)

The C20d analogs are V1 0.4983326, V2 0.4981375, VM 0.4514645 and DT 0.5118576. Gains are measured against the
C20d analog, and U and V are identical in every row. **No item passes, so no candidates were built.**

| Variant | V1 | V2 | DT | VM | Verdict |
|---|---|---|---|---|---|
| (a) LL hour members | −0.00040 | −0.00006 | −0.00022 | −0.00005 | fail |
| (b) n_eff penalty | −0.00021 | −0.00022 | −0.00015 | −0.00027 | fail |
| (c-sat) soft saturation | −0.00030 | −0.00004 | −0.00038 | −0.00137 | fail |
| (c-clip) m = 1 (m*) | −0.00107 | +0.00004 | −0.00207 | −0.00223 | fail |
| (c-clip) m = 0.5 | −0.00283 | −0.00015 | −0.00550 | −0.00515 | fail |

Diagnostic: it triggered only through HLf_lag0 at 21 UTC (RH +0.37, T +0.07 K for base; +0.31 / +0.06 for tau10).
The interior hours carry biases of the same size, for example HLf_lag0 at 18 UTC RH −0.49, so the bias is not
specific to the boundary. LL reduces the T error at 03 and 21 UTC (V1 Δr_T −0.00035 / −0.00043) but raises it at
12-18 UTC (+0.003 to +0.004). Every combination and every clip variant is also negative on V1. Full table:
`out/bh-t86-val/out/t86_val.json`.

`bh-t86-build` v1 was a code-path test with candidate `smoketest = abs+k0.5`, a failing configuration that must never
be submitted. It reproduced the C20d and C20dm csv sha256 exactly, and the zoo refit matched ZOOA1 and ZN with max
|Δ| 0. Its log and json are in `out/bh-t86-build-smoketest/`.
