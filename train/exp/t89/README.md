# T89: anchor-regression zoo member, vapour-pressure RH blend, level-invariant member (S41, S42)

The rules are in `PREREG.md`, written before any scoring. Every variant changes RH and/or T only. U and V are
bit-identical to the C26 analog in every row of every fold (asserted).

| Item | Change |
|---|---|
| (a) | Anchor-regression zoo composite: in every zoo5 weighted ridge fit, Z and R − rm are transformed by I − (1 − √γ)Π_A, where A holds 10-day block dummies and Π_A is the weighted block mean. γ ∈ {0, 3, 10}. The composite is added to the 03-21 UTC zoo (RH/T) as a 7th equal entry. |
| (b) | RH · [es(T_RHw) / es(T_blend)]^κ with κ ∈ {0.5, 1}. T_RHw is the T channel blended with the RH weights. |
| (c) | Level-invariant member: HLd_tau30 a1 design fitted on cell-minus-domain-mean anomalies (GFS inputs, WRF target), then recentred. It enters RH/T at 03-21 UTC as Q + w·(A − (Q − m(Q))), with w = 0.15 pre-registered. |

| File | What it does |
|---|---|
| `t89_lib.py` | `member89`, which is t66 `member66` plus anchor variants and a clip switch. Base and tau10 keep the member66 arithmetic. Also `anomaly_ctx`, `li_member`, `apply_li`, `vp_factor` and the pass rule. |
| `t89_val.py` | Kernel `bh-t89-val`. Builds the C20d and C26 analogs on V1, V2 and VM as t83_val item 1 does. Then it scores (a), (b), (c) and all combinations, and writes the verdicts and `build_args`. |
| `t89_build.py` | Kernel `bh-t89-build`. Rebuilds C26 and C26m2 as t83_build does and checks their csv sha256. Then it builds `C28<items>` (on C26) and `C28<items>m2` (+ the C26m2 shift) for passing items. |
| `kaggle_t89.sh` | Push (`val`, `SMOKE=N val`, `CANDS=... [GAMMA= KAPPA= LIW=] build`), `status <slug>`, `fetch <slug> [pattern]`. |

Results go to `out/<kernel>/`, which is git-ignored.

## Results (bh-t89-val 9.9 min, Kaggle CPU; smoke bh-t89-val-smoke 3.9 min)

All reference analogs were reproduced exactly: C20d V1 0.4983326, V2 0.4981375, VM 0.4514645, and C26 V1 0.4987663,
V2 0.4984814, VM 0.4513530. The C26 analog α_RH is 0.70494, with LOBO α between 0.633 and 0.758. Gains are measured
against the C26 analog. RH+T is the total gain, because U and V do not change.

**Pass rule:** RH+T ≥ +0.0003 on V1, ≥ 0 on V2, and VM ≥ −0.0015. **No item passes, so no candidates were built.**

| Variant | V1 RH+T (RH / T) | V1 p05, blocks + | V2 RH+T (RH / T) | VM RH+T (RH / T) | Verdict |
|---|---|---|---|---|---|
| (a) γ 0 | −0.00001 (−0.00001 / −0.00001) | −0.00023, 3/6 | −0.00026 (−0.00004 / −0.00022) | −0.00034 (−0.00024 / −0.00010) | fail |
| (a) γ 3 | −0.00005 (−0.00005 / +0.00001) | −0.00011, 2/6 | +0.00001 (−0.00002 / +0.00003) | −0.00001 | fail |
| (a) γ 10 | −0.00006 (−0.00008 / +0.00002) | −0.00015, 2/6 | +0.00004 (−0.00003 / +0.00007) | −0.00001 | fail |
| (b) κ 0.5 | −0.00002 (RH only) | −0.00007, 3/6 | −0.00002 | +0.00024 (6/6) | fail |
| (b) κ 1 | −0.00007 (RH only) | −0.00016, 2/6 | −0.00006 | +0.00046 (6/6) | fail |
| (c) w 0.15 | −0.00035 (−0.00035 / −0.000004) | −0.00076, 1/6 | +0.00055 (+0.00018 / +0.00037) | +0.00161 (+0.00086 / +0.00075; 6/6) | fail |
| (c) w 0.10 (info) | −0.00012 (−0.00018 / +0.00006) | −0.00039, 1/6 | +0.00046 | +0.00119 | — |
| (c) w 0.25 (info) | −0.00114 (−0.00085 / −0.00029) | −0.00184, 1/6 | +0.00044 | +0.00210 | — |

- The informative combinations also fail on V1: ab −0.00009, ac −0.00041, bc −0.00038, abc −0.00043. They used
  γ 10, κ 0.5 and w 0.15, the best-mean values.
- (a) moves the zoo only slightly. The mean |Δ| of the 03-21 UTC zoo on V1 is 0.39 / 0.12 / 0.20 % RH for γ 0 / 3 / 10.
  The anchor member adds almost no information to the zoo.
- (b) T_RHw − T_blend averages −0.011 K, with a mean |Δ| of 0.05 K. The correction helps in May only, which is the
  May-only pattern again.
- (c) The member gains on May and on Jun 16-30 but loses on 5 of 6 V1 blocks. On V1 it helps RH at 03-12 UTC and hurts
  T at 12-18 UTC. This is the "gains on one month, losses on the other" pattern of L82 and L90. Under L130, V1 decides
  for RH/T.

## Build check (bh-t89-build, `CANDS=none`, 1.5 min)

C26 and C26m2 were rebuilt from bh-t62-build and bh-t66-build: h00 rh_phys refit, rollout re-run (λ 0.03) and
α_RH 0.7049391116252829. Their csv sha256 values equal the bh-t83-build csvs: C26 `3ef9a888…8148709` and C26m2
`f806af19…021a6e0`. No C28 zips exist because no item passed.
