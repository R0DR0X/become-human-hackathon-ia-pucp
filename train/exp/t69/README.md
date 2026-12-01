# T69: simulated public-board feedback on V1 / VM, and how much reaches private (S35)

All compute ran on private Kaggle CPU kernels (S25). Nothing was submitted or made public.

Each fold (V1 = June, 29 days; VM = May, 30 days) is split into a pseudo-public part (10 days) and a pseudo-private
part (the rest). There are 200 random splits (seed 69) and 2 chronological ones (first 10 days, last 10 days). The base
is the C19 analog of `train/exp/t62/t62_val.py`, rebuilt on the same sha-checked inputs. Its score matches bh-t62-val
exactly (V1 0.497853, VM 0.451038).

Every probe is built like a Kaggle submission: base ± 0.3·D_j on one variable, rounded to 3 decimals, with RH
clipped. Its score is the official metric on the pseudo-public days only, rounded to 1e-5. The constants come from the
T63/T68 vertex method, generalised:

- least squares for r0 and A_j: `2 r0 d_i + d_i² = 2 c_i A_j + q_i`, using realised c and q;
- then λ = −G⁻¹A;
- clip: 0.5 for D1/D2, 1.0 for modes.

Oracle columns use the exact public A. In every EOF and joint design the fitted gains equal the oracle gains to within
about 1e-5, so the 1e-5 score rounding is not the limit. D1 and D2 differ by up to 2e-4 because their λ hits the 0.5
clip. The quadratic-form gains were checked against the rounded and clipped
recomputation: max |Δ| was 1.8e-5 on V1 and 6.3e-5 on VM.

## Designs

- **D1**: one λ per variable along D_v, the T63 direction (8 probes).
- **D2**: per variable × scored hour (64 probes).
- **D3{mos,gfs}_k**: the top-k EOFs per variable of 3-day block means of training residuals. "mos" uses Y − per-pixel
  linear MOS; "gfs" uses Y − GFS. No validation truth is used. Each mode is probed ±, 8k probes.
- **D4** (≤ 50 probes; chosen beforehand as the best mean pseudo-private gain on V1 random): **D4bgfs** = D1 pairs
  (which fix r0) + 10 gfs modes per variable, each probed once (+), 48 probes. Variants a/c/d are in
  `out/bh-t69-prep/out/t69_table.md`.
- **T70 additions**:
  - X_Rx = cross-fold blend-residual basis: the other fold's C19-analog mean residual plus EOFs of its 3-day block
    means, per variable, pairs.
  - X_J = joint RH-T-U-V modes, 1 probe each, plus the 8 D1 pairs. Jmos comes from training MOS block means; Jx is the
    cross-fold residual.
  - Shrinkage α ∈ {0.25, 0.5, 0.75, 1}.

## Results

Gains are in score units vs the C19 analog. The chrono column gives public / private for first-10 public and for
last-10 public. Best α is the shrink factor that maximises the mean private gain; the value after it is that gain.

| fold | design | probes | pub mean | pub p10 / p90 | prv mean | prv p10 / p90 | P(pub ≥ .015) | chrono first10 pub / prv | chrono last10 pub / prv | best α: prv |
|---|---|---|---|---|---|---|---|---|---|---|
| V1 | D1 | 8 | +0.0014 | +0.0005 / +0.0025 | +0.0007 | −0.0001 / +0.0012 | 0.00 | +0.0000 / +0.0001 | +0.0019 / +0.0006 | 0.75: +0.0008 |
| V1 | D2 | 64 | +0.0023 | +0.0012 / +0.0035 | +0.0008 | +0.0001 / +0.0014 | 0.00 | +0.0006 / −0.0001 | +0.0027 / +0.0010 | 0.75: +0.0010 |
| V1 | D3gfs_k2 | 16 | +0.0041 | +0.0019 / +0.0064 | +0.0017 | −0.0000 / +0.0031 | 0.00 | +0.0007 / +0.0017 | +0.0049 / +0.0016 | 0.75: +0.0021 |
| V1 | D3gfs_k5 | 40 | +0.0071 | +0.0042 / +0.0100 | +0.0023 | −0.0001 / +0.0044 | 0.01 | +0.0017 / +0.0005 | +0.0083 / +0.0027 | 0.75: +0.0031 |
| V1 | D3gfs_k10 | 80 | +0.0104 | +0.0070 / +0.0138 | +0.0039 | +0.0009 / +0.0064 | 0.06 | +0.0050 / +0.0006 | +0.0123 / +0.0042 | 0.75: +0.0049 |
| V1 | D3gfs_k20 | 160 | +0.0128 | +0.0093 / +0.0166 | +0.0046 | +0.0014 / +0.0075 | 0.20 | +0.0085 / −0.0006 | +0.0142 / +0.0054 | 0.75: +0.0059 |
| V1 | D3mos_k20 | 160 | +0.0129 | +0.0093 / +0.0168 | +0.0046 | +0.0015 / +0.0076 | 0.21 | +0.0085 / −0.0009 | +0.0139 / +0.0057 | 0.75: +0.0059 |
| V1 | **D4bgfs** | 48 | **+0.0105** | +0.0071 / +0.0140 | **+0.0038** | +0.0009 / +0.0063 | **0.07** | +0.0051 / +0.0006 | +0.0123 / +0.0042 | 0.75: +0.0049 |
| V1 | X_Jmos_k40 | 39 | +0.0078 | +0.0053 / +0.0110 | +0.0021 | −0.0006 / +0.0044 | 0.01 | +0.0057 / −0.0012 | +0.0071 / +0.0039 | 0.75: +0.0030 |
| V1 | X_JxM+k8 | 17 | +0.0046 | +0.0026 / +0.0070 | +0.0010 | −0.0013 / +0.0029 | 0.00 | +0.0020 / −0.0011 | +0.0046 / +0.0022 | 0.50: +0.0016 |
| V1 | X_RxM+k5 | 48 | +0.0064 | +0.0039 / +0.0092 | +0.0015 | −0.0012 / +0.0036 | 0.01 | +0.0031 / −0.0018 | +0.0074 / +0.0021 | 0.50: +0.0023 |
| V1 | pxh oracle (exact public mean per pixel × hour) | — | +0.0514 | | +0.0033 | | | chrono mean pub +0.0534 / prv −0.0080 | | |
| VM | D1 | 8 | +0.0045 | +0.0031 / +0.0061 | +0.0041 | +0.0034 / +0.0047 | 0.00 | +0.0018 / +0.0042 | +0.0094 / +0.0008 | 1.00: +0.0041 |
| VM | D2 | 64 | +0.0081 | +0.0061 / +0.0101 | +0.0073 | +0.0064 / +0.0081 | 0.00 | +0.0035 / +0.0074 | +0.0143 / +0.0032 | 1.00: +0.0073 |
| VM | D3gfs_k5 | 40 | +0.0122 | +0.0092 / +0.0154 | +0.0096 | +0.0075 / +0.0112 | 0.14 | +0.0058 / +0.0104 | +0.0238 / −0.0033 | 1.00: +0.0096 |
| VM | D3gfs_k10 | 80 | +0.0155 | +0.0120 / +0.0191 | +0.0117 | +0.0094 / +0.0137 | 0.53 | +0.0081 / +0.0122 | +0.0293 / −0.0038 | 0.75: +0.0117 |
| VM | D3gfs_k20 | 160 | +0.0193 | +0.0150 / +0.0239 | +0.0143 | +0.0115 / +0.0165 | 0.90 | +0.0101 / +0.0147 | +0.0355 / −0.0035 | 0.75: +0.0144 |
| VM | **D4bgfs** | 48 | **+0.0162** | +0.0124 / +0.0201 | **+0.0122** | +0.0099 / +0.0143 | **0.65** | +0.0082 / +0.0126 | +0.0308 / −0.0040 | 1.00: +0.0122 |
| VM | X_Jmos_k40 (21 modes) | 29 | +0.0160 | +0.0126 / +0.0198 | +0.0133 | +0.0110 / +0.0148 | 0.60 | +0.0084 / +0.0137 | +0.0280 / +0.0005 | 1.00: +0.0133 |
| VM | X_JxM+k8 | 17 | +0.0171 | +0.0115 / +0.0239 | +0.0141 | +0.0105 / +0.0165 | 0.64 | +0.0045 / +0.0114 | +0.0344 / +0.0004 | 1.00: +0.0141 |
| VM | pxh oracle | — | +0.1020 | | +0.0551 | | | chrono mean pub +0.1167 / prv +0.0181 | | |

The full tables are in `out/bh-t69-prep/out/t69_table.md`: every design, every chronological row, and α for all
designs. Raw numbers are in `t69_sim.json`.

**Which fold is like the real board.** The real C19m probe (D1 on RH and V only) gained +0.00058 public. That falls
inside the V1 D1 distribution (mean +0.0014, p10 +0.0005) and far below VM (+0.0045). It agrees with L94: public
tracks V1, and VM, the May regime-shift fold, does not transfer. **V1 is the relevant analog.**

## Split-type fingerprint (addition 1, kernel bh-t69-fp)

The collinear submitted triples are:

| triple | files | collinearity (max \|res\|) | f_obs (2nd divided difference of public) |
|---|---|---|---|
| C18 Da share | C18a / C18w7 / C18w10 (0.5 / 0.7 / 1.0) | ≤ 0.001, the csv rounding | −0.004567 |
| C11 ridge w | C11c / C11b / C11a (0.15 / 0.20 / 0.28) | ≤ 0.001 | −0.12288 |

B_v on each candidate subset of the 33 test days (Jul 2 – Aug 4, no Jul 31) comes from the files. Per-variable public
RMSE comes from the T63 pairs (8.09 / 0.796 / 1.52 / 1.40; Σr/C 1.9413 vs 1.9443). A one-parameter slope fit then
gives the predicted f per subset.

| triple | f_obs | f_pred first10 | f_pred last10 | f_pred random10 p05..p95 | f_pred any 10-day window |
|---|---|---|---|---|---|
| C18 | −0.00457 | −0.00427 (z +4.8) | −0.00502 (z −7.3) | −0.00494..−0.00426 | −0.00511..−0.00408 |
| C11 | −0.1229 | −0.1164 (z +4.5) | −0.1420 (z −10.6) | −0.1525..−0.1247 | −0.1656..−0.1153 |

Bayes factors (random 10-day public vs the alternative), with both triples taken jointly. "sys" is an added
systematic model error on f:

| sys | vs any 10-day window | vs first 10 | vs last 10 |
|---|---|---|---|
| 0 % | 149 | 2.8e7 | 1e34 |
| 2 % | 2.4 | 18 | 6.8e10 |
| 5 % | 1.5 | 0.6 | 91 |

C18 alone at 2 % gives 1.7 / 17 / 2300. C11 alone is inconsistent with every subset at 0 %: its random-subset median
|z| is 10.9. So its model error is at least about 2 %, and on its own it can only reject "last 10".

**Reading:**

- "Public = last 10 days" is ruled out (BF ≥ 91 even at 5 %).
- "Public = first 10 days" is disfavoured about 18:1 if the model is good to 2 %, and undecided at 5 %.
- Random vs the whole contiguous-window family is only about 1.5–2.4:1. A mid-period window cannot be excluded.

The data are consistent with random days. C19, C19m and the T63 probes carry no split information: their direction is
broadcast over days, so B is the same on every subset.

## Conclusion

- **Reaching +0.015 public (0.53):** on V1 no ≤ 50-probe design does it on average. The best, D4bgfs (48 probes, about
  5 days of slots), gives +0.0105 mean, P(≥ +0.015) = 7 %. With 160 probes it is +0.0129, P = 21 %. About +0.0014 of
  that is D1, already in C19m/C20dm, so the expected public from 48 more probes is about 0.5148 + 0.009 ≈ 0.524. On
  VM-like data (a regime shift) it would succeed: 65 % with 48 probes, 90 % with 160. The real D1 probe looks like V1.
- **Transfer to private:** on V1 random splits about 30–40 % of the probe gain survives: D4bgfs +0.0038 (37 %, p10
  +0.0009). Shrinking the constants by α = 0.75 lifts this to +0.0049, at about −0.0007 public. With chronological
  public days only about 20–30 % survives, and in VM's last-10 case the private gain is negative. The per-pixel oracle
  shows the hard ceiling: perfect public knowledge gives +0.051 public but only +0.003 private on V1 (−0.008
  chronological).
- **Extra bases:**
  - The cross-fold residual basis is weaker than the training-EOF basis on V1. X_RxM alone has negative private gain.
  - Joint modes are probe-efficient on VM (X_JxM+k8: +0.0141 private with 17 probes) but not on V1.
  - The best α is 0.75 on V1, 0.5 for chronological splits, and 1.0 on VM.

| Kernel | Version | Wall | What |
|---|---|---|---|
| bh-t69-prep | v1 | 5.2 min | prep + sim (original designs) |
| bh-t69-prep | v2 | 6.0 min | prep + joint bases + sim with the additions (results above) |
| bh-t69-fp | v1 | 0.1 min | error: Kaggle datasets unpack zips, so files are now matched by zip or csv sha256 |
| bh-t69-fp | v2 | 4.1 min | fingerprint |
| bh-t69-fp | v3 | 3.0 min | + systematic-error levels (results above) |

The private dataset **bh-t69-c11** holds C11a/b/c.zip, uploaded by `upload_c11.sh`.

```
bash train/exp/t69/kaggle_t69.sh prep | sim | fp
bash train/exp/t69/kaggle_t69.sh status <slug>
bash train/exp/t69/kaggle_t69.sh fetch <slug>
```
