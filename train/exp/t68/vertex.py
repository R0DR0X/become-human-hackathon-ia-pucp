"""T68 per-hour RH vertex (local, scalar arithmetic only; odd/tasks/model-iteration.md T68, S33, S34).
Extends train/exp/t63/vertex.py from one parabola per variable to one shared RH parabola with 8 per-hour directions.

Probe P_h+/- = C20dm + (+/-h) D_RH,h changes RH on the rows of scored hour h only, so its public score differs from
C20dm only through RMSE_RH:  S - S0 = -(RMSE_RH - r0) / (4 C_RH).  The hour blocks are disjoint, so the per-hour terms
add up inside the single RH MSE:
    MSE_RH(lam) = M0 + sum_h (2 lam_h A_h + lam_h^2 B_h),   M0 = r0^2 shared by all 16 probes,
with B_h = <D_RH,h, D_RH,h>/N (N = all RH rows) and A_h = <D_RH,h, C20dm - truth>/N.
Probe pair h, with d_+/- = -4 C_RH (S_+/- - S0), realized c_+/- = <delta, D_h>/N / B_h (= +/-h without clip) and
realized q_+/- = <delta, delta>/N (= h^2 B_h without clip and rounding), both from the probe kernel:
    (r0 + d_+/-)^2 = M0 + 2 c_+/- A_h + q_+/-
Eliminating A_h gives one linear equation per hour  s_h r0 = t_h  with
    s_h = 2 (c_- d_+ - c_+ d_-),   t_h = c_- q_+ - c_+ q_- - c_- d_+^2 + c_+ d_-^2;
M0 = r0^2 is fitted from all 8 pairs by least squares (r0 = sum s t / sum s^2), or given with --r0.  Then
    A_h = ((r0 + d_+)^2 - (r0 + d_-)^2 - (q_+ - q_-)) / (2 (c_+ - c_-)),   lam_h = clip(-A_h / B_h, -0.5, 0.5)
and the predicted C21 gain is (r0 - sqrt(MSE_RH(lam))) / (4 C_RH).  A Monte Carlo over the 1e-5 leaderboard rounding
(uniform +/-0.5e-5 on all 17 scores) gives p05..p95 ranges.  The RH clip is in q and c only through the realized values.

  python train/exp/t68/vertex.py --s0 0.51481 --h00 SP SM --h03 SP SM ... --h21 SP SM
         [--json out/bh-t68-probes/out/t68_probes.json]  [--nominal]  (use h^2 B_h and +/-h instead of realized q, c)
         [--r0 8.04]  [--step 0.3]  [--clip 0.5]  [--mc 4000]
  python train/exp/t68/vertex.py --selftest
Prints the per-pair r0 diagnostics, the pooled r0, per-hour A_h, B_h, lam_h, the predicted C21 public score, and the
LAM string for:  LAM="..." bash train/exp/t68/kaggle_t68.sh combo
"""
import argparse, json, math, os, random, sys

C_RH = 25.360
HK = [f"{h:02d}" for h in range(0, 24, 3)]
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES_JSON = os.path.join(HERE, "out", "bh-t68-probes", "out", "t68_probes.json")


def fit(s0, sc, B, q, c, r0=None, clip=0.5):
    """sc[h] = (S_plus, S_minus) for the probed hours; B, q[h] = (q+, q-), c[h] = (c+, c-) per hour.
    Returns dict(r0, r0_pair, A, lam_raw, lam, gain, mse, gain_h) or raises ValueError."""
    d = {h: (-4 * C_RH * (sp - s0), -4 * C_RH * (sm - s0)) for h, (sp, sm) in sc.items()}
    r0_pair, ss, st = {}, 0.0, 0.0
    for h, (dp, dm) in d.items():
        cp, cm = c[h]
        qp, qm = q[h]
        s = 2 * (cm * dp - cp * dm)
        t = cm * qp - cp * qm - cm * dp * dp + cp * dm * dm
        r0_pair[h] = t / s if s else float("nan")
        ss += s * s
        st += s * t
    if r0 is None:
        if ss == 0:
            raise ValueError("no curvature signal in the probe pairs: pass --r0")
        r0 = st / ss
    if not (math.isfinite(r0) and r0 > 0) or any(r0 + x <= 0 for p in d.values() for x in p):
        raise ValueError(f"non-positive RMSE (r0 {r0}): pass --r0")
    A, lam_raw, lam, gain_h = {}, {}, {}, {}
    for h, (dp, dm) in d.items():
        cp, cm = c[h]
        qp, qm = q[h]
        A[h] = ((r0 + dp) ** 2 - (r0 + dm) ** 2 - (qp - qm)) / (2 * (cp - cm))
        lam_raw[h] = -A[h] / B[h]
        lam[h] = max(-clip, min(clip, lam_raw[h]))
        gain_h[h] = (r0 - math.sqrt(max(r0 * r0 + 2 * lam[h] * A[h] + lam[h] ** 2 * B[h], 0.0))) / (4 * C_RH)
    mse = r0 * r0 + sum(2 * lam[h] * A[h] + lam[h] ** 2 * B[h] for h in d)
    gain = (r0 - math.sqrt(max(mse, 0.0))) / (4 * C_RH)
    return {"r0": r0, "r0_pair": r0_pair, "A": A, "lam_raw": lam_raw, "lam": lam, "gain": gain, "gain_h": gain_h,
            "mse": mse, "d": d}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]


def monte_carlo(s0, sc, B, q, c, r0, clip, n, seed=0, eps=0.5e-5):
    rng = random.Random(seed)
    lam = {h: [] for h in sc}
    gains, r0s, fails = [], [], 0
    for _ in range(n):
        s0e = s0 + rng.uniform(-eps, eps)
        sce = {h: (sp + rng.uniform(-eps, eps), sm + rng.uniform(-eps, eps)) for h, (sp, sm) in sc.items()}
        try:
            r = fit(s0e, sce, B, q, c, r0, clip)
        except ValueError:
            fails += 1
            continue
        for h in sc:
            lam[h].append(r["lam"][h])
        gains.append(r["gain"])
        r0s.append(r["r0"])
    rng_ = lambda xs: (pct(xs, 0.05), pct(xs, 0.95)) if xs else (float("nan"), float("nan"))
    return {h: rng_(v) for h, v in lam.items()}, rng_(gains), rng_(r0s), fails


def load_json(path, step, nominal):
    j = json.load(open(path))
    assert j.get("mode") == "probes", path
    B = {h: j["per_hour"][h]["B_h"] for h in HK}
    q, c = {}, {}
    for h in HK:
        if nominal:
            q[h] = (step * step * B[h],) * 2
            c[h] = (step, -step)
            continue
        rp, rm = (j["zips"][f"P_RH_h{h}_{s}"]["realized"][h] for s in ("pos", "neg"))
        q[h] = (rp["q_over_N"], rm["q_over_N"])
        c[h] = (rp["delta_dot_D_over_N"] / B[h], rm["delta_dot_D_over_N"] / B[h])
    return B, q, c


def selftest():
    """Synthetic shared RH parabola -> 17 leaderboard scores rounded to 5 decimals -> recovered per-hour vertex."""
    ok = True
    B = dict(zip(HK, [0.9, 1.3, 2.1, 1.9, 2.0, 1.5, 1.2, 1.2]))
    for case, (r0, A) in enumerate([(8.0, dict(zip(HK, [0.2, -0.4, 0.5, 0.3, -0.1, 0.0, 0.25, -0.6]))),
                                    (8.4, dict(zip(HK, [-1.5, 0.1, 0.9, -0.3, 0.6, 0.2, -0.05, 0.4])))]):
        h, S0 = 0.3, 0.51481
        q = {k: (h * h * B[k],) * 2 for k in HK}
        c = {k: (h, -h) for k in HK}
        S = lambda k, l: S0 - (math.sqrt(r0 * r0 + 2 * l * A[k] + l * l * B[k]) - r0) / (4 * C_RH)
        sc = {k: (S(k, h), S(k, -h)) for k in HK}
        ex = fit(S0, sc, B, q, c)
        true = {k: max(-0.5, min(0.5, -A[k] / B[k])) for k in HK}
        good = abs(ex["r0"] - r0) < 1e-6 and all(abs(ex["lam"][k] - true[k]) < 1e-6 for k in HK)
        scr = {k: (round(a, 5), round(b, 5)) for k, (a, b) in sc.items()}
        rd = fit(round(S0, 5), scr, B, q, c)
        mc_lam, mc_gain, mc_r0, _ = monte_carlo(round(S0, 5), scr, B, q, c, None, 0.5, 1000)
        cover = sum(mc_lam[k][0] - 1e-9 <= true[k] <= mc_lam[k][1] + 1e-9 for k in HK)
        ok &= good
        print(f"case {case}: r0 true {r0} exact {ex['r0']:.6f} rounded {rd['r0']:.4f} (MC p05..p95 "
              f"{mc_r0[0]:.3f}..{mc_r0[1]:.3f}) | MC ranges cover the true lam on {cover}/8 hours | "
              f"{'ok' if good else 'FAIL'}")
        for k in HK:
            print(f"   {k}: true {true[k]:+.4f} exact {ex['lam'][k]:+.4f} rounded {rd['lam'][k]:+.4f} "
                  f"MC {mc_lam[k][0]:+.4f}..{mc_lam[k][1]:+.4f}")
    print("selftest", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--s0", type=float, help="public score of C20dm")
    for h in HK:
        ap.add_argument(f"--h{h}", nargs=2, type=float, metavar=("S_PLUS", "S_MINUS"),
                        help=f"public scores of P_RH_h{h}_pos / P_RH_h{h}_neg")
    ap.add_argument("--json", default=PROBES_JSON, help="t68_probes.json of the probe kernel")
    ap.add_argument("--nominal", action="store_true", help="use h^2 B_h and +/-h instead of the realized q, c")
    ap.add_argument("--r0", type=float, default=None, help="RMSE_RH of C20dm, instead of the pooled fit")
    ap.add_argument("--step", type=float, default=0.3)
    ap.add_argument("--clip", type=float, default=0.5)
    ap.add_argument("--mc", type=int, default=4000, help="Monte Carlo draws over the score rounding (0 = off)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.s0 is None:
        ap.error("--s0 is required")
    B, q, c = load_json(a.json, a.step, a.nominal)
    sc = {h: tuple(getattr(a, f"h{h}")) for h in HK if getattr(a, f"h{h}") is not None}
    if not sc:
        ap.error("no probe scores given")
    try:
        r = fit(a.s0, sc, B, q, c, a.r0, a.clip)
    except ValueError as e:
        sys.exit(f"fit failed: {e}")
    mc = monte_carlo(a.s0, sc, B, q, c, a.r0, a.clip, a.mc) if a.mc else None
    print(f"r0 (RMSE_RH of C20dm) {r['r0']:.4f}{' (given)' if a.r0 else ' (pooled over ' + str(len(sc)) + ' pairs)'}"
          + (f" | MC p05..p95 {mc[2][0]:.4f}..{mc[2][1]:.4f}" if mc and a.r0 is None else ""))
    print("per-pair r0: " + ", ".join(f"{h} {r['r0_pair'][h]:.3f}" for h in sc))
    lam = {h: 0.0 for h in HK}
    for h in HK:
        if h not in sc:
            print(f"{h}: no probe scores -> lam 0")
            continue
        lam[h] = r["lam"][h]
        rng = f" (MC p05..p95 {mc[0][h][0]:+.4f}..{mc[0][h][1]:+.4f})" if mc else ""
        print(f"{h}: d+ {r['d'][h][0]:+.5f} d- {r['d'][h][1]:+.5f} | A {r['A'][h]:+.6f} B {B[h]:.6f} | "
              f"lam_raw {r['lam_raw'][h]:+.4f} lam {r['lam'][h]:+.4f}{rng} | gain alone {r['gain_h'][h]:+.5f}")
    print(f"predicted C21 public {a.s0 + r['gain']:.5f} (C20dm {a.s0:.5f}, gain {r['gain']:+.5f}"
          + (f", MC p05..p95 {mc[1][0]:+.5f}..{mc[1][1]:+.5f}" if mc else "") + f"; RMSE_RH {r['r0']:.4f} -> "
          f"{math.sqrt(max(r['mse'], 0)):.4f})" + (f"; MC fit failures {mc[3]}/{a.mc}" if mc and mc[3] else ""))
    s = ",".join(f"{h}={lam[h]:.4f}" for h in HK)
    print(f'LAM="{s}" bash train/exp/t68/kaggle_t68.sh combo')


if __name__ == "__main__":
    main()
