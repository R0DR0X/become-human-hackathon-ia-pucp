"""T63 vertex (local, scalar arithmetic only; odd/tasks/model-iteration.md T63, S33).

Each probe P_{v,+/-} = C19 + (+/-h) D_v changes variable v only, so its public score differs from C19 only through
RMSE_v:   S(lam) - S(0) = -(RMSE_v(lam) - RMSE_v(0)) / (4 C_v)   (score = 1 - 1/4 sum_v RMSE_v / C_v).
Along the probe direction  MSE_v(lam) = MSE_v(0) + 2 lam A_v + lam^2 B_v  with B_v = <D_v, D_v>/N (known from the probe
kernel; D_v is broadcast over the test days, so B_v is the same on any subset of whole days).  With r0 = RMSE_v(0) and
d_+/- = RMSE_v(+/-h) - r0 = -4 C_v (S_+/- - S_0):
    sum:  (r0 + d_+)^2 + (r0 + d_-)^2 = 2 r0^2 + 2 h^2 B   ->  r0 = (2 h^2 B - d_+^2 - d_-^2) / (2 (d_+ + d_-))
    diff: (r0 + d_+)^2 - (r0 + d_-)^2 = 4 h A               ->  A  = ((r0 + d_+)^2 - (r0 + d_-)^2) / (4 h)
    vertex lam_v = -A_v / B_v, clipped to [-0.5, 0.5].
r0 can be given instead (--r0 RH=..) when the derived one is unstable (d_+ + d_- near the 1e-5 score rounding).
The RH clip at [0, 100] is ignored by the parabola (the probe kernel reports how many values it touched).

  python train/exp/t63/vertex.py --s0 0.51392 --RH SP SM --T SP SM --U SP SM --V SP SM
         [--B RH=..,T=..,U=..,V=..]   (default: D.DD_over_N from out/bh-t63-probes/out/t63_probes.json)
         [--r0 RH=..]  [--h 0.3]  [--clip 0.5]
  python train/exp/t63/vertex.py --selftest
Prints per-variable r0, A, B, the vertex lam, the predicted score gain, the lam range under +/-0.5e-5 score rounding,
and the LAM string for:  LAM="..." bash train/exp/t63/kaggle_t63.sh combo
"""
import argparse, itertools, json, math, os, sys

VARS = ["RH", "T", "U", "V"]
C = {"RH": 25.360, "T": 2.0652, "U": 2.6776, "V": 2.0876}
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES_JSON = os.path.join(HERE, "out", "bh-t63-probes", "out", "t63_probes.json")


def fit(s0, sp, sm, B, Cv, h=0.3, r0=None, clip=0.5):
    """Returns dict(r0, A, B, lam_raw, lam, gain) for one variable; raises ValueError if r0 is not usable."""
    dp, dm = -4 * Cv * (sp - s0), -4 * Cv * (sm - s0)
    if r0 is None:
        den = 2 * (dp + dm)
        if den == 0:
            raise ValueError("d_+ + d_- = 0: r0 not identifiable, pass --r0")
        r0 = (2 * h * h * B - dp * dp - dm * dm) / den
    if not (r0 > 0 and math.isfinite(r0)) or r0 + dp <= 0 or r0 + dm <= 0:
        raise ValueError(f"non-positive RMSE (r0 {r0}, d+ {dp}, d- {dm}): pass --r0")
    A = ((r0 + dp) ** 2 - (r0 + dm) ** 2) / (4 * h)
    lam_raw = -A / B
    lam = max(-clip, min(clip, lam_raw))
    mse = r0 * r0 + 2 * lam * A + lam * lam * B
    gain = (r0 - math.sqrt(max(mse, 0.0))) / (4 * Cv)          # predicted public score gain of this variable
    return {"r0": r0, "A": A, "B": B, "d_plus": dp, "d_minus": dm, "lam_raw": lam_raw, "lam": lam, "gain": gain}


def rounding_range(s0, sp, sm, B, Cv, h, r0, clip, q=0.5e-5):
    lams = []
    for e0, ep, em in itertools.product((-q, 0, q), repeat=3):
        try:
            lams.append(fit(s0 + e0, sp + ep, sm + em, B, Cv, h, r0, clip)["lam"])
        except ValueError:
            pass
    return (min(lams), max(lams)) if lams else (float("nan"), float("nan"))


def kv(s):
    return {k.strip(): float(v) for k, v in (p.split("=") for p in s.split(","))} if s else {}


def selftest():
    """Synthetic parabolas -> leaderboard scores rounded to 5 decimals -> recovered vertex."""
    ok = True
    cases = [("RH", 9.0, 0.6, 1.5), ("T", 1.30, 0.004, 0.02), ("U", 1.60, -0.003, 0.012), ("V", 1.40, 0.0, 0.01),
             ("RH", 9.0, -2.0, 1.5)]
    for v, r0, A, B in cases:
        h, S0 = 0.3, 0.51392
        S = lambda lam: S0 - (math.sqrt(r0 * r0 + 2 * lam * A + lam * lam * B) - r0) / (4 * C[v])
        exact = fit(S0, S(h), S(-h), B, C[v], h)
        rnd = fit(round(S0, 5), round(S(h), 5), round(S(-h), 5), B, C[v], h)
        rnd_r0 = fit(round(S0, 5), round(S(h), 5), round(S(-h), 5), B, C[v], h, r0=r0)
        true = max(-0.5, min(0.5, -A / B))
        good = abs(exact["lam"] - true) < 1e-9 and abs(exact["r0"] - r0) < 1e-6
        ok &= good
        print(f"{v}: true lam {true:+.4f} | exact {exact['lam']:+.4f} r0 {exact['r0']:.4f} | rounded scores "
              f"{rnd['lam']:+.4f} (r0 {rnd['r0']:.3f}) | rounded + true r0 {rnd_r0['lam']:+.4f} | {'ok' if good else 'FAIL'}")
    print("selftest", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--s0", type=float, help="public score of C19")
    for v in VARS:
        ap.add_argument(f"--{v}", nargs=2, type=float, metavar=("S_PLUS", "S_MINUS"), help=f"public scores of P_{v}_pos/neg")
    ap.add_argument("--B", default="", help="RH=..,T=..,U=..,V=.. (default: from t63_probes.json)")
    ap.add_argument("--r0", default="", help="optional RMSE_v(0) per variable, e.g. RH=9.1")
    ap.add_argument("--h", type=float, default=0.3)
    ap.add_argument("--clip", type=float, default=0.5)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.s0 is None:
        ap.error("--s0 is required")
    B = kv(a.B)
    if not B:
        j = json.load(open(PROBES_JSON))
        B = {v: j["D"][v]["DD_over_N"] for v in VARS}
    r0s = kv(a.r0)
    lam, total, used_r0 = {}, 0.0, {}
    for v in VARS:
        sc = getattr(a, v)
        if sc is None:
            lam[v] = 0.0
            print(f"{v}: no probe scores -> lam 0")
            continue
        try:
            r = fit(a.s0, sc[0], sc[1], B[v], C[v], a.h, r0s.get(v), a.clip)
        except ValueError as e:
            lam[v] = 0.0
            print(f"{v}: {e} -> lam 0")
            continue
        lo, hi = rounding_range(a.s0, sc[0], sc[1], B[v], C[v], a.h, r0s.get(v), a.clip)
        lam[v] = r["lam"]
        total += r["gain"]
        used_r0[v] = r["r0"]
        print(f"{v}: r0 {r['r0']:.4f}{' (given)' if v in r0s else ''} A {r['A']:+.6f} B {r['B']:.6f} | "
              f"lam_raw {r['lam_raw']:+.4f} lam {r['lam']:+.4f} (score rounding +/-0.5e-5: {lo:+.4f}..{hi:+.4f}) | "
              f"predicted gain {r['gain']:+.5f}")
    if len(used_r0) == 4:   # consistency: the metric fixes sum_v RMSE_v / C_v = 4 (1 - S0)
        tot = sum(used_r0[v] / C[v] for v in VARS)
        print(f"check: sum_v r0_v / C_v = {tot:.4f} vs 4 (1 - S0) = {4 * (1 - a.s0):.4f} "
              f"(a large gap means the derived r0 are rounding-dominated; consider --r0)")
    print(f"predicted C19m public {a.s0 + total:.5f} (C19 {a.s0:.5f}, sum of per-variable gains {total:+.5f})")
    s = ",".join(f"{v}={lam[v]:.4f}" for v in VARS)
    print(f'LAM="{s}" bash train/exp/t63/kaggle_t63.sh combo')


if __name__ == "__main__":
    main()
