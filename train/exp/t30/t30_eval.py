"""T30: pre-registered fixed-weight evaluation of the domain-state zoo members (pcz.py) and the whole-day context second
stage (ctx2.py) against the C15a analog, with the T25 fitter (fold_stats, evaluate, paired_day_bootstrap k = 10).

C15a analog (both folds, nothing fitted on the folds):
  B = 0.60 ens + 0.40 Z            (ens = t8_eval.BASE[fold] U-Net mean, Z = zoo8 = out/t29/zoo8_<fold>.npy)
  00 UTC: alpha_v * h00 + (1 - alpha_v) * B   (h00 = out/t25/H00_<fold>_val.npy, C13h alphas RH .5615 T .9740 U .9719
          V .9602)                    other hours: B (+ c * S for the second stage)            -> RH clip [0, 100]
Pre-registered variants (only Z or S changes; N_b,k = base member b (out/t29/m_<b>_<fold>.npy) + delta (pcz.py);
k in {10, 20, 40}; bases HLb, HLd_tau30 (HLd), GLtau30 (GL)):
  lever 1, (a) added   : add_<b>_pc<k> Z = (8 zoo8 + N_b,k) / 9;  add2_pc<k> = + N_HLb,k + N_HLd,k (/10);
                         add3_pc<k> = + all three (/11)
  lever 1, (b) replaced: rep_<b>_pc<k> Z = zoo8 + delta_b,k / 8;  rep2_pc<k> (HLb and HLd);  rep3_pc<k> (all three)
  lever 2              : s2_pc<k>_c<c>, k in {20, 40}, c in {0.2, 0.4}: + c * S at hours != 00 (S = ctx2.py)
  combinations (rule fixed before looking): every passing lever-1 variant x every passing lever-2 variant.
Per variant and fold: score, r = RMSE / C per variable, gain and dr vs the C15a analog, paired day bootstrap (10 days
without replacement, 1e4 draws, seed 0), gains per 5-day block.  Pass bar: gain >= +0.0015 on both folds and bootstrap
p5 > 0 on both folds.  Checks: the materialized C15a analog equals the fitter's Gram evaluation and t29_eval.json.

  python train/exp/t30/t30_eval.py --json train/exp/out/t30/t30_eval.json
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "fam2"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t29")]
import numpy as np
from common import load, splits, hours
from t8_eval import BASE, mean_of
import fitter as F
from t29_eval import blocks, clipped

OUTD = os.path.normpath(os.path.join(HERE, "..", "out"))
T30 = os.path.join(OUTD, "t30")
FOLDS = ("V1", "VM")
BASES = {"HLb": "HLb", "HLd": "HLd_tau30", "GL": "GLtau30"}
KS1, KS2, CS = (10, 20, 40), (20, 40), (0.2, 0.4)
BAR, BAR_P5 = 0.0015, 0.0
W_ENS, W_ZOO = 0.60, 0.40


def lever1_specs():
    """name -> (added base keys, replaced base keys, k)."""
    sp = {}
    for k in KS1:
        for b in BASES:
            sp[f"add_{b}_pc{k}"] = ([b], [], k)
        sp[f"add2_pc{k}"] = (["HLb", "HLd"], [], k)
        sp[f"add3_pc{k}"] = (list(BASES), [], k)
        for b in BASES:
            sp[f"rep_{b}_pc{k}"] = ([], [b], k)
        sp[f"rep2_pc{k}"] = ([], ["HLb", "HLd"], k)
        sp[f"rep3_pc{k}"] = ([], list(BASES), k)
    return sp


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Fold:
    def __init__(self, fold, d, alpha):
        t, Y = d["ttr"], d["Ytr"]
        _, va = splits(t)[fold]
        self.rows = np.load(f"{T30}/rows_{fold}.npy")
        tv = t[va]
        assert (hours(tv[self.rows]) % 3 == 0).all() and len(self.rows) == (hours(tv) % 3 == 0).sum()
        self.fold, self.t, self.Y = fold, tv[self.rows], Y[va][self.rows]
        self.ens = mean_of(BASE[fold])[self.rows]
        self.zoo8 = clipped(f"{OUTD}/t29/zoo8_{fold}.npy")[self.rows]
        self.h00 = np.load(f"{OUTD}/t25/H00_{fold}_val.npy").astype(np.float32)[self.rows]
        self.m0 = hours(self.t) == 0
        self.alpha = alpha.astype(np.float32)
        self._base, self._delta, self._s2 = {}, {}, {}

    def base(self, b):
        if b not in self._base:
            self._base[b] = clipped(f"{OUTD}/t29/m_{BASES[b]}_{self.fold}.npy")[self.rows]
        return self._base[b]

    def delta(self, b, k):
        if (b, k) not in self._delta:
            self._delta[(b, k)] = np.load(f"{T30}/d_{BASES[b]}_pc{k}_{self.fold}.npy").astype(np.float32)
        return self._delta[(b, k)]

    def s2(self, k):
        if k not in self._s2:
            self._s2[k] = np.load(f"{T30}/s2_day8pc{k}_{self.fold}.npy").astype(np.float32)
            assert np.abs(self._s2[k][self.m0]).max() == 0
        return self._s2[k]

    def zoo(self, spec):
        if spec is None:
            return self.zoo8
        add, rep, k = spec
        Z = self.zoo8.copy()
        for b in rep:
            Z += self.delta(b, k) / 8
        if add:
            Z *= 8
            for b in add:
                Z += self.base(b) + self.delta(b, k)
            Z /= 8 + len(add)
        Z[..., 0] = np.clip(Z[..., 0], 0, 100)
        return Z

    def final(self, spec=None, s2=None):
        B = W_ENS * self.ens + W_ZOO * self.zoo(spec)
        B[self.m0] = self.alpha * self.h00[self.m0] + (1 - self.alpha) * B[self.m0]
        if s2 is not None:
            k, c = s2
            B += np.float32(c) * self.s2(k)
        B[..., 0] = np.clip(B[..., 0], 0, 100)
        return B

    def stats(self, P):
        st = F.fold_stats([P], self.Y, self.t)
        return st, F.evaluate(st, np.ones((8, 4, 1)))


def row(name, ev, ref, days, nd):
    o = {"name": name}
    for f in FOLDS:
        s, r, sse, _ = ev[f]
        sr, rr, sser, _ = ref[f]
        o[f] = {"score": s, "r_RH_T_U_V": r.round(5).tolist(), "gain_vs_C15a": s - sr,
                "dr_vs_C15a": (r - rr).round(5).tolist(),
                "boot_vs_C15a": F.paired_day_bootstrap(sse, sser, nd[f], k=10, draws=10000, seed=0),
                "blocks_vs_C15a": [(b0, b1, round(x - y, 5)) for (b0, b1, x), (_, _, y)
                                   in zip(blocks(sse, nd[f], days[f]), blocks(sser, nd[f], days[f]))]}
    o["pass"] = bool(all(o[f]["gain_vs_C15a"] >= BAR and o[f]["boot_vs_C15a"]["p5"] > BAR_P5 for f in FOLDS))
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--no-s2", action="store_true", help="lever 1 only (ctx2 outputs not ready)")
    a = ap.parse_args()
    assert not os.path.exists(a.json), f"{a.json} exists"
    t0 = time.time()
    alpha = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    d = load()
    t29 = {o["name"]: o for o in json.load(open(f"{OUTD}/t29/t29_eval.json"))["rows"]}
    L1 = lever1_specs()
    L2 = {} if a.no_s2 else {f"s2_pc{k}_c{c}": (k, c) for k in KS2 for c in CS}
    EV = {}
    ref, days, nd, checks = {}, {}, {}, {}
    folds = {}
    for f in FOLDS:
        fo = folds[f] = Fold(f, d, alpha)
        st, ref[f] = fo.stats(fo.final())
        days[f], nd[f] = st["days"], st["n"].sum(1)
        stg = F.fold_stats([fo.ens, fo.zoo8], fo.Y, fo.t, h00=fo.h00)
        Cg, _ = F.fit_coef(np.zeros((8, 4, 3, 3)), 1.0, 2, True, "shared", alpha=tuple(alpha), w_fixed=[W_ENS, W_ZOO])
        checks[f] = {"materialized": ref[f][0], "gram": F.evaluate(stg, Cg)[0], "t29_eval": t29["C15a"][f]["score"]}
        assert abs(checks[f]["materialized"] - checks[f]["gram"]) < 2e-6, checks[f]
        assert abs(checks[f]["materialized"] - checks[f]["t29_eval"]) < 2e-6, checks[f]
        EV[f] = {n: fo.stats(fo.final(spec=sp))[1] for n, sp in L1.items()}
        EV[f].update({n: fo.stats(fo.final(s2=sp))[1] for n, sp in L2.items()})
        print(f, "lever 1/2 done", f"{time.time() - t0:.0f}s rss {rss_mb():.0f} MB", flush=True)
    rows = [row(n, {f: EV[f][n] for f in FOLDS}, ref, days, nd) for n in list(L1) + list(L2)]
    R = {o["name"]: o for o in rows}
    combos = {f"{p1}+{p2}": (L1[p1], L2[p2]) for p1 in L1 if R[p1]["pass"] for p2 in L2 if R[p2]["pass"]}
    if combos:
        CE = {f: {n: folds[f].stats(folds[f].final(spec=s1, s2=s2))[1] for n, (s1, s2) in combos.items()} for f in FOLDS}
        rows += [row(n, {f: CE[f][n] for f in FOLDS}, ref, days, nd) for n in combos]
    res = {"ref": "C15a analog: 0.60 ens + 0.40 zoo8 + 00 UTC model (C13h alphas) + RH clip",
           "alpha00_RH_T_U_V": alpha.round(4).tolist(), "bar": {"gain": BAR, "p5": BAR_P5},
           "C15a_analog": {f: {"score": ref[f][0], "r_RH_T_U_V": ref[f][1].round(5).tolist()} for f in FOLDS},
           "checks": checks, "rows": rows, "passing": [o["name"] for o in rows if o["pass"]],
           "minutes": (time.time() - t0) / 60, "max_rss_mb": rss_mb()}
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("checks:", json.dumps(checks))
    print("C15a analog:", {f: round(ref[f][0], 5) for f in FOLDS})
    for o in rows:
        print(f"{o['name']:26s} " + " | ".join(
            f"{f} {o[f]['score']:.5f} {o[f]['gain_vs_C15a']:+.5f} (p5 {o[f]['boot_vs_C15a']['p5']:+.5f} "
            f"P>0 {o[f]['boot_vs_C15a']['P(diff>0)']:.2f}) dr {o[f]['dr_vs_C15a']}" for f in FOLDS)
              + f" | pass {o['pass']}")
    print("passing:", res["passing"])
    print(f"done {res['minutes']:.1f} min, max RSS {res['max_rss_mb']:.0f} MB")
