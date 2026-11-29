"""T43 evaluation of the three levers against the C17b analog (V1 = June, VM = May), direct per-day scores.

Reference: the C17b analog = per-variable weights on [ens20, zoo5, LGBr] (RH .55/.45/0, T .40/.45/.15, U .55/.30/.15,
V .55/.35/.10) + the T25 00 UTC model with the C13h alphas + RH clip (t41_eval.materialize; checked against
out/t41/t41_eval.json).  Every variant changes only the 03..21 UTC rows.

  (a) zoo without the cold start (out/t43/zoo43_<fold>.npz): zoo5 hour-local members replaced by the a1 / a2 refits
      (GLtau30 kept), diagnostics a1g / a2g (GLtau30 refitted too), and zoo8 (7 members + FBn3, float16 members as
      zoo5) original / a1 / a2 at the C17b weights (zoo8 in the zoo slot)
  (b) scale-separated shrink of the final prediction (t43_lib.shrink; mean = the period's own per-(hour, pixel) mean of
      the prediction, no labels; the fold's training-row predictions of the U-Nets do not exist), sigma 1.5 / 2.5,
      gamma_v in {0.6, 0.7, 0.8, 0.9} chosen per variable on the OTHER fold (V1 <- VM, VM <- V1); also reported:
      every uniform gamma per fold, the choice with 1.0 allowed, and the in-fold optimum (optimistic, diagnostic)
  (c) RRR member (out/t43/rrr43_<fold>.npz), r 15 / 25 / 40: 'add' = sixth member of the zoo5 equal mean,
      'sep' = separate member at weight 0.10 taken from ens (every variable)
  combo: the passing levers together (--combo spec names, e.g. a1 c_add25 b25)
Per variant and fold: score, r = RMSE / C per variable, gain and dr vs the C17b analog, paired day bootstrap (10 days
without replacement, 1e4 draws, seed 0) mean / p05 / P>0, gains per 5-day block.  Pass: gain >= +0.001 on both folds
and p05 > 0 on both.

  OPENBLAS_NUM_THREADS=2 .venv/bin/python train/exp/t43/t43_eval.py --part a|b|c|combo [--combo ...] --json <path>
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t29")]
import numpy as np
import t43_lib as L
import zoo as Z

GAMMAS = (0.6, 0.7, 0.8, 0.9)
SIGMAS = (1.5, 2.5)
RANKS = (15, 25, 40)
HLZ5 = [n for n in L.Z5 if n != "GLtau30"]
HLZ8 = [n for n in L.Z8 if n != "GLtau30"]


def load_aux(fb):
    f = fb["fold"]
    o = fb["oth"]
    za = np.load(f"{L.OUTD}/t43/zoo43_{f}.npz") if os.path.exists(f"{L.OUTD}/t43/zoo43_{f}.npz") else None
    rr = np.load(f"{L.OUTD}/t43/rrr43_{f}.npz") if os.path.exists(f"{L.OUTD}/t43/rrr43_{f}.npz") else None
    for z in (za, rr):
        if z is not None:
            assert len(z["rows"]) == o.sum()
    fb["za"], fb["rr"] = za, rr
    fb["FBn3"] = L.clip_rh(Z.load_fbn3(f)[fb["ms"]].astype(np.float32))


def members(fb, zoo):
    """Member dict with the 03..21 rows replaced for the zoo mode ('orig', 'a1', 'a2', 'a1g', 'a2g')."""
    if zoo == "orig":
        return fb["m"]
    mode, gl = zoo[:2], zoo.endswith("g")
    m = dict(fb["m"])
    o = fb["oth"]
    for n in L.Z8:
        key = (f"{n}|g{mode[1]}" if gl else None) if n == "GLtau30" else f"{n}|{mode}"
        if key is None:
            continue
        x = m[n].copy()
        x[o] = fb["za"][key].astype(np.float32)
        m[n] = x
    return m


def final(fb, spec):
    """Final prediction for a spec dict(zoo=..., zoo8=bool, rrr=None|('add'|'sep', r))."""
    m = members(fb, spec.get("zoo", "orig"))
    if spec.get("zoo8"):
        zoo = L.clip_rh((fb["FBn3"] + sum(m[n] for n in L.Z8)) / np.float32(8))
    else:
        zoo = L.zoo_mean(m, L.Z5)
    W = L.w_c17b()
    Ps = [fb["ens"], zoo, fb["LGBr"]]
    rrr = spec.get("rrr")
    if rrr:
        R = fb["Q"].copy()                                   # 00 UTC rows unused (the blend changes 03..21 only)
        R[fb["oth"]] = fb["rr"][f"r{rrr[1]}"].astype(np.float32)
        if rrr[0] == "add":
            Ps[1] = L.clip_rh((sum(m[n] for n in L.Z5) + R) / np.float32(6))
        else:
            W = [[e - 0.10, z, l, 0.10] for e, z, l in W]
            Ps.append(R)
    return L.blend(fb, W, Ps)


def spec_of(name):
    """Parse a variant name: orig | a1 | a2 | a1g | a2g | z8orig | z8a1 | z8a2 | c_add<r> | c_sep<r>, joined by '+'."""
    sp = {"zoo": "orig"}
    for p in name.split("+"):
        if p in ("a1", "a2", "a1g", "a2g"):
            sp["zoo"] = p
        elif p.startswith("z8"):
            sp["zoo8"], sp["zoo"] = True, p[2:]
        elif p.startswith("c_"):
            sp["rrr"] = (p[2:5], int(p[5:]))
        elif p.startswith("b"):
            sp["shrink"] = float(p[1:]) / 10
        else:
            raise ValueError(p)
    return sp


def run_linear(FB, names, ref_sse, out):
    for nm in names:
        sp = spec_of(nm)
        res = {}
        for f, fb in FB.items():
            sse, nd, days = L.day_sse(final(fb, sp), fb)
            res[f] = L.compare(sse, ref_sse[f], nd, days)
        res["pass"] = L.passes(res)
        out[nm] = res
        print(L.fmt(nm, res), "| pass", res["pass"], flush=True)


def run_shrink(FB, base_name, ref_sse, out):
    """(b) on top of the final prediction of base_name ('orig' = the C17b analog)."""
    sp = spec_of(base_name) if base_name != "orig" else {"zoo": "orig"}
    base = {f: final(fb, sp) if base_name != "orig" else fb["Q"] for f, fb in FB.items()}
    grid = GAMMAS + (1.0,)
    for sigma in SIGMAS:
        S = {f: {g: L.day_sse(L.shrink(base[f], fb["oth"], fb["h"], sigma, [g] * 4), fb) for g in grid}
             for f, fb in FB.items()}
        tot = {f: {g: S[f][g][0].sum(0) for g in grid} for f in FB}
        uniform = {f: {str(g): L.compare(S[f][g][0], ref_sse[f], S[f][g][1], S[f][g][2]) for g in grid} for f in FB}

        def pick(f, allowed):
            return [min(allowed, key=lambda g: tot[f][g][v]) for v in range(4)]

        def assemble(f, gam):
            sse = np.stack([S[f][gam[v]][0][:, v] for v in range(4)], 1)
            return L.compare(sse, ref_sse[f], S[f][grid[0]][1], S[f][grid[0]][2])

        other = {"V1": "VM", "VM": "V1"}
        for tag, allowed in (("", GAMMAS), ("_with1", grid)):
            nm = f"{base_name}+b{int(sigma * 10)}{tag}"
            res = {}
            for f in FB:
                gam = pick(other[f], allowed)
                res[f] = assemble(f, gam)
                res[f]["gamma_RH_T_U_V_from_" + other[f]] = gam
                res[f]["infold_opt"] = {"gamma": pick(f, allowed), "gain": assemble(f, pick(f, allowed))["gain"]}
            res["pass"] = L.passes(res)
            res["uniform_gamma"] = {f: {g: {k: u[k] for k in ("gain", "dr")} for g, u in uniform[f].items()}
                                    for f in FB} if tag == "" else "see the entry without _with1"
            out[nm] = res
            print(L.fmt(nm, res), "| gamma", {f: res[f]["gamma_RH_T_U_V_from_" + other[f]] for f in FB},
                  "| pass", res["pass"], flush=True)
        for f in FB:
            print(f"   {f} sigma {sigma} uniform gamma gains: "
                  + " ".join(f"{g}:{uniform[f][g]['gain']:+.5f}{uniform[f][g]['dr']}" for g in uniform[f]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["a", "b", "c", "combo"])
    ap.add_argument("--combo", nargs="*", default=[], help="variant names for --part combo, e.g. a1+c_add25 a1+b25")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    assert not os.path.exists(a.json), f"{a.json} exists"
    t0 = time.time()
    FB = {f: L.fold_base(f) for f in L.FOLDS}
    t41 = {o["name"]: o for o in json.load(open(f"{L.OUTD}/t41/t41_eval.json"))["rows"]}
    ref_sse, checks = {}, {}
    for f, fb in FB.items():
        load_aux(fb)
        sse, nd, days = L.day_sse(fb["Q"], fb)
        ref_sse[f] = sse
        s = L.score_of(sse, nd)[0]
        checks[f] = {"C17b_analog": s, "t41_C17b": t41["C17b"][f]["score"], "diff": s - t41["C17b"][f]["score"],
                     "blend_identity": float(np.nanmax(np.abs(final(fb, {"zoo": "orig"}) - fb["Q"])))}
        assert abs(checks[f]["diff"]) < 2e-6 and checks[f]["blend_identity"] == 0.0, checks
    print("checks:", json.dumps(checks), flush=True)
    out = {}
    if a.part == "a":
        run_linear(FB, ["a1", "a2", "a1g", "a2g", "z8orig", "z8a1", "z8a2"], ref_sse, out)
        z8 = {f: L.day_sse(final(fb, spec_of("z8orig")), fb)[0] for f, fb in FB.items()}
        out["zoo8_vs_zoo8orig"] = {}
        for nm in ("z8a1", "z8a2"):
            r = {f: L.compare(L.day_sse(final(fb, spec_of(nm)), fb)[0], z8[f], *L.day_sse(fb["Q"], fb)[1:])
                 for f, fb in FB.items()}
            out["zoo8_vs_zoo8orig"][nm] = r
            print(L.fmt(nm + " vs z8orig", r), flush=True)
    elif a.part == "b":
        run_shrink(FB, "orig", ref_sse, out)
    elif a.part == "c":
        run_linear(FB, [f"c_{k}{r}" for k in ("add", "sep") for r in RANKS], ref_sse, out)
    else:
        for nm in a.combo:
            parts = nm.split("+")
            lin = "+".join(p for p in parts if not p.startswith("b")) or "orig"
            shr = [p for p in parts if p.startswith("b")]
            if shr:
                run_shrink(FB, lin, ref_sse, out)
            else:
                run_linear(FB, [lin], ref_sse, out)
    res = {"part": a.part, "ref": "C17b analog", "bar": {"gain": L.BAR, "p5": L.BAR_P5}, "checks": checks,
           "variants": out, "passing": [k for k, v in out.items() if isinstance(v, dict) and v.get("pass")],
           "minutes": (time.time() - t0) / 60, "max_rss_mb": Z.rss_mb()}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("passing:", res["passing"], f"done {res['minutes']:.1f} min, max RSS {res['max_rss_mb']:.0f} MB")
