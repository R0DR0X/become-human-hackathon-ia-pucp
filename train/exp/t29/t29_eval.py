"""T29: pre-registered fixed-weight blends with the hour-local ridge zoo (zoo8, train/exp/t29/zoo.py), judged on V1 (June)
and VM (May) with the T25 fitter against the C13h analog and the C14b analog.

Members per fold (validation predictions, RH clipped per member):
  ens   = t8_eval.BASE[fold] U-Net mean (ens20 analog)      FBn3  = fam_eval.member("FBn3", fold)
  zoo8  = out/t29/zoo8_{V1,VM}.npy (this task; NaN at unscored hours, which fold_stats never reads)
  AnEnR = out/t22a/AnEnR_{v1,vmfwd}_val.npy (VM: forward-chain pool, as the test; never AnEnR_vm_val.npy)
  LGBr  = out/t22b/LGBr_{v1,vm}_val.npy                     h00   = out/t25/H00_{V1,VM}_val.npy (00 UTC model)
  zoo8_t28 = out/t28/zoo8_{V1,VM}.npy (Fable's arrays; only for the reproduction rows "*_t28zoo")

  final(h != 00) = w . P          final(00 UTC) = alpha_v * h00 + (1 - alpha_v) * w . P          (then RH clip)
alpha = the C13h build alphas (out/t25/t25_eval_v2_coef.npz 'C13h|fitV1': RH 0.5615, T 0.9740, U 0.9719, V 0.9602),
the same on both folds, so nothing is fitted on the folds.  Pre-registered member weights on [ens, FBn3, zoo8, AnEnR, LGBr]:
  C13h_analog [0.80, 0.20, 0, 0, 0]        C14b_analog [0.70, 0, 0, 0.20, 0.10]
  C15a [0.60, 0, 0.40, 0, 0]   C15b [0.70, 0, 0.30, 0, 0]   C15c [0.55, 0, 0.35, 0, 0.10]   C15d [0.50, 0, 0.30, 0.10, 0.10]
Per combination and fold: score, r = RMSE / C per variable, gain vs C13h analog and vs C14b analog, paired day bootstrap
(10 days without replacement, 1e4 draws, seed 0) vs both, gains per 5-day block, 00 UTC / other-hours split of the gain.
Pass bar (T29): gain vs the C13h analog >= +0.006 on both folds and bootstrap p5 > +0.003 on both folds.
Checks: C13h / C14b analogs reproduce t22d_eval.json (fixed protocol); Gram vs a materialized prediction for C15c.

  python train/exp/t29/t29_eval.py --json train/exp/out/t29/t29_eval.json
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "fam2"),
                os.path.join(HERE, "..", "t25")]
import numpy as np
from common import load, splits, hours, score
from t8_eval import BASE, mean_of
from fam_eval import member
import fitter as F

OUTD = os.path.normpath(os.path.join(HERE, "..", "out"))
FOLDS = ("V1", "VM")
NAMES = ["ens", "FBn3", "zoo8", "AnEnR", "LGBr", "zoo8_t28"]
COMBOS = {"C13h_analog": [0.80, 0.20, 0, 0, 0, 0], "C14b_analog": [0.70, 0, 0, 0.20, 0.10, 0],
          "C15a": [0.60, 0, 0.40, 0, 0, 0], "C15b": [0.70, 0, 0.30, 0, 0, 0],
          "C15c": [0.55, 0, 0.35, 0, 0.10, 0], "C15d": [0.50, 0, 0.30, 0.10, 0.10, 0],
          "C15a_t28zoo": [0.60, 0, 0, 0, 0, 0.40], "C15c_t28zoo": [0.55, 0, 0, 0, 0.10, 0.35]}
CANDS = ("C15a", "C15b", "C15c", "C15d")
BAR, BAR_P5 = 0.006, 0.003
FABLE = {"C15a": {"V1": 0.0099, "VM": 0.0126}, "C15c": {"V1": 0.0098, "VM": 0.0141}}


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def clipped(p):
    P = np.load(p).astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def hybrid(C_a, C_b):
    """00 UTC row of C_a, other hours of C_b."""
    C = C_b.copy()
    C[0] = C_a[0]
    return C


def blocks(sse, nd, days, size=5):
    """Official score per block of `size` consecutive validation days from per-day SSE (D, 4) and counts (D,)."""
    out = []
    for a in range(0, len(days), size):
        s, n = sse[a:a + size].sum(0), nd[a:a + size].sum()
        out.append((days[a], days[min(a + size, len(days)) - 1], 1 - float((np.sqrt(s / n) / F.CNORM).mean())))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    COEF_NPZ = a.json.replace(".json", "_coef.npz")
    assert not os.path.exists(a.json) and not os.path.exists(COEF_NPZ), f"{a.json} exists"
    t0 = time.time()
    A13 = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    ST, alone, gram_check = {}, {}, {}
    G_, N_ = None, None
    COEF = {}
    for k, w in COMBOS.items():                  # nothing fitted: fixed weights and fixed alphas
        Gz, Nz = np.zeros((8, 4, len(NAMES) + 1, len(NAMES) + 1)), 1.0
        Cf, _ = F.fit_coef(Gz, Nz, len(NAMES), True, "shared", alpha=tuple(A13), w_fixed=w)
        assert np.allclose(Cf.sum(-1), 1) and np.allclose(Cf[1:, :, :-1], w) and np.allclose(Cf[0, :, -1], A13)
        COEF[k] = Cf
    for fold in FOLDS:
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        tag = fold.lower()
        Ps = [mean_of(BASE[fold]), member("FBn3", fold)[0], clipped(f"{OUTD}/t29/zoo8_{fold}.npy"),
              clipped(f"{OUTD}/t22a/AnEnR_{'v1' if fold == 'V1' else 'vmfwd'}_val.npy"),
              clipped(f"{OUTD}/t22b/LGBr_{tag}_val.npy"), clipped(f"{OUTD}/t28/zoo8_{fold}.npy")]
        H0 = np.load(f"{OUTD}/t25/H00_{fold}_val.npy").astype(np.float32)
        ms, m0 = hours(tv) % 3 == 0, hours(tv) == 0
        for P in Ps + [H0]:
            assert P.shape == Yv.shape, (fold, P.shape, Yv.shape)
        assert np.isfinite(H0[m0]).all() and all(np.isfinite(P[ms]).all() for P in Ps)
        ST[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        alone[fold] = {n: score(P, Yv, tv)[0] for n, P in zip(NAMES, Ps)}
        # materialized check of C15c
        w = np.array(COMBOS["C15c"], np.float32)
        B = sum(w[i] * Ps[i] for i in range(len(Ps)) if w[i] > 0)
        Q = B.copy()
        Q[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * B[m0]
        gram_check[fold] = {"gram": F.evaluate(ST[fold], COEF["C15c"])[0], "direct": score(Q, Yv, tv)[0]}
        assert abs(gram_check[fold]["gram"] - gram_check[fold]["direct"]) < 2e-6, gram_check[fold]
        del Ps, H0, B, Q
        print(fold, "stats done", f"{time.time() - t0:.0f}s rss {rss_mb():.0f} MB", flush=True)

    nd = {f: ST[f]["n"].sum(1) for f in FOLDS}
    EV = {f: {k: F.evaluate(ST[f], COEF[k]) for k in COMBOS} for f in FOLDS}
    rows = []
    for k in COMBOS:
        o = {"name": k, "w_" + "_".join(NAMES): COMBOS[k], "alpha00_RH_T_U_V": A13.round(4).tolist()}
        for f in FOLDS:
            s, r, sse, _ = EV[f][k]
            p = {"score": s, "r_RH_T_U_V": r.round(5).tolist()}
            for ref in ("C13h_analog", "C14b_analog"):
                sr, rr, sser, _ = EV[f][ref]
                tag = ref.split("_")[0]
                p[f"gain_vs_{tag}"] = s - sr
                p[f"dr_vs_{tag}"] = (r - rr).round(5).tolist()
                if k != ref:
                    p[f"boot_vs_{tag}"] = F.paired_day_bootstrap(sse, sser, nd[f], k=10, draws=10000, seed=0)
                    p[f"blocks_vs_{tag}"] = [(b0, b1, round(x - y, 5)) for (b0, b1, x), (_, _, y)
                                             in zip(blocks(sse, nd[f], ST[f]["days"]), blocks(sser, nd[f], ST[f]["days"]))]
            Ch = COEF["C13h_analog"]
            sh = EV[f]["C13h_analog"][0]
            p["gain_vs_C13h_00UTC_only"] = F.evaluate(ST[f], hybrid(COEF[k], Ch))[0] - sh
            p["gain_vs_C13h_other_hours_only"] = F.evaluate(ST[f], hybrid(Ch, COEF[k]))[0] - sh
            o[f] = p
        if k != "C13h_analog":
            o["pass"] = bool(all(o[f]["gain_vs_C13h"] >= BAR and o[f]["boot_vs_C13h"]["p5"] > BAR_P5 for f in FOLDS))
        rows.append(o)

    t22d = {o["name"]: o["fixed"] for o in json.load(open(f"{OUTD}/t22d/t22d_eval.json"))["rows"]}
    R = {o["name"]: o for o in rows}
    checks = {"C13h_analog_vs_t22d": {f: R["C13h_analog"][f]["score"] - t22d["C13h_analog"][f]["score"] for f in FOLDS},
              "C14b_analog_vs_t22d": {f: R["C14b_analog"][f]["score"] - t22d["C14b"][f]["score"] for f in FOLDS},
              "gram_vs_direct_C15c": gram_check,
              "zoo8_t29_minus_t28_gain": {k: {f: R[k][f]["gain_vs_C13h"] - R[k + "_t28zoo"][f]["gain_vs_C13h"]
                                              for f in FOLDS} for k in ("C15a", "C15c")},
              "fable_expected_gain_vs_C13h": FABLE}
    checks["ok"] = {"C13h": all(abs(v) < 2e-6 for v in checks["C13h_analog_vs_t22d"].values()),
                    "C14b": all(abs(v) < 2e-6 for v in checks["C14b_analog_vs_t22d"].values()),
                    "zoo8_vs_t28": all(abs(v) < 2e-5 for x in checks["zoo8_t29_minus_t28_gain"].values()
                                       for v in x.values()),
                    "fable_within_1e-4": all(abs(R[k][f]["gain_vs_C13h"] - FABLE[k][f]) < 1e-4
                                             for k in FABLE for f in FOLDS)}
    res = {"names": NAMES, "bar": {"gain": BAR, "p5": BAR_P5}, "checks": checks, "alone": alone, "rows": rows,
           "passing": [k for k in CANDS if R[k]["pass"]], "minutes": (time.time() - t0) / 60, "max_rss_mb": rss_mb()}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    np.savez(COEF_NPZ, **{f"{k}|C13halpha": COEF[k] for k in COMBOS})

    print("checks:", json.dumps(checks, default=float))
    print("alone:", {f: {n: round(v, 5) for n, v in alone[f].items()} for f in FOLDS})
    for o in rows:
        print(f"{o['name']:12s} " + " | ".join(
            f"{f} {o[f]['score']:.5f} vsC13h {o[f]['gain_vs_C13h']:+.5f} (00 {o[f]['gain_vs_C13h_00UTC_only']:+.5f}"
            f" oth {o[f]['gain_vs_C13h_other_hours_only']:+.5f}) vsC14b {o[f]['gain_vs_C14b']:+.5f} r {o[f]['r_RH_T_U_V']}"
            for f in FOLDS) + f" | pass {o.get('pass')}")
    for o in rows:
        for tag in ("C13h", "C14b"):
            if f"boot_vs_{tag}" in o["V1"]:
                print(f"  boot vs {tag} {o['name']:12s} " + " | ".join(
                    f"{f} mean {b['mean']:+.5f} p5 {b['p5']:+.5f} P>0 {b['P(diff>0)']:.3f}"
                    for f in FOLDS for b in [o[f][f"boot_vs_{tag}"]])
                      + "  blocks " + " | ".join(f"{f} " + " ".join(f"{x[2]:+.4f}" for x in o[f][f"blocks_vs_{tag}"])
                                                 for f in FOLDS))
    print("passing:", res["passing"])
    print(f"done {res['minutes']:.1f} min, max RSS {res['max_rss_mb']:.0f} MB")
