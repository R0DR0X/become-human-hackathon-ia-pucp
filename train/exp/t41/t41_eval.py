"""T41: C17b (T39 lever 1) = per-variable fixed weights on [ens20, zoo5, LGBr] + the 00 UTC model, judged on V1 (June)
and VM (May) with the T25 fitter (exact Gram scores) against the C15c analog; C17a (same weights with zoo8) is the control.

Members per fold (validation predictions, RH clipped per member; same loaders as train/exp/t29/t29_eval.py):
  ens  = t8_eval.BASE[fold] U-Net mean            zoo8 = out/t29/zoo8_{V1,VM}.npy
  zoo5 = equal mean of out/t29/m_{HLc5,HLd_tau30,HLg_lag6,GLtau30,HLf_lag0}_{fold}.npy (float32), RH clipped
  LGBr = out/t22b/LGBr_{v1,vm}_val.npy            h00  = out/t25/H00_{V1,VM}_val.npy (00 UTC model)

  final(h != 00) = W_v . P        final(00 UTC) = alpha_v * h00 + (1 - alpha_v) * W_v . P        (then RH clip)
alpha = the C13h build alphas (t25_eval_v2_coef.npz 'C13h|fitV1': RH 0.5615, T 0.9740, U 0.9719, V 0.9602).
Pre-registered weights W_v on [ens, zoo8, zoo5, LGBr] (nothing fitted on the folds):
  C15c_analog  all variables 0.55 / 0.35 / 0 / 0.10
  C17a         RH 0.55/0.45/0/0, T 0.40/0.45/0/0.15, U 0.55/0.30/0/0.15, V 0.55/0.35/0/0.10   (zoo8, control)
  C17b         the same weights with zoo5 in place of zoo8
  C15c_zoo5    diagnostic: shared C15c weights with zoo5
Per combination and fold: score, r = RMSE / C per variable, gain vs the C15c analog (total, 00 UTC only, other hours
only), paired day bootstrap (10 days without replacement, 1e4 draws, seed 0), gains per 5-day block.
Pass bar (T41): gain vs the C15c analog >= +0.001 on both folds and bootstrap p5 > 0 on both folds.
Checks: the C15c analog reproduces out/t29/t29_eval.json (C15c score, < 2e-6); Gram vs a materialized C17b prediction.

  OPENBLAS_NUM_THREADS=2 .venv/bin/python train/exp/t41/t41_eval.py --json train/exp/out/t41/t41_eval.json
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25")]
import numpy as np
from common import load, splits, hours, score
from t8_eval import BASE, mean_of
import fitter as F

OUTD = os.path.normpath(os.path.join(HERE, "..", "out"))
FOLDS = ("V1", "VM")
NAMES = ["ens", "zoo8", "zoo5", "LGBr"]
Z5 = ["HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"]
PV = {"RH": (0.55, 0.45, 0.0), "T": (0.40, 0.45, 0.15), "U": (0.55, 0.30, 0.15), "V": (0.55, 0.35, 0.10)}  # ens, zoo, LGBr
COMBOS = {"C15c_analog": [[0.55, 0.35, 0.0, 0.10]] * 4,
          "C17a": [[e, z, 0.0, l] for e, z, l in PV.values()],
          "C17b": [[e, 0.0, z, l] for e, z, l in PV.values()],
          "C15c_zoo5": [[0.55, 0.0, 0.35, 0.10]] * 4}
REF = "C15c_analog"
CANDS = ("C17b", "C17a")
BAR, BAR_P5 = 0.001, 0.0
T39 = {"C17b": {"V1": 0.49442, "VM": 0.44690}}


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def clipped(p):
    P = np.load(p).astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def zoo5(fold):
    P = sum(np.load(f"{OUTD}/t29/m_{n}_{fold}.npy").astype(np.float32) for n in Z5) / np.float32(5)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def coef(W, alpha):
    """Coefficients (8, 4, M + 1) on [members..., h00] from per-variable weights W (4, M) and alphas (4,)."""
    W, alpha = np.asarray(W, float), np.asarray(alpha, float)
    assert W.shape == (4, len(NAMES)) and np.allclose(W.sum(1), 1)
    C = np.zeros((8, 4, len(NAMES) + 1))
    C[:, :, :-1] = W[None]
    C[0, :, :-1] *= (1 - alpha)[:, None]
    C[0, :, -1] = alpha
    return C


def hybrid(C_a, C_b):
    """00 UTC row of C_a, other hours of C_b."""
    C = C_b.copy()
    C[0] = C_a[0]
    return C


def blocks(sse, nd, days, size=5):
    out = []
    for a in range(0, len(days), size):
        s, n = sse[a:a + size].sum(0), nd[a:a + size].sum()
        out.append((days[a], days[min(a + size, len(days)) - 1], 1 - float((np.sqrt(s / n) / F.CNORM).mean())))
    return out


def materialize(Ps, H0, C, m0):
    """Direct prediction from coefficients C (8, 4, M+1); returns (unclipped, RH-clipped)."""
    W = C[1, :, :-1].astype(np.float32)
    B = sum(Ps[i] * W[:, i] for i in range(len(Ps)) if W[:, i].any())
    a = C[0, :, -1].astype(np.float32)
    W0 = (C[0, :, :-1] / (1 - C[0, :, -1])[:, None]).astype(np.float32)
    B0 = sum(Ps[i][m0] * W0[:, i] for i in range(len(Ps)) if W0[:, i].any())
    Q = B.copy()
    Q[m0] = a * H0[m0] + (1 - a) * B0
    Qc = Q.copy()
    Qc[..., 0] = np.clip(Qc[..., 0], 0, 100)
    return Q, Qc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    COEF_NPZ = a.json.replace(".json", "_coef.npz")
    assert not os.path.exists(a.json) and not os.path.exists(COEF_NPZ), f"{a.json} exists"
    t0 = time.time()
    A13 = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    COEF = {k: coef(w, A13) for k, w in COMBOS.items()}
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    ST, alone, direct = {}, {}, {}
    for fold in FOLDS:
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        tag = fold.lower()
        Ps = [mean_of(BASE[fold]), clipped(f"{OUTD}/t29/zoo8_{fold}.npy"), zoo5(fold),
              clipped(f"{OUTD}/t22b/LGBr_{tag}_val.npy")]
        H0 = np.load(f"{OUTD}/t25/H00_{fold}_val.npy").astype(np.float32)
        ms, m0 = hours(tv) % 3 == 0, hours(tv) == 0
        for P in Ps + [H0]:
            assert P.shape == Yv.shape, (fold, P.shape, Yv.shape)
        assert np.isfinite(H0[m0]).all() and all(np.isfinite(P[ms]).all() for P in Ps)
        ST[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        alone[fold] = {n: score(P, Yv, tv)[0] for n, P in zip(NAMES, Ps)}
        direct[fold] = {}
        for k in ("C17b", REF):
            Q, Qc = materialize(Ps, H0, COEF[k], m0)
            direct[fold][k] = {"gram": F.evaluate(ST[fold], COEF[k])[0], "direct": score(Q, Yv, tv)[0],
                               "direct_RH_clipped": score(Qc, Yv, tv)[0]}
            assert abs(direct[fold][k]["gram"] - direct[fold][k]["direct"]) < 2e-6, (fold, k, direct[fold][k])
            del Q, Qc
        del Ps, H0
        print(fold, "stats done", f"{time.time() - t0:.0f}s rss {rss_mb():.0f} MB", flush=True)

    nd = {f: ST[f]["n"].sum(1) for f in FOLDS}
    EV = {f: {k: F.evaluate(ST[f], COEF[k]) for k in COMBOS} for f in FOLDS}
    rows = []
    for k in COMBOS:
        o = {"name": k, "W_var_x_" + "_".join(NAMES): COMBOS[k], "alpha00_RH_T_U_V": A13.round(4).tolist()}
        for f in FOLDS:
            s, r, sse, _ = EV[f][k]
            sr, rr, sser, _ = EV[f][REF]
            p = {"score": s, "r_RH_T_U_V": r.round(5).tolist(), "gain_vs_C15c": s - sr,
                 "dr_vs_C15c": (r - rr).round(5).tolist()}
            if k != REF:
                p["boot_vs_C15c"] = F.paired_day_bootstrap(sse, sser, nd[f], k=10, draws=10000, seed=0)
                p["blocks_vs_C15c"] = [(b0, b1, round(x - y, 5)) for (b0, b1, x), (_, _, y)
                                       in zip(blocks(sse, nd[f], ST[f]["days"]), blocks(sser, nd[f], ST[f]["days"]))]
                p["gain_vs_C15c_00UTC_only"] = F.evaluate(ST[f], hybrid(COEF[k], COEF[REF]))[0] - sr
                p["gain_vs_C15c_other_hours_only"] = F.evaluate(ST[f], hybrid(COEF[REF], COEF[k]))[0] - sr
            o[f] = p
        if k in CANDS:
            o["pass"] = bool(all(o[f]["gain_vs_C15c"] >= BAR and o[f]["boot_vs_C15c"]["p5"] > BAR_P5 for f in FOLDS))
        rows.append(o)
    R = {o["name"]: o for o in rows}
    t29 = {o["name"]: o for o in json.load(open(f"{OUTD}/t29/t29_eval.json"))["rows"]}
    checks = {"C15c_analog_vs_t29": {f: R[REF][f]["score"] - t29["C15c"][f]["score"] for f in FOLDS},
              "C17b_vs_T39_expected": {f: R["C17b"][f]["score"] - T39["C17b"][f] for f in FOLDS},
              "gram_vs_direct": direct}
    checks["ok"] = {"C15c_analog": all(abs(v) < 2e-6 for v in checks["C15c_analog_vs_t29"].values()),
                    "C17b_T39_within_1e-5": all(abs(v) < 1e-5 for v in checks["C17b_vs_T39_expected"].values())}
    assert checks["ok"]["C15c_analog"], checks
    res = {"names": NAMES, "zoo5": Z5, "bar": {"gain": BAR, "p5": BAR_P5}, "ref": REF, "checks": checks,
           "alone": alone, "rows": rows, "passing": [k for k in CANDS if R[k]["pass"]],
           "minutes": (time.time() - t0) / 60, "max_rss_mb": rss_mb()}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    np.savez(COEF_NPZ, **{f"{k}|C13halpha": COEF[k] for k in COMBOS})

    print("checks:", json.dumps(checks, default=float))
    print("alone:", {f: {n: round(v, 5) for n, v in alone[f].items()} for f in FOLDS})
    for o in rows:
        print(f"{o['name']:12s} " + " | ".join(
            f"{f} {o[f]['score']:.5f} vsC15c {o[f]['gain_vs_C15c']:+.5f} r {o[f]['r_RH_T_U_V']} dr {o[f]['dr_vs_C15c']}"
            for f in FOLDS) + f" | pass {o.get('pass')}")
    for o in rows:
        if "boot_vs_C15c" in o["V1"]:
            print(f"  {o['name']:12s} " + " | ".join(
                f"{f} 00 {o[f]['gain_vs_C15c_00UTC_only']:+.5f} oth {o[f]['gain_vs_C15c_other_hours_only']:+.5f} "
                f"boot mean {b['mean']:+.5f} p5 {b['p5']:+.5f} P>0 {b['P(diff>0)']:.3f}"
                for f in FOLDS for b in [o[f]["boot_vs_C15c"]])
                  + "  blocks " + " | ".join(f"{f} " + " ".join(f"{x[2]:+.4f}" for x in o[f]["blocks_vs_C15c"])
                                             for f in FOLDS))
    print("passing:", res["passing"])
    print(f"done {res['minutes']:.1f} min, max RSS {res['max_rss_mb']:.0f} MB")
