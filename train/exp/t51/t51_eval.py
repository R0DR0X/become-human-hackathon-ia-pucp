"""T51 evaluation (runs on the Colab VM, S25): the compact net N against the matched baseline Da, blended into the C17b
analog at equal member count, as T44 / T46 / T47 (train/exp/t46/t47_eval.py protocol).

Members per fold (scored validation rows):
  ens, zoo5, LGBr, h00 = pack_<fold>.npz from pack_eval.py (the T47 eval's member averaging, done on the PC)
  N    = 3-seed mean of out/t51/T51N_<fold>_s{0,1,2}   (compactnet.py)                                primary
  Da   = 3-seed mean of out/t46/T47Da_<fold>_s{0,1} (T47) + out/t51/T51Da_<fold>_s2 (same dualnet.py --single-head
         settings, seed 2, this session)                                                                matched baseline
  N_sK, Da_sK = single seeds (per-seed rows)
  final(h != 00) = W_v . P      final(00 UTC) = alpha_v * h00 + (1 - alpha_v) * W_v . P   (alpha = C13h build alphas)
C17b weights (T41) on [U-Net slot, zoo5, LGBr]: RH .55/.45/0, T .40/.45/.15, U .55/.30/.15, V .55/.35/.10.
  C17b_<Y>: the U-Net slot is 0.5 ens + 0.5 Y        C17b: the slot is ens alone (must reproduce T41: V1 0.49442,
  VM 0.44690)
Bar (pre-registered): C17b_N - C17b_Da >= +0.0015 on BOTH folds and paired day-bootstrap p5 > 0 on BOTH folds (10 days
without replacement, 1e4 draws, seed 0).
  python train/exp/t51/t51_eval.py --json out/t51/t51_eval.json [--outd out]
  python train/exp/t51/t51_eval.py --json <tmp>.json --self-test      (every N slot := Da: all bar gains exactly 0)
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25")]
import numpy as np
from common import load, splits, hours, score
import fitter as F

FOLDS = ("V1", "VM")
SEEDS = (0, 1, 2)
PV = {"RH": (0.55, 0.45, 0.0), "T": (0.40, 0.45, 0.15), "U": (0.55, 0.30, 0.15), "V": (0.55, 0.35, 0.10)}
BAR, BAR_P5 = 0.0015, 0.0
SLOT = ["Da", "N", *[f"{y}_s{k}" for y in ("Da", "N") for k in SEEDS]]
NAMES = ["ens", *SLOT, "zoo5", "LGBr"]


def W_of(slot):
    W = np.zeros((4, len(NAMES)))
    for v, (e, z, l) in enumerate(PV.values()):
        for n, s in slot.items():
            W[v, NAMES.index(n)] += e * s
        W[v, NAMES.index("zoo5")], W[v, NAMES.index("LGBr")] = z, l
    return W


def one_hot(n):
    W = np.zeros((4, len(NAMES)))
    W[:, NAMES.index(n)] = 1
    return W


def coef(W, alpha):
    W, alpha = np.asarray(W, float), np.asarray(alpha, float)
    assert W.shape == (4, len(NAMES)) and np.allclose(W.sum(1), 1)
    Cf = np.zeros((8, 4, len(NAMES) + 1))
    Cf[:, :, :-1] = W[None]
    Cf[0, :, :-1] *= (1 - alpha)[:, None]
    Cf[0, :, -1] = alpha
    return Cf


def hybrid(C_a, C_b):
    Cf = C_b.copy()
    Cf[0] = C_a[0]
    return Cf


def blocks(sse, nd, days, size=5):
    out = []
    for a in range(0, len(days), size):
        s, n = sse[a:a + size].sum(0), nd[a:a + size].sum()
        out.append((days[a], days[min(a + size, len(days)) - 1], 1 - float((np.sqrt(s / n) / F.CNORM).mean())))
    return out


def run_path(outd, y, fold, k):
    f = fold.lower()
    if y == "N":
        return f"{outd}/t51/T51N_{f}_s{k}"
    return f"{outd}/t46/T47Da_{f}_s{k}" if k in (0, 1) else f"{outd}/t51/T51Da_{f}_s{k}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--outd", default="out")
    ap.add_argument("--self-test", action="store_true", help="every N slot := Da (bar gains must be 0)")
    a = ap.parse_args()
    assert not os.path.exists(a.json), f"{a.json} exists"
    t0 = time.time()
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    del d
    ST, runs, check, COEF, A13 = {}, [], {}, {}, None
    for fold in FOLDS:
        pk = np.load(f"{a.outd}/t51pack/pack_{fold}.npz")
        _, va = splits(t)[fold]
        ms = hours(t[va]) % 3 == 0
        tv, Yv = t[va][ms], Y[va][ms]
        assert (pk["t"] == tv).all(), fold
        m0 = hours(tv) == 0
        A13 = pk["a13"] if A13 is None else A13
        assert np.allclose(A13, pk["a13"])
        H0 = np.full(Yv.shape, np.nan, np.float32)
        H0[m0] = pk["h00"]
        ens, z5, lg = pk["ens"], pk["z5"], pk["lg"].astype(np.float32)
        slot, seeds = {}, {}
        for y in ("Da", "N"):
            Ps = []
            for k in SEEDS:
                yy = "Da" if a.self_test else y
                path = run_path(a.outd, yy, fold, k)
                P = np.load(path + "_val_scored.npy").astype(np.float32)
                j = json.load(open(path + ".json"))
                assert j["args"]["split"] == fold and j["args"]["seed"] == k and j["args"]["epochs"] == 40, (y, fold, k)
                if yy == "Da":
                    assert j["args"].get("single_head") is True and j["args"]["width"] == 64 and j["args"]["lr"] == 1e-3
                else:
                    assert j["model"] == "T51 compactnet" and j["args"]["split"] == fold
                Q = P.copy()
                Q[..., 0] = np.clip(Q[..., 0], 0, 100)
                slot[f"{y}_s{k}"] = Q
                Ps.append(P)
                Q0 = Q.copy()
                Q0[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Q[m0]
                s_plain, r_plain = score(Q, Yv, tv)
                runs.append({"slot": y, "run": j["name"], "fold": fold, "seed": k, "val_score_json": j.get("val_score"),
                             "score_plain": s_plain, "rmse_plain": {v: float(x) for v, x in r_plain.items()},
                             "score_h00": score(Q0, Yv, tv)[0], "minutes": j["minutes"], "params": j.get("params"),
                             "base_val_score": j.get("base_val_score")})
            P = sum(Ps) / np.float32(len(Ps))
            P[..., 0] = np.clip(P[..., 0], 0, 100)
            slot[y] = P
        Ps = [ens, *[slot[y] for y in SLOT], z5, lg]
        for P in Ps:
            assert P.shape == Yv.shape and np.isfinite(P).all(), (fold, P.shape)
        ST[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        if not COEF:
            COEF["C17b"] = coef(W_of({"ens": 1.0}), A13)
            for y in SLOT:
                COEF[f"C17b_{y}"] = coef(W_of({"ens": 0.5, y: 0.5}), A13)
                COEF[f"{y}_alone"] = coef(one_hot(y), np.zeros(4))
                COEF[f"{y}_h00"] = coef(one_hot(y), A13)
        W = W_of({"ens": 0.5, "N": 0.5})                       # materialized check of one blended row
        Bl = sum(Ps[i] * W[:, i].astype(np.float32) for i in range(len(Ps)) if W[:, i].any())
        Q = Bl.copy()
        Q[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Bl[m0]
        check[fold] = {"gram_C17b_N": F.evaluate(ST[fold], COEF["C17b_N"])[0], "direct_C17b_N": score(Q, Yv, tv)[0],
                       "C17b_vs_T41": F.evaluate(ST[fold], COEF["C17b"])[0] - float(pk["t41"])}
        assert abs(check[fold]["gram_C17b_N"] - check[fold]["direct_C17b_N"]) < 2e-6, check[fold]
        assert abs(check[fold]["C17b_vs_T41"]) < 1e-5, check[fold]
        print(fold, "stats done", f"{time.time() - t0:.0f}s", flush=True)

    nd = {f: ST[f]["n"].sum(1) for f in FOLDS}
    EV = {f: {k: F.evaluate(ST[f], Cf) for k, Cf in COEF.items()} for f in FOLDS}
    rows = {k: {f: {"score": EV[f][k][0], "r_RH_T_U_V": EV[f][k][1].round(5).tolist()} for f in FOLDS} for k in COEF}

    def gain(x, y):
        out = {}
        for f in FOLDS:
            sx, rx, ssx, _ = EV[f][x]
            sy, ry, ssy, _ = EV[f][y]
            out[f] = {"gain": sx - sy, "dr_RH_T_U_V": (rx - ry).round(5).tolist(),
                      "boot": F.paired_day_bootstrap(ssx, ssy, nd[f], k=10, draws=10000, seed=0),
                      "blocks": [(b0, b1, round(p - q, 5)) for (b0, b1, p), (_, _, q)
                                 in zip(blocks(ssx, nd[f], ST[f]["days"]), blocks(ssy, nd[f], ST[f]["days"]))],
                      "gain_00UTC_only": F.evaluate(ST[f], hybrid(COEF[x], COEF[y]))[0] - sy,
                      "gain_other_hours_only": F.evaluate(ST[f], hybrid(COEF[y], COEF[x]))[0] - sy}
        return out

    gains = {"C17b_N - C17b_Da (bar)": gain("C17b_N", "C17b_Da"),
             "N_alone - Da_alone": gain("N_alone", "Da_alone"),
             "N_h00 - Da_h00": gain("N_h00", "Da_h00"),
             "C17b_Da - C17b (half of ens20 replaced by Da)": gain("C17b_Da", "C17b"),
             "C17b_N - C17b (half of ens20 replaced by N)": gain("C17b_N", "C17b")}
    for k in SEEDS:
        gains[f"C17b_N_s{k} - C17b_Da_s{k} (per seed)"] = gain(f"C17b_N_s{k}", f"C17b_Da_s{k}")
    g = gains["C17b_N - C17b_Da (bar)"]
    verdict = {"gain_V1": g["V1"]["gain"], "gain_VM": g["VM"]["gain"], "p5_V1": g["V1"]["boot"]["p5"],
               "p5_VM": g["VM"]["boot"]["p5"]}
    verdict["pass"] = bool(verdict["gain_V1"] >= BAR and verdict["gain_VM"] >= BAR and verdict["p5_V1"] > BAR_P5
                           and verdict["p5_VM"] > BAR_P5)
    res = {"self_test": a.self_test, "names": NAMES, "weights_C17b_slot_zoo5_LGBr": PV,
           "alpha00_RH_T_U_V": np.asarray(A13).round(4).tolist(), "bar": {"gain": BAR, "p5": BAR_P5}, "checks": check,
           "runs": runs, "rows": rows, "gains": gains, "verdict": verdict, "minutes": (time.time() - t0) / 60,
           "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("checks:", json.dumps(check, default=float))
    for r in runs:
        print(f"  {r['slot']:3s} {r['run']:16s} {r['fold']} s{r['seed']} plain {r['score_plain']:.5f} +h00 "
              f"{r['score_h00']:.5f} rmse {r['rmse_plain']} base {r['base_val_score']} {r['minutes']:.1f} min")
    for k in COEF:
        print(f"{k:12s} " + " | ".join(f"{f} {rows[k][f]['score']:.5f} r {rows[k][f]['r_RH_T_U_V']}" for f in FOLDS))
    for name, gg in gains.items():
        print(f"{name:46s} " + " | ".join(
            f"{f} {gg[f]['gain']:+.5f} (p5 {gg[f]['boot']['p5']:+.5f}, P>0 {gg[f]['boot']['P(diff>0)']:.2f}; 00 "
            f"{gg[f]['gain_00UTC_only']:+.5f} oth {gg[f]['gain_other_hours_only']:+.5f}) dr {gg[f]['dr_RH_T_U_V']}"
            for f in FOLDS))
        print(" " * 47 + "blocks " + " | ".join(f"{f} " + " ".join(f"{b[2]:+.4f}" for b in gg[f]["blocks"]) for f in FOLDS))
    print("verdict:", json.dumps(verdict), flush=True)
    print("EVALDONE", flush=True)
