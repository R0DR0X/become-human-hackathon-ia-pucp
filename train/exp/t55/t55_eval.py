"""T55 evaluation (runs in the private Kaggle kernel, S25): each lever against the MATCHED Da baseline trained in the
same kernel under the same seeds, blended into the C17b analog at equal member count (train/exp/t51/t51_eval.py /
T47 protocol), judged by the L94 rule.

Members per fold (scored validation rows):
  ens, zoo5, LGBr, h00 = pack_<fold>.npz (train/exp/t55/pack_eval.py; private dataset bh-t55-pack)
  Da = mean over seeds of T55Da_<fold>_s<k>  (dualnet55.py --mode spec: the epoch-40 joint readout)   matched baseline
  G  = mean over seeds of T55G_<fold>_s<k>   (lever b: RH / T / U+V specialists)
  PF = mean over seeds of T55PF_<fold>_s<k>  (lever a: perfect-framework pretraining + GFS fine-tune)
  J  = mean over seeds of T55J_<fold>_s<k>   (diagnostic control: joint fine-tune with the difference loss)
  final(h != 00) = W_v . P      final(00 UTC) = alpha_v * h00 + (1 - alpha_v) * W_v . P   (C13h alphas)
C17b weights (T41) on [U-Net slot, zoo5, LGBr]: RH .55/.45/0, T .40/.45/.15, U .55/.30/.15, V .55/.35/.10.
  C17b_<Y>: the U-Net slot is 0.5 ens + 0.5 Y        C17b: the slot is ens alone (must reproduce T41)
L94 rule (pre-registered) on C17b_<lever> - C17b_Da: V1 gain >= +0.0015, V1 paired day-bootstrap p5 > 0 (10 days without
replacement, 1e4 draws, seed 0), >= 5 of the 6 V1 five-day blocks positive; VM only a veto (fail if VM gain < -0.0015).
  python train/exp/t55/t55_eval.py --json out/t55_eval.json --outd out --pack <dir with pack_V1.npz>
  python train/exp/t55/t55_eval.py ... --self-test      (every lever slot := Da: all lever gains exactly 0)
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25")]
import numpy as np
from common import load, splits, hours, score
import fitter as F

FOLDS = ("V1", "VM")
PV = {"RH": (0.55, 0.45, 0.0), "T": (0.40, 0.45, 0.15), "U": (0.55, 0.30, 0.15), "V": (0.55, 0.35, 0.10)}
GAIN, P5, MIN_BLOCKS, VETO = 0.0015, 0.0, 5, -0.0015
LEVERS = ("G", "PF")
YS = ("Da", "G", "PF", "J")


def blocks(sse, nd, days, size=5):
    out = []
    for a in range(0, len(days), size):
        s, n = sse[a:a + size].sum(0), nd[a:a + size].sum()
        out.append((days[a], days[min(a + size, len(days)) - 1], 1 - float((np.sqrt(s / n) / F.CNORM).mean())))
    return out


def coef(W, alpha):
    W, alpha = np.asarray(W, float), np.asarray(alpha, float)
    assert np.allclose(W.sum(1), 1)
    Cf = np.zeros((8, 4, W.shape[1] + 1))
    Cf[:, :, :-1] = W[None]
    Cf[0, :, :-1] *= (1 - alpha)[:, None]
    Cf[0, :, -1] = alpha
    return Cf


def l94(g):
    v1, vm = g["V1"], g["VM"]
    pos = sum(b[2] > 0 for b in v1["blocks"])
    out = {"V1_gain": v1["gain"], "V1_p5": v1["boot"]["p5"], "V1_blocks_positive": pos, "V1_blocks": len(v1["blocks"]),
           "VM_gain": vm["gain"], "VM_p5": vm["boot"]["p5"]}
    out["pass"] = bool(v1["gain"] >= GAIN and v1["boot"]["p5"] > P5 and pos >= MIN_BLOCKS and vm["gain"] >= VETO)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--outd", required=True, help="dir with the T55*_val_scored.npy / .json runs")
    ap.add_argument("--pack", required=True, help="dir with pack_V1.npz, pack_VM.npz")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="accept smoke runs (no epoch / row checks)")
    a = ap.parse_args()
    assert not os.path.exists(a.json), f"{a.json} exists"
    SEEDS = [int(s) for s in a.seeds.split(",")]
    t0 = time.time()
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    del d
    ys = [y for y in YS if all(os.path.exists(f"{a.outd}/T55{y}_{f.lower()}_s{k}.json") for f in FOLDS for k in SEEDS)]
    assert "Da" in ys, "matched Da runs missing"
    SLOT = [*ys, *[f"{y}_s{k}" for y in ys for k in SEEDS]]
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

    def hybrid(C_a, C_b):
        Cf = C_b.copy()
        Cf[0] = C_a[0]
        return Cf

    ST, runs, check, COEF, A13 = {}, [], {}, {}, None
    for fold in FOLDS:
        pk = np.load(f"{a.pack}/pack_{fold}.npz")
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
        slot = {}
        for y in ys:
            Ps = []
            for k in SEEDS:
                yy = "Da" if a.self_test else y
                path = f"{a.outd}/T55{yy}_{fold.lower()}_s{k}"
                P = np.load(path + "_val_scored.npy").astype(np.float32)
                j = json.load(open(path + ".json"))
                assert j["args"]["split"] == fold and j["args"]["seed"] == k and j["slot"] == yy, (y, fold, k)
                if not a.smoke:
                    assert j["args"]["max_train"] == 0 and j["args"]["width"] == 64 and j["args"]["lr"] == 1e-3
                    ep = j["args"]["epochs"] if yy in ("Da", "G", "J") else j["args"]["pre_epochs"] + j["args"]["ft_epochs"]
                    assert ep == 40, (y, ep)
                Q = P.copy()
                Q[..., 0] = np.clip(Q[..., 0], 0, 100)
                slot[f"{y}_s{k}"] = Q
                Ps.append(P)
                Q0 = Q.copy()
                Q0[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Q[m0]
                s_plain, r_plain = score(Q, Yv, tv)
                runs.append({"slot": y, "run": j["name"], "fold": fold, "seed": k, "val_score_json": j.get("val_score"),
                             "score_plain": s_plain, "rmse_plain": {v: float(x) for v, x in r_plain.items()},
                             "score_h00": score(Q0, Yv, tv)[0], "minutes": j["minutes"],
                             **{x: j[x] for x in ("oracle_val_score", "zeroshot_val_score", "snapshot_val_score",
                                                  "specialist_val") if x in j}})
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
        yl = ys[-1]
        W = W_of({"ens": 0.5, yl: 0.5})                       # materialized check of one blended row
        Bl = sum(Ps[i] * W[:, i].astype(np.float32) for i in range(len(Ps)) if W[:, i].any())
        Q = Bl.copy()
        Q[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Bl[m0]
        check[fold] = {f"gram_C17b_{yl}": F.evaluate(ST[fold], COEF[f"C17b_{yl}"])[0], f"direct_C17b_{yl}": score(Q, Yv, tv)[0],
                       "C17b_vs_T41": F.evaluate(ST[fold], COEF["C17b"])[0] - float(pk["t41"])}
        assert abs(check[fold][f"gram_C17b_{yl}"] - check[fold][f"direct_C17b_{yl}"]) < 2e-6, check[fold]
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

    gains, verdict = {}, {}
    for y in [v for v in ys if v != "Da"]:
        tag = "bar" if y in LEVERS else "diagnostic"
        gains[f"C17b_{y} - C17b_Da ({tag})"] = gain(f"C17b_{y}", "C17b_Da")
        gains[f"{y}_alone - Da_alone"] = gain(f"{y}_alone", "Da_alone")
        gains[f"{y}_h00 - Da_h00"] = gain(f"{y}_h00", "Da_h00")
        for k in SEEDS:
            gains[f"C17b_{y}_s{k} - C17b_Da_s{k} (per seed)"] = gain(f"C17b_{y}_s{k}", f"C17b_Da_s{k}")
        verdict[y] = l94(gains[f"C17b_{y} - C17b_Da ({tag})"])
        verdict[y]["role"] = tag
        verdict[y]["per_seed_V1"] = [gains[f"C17b_{y}_s{k} - C17b_Da_s{k} (per seed)"]["V1"]["gain"] for k in SEEDS]
        verdict[y]["per_seed_VM"] = [gains[f"C17b_{y}_s{k} - C17b_Da_s{k} (per seed)"]["VM"]["gain"] for k in SEEDS]
    for y in ys:
        gains[f"C17b_{y} - C17b (half of ens20 replaced by {y})"] = gain(f"C17b_{y}", "C17b")
    res = {"self_test": a.self_test, "smoke": a.smoke, "seeds": SEEDS, "slots": ys, "names": NAMES,
           "weights_C17b_slot_zoo5_LGBr": PV, "alpha00_RH_T_U_V": np.asarray(A13).round(4).tolist(),
           "rule_L94": {"V1_gain": GAIN, "V1_p5": P5, "V1_min_blocks_positive": MIN_BLOCKS, "VM_veto": VETO},
           "checks": check, "runs": runs, "rows": rows, "gains": gains, "verdict": verdict,
           "minutes": (time.time() - t0) / 60, "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("checks:", json.dumps(check, default=float))
    for r in runs:
        extra = {k: r[k] for k in ("oracle_val_score", "zeroshot_val_score", "snapshot_val_score") if k in r}
        print(f"  {r['slot']:3s} {r['run']:18s} {r['fold']} s{r['seed']} plain {r['score_plain']:.5f} +h00 "
              f"{r['score_h00']:.5f} rmse {r['rmse_plain']} {r['minutes']:.1f} min {extra}")
    for k in COEF:
        print(f"{k:14s} " + " | ".join(f"{f} {rows[k][f]['score']:.5f} r {rows[k][f]['r_RH_T_U_V']}" for f in FOLDS))
    for name, gg in gains.items():
        print(f"{name:50s} " + " | ".join(
            f"{f} {gg[f]['gain']:+.5f} (p5 {gg[f]['boot']['p5']:+.5f}, P>0 {gg[f]['boot']['P(diff>0)']:.2f}; 00 "
            f"{gg[f]['gain_00UTC_only']:+.5f} oth {gg[f]['gain_other_hours_only']:+.5f}) dr {gg[f]['dr_RH_T_U_V']}"
            for f in FOLDS))
        print(" " * 51 + "blocks " + " | ".join(f"{f} " + " ".join(f"{b[2]:+.4f}" for b in gg[f]["blocks"]) for f in FOLDS))
    print("verdict:", json.dumps(verdict), flush=True)
    print("EVALDONE", flush=True)
