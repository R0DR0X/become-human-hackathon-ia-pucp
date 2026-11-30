"""T56 evaluation (runs in a private Kaggle kernel, S25): wider Da (10 seeds) and the snapshot readout against the C18a
analog, judged by the L94 rule.  Protocol and averaging as train/exp/t55/t55_eval.py (T47 / T51 C17b analog).

Members per fold (scored validation rows):
  ens, zoo5, LGBr, h00 = pack_<fold>.npz (train/exp/t55/pack_eval.py; private dataset bh-t55-pack)
  Dc_sK (K = 0, 1, 2)  = the existing Da runs reused by T51 / C18a: T47Da_<fold>_s0, T47Da_<fold>_s1 (Colab, T47) and
                         T51Da_<fold>_s2 (Colab, T51)  (private dataset bh-t56-da3, copied byte for byte)
  Dk_sK (K = 0..9)     = T56Da_<fold>_sK, Da readout (EMA 0.999) of train/exp/t56/dualnet56.py --single-head
                         --ema-extra 0.998,0.9995 on Kaggle (K = 0..2 are reruns, only for the snapshot readout)
  Sk_sK (K = 0..9)     = the same runs' snapshot readout (mean of the EMA 0.999, 0.998, 0.9995 readouts, L33)
  Da3  = mean(Dc_s0..2)                               the C18a analog's slot member  (REFERENCE)
  Da10 = mean(Dc_s0..2, Dk_s3..9)                     PRIMARY A
  S10  = mean(Sk_s0..9)                               PRIMARY B (snapshot readout)
  diagnostics: Da10k = mean(Dk_s0..9), Da3k = mean(Dk_s0..2), Da5 / Da7 = mean(Dc_s0..2, Dk_s3..4 / s3..6)
  final(h != 00) = W_v . P      final(00 UTC) = alpha_v * h00 + (1 - alpha_v) * W_v . P   (C13h alphas)
C17b weights (T41) on [U-Net slot, zoo5, LGBr]: RH .55/.45/0, T .40/.45/.15, U .55/.30/.15, V .55/.35/.10.
  C17b_<Y>: slot 0.5 ens + 0.5 Y         C17b: slot ens alone (must reproduce T41)        C18a analog = C17b_Da3
L94 rule (pre-registered) on C17b_<Y> - C17b_Da3 for Y in (Da10, S10): V1 gain >= +0.0015, V1 paired day-bootstrap
p5 > 0 (10 days without replacement, 1e4 draws, seed 0), >= 5 of the 6 V1 five-day blocks positive; VM only a veto
(fail if VM gain < -0.0015).  Choice for C18c (pre-registered): S10 only if it passes AND C17b_S10 - C17b_Da10 has a
V1 gain > 0 with p5 > 0 (or Da10 fails); else Da10 if it passes; else no C18c.
  python train/exp/t56/t56_eval.py --json out/t56_eval.json --outd <runs> --pack <pack dir> --da3 <da3 dir>
  python train/exp/t56/t56_eval.py ... --self-test   (every Dk / Sk file := Da3: every gain vs C18a ~0, |.| < 1e-6)
"""
import argparse, glob, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25")]
import numpy as np
from common import load, splits, hours, score
import fitter as F

FOLDS = ("V1", "VM")
PV = {"RH": (0.55, 0.45, 0.0), "T": (0.40, 0.45, 0.15), "U": (0.55, 0.30, 0.15), "V": (0.55, 0.35, 0.10)}
GAIN, P5, MIN_BLOCKS, VETO = 0.0015, 0.0, 5, -0.0015
DC = {0: "T47Da_{f}_s0", 1: "T47Da_{f}_s1", 2: "T51Da_{f}_s2"}       # the C18a analog's three Da runs
SNAP_DECAYS = [0.999, 0.998, 0.9995]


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


def hybrid(C_a, C_b):
    Cf = C_b.copy()
    Cf[0] = C_a[0]
    return Cf


def l94(g):
    v1, vm = g["V1"], g["VM"]
    pos = sum(b[2] > 0 for b in v1["blocks"])
    out = {"V1_gain": v1["gain"], "V1_p5": v1["boot"]["p5"], "V1_blocks_positive": pos, "V1_blocks": len(v1["blocks"]),
           "V1_blocks_1e4": [round(b[2] * 1e4, 1) for b in v1["blocks"]], "VM_gain": vm["gain"],
           "VM_p5": vm["boot"]["p5"], "VM_blocks_1e4": [round(b[2] * 1e4, 1) for b in vm["blocks"]]}
    out["pass"] = bool(v1["gain"] >= GAIN and v1["boot"]["p5"] > P5 and pos >= MIN_BLOCKS and vm["gain"] >= VETO)
    return out


def mean32(arrs):
    P = sum(arrs) / np.float32(len(arrs))
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--outd", required=True, help="dir with the T56Da_<fold>_s<k> runs")
    ap.add_argument("--pack", required=True, help="dir with pack_V1.npz, pack_VM.npz")
    ap.add_argument("--da3", required=True, help="dir with the T47Da / T51Da runs (bh-t56-da3)")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9", help="Kaggle seeds; must hold 0,1,2 and the new ones")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="accept smoke runs (no epoch / row checks)")
    a = ap.parse_args()
    assert not os.path.exists(a.json), f"{a.json} exists"
    KS = [int(s) for s in a.seeds.split(",")]
    assert KS[:3] == [0, 1, 2] and len(KS) >= 4, KS
    NEW = KS[3:]
    t0 = time.time()
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    del d
    AGG = ["Da3", f"Da{3 + len(NEW)}", f"S{len(KS)}", f"Da{len(KS)}k", "Da3k"]
    A10, S10, K10 = AGG[1], AGG[2], AGG[3]
    CURVE = {f"Da{3 + n}": n for n in (2, 4) if n < len(NEW)}         # diagnostic seed-count curve
    SINGLE = [f"Dc_s{k}" for k in range(3)] + [f"Dk_s{k}" for k in KS] + [f"Sk_s{k}" for k in KS]
    SLOT = AGG + list(CURVE) + SINGLE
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

    ST, runs, check, COEF, A13 = {}, [], {}, {}, None
    for fold in FOLDS:
        f = fold.lower()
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
        M = {}

        def add(key, path, j, kind):
            P = np.load(path).astype(np.float32)
            Q = P.copy()
            Q[..., 0] = np.clip(Q[..., 0], 0, 100)
            Q0 = Q.copy()
            Q0[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Q[m0]
            s_plain, r_plain = score(Q, Yv, tv)
            runs.append({"member": key, "kind": kind, "run": j["name"], "fold": fold, "seed": j["args"]["seed"],
                         "score_plain": s_plain, "rmse_plain": {v: float(x) for v, x in r_plain.items()},
                         "score_h00": score(Q0, Yv, tv)[0], "val_score_json": j.get("val_score"),
                         "snap_val_score_json": j.get("snap_val_score"), "ema_extra_val_json": j.get("ema_extra_val_score"),
                         "minutes": j.get("minutes")})
            M[key] = Q
            return P

        raw = {}
        for k in range(3):                                    # existing Colab Da (C18a analog)
            base = f"{a.da3}/{DC[k].format(f=f)}"
            j = json.load(open(base + ".json"))
            assert j["args"]["split"] == fold and j["args"]["seed"] == k and j["args"].get("single_head"), (fold, k)
            assert j["args"]["epochs"] == 40 and j["args"]["width"] == 64 and j["args"]["max_train"] == 0
            raw[f"Dc_s{k}"] = add(f"Dc_s{k}", base + "_val_scored.npy", j, "Da colab")
        Da3 = mean32([raw[f"Dc_s{k}"] for k in range(3)])
        for k in KS:                                          # new Kaggle runs
            base = f"{a.outd}/T56Da_{f}_s{k}"
            j = json.load(open(base + ".json"))
            assert j["args"]["split"] == fold and j["args"]["seed"] == k and j["args"].get("single_head"), (fold, k)
            assert [float(x) for x in j["args"]["ema_extra"].split(",")] == SNAP_DECAYS[1:] and j["args"]["ema"] == 0.999
            if not a.smoke:
                assert j["args"]["epochs"] == 40 and j["args"]["width"] == 64 and j["args"]["max_train"] == 0
            if a.self_test:                                   # every Kaggle file := Da3 (all gains vs C18a ~0)
                for key in (f"Dk_s{k}", f"Sk_s{k}"):
                    raw[key] = Da3.copy()
                    M[key] = Da3.copy()
                continue
            raw[f"Dk_s{k}"] = add(f"Dk_s{k}", base + "_val_scored.npy", j, "Da kaggle")
            raw[f"Sk_s{k}"] = add(f"Sk_s{k}", base + "_snap_val_scored.npy", j, "snapshot kaggle")
        M["Da3"] = Da3
        M[A10] = mean32([raw[f"Dc_s{k}"] for k in range(3)] + [raw[f"Dk_s{k}"] for k in NEW])
        M[S10] = mean32([raw[f"Sk_s{k}"] for k in KS])
        M[K10] = mean32([raw[f"Dk_s{k}"] for k in KS])
        M["Da3k"] = mean32([raw[f"Dk_s{k}"] for k in range(3)])
        for key, n in CURVE.items():
            M[key] = mean32([raw[f"Dc_s{k}"] for k in range(3)] + [raw[f"Dk_s{k}"] for k in NEW[:n]])
        del raw
        Ps = [ens, *[M[y] for y in SLOT], z5, lg]
        for P in Ps:
            assert P.shape == Yv.shape and np.isfinite(P).all(), (fold, P.shape)
        ST[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        if not COEF:
            COEF["C17b"] = coef(W_of({"ens": 1.0}), A13)
            for y in SLOT:
                COEF[f"C17b_{y}"] = coef(W_of({"ens": 0.5, y: 0.5}), A13)
                COEF[f"{y}_alone"] = coef(one_hot(y), np.zeros(4))
                COEF[f"{y}_h00"] = coef(one_hot(y), A13)
        W = W_of({"ens": 0.5, A10: 0.5})                    # materialized check of one blended row
        Bl = sum(Ps[i] * W[:, i].astype(np.float32) for i in range(len(Ps)) if W[:, i].any())
        Q = Bl.copy()
        Q[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Bl[m0]
        check[fold] = {f"gram_C17b_{A10}": F.evaluate(ST[fold], COEF[f"C17b_{A10}"])[0],
                       f"direct_C17b_{A10}": score(Q, Yv, tv)[0],
                       "C17b_vs_T41": F.evaluate(ST[fold], COEF["C17b"])[0] - float(pk["t41"])}
        assert abs(check[fold][f"gram_C17b_{A10}"] - check[fold][f"direct_C17b_{A10}"]) < 2e-6, check[fold]
        assert abs(check[fold]["C17b_vs_T41"]) < 1e-5, check[fold]
        del M, Ps, Bl, Q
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
                      "blocks": [(b0, b1, round(p - q, 6)) for (b0, b1, p), (_, _, q)
                                 in zip(blocks(ssx, nd[f], ST[f]["days"]), blocks(ssy, nd[f], ST[f]["days"]))],
                      "gain_00UTC_only": F.evaluate(ST[f], hybrid(COEF[x], COEF[y]))[0] - sy,
                      "gain_other_hours_only": F.evaluate(ST[f], hybrid(COEF[y], COEF[x]))[0] - sy}
        return out

    REF = "C17b_Da3"
    gains = {
        f"C17b_{A10} - C18a analog (PRIMARY A)": gain(f"C17b_{A10}", REF),
        f"C17b_{S10} - C18a analog (PRIMARY B, snapshot)": gain(f"C17b_{S10}", REF),
        f"C17b_{S10} - C17b_{A10} (choice A vs B)": gain(f"C17b_{S10}", f"C17b_{A10}"),
        f"C17b_{K10} - C18a analog (diagnostic: 10 Kaggle seeds)": gain(f"C17b_{K10}", REF),
        f"C17b_{S10} - C17b_{K10} (diagnostic: readout effect, same runs)": gain(f"C17b_{S10}", f"C17b_{K10}"),
        "C17b_Da3k - C18a analog (diagnostic: Kaggle reruns of seeds 0-2)": gain("C17b_Da3k", REF),
        "C18a analog - C17b (T51: +0.00170 / +0.00113)": gain(REF, "C17b"),
        f"C17b_{A10} - C17b": gain(f"C17b_{A10}", "C17b"),
        f"C17b_{S10} - C17b": gain(f"C17b_{S10}", "C17b"),
        f"{A10}_alone - Da3_alone": gain(f"{A10}_alone", "Da3_alone"),
        f"{S10}_alone - Da3_alone": gain(f"{S10}_alone", "Da3_alone"),
    }
    for key in CURVE:
        gains[f"C17b_{key} - C18a analog (diagnostic: seed curve)"] = gain(f"C17b_{key}", REF)
    per_seed = {}
    for y in SINGLE:
        g = gain(f"C17b_{y}", "C17b")
        per_seed[y] = {f: {"C17b_slot_gain": g[f]["gain"], "alone": rows[f"{y}_alone"][f]["score"],
                           "alone_h00": rows[f"{y}_h00"][f]["score"]} for f in FOLDS}
    verdict = {"A_" + A10: l94(gains[f"C17b_{A10} - C18a analog (PRIMARY A)"]),
               "B_" + S10: l94(gains[f"C17b_{S10} - C18a analog (PRIMARY B, snapshot)"])}
    ab = gains[f"C17b_{S10} - C17b_{A10} (choice A vs B)"]["V1"]
    pa, pb = verdict["A_" + A10]["pass"], verdict["B_" + S10]["pass"]
    if pb and (not pa or (ab["gain"] > 0 and ab["boot"]["p5"] > 0)):
        choice = S10
    elif pa:
        choice = A10
    else:
        choice = None
    verdict["choice_for_C18c"] = choice
    if a.self_test:
        for k, g in gains.items():
            if "C18a analog" in k and "- C17b" not in k:
                for f in FOLDS:
                    assert abs(g[f]["gain"]) < 1e-6, (k, f, g[f]["gain"])
        verdict["self_test"] = "PASS: every gain vs the C18a analog |.| < 1e-6"
    res = {"self_test": a.self_test, "smoke": a.smoke, "kaggle_seeds": KS, "new_seeds": NEW, "names": NAMES,
           "colab_runs": DC, "snapshot_decays": SNAP_DECAYS,
           "weights_C17b_slot_zoo5_LGBr": PV, "alpha00_RH_T_U_V": np.asarray(A13).round(4).tolist(),
           "rule_L94": {"V1_gain": GAIN, "V1_p5": P5, "V1_min_blocks_positive": MIN_BLOCKS, "VM_veto": VETO},
           "checks": check, "runs": runs, "rows": rows, "gains": gains, "per_seed": per_seed, "verdict": verdict,
           "minutes": (time.time() - t0) / 60, "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("checks:", json.dumps(check, default=float))
    for r in runs:
        print(f"  {r['member']:8s} {r['run']:16s} {r['fold']} plain {r['score_plain']:.5f} +h00 {r['score_h00']:.5f} "
              f"rmse {r['rmse_plain']} json {r['val_score_json']} snap {r['snap_val_score_json']} "
              f"extra {r['ema_extra_val_json']} {r['minutes'] or 0:.1f} min")
    for k in [k for k in COEF if k.startswith("C17b")]:
        print(f"{k:16s} " + " | ".join(f"{f} {rows[k][f]['score']:.5f} r {rows[k][f]['r_RH_T_U_V']}" for f in FOLDS))
    for y, v in per_seed.items():
        print(f"per seed {y:8s} " + " | ".join(f"{f} slot {v[f]['C17b_slot_gain']:+.5f} alone {v[f]['alone']:.5f} "
                                                f"+h00 {v[f]['alone_h00']:.5f}" for f in FOLDS))
    for name, gg in gains.items():
        print(f"{name:62s} " + " | ".join(
            f"{f} {gg[f]['gain']:+.5f} (p5 {gg[f]['boot']['p5']:+.5f}, P>0 {gg[f]['boot']['P(diff>0)']:.2f}; 00 "
            f"{gg[f]['gain_00UTC_only']:+.5f} oth {gg[f]['gain_other_hours_only']:+.5f}) dr {gg[f]['dr_RH_T_U_V']}"
            for f in FOLDS))
        print(" " * 63 + "blocks 1e-4 " + " | ".join(f"{f} " + " ".join(f"{b[2] * 1e4:+.1f}" for b in gg[f]["blocks"])
                                                    for f in FOLDS))
    print("verdict:", json.dumps(verdict), flush=True)
    print("EVALDONE", flush=True)
