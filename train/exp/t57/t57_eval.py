"""T57 evaluation (runs in a private Kaggle kernel, S25): the C18b analog against the C18a analog, judged by the L94 rule.

The C18a analog is T51's (L94/L98): C17b with its U-Net slot = 0.5 ens + 0.5 Da, Da = 3-seed mean of
T47Da_<fold>_s{0,1} + T51Da_<fold>_s2 (train/exp/t46/dualnet.py --single-head --light).  It must reproduce T51's
C17b_Da (V1 0.49611 / VM 0.44803).
The C18b analog (pre-registered, L94 / T57): the same slot for RH and T, and for U and V 0.5 ens + 0.5 Db, Db = 3-seed
mean of T47Db_<fold>_s{0,1} + T57Db_<fold>_s2 (dualnet.py --keep-hours 0,1 --light; s2 trained by T57 on Kaggle).
Everything else is the T47 / T51 / T55 protocol (t55_eval.py): ens, zoo5, LGBr, h00 = pack_<fold>.npz (private dataset
bh-t55-pack), T41's per-variable weights on [U-Net slot, zoo5, LGBr]: RH .55/.45/0, T .40/.45/.15, U .55/.30/.15,
V .55/.35/.10; final(00 UTC) = alpha_v * h00 + (1 - alpha_v) * blend (C13h alphas).  Seed means: float32 mean of the
float16 files, RH clipped to [0, 100] (as t51_eval.py).
L94 rule on C18b - C18a: V1 gain >= +0.0015, V1 paired day-bootstrap p5 > 0 (10 days without replacement, 1e4 draws,
seed 0), >= 5 of the 6 V1 five-day blocks positive; VM only a veto (fail if VM gain < -0.0015).
The score is separable by variable, so RH / T gains are exactly 0 by construction; per-variable gains are -dr_v / 4.
Diagnostics (not judged): C18b with the 2-seed Db (T47 runs only), Db in all four variables, per-seed pairs
(seed k: Da_sk vs Da_sk with U/V from Db_sk), each run alone.
  python train/exp/t57/t57_eval.py --json out/t57_eval.json --pack <dir> --dadb <dir> --newdb <dir>
  ... --self-test      (every Db := Da of the same seed: every C18b - C18a gain exactly 0)
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25")]
import numpy as np
from common import load, splits, hours, score
import fitter as F

FOLDS = ("V1", "VM")
VARS = ("RH", "T", "U", "V")
PV = {"RH": (0.55, 0.45, 0.0), "T": (0.40, 0.45, 0.15), "U": (0.55, 0.30, 0.15), "V": (0.55, 0.35, 0.10)}
GAIN, P5, MIN_BLOCKS, VETO = 0.0015, 0.0, 5, -0.0015
SEEDS = (0, 1, 2)
T51_C18A = {"V1": 0.4961146138925503, "VM": 0.4480333098611352}      # out/t51/t51_eval.json rows C17b_Da


def run_path(a, y, fold, k):
    f = fold.lower()
    if y == "Da":
        return f"{a.dadb}/T47Da_{f}_s{k}" if k in (0, 1) else f"{a.dadb}/T51Da_{f}_s{k}"
    return f"{a.dadb}/T47Db_{f}_s{k}" if k in (0, 1) else f"{a.newdb}/T57Db_{f}_s{k}"


def blocks(sse, nd, days, size=5):
    out = []
    for i in range(0, len(days), size):
        s, n = sse[i:i + size].sum(0), nd[i:i + size].sum()
        out.append((days[i], days[min(i + size, len(days)) - 1], 1 - float((np.sqrt(s / n) / F.CNORM).mean())))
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
           "VM_gain": vm["gain"], "VM_p5": vm["boot"]["p5"], "VM_blocks_positive": sum(b[2] > 0 for b in vm["blocks"])}
    out["pass"] = bool(v1["gain"] >= GAIN and v1["boot"]["p5"] > P5 and pos >= MIN_BLOCKS and vm["gain"] >= VETO)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--pack", required=True, help="dir with pack_V1.npz, pack_VM.npz (bh-t55-pack)")
    ap.add_argument("--dadb", required=True, help="dir with the T47Da/T47Db s0,s1 and T51Da s2 runs (bh-t57-dadb)")
    ap.add_argument("--newdb", required=True, help="dir with the T57Db_<fold>_s2 runs")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="accept smoke T57Db runs (no epoch / row checks for them)")
    ap.add_argument("--db-seeds", default="0,1,2", help="0,1 = PRELIMINARY diagnostic with the 2-seed T47 Db only "
                    "(not the pre-registered 3-seed C18b analog; no T57Db runs needed)")
    a = ap.parse_args()
    assert not os.path.exists(a.json), f"{a.json} exists"
    t0 = time.time()
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    del d
    DBS = tuple(int(s) for s in a.db_seeds.split(","))
    assert DBS in (SEEDS, (0, 1)), DBS
    PRELIM = DBS != SEEDS
    SLOT = ["Da", "Db", "Db2", *[f"Da_s{k}" for k in SEEDS], *[f"Db_s{k}" for k in DBS]]
    NAMES = ["ens", *SLOT, "zoo5", "LGBr"]

    def W_of(slot_rh_t, slot_u_v):
        """slot_*: {member: share of the U-Net slot}; RH / T use the first, U / V the second."""
        W = np.zeros((4, len(NAMES)))
        for v, (e, z, l) in enumerate(PV.values()):
            for n, s in (slot_rh_t if v < 2 else slot_u_v).items():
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
        slot, raw = {}, {}
        for y in ("Da", "Db"):
            for k in (SEEDS if y == "Da" else DBS):
                yy = "Da" if a.self_test else y
                path = run_path(a, yy, fold, k)
                P = np.load(path + "_val_scored.npy").astype(np.float32)
                j = json.load(open(path + ".json"))
                ar = j["args"]
                assert ar["split"] == fold and ar["seed"] == k and ar["light"], (y, fold, k, ar)
                if yy == "Da":
                    assert ar.get("single_head") and not ar.get("keep_hours"), ar
                    assert j["model"] == "T47 dualnet --single-head", j["model"]
                else:
                    assert not ar.get("single_head") and ar.get("keep_hours") == "0,1", ar
                    assert j["model"] == "T47 dualnet --keep-hours 0,1", j["model"]
                assert j["at00"] == "model", j["at00"]
                new = path.startswith(a.newdb)
                if not (a.smoke and new):
                    assert ar["max_train"] == 0 and ar["epochs"] == 40 and ar["width"] == 64 and ar["lr"] == 1e-3, ar
                    assert ar["lags"] == "-2,-1,0,1,2" and ar["ema"] == 0.999 and ar["bs"] == 32, ar
                Q = P.copy()
                Q[..., 0] = np.clip(Q[..., 0], 0, 100)
                slot[f"{y}_s{k}"] = Q
                raw[(y, k)] = P
                Q0 = Q.copy()
                Q0[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Q[m0]
                s_plain, r_plain = score(Q, Yv, tv)
                runs.append({"slot": y, "run": j["name"], "fold": fold, "seed": k, "val_score_json": j.get("val_score"),
                             "score_plain": s_plain, "rmse_plain": {v: float(x) for v, x in r_plain.items()},
                             "score_h00": score(Q0, Yv, tv)[0], "minutes": j["minutes"], "trained_by_t57": new})
        for y, ks, nm in (("Da", SEEDS, "Da"), ("Db", DBS, "Db"), ("Db", (0, 1), "Db2")):
            P = sum(raw[(y, k)] for k in ks) / np.float32(len(ks))
            P[..., 0] = np.clip(P[..., 0], 0, 100)
            slot[nm] = P
        del raw
        Ps = [ens, *[slot[y] for y in SLOT], z5, lg]
        for P in Ps:
            assert P.shape == Yv.shape and np.isfinite(P).all(), (fold, P.shape)
        ST[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        if not COEF:
            E, EDa = {"ens": 1.0}, {"ens": 0.5, "Da": 0.5}
            COEF["C17b"] = coef(W_of(E, E), A13)
            COEF["C18a"] = coef(W_of(EDa, EDa), A13)
            COEF["C18b"] = coef(W_of(EDa, {"ens": 0.5, "Db": 0.5}), A13)
            COEF["C18b_Db2"] = coef(W_of(EDa, {"ens": 0.5, "Db2": 0.5}), A13)
            COEF["C17b_Db_allvars"] = coef(W_of({"ens": 0.5, "Db": 0.5}, {"ens": 0.5, "Db": 0.5}), A13)
            for k in DBS:
                Ek = {"ens": 0.5, f"Da_s{k}": 0.5}
                COEF[f"C18a_s{k}"] = coef(W_of(Ek, Ek), A13)
                COEF[f"C18b_s{k}"] = coef(W_of(Ek, {"ens": 0.5, f"Db_s{k}": 0.5}), A13)
            for y in SLOT:
                COEF[f"{y}_alone"] = coef(one_hot(y), np.zeros(4))
                COEF[f"{y}_h00"] = coef(one_hot(y), A13)
        W = W_of({"ens": 0.5, "Da": 0.5}, {"ens": 0.5, "Db": 0.5})        # materialized check of the C18b row
        Bl = sum(Ps[i] * W[:, i].astype(np.float32) for i in range(len(Ps)) if W[:, i].any())
        Q = Bl.copy()
        Q[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Bl[m0]
        check[fold] = {"gram_C18b": F.evaluate(ST[fold], COEF["C18b"])[0], "direct_C18b": score(Q, Yv, tv)[0],
                       "C17b_vs_T41": F.evaluate(ST[fold], COEF["C17b"])[0] - float(pk["t41"]),
                       "C18a_vs_T51": F.evaluate(ST[fold], COEF["C18a"])[0] - T51_C18A[fold]}
        assert abs(check[fold]["gram_C18b"] - check[fold]["direct_C18b"]) < 2e-6, check[fold]
        assert abs(check[fold]["C17b_vs_T41"]) < 1e-5, check[fold]
        assert abs(check[fold]["C18a_vs_T51"]) < 1e-5, check[fold]
        print(fold, "stats done", f"{time.time() - t0:.0f}s", flush=True)

    nd = {f: ST[f]["n"].sum(1) for f in FOLDS}
    EV = {f: {k: F.evaluate(ST[f], Cf) for k, Cf in COEF.items()} for f in FOLDS}
    rows = {k: {f: {"score": EV[f][k][0], "r_RH_T_U_V": EV[f][k][1].round(5).tolist()} for f in FOLDS} for k in COEF}

    def gain(x, y):
        out = {}
        for f in FOLDS:
            sx, rx, ssx, _ = EV[f][x]
            sy, ry, ssy, _ = EV[f][y]
            dr = rx - ry
            out[f] = {"gain": sx - sy, "dr_RH_T_U_V": dr.round(5).tolist(),
                      "gain_per_var": dict(zip(VARS, (-dr / 4).round(6).tolist())),
                      "boot": F.paired_day_bootstrap(ssx, ssy, nd[f], k=10, draws=10000, seed=0),
                      "blocks": [(b0, b1, round(p - q, 5)) for (b0, b1, p), (_, _, q)
                                 in zip(blocks(ssx, nd[f], ST[f]["days"]), blocks(ssy, nd[f], ST[f]["days"]))],
                      "gain_00UTC_only": F.evaluate(ST[f], hybrid(COEF[x], COEF[y]))[0] - sy,
                      "gain_other_hours_only": F.evaluate(ST[f], hybrid(COEF[y], COEF[x]))[0] - sy}
        return out

    gains = {"C18b - C18a (bar)": gain("C18b", "C18a"),
             "C18b_Db2 - C18a (diagnostic: 2-seed T47 Db)": gain("C18b_Db2", "C18a"),
             "C17b_Db_allvars - C18a (diagnostic)": gain("C17b_Db_allvars", "C18a"),
             "C18a - C17b (check: T51 +0.00170 / +0.00113)": gain("C18a", "C17b"),
             "C18b - C17b": gain("C18b", "C17b"),
             "Db_alone - Da_alone": gain("Db_alone", "Da_alone"),
             "Db_h00 - Da_h00": gain("Db_h00", "Da_h00")}
    for k in DBS:
        gains[f"C18b_s{k} - C18a_s{k} (per seed)"] = gain(f"C18b_s{k}", f"C18a_s{k}")
    verdict = l94(gains["C18b - C18a (bar)"])
    verdict["gain_per_var"] = {f: gains["C18b - C18a (bar)"][f]["gain_per_var"] for f in FOLDS}
    verdict["per_seed_V1"] = [gains[f"C18b_s{k} - C18a_s{k} (per seed)"]["V1"]["gain"] for k in DBS]
    verdict["per_seed_VM"] = [gains[f"C18b_s{k} - C18a_s{k} (per seed)"]["VM"]["gain"] for k in DBS]
    verdict["preliminary_2seed_Db_not_the_verdict"] = PRELIM
    res = {"self_test": a.self_test, "smoke": a.smoke, "preliminary_2seed_Db": PRELIM, "db_seeds": DBS, "seeds": SEEDS, "names": NAMES,
           "weights_C17b_slot_zoo5_LGBr": PV, "alpha00_RH_T_U_V": np.asarray(A13).round(4).tolist(),
           "rule_L94": {"V1_gain": GAIN, "V1_p5": P5, "V1_min_blocks_positive": MIN_BLOCKS, "VM_veto": VETO},
           "checks": check, "runs": runs, "rows": rows, "gains": gains, "verdict": verdict,
           "minutes": (time.time() - t0) / 60, "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("checks:", json.dumps(check, default=float))
    for r in runs:
        print(f"  {r['slot']:3s} {r['run']:14s} {r['fold']} s{r['seed']} plain {r['score_plain']:.5f} +h00 "
              f"{r['score_h00']:.5f} rmse {r['rmse_plain']} {r['minutes']:.1f} min t57 {r['trained_by_t57']}")
    for k in COEF:
        print(f"{k:16s} " + " | ".join(f"{f} {rows[k][f]['score']:.5f} r {rows[k][f]['r_RH_T_U_V']}" for f in FOLDS))
    for name, gg in gains.items():
        print(f"{name:46s} " + " | ".join(
            f"{f} {gg[f]['gain']:+.5f} (p5 {gg[f]['boot']['p5']:+.5f}, P>0 {gg[f]['boot']['P(diff>0)']:.2f}; 00 "
            f"{gg[f]['gain_00UTC_only']:+.5f} oth {gg[f]['gain_other_hours_only']:+.5f}) per var {gg[f]['gain_per_var']}"
            for f in FOLDS))
        print(" " * 47 + "blocks " + " | ".join(f"{f} " + " ".join(f"{b[2]:+.4f}" for b in gg[f]["blocks"]) for f in FOLDS))
    print("verdict:", json.dumps(verdict), flush=True)
    print("EVALDONE", flush=True)
