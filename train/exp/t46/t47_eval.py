"""T47: do T46's dual-grid ablations (train/exp/t46/dualnet.py --single-head / --keep-hours 0,1) improve the U-Net half
of C17b?  Same protocol as train/exp/t46/t46_eval.py (copied, with the variant slots replaced; itself T44's): V1 (June) and VM (May), official
metric, scored hours only, exact Gram scores from the T25 fitter (train/exp/t25/fitter.py); nothing is fitted on the folds.

Members per fold (validation predictions at the scored hours, RH clipped per member):
  ens  = t8_eval.BASE[fold] U-Net mean (the ens20 analog in C17b)
  B    = 2-seed mean of out/t31/T31B_<fold>_s{0,1}  (T31's default W64 / lr 1e-3 / 40-epoch twins: the matched baseline)
  Da   = 2-seed mean of out/t46/T47Da_<fold>_s{0,1}  (dualnet --single-head: one head, every hour in the loss,
         00 UTC from the model; same width / lr / epochs / seeds)                         primary
  Db   = 2-seed mean of out/t46/T47Db_<fold>_s{0,1}  (dualnet --keep-hours 0,1: T46's hour heads, 00/01 UTC in the
         loss routed to head 03, 00 UTC from the model)                                    primary
  Da_b, Db_b = Da, Db with their 00 UTC rows = GFS + 00 UTC bias (<run>_val_base00.npy; diagnostic)
  D    = 2-seed mean of out/t46/T46D_<fold>_s{0,1}  (T46 dualnet, 00 UTC = GFS + bias; reference, as T46)
  N    = 2-seed mean of out/t44/T44B_<fold>_s{2,3} (T44's null control: default unet.py, other seeds)
  zoo5 = equal mean of out/t29/m_{HLc5,HLd_tau30,HLg_lag6,GLtau30,HLf_lag0}_<fold>.npy, RH clipped (as t41_eval.py)
  LGBr = out/t22b/LGBr_<fold>_val.npy        h00 = out/t25/H00_<fold>_val.npy (00 UTC model)
  final(h != 00) = W_v . P      final(00 UTC) = alpha_v * h00 + (1 - alpha_v) * W_v . P   (alpha = C13h build alphas)
C17b weights (T41) on [U-Net slot, zoo5, LGBr]: RH .55/.45/0, T .40/.45/.15, U .55/.30/.15, V .55/.35/.10.
  C17b_<Y>: the U-Net slot is 0.5 ens + 0.5 Y (Y in B, Da, Db, Da_b, Db_b, D, N), so every row has the same member count.
  C17b    : the slot is ens alone (reproduces T41's C17b analog: V1 0.49442, VM 0.44690; checked).
Comparisons (gain = score difference; paired day bootstrap, 10 days without replacement, 1e4 draws, seed 0; 5-day
blocks; 00 UTC-only / other-hours split; per-variable change of r = RMSE / C):
  primary (bar)  C17b_Da - C17b_B, C17b_Db - C17b_B   pass (each): >= +0.0015 on BOTH folds and bootstrap p5 > 0 on BOTH folds
  alone plain    Y - B (no 00 UTC model)    alone + h00: Y + 00 UTC model - (B + 00 UTC model)
  null           the same three rows for N (2-seed noise of the comparison at equal config)
  python train/exp/t46/t47_eval.py --json train/exp/out/t46/t47_eval.json
  python train/exp/t46/t47_eval.py --json <tmp>.json --self-test     (every slot := B: all gains must be 0)
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25")]
import numpy as np
from common import load, splits, hours, score
from t8_eval import BASE
import fitter as F

OUTD = os.path.normpath(os.path.join(HERE, "..", "out"))
FOLDS = ("V1", "VM")
VARIANTS = ("Da", "Db", "Da_b", "Db_b", "D")      # Da, Db primary; Da_b, Db_b diagnostic; D = T46 reference
PRIMARY = ("Da", "Db")
ALT00 = {"Da_b": "_val_base00.npy", "Db_b": "_val_base00.npy"}
SLOT = ["B", *VARIANTS, "N"]                      # candidates for half of the U-Net slot
NAMES = ["ens", *SLOT, "zoo5", "LGBr"]
Z5 = ["HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"]
PV = {"RH": (0.55, 0.45, 0.0), "T": (0.40, 0.45, 0.15), "U": (0.55, 0.30, 0.15), "V": (0.55, 0.35, 0.10)}
BAR, BAR_P5 = 0.0015, 0.0
T41 = {"V1": 0.49442, "VM": 0.44690}


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def W_of(slot):
    """Per-variable weights (4, len(NAMES)) for C17b with the U-Net slot = {name: share}."""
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
    """Coefficients (8, 4, M + 1) on [members..., h00] from weights W (4, M) and 00 UTC alphas (4,)."""
    W, alpha = np.asarray(W, float), np.asarray(alpha, float)
    assert W.shape == (4, len(NAMES)) and np.allclose(W.sum(1), 1)
    C = np.zeros((8, 4, len(NAMES) + 1))
    C[:, :, :-1] = W[None]
    C[0, :, :-1] *= (1 - alpha)[:, None]
    C[0, :, -1] = alpha
    return C


def hybrid(C_a, C_b):
    C = C_b.copy()
    C[0] = C_a[0]
    return C


def blocks(sse, nd, days, size=5):
    out = []
    for a in range(0, len(days), size):
        s, n = sse[a:a + size].sum(0), nd[a:a + size].sum()
        out.append((days[a], days[min(a + size, len(days)) - 1], 1 - float((np.sqrt(s / n) / F.CNORM).mean())))
    return out


def scored_pred(path, ms):
    """Scored-hour float32 prediction from <path>_val_scored.npy (T44) or <path>_val.npy (24 hours, sliced)."""
    if os.path.exists(path + "_val_scored.npy"):
        P = np.load(path + "_val_scored.npy").astype(np.float32)
    else:
        P = np.load(path + "_val.npy")[ms].astype(np.float32)
    return P


def two_seed(prefix, fold, seeds, ms, m0=None, alt="_val_base00.npy"):
    """2-seed mean; with m0 (00 UTC mask of the scored rows) the 00 UTC rows come from <run><alt>."""
    paths = [f"{OUTD}/{prefix}_{fold.lower()}_s{k}" for k in seeds]
    Ps = [scored_pred(p, ms) for p in paths]
    if m0 is not None:
        for p, P in zip(paths, Ps):
            P[m0] = np.load(p + alt).astype(np.float32)
    js = [json.load(open(p + ".json")) for p in paths]
    P = (Ps[0] + Ps[1]) / 2
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P, Ps, js


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--self-test", action="store_true", help="every variant and the null := B (gains must be 0)")
    a = ap.parse_args()
    assert not os.path.exists(a.json), f"{a.json} exists"
    t0 = time.time()
    A13 = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    ZERO = np.zeros(4)
    COEF = {"C17b": coef(W_of({"ens": 1.0}), A13)}
    for y in SLOT:
        COEF[f"C17b_{y}"] = coef(W_of({"ens": 0.5, y: 0.5}), A13)
        COEF[f"{y}_alone"] = coef(one_hot(y), ZERO)            # plain: no 00 UTC model
        COEF[f"{y}_h00"] = coef(one_hot(y), A13)               # + 00 UTC model (C13h alphas)
    src = {y: ("t31/T31B", (0, 1)) for y in SLOT} if a.self_test else \
        {"B": ("t31/T31B", (0, 1)), "Da": ("t46/T47Da", (0, 1)), "Db": ("t46/T47Db", (0, 1)), "Da_b": ("t46/T47Da", (0, 1)),
         "Db_b": ("t46/T47Db", (0, 1)), "D": ("t46/T46D", (0, 1)), "N": ("t44/T44B", (2, 3))}
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    del d
    ST, runs, check = {}, [], {}
    for fold in FOLDS:
        _, va = splits(t)[fold]
        tv_all = t[va]
        ms = hours(tv_all) % 3 == 0
        tv, Yv = tv_all[ms], Y[va][ms]
        m0 = hours(tv) == 0
        ens = sum(np.load(f"{OUTD}/{n}_val.npy")[ms].astype(np.float32) for n in BASE[fold]) / len(BASE[fold])
        ens[..., 0] = np.clip(ens[..., 0], 0, 100)
        z5 = sum(np.load(f"{OUTD}/t29/m_{n}_{fold}.npy")[ms].astype(np.float32) for n in Z5) / np.float32(5)
        z5[..., 0] = np.clip(z5[..., 0], 0, 100)
        lg = np.load(f"{OUTD}/t22b/LGBr_{fold.lower()}_val.npy")[ms].astype(np.float32)
        lg[..., 0] = np.clip(lg[..., 0], 0, 100)
        H0 = np.load(f"{OUTD}/t25/H00_{fold}_val.npy")[ms].astype(np.float32)
        slot = {}
        for y in SLOT:
            prefix, seeds = src[y]
            alt = y in ALT00 and not a.self_test
            P, Ps, js = two_seed(prefix, fold, seeds, ms, m0 if alt else None, ALT00.get(y, ""))
            slot[y] = P
            for k, Pk, j in zip(seeds, Ps, js):
                assert j["args"]["split"] == fold and j["args"]["seed"] == k and j["args"]["width"] == 64 \
                    and j["args"]["lr"] == 1e-3 and j["args"]["epochs"] == 40, (y, fold, k)
                if not a.self_test and y != "B" and y != "N":
                    want = {"Da": (True, None), "Da_b": (True, None), "Db": (None, "0,1"), "Db_b": (None, "0,1"),
                            "D": (None, None)}[y]
                    assert (j["args"].get("single_head"), j["args"].get("keep_hours")) == want, (y, fold, k, j["args"])
                    assert j.get("at00", "base") == ("base" if y == "D" else "model"), (y, j.get("at00"))
                Q = Pk.copy()
                Q[..., 0] = np.clip(Q[..., 0], 0, 100)
                Q0 = Q.copy()
                Q0[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Q[m0]
                s_plain, r_plain = score(Q, Yv, tv)
                runs.append({"slot": y, "run": j["name"], "fold": fold, "seed": k, "val_score_json": j["val_score"],
                             "score_plain": s_plain, "rmse_plain": {v: float(x) for v, x in r_plain.items()},
                             "score_h00": score(Q0, Yv, tv)[0], "minutes": j["minutes"],
                             "model": j.get("model", "unet.py"), "params": j.get("params")})
        Ps = [ens, *[slot[y] for y in SLOT], z5, lg]
        for P in Ps:
            assert P.shape == Yv.shape and np.isfinite(P).all(), (fold, P.shape)
        assert H0.shape == Yv.shape and np.isfinite(H0[m0]).all()         # the 00 UTC model is read at 00 UTC only
        ST[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        W = W_of({"ens": 0.5, "Da": 0.5})                        # materialized check of one blended row
        Bl = sum(Ps[i] * W[:, i].astype(np.float32) for i in range(len(Ps)) if W[:, i].any())
        Q = Bl.copy()
        Q[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Bl[m0]
        check[fold] = {"gram_C17b_Da": F.evaluate(ST[fold], COEF["C17b_Da"])[0], "direct_C17b_Da": score(Q, Yv, tv)[0],
                       "C17b_vs_T41": F.evaluate(ST[fold], COEF["C17b"])[0] - T41[fold]}
        assert abs(check[fold]["gram_C17b_Da"] - check[fold]["direct_C17b_Da"]) < 2e-6, check[fold]
        assert abs(check[fold]["C17b_vs_T41"]) < 1e-5, check[fold]
        del Ps, slot, ens, z5, lg, H0, Bl, Q
        print(fold, "stats done", f"{time.time() - t0:.0f}s rss {rss_mb():.0f} MB", flush=True)

    nd = {f: ST[f]["n"].sum(1) for f in FOLDS}
    EV = {f: {k: F.evaluate(ST[f], C) for k, C in COEF.items()} for f in FOLDS}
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

    gains = {}
    for y in [*VARIANTS, "N"]:
        gains[f"C17b_{y} - C17b_B (bar)"] = gain(f"C17b_{y}", "C17b_B")
        gains[f"{y}_alone - B_alone"] = gain(f"{y}_alone", "B_alone")
        gains[f"{y}_h00 - B_h00"] = gain(f"{y}_h00", "B_h00")
    gains["C17b_B - C17b (half of ens20 replaced by B)"] = gain("C17b_B", "C17b")
    verdict = {x: {"gain_V1": gains[f"C17b_{x} - C17b_B (bar)"]["V1"]["gain"],
                   "gain_VM": gains[f"C17b_{x} - C17b_B (bar)"]["VM"]["gain"],
                   "p5_V1": gains[f"C17b_{x} - C17b_B (bar)"]["V1"]["boot"]["p5"],
                   "p5_VM": gains[f"C17b_{x} - C17b_B (bar)"]["VM"]["boot"]["p5"]} for x in VARIANTS}
    for x, v in verdict.items():
        v["pass"] = bool(v["gain_V1"] >= BAR and v["gain_VM"] >= BAR and v["p5_V1"] > BAR_P5 and v["p5_VM"] > BAR_P5)
    res = {"self_test": a.self_test, "primary": list(PRIMARY), "diagnostic": ["Da_b", "Db_b"], "reference": "D (T46)", "sources": src, "names": NAMES, "weights_C17b_slot_zoo5_LGBr": PV,
           "alpha00_RH_T_U_V": A13.round(4).tolist(), "bar": {"gain": BAR, "p5": BAR_P5}, "checks": check,
           "runs": runs, "rows": rows, "gains": gains, "verdict": verdict,
           "pass_primary": {x: verdict[x]["pass"] for x in PRIMARY}, "passing": [x for x in PRIMARY if verdict[x]["pass"]], "minutes": (time.time() - t0) / 60,
           "max_rss_mb": rss_mb()}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)

    print("checks:", json.dumps(check, default=float))
    for r in runs:
        print(f"  {r['slot']:5s} {r['run']:16s} {r['fold']} s{r['seed']} plain {r['score_plain']:.5f} (json {r['val_score_json']:.5f}) "
              f"+h00 {r['score_h00']:.5f}  rmse {r['rmse_plain']}  {r['minutes']:.1f} min")
    for k in COEF:
        print(f"{k:10s} " + " | ".join(f"{f} {rows[k][f]['score']:.5f} r {rows[k][f]['r_RH_T_U_V']}" for f in FOLDS))
    for name, g in gains.items():
        print(f"{name:44s} " + " | ".join(
            f"{f} {g[f]['gain']:+.5f} (p5 {g[f]['boot']['p5']:+.5f}, P>0 {g[f]['boot']['P(diff>0)']:.2f}; 00 "
            f"{g[f]['gain_00UTC_only']:+.5f} oth {g[f]['gain_other_hours_only']:+.5f}) dr {g[f]['dr_RH_T_U_V']}"
            for f in FOLDS))
        print(" " * 45 + "blocks " + " | ".join(f"{f} " + " ".join(f"{b[2]:+.4f}" for b in g[f]["blocks"]) for f in FOLDS))
    print("verdict:", json.dumps(verdict))
    print("passing:", res["passing"], f"| done {res['minutes']:.1f} min, max RSS {res['max_rss_mb']:.0f} MB")
