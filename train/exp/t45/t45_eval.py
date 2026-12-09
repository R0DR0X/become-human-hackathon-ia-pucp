"""T45: the CatBoost (CB) and TabPFN (PFN) residual members in the C17b analog, at pre-registered fixed weights.

Members per fold (validation rows, RH clipped per member; loaders as train/exp/t41/t41_eval.py):
  ens, zoo8, zoo5, LGBr, h00 as T41;  CB / PFN = zoo5 (the T41 fold zoo5) + the kernel residual R
  (out/t45/{CB,PFN}_{v1,vm}.npz, scored hours, aligned by time; residual 0 at 00 UTC and for unmodelled variables).
C17b analog: per-variable weights on [ens, zoo8, zoo5, LGBr] RH 0.55/0/0.45/0, T 0.40/0/0.45/0.15,
  U 0.55/0/0.30/0.15, V 0.55/0/0.35/0.10, then the T25 00 UTC model with the C13h alphas (as T41).
Pre-registered member weight w in {0.10, 0.20}, per modelled variable: min(w / 2, LGBr_v) is taken from LGBr and the
rest from ens (zoo5 untouched); variables a member does not model keep the C17b weights.  Combination row
CB10+PFN10: both members at 0.10 each, taken by the same rule (total 0.20).  CB20+PFN20 (0.20 each) is reported for
information only: not pre-registered, never marked as passing.
Per row and fold: score, r = RMSE / C per variable, gain vs the C17b analog (total, 00 UTC only), paired day bootstrap
(10 days without replacement, 1e4 draws, seed 0: mean, p05, P>0), gains per 5-day block.
Pass bar (T45): gain >= +0.0015 on both folds and bootstrap p05 > 0 on both folds.
Check: the C17b analog reproduces out/t41/t41_eval.json (< 2e-6).

  OPENBLAS_NUM_THREADS=2 .venv/bin/python train/exp/t45/t45_eval.py --json train/exp/out/t45/t45_eval.json
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25"),
                os.path.join(HERE, "..", "t41")]
import numpy as np
from common import load, splits, hours, score, VARS
from t8_eval import BASE, mean_of
import fitter as F
from t41_eval import clipped, zoo5, hybrid, blocks

OUTD = os.path.normpath(os.path.join(HERE, "..", "out"))
FOLDS = ("V1", "VM")
NAMES = ["ens", "zoo8", "zoo5", "LGBr", "CB", "PFN"]
C17B = {"RH": (0.55, 0.45, 0.0), "T": (0.40, 0.45, 0.15), "U": (0.55, 0.30, 0.15), "V": (0.55, 0.35, 0.10)}
REF = "C17b_analog"
BAR, BAR_P5 = 0.0015, 0.0


def weights(adds, modelled):
    """(4, 6) weights: C17b plus the new members {name: w}; per variable, min(w/2, LGBr) from LGBr, rest from ens."""
    W = []
    for v, (e, z, l) in C17B.items():
        row = dict(ens=e, zoo8=0.0, zoo5=z, LGBr=l, CB=0.0, PFN=0.0)
        for n, w in adds.items():
            if v not in modelled[n]:
                continue
            take = min(w / 2, row["LGBr"])
            row["LGBr"] -= take
            row["ens"] -= w - take
            row[n] += w
        assert min(row.values()) >= -1e-12, (v, row)
        W.append([row[n] for n in NAMES])
    return np.array(W)


def load_res(name, fold, tv):
    """Residual (len(tv), 70, 35, 4) float32 from out/t45/<name>_<fold>.npz (0 where not predicted) + its info."""
    p = f"{OUTD}/t45/{name}_{fold.lower()}.npz"
    if not os.path.exists(p):
        return None, None
    z = np.load(p)
    pos = {k: i for i, k in enumerate(tv)}
    R = np.zeros((len(tv), 70, 35, 4), np.float32)
    ii = np.array([pos[k] for k in z["t"].astype(str)])
    R[ii] = z["R"].astype(np.float32)
    js = json.load(open(p.replace(".npz", ".json")))
    return R, js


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
    ST, alone, base_chk, modelled, kinfo = {}, {}, {}, {}, {}
    for fold in FOLDS:
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        tag = fold.lower()
        z5 = zoo5(fold)
        Ps = [mean_of(BASE[fold]), clipped(f"{OUTD}/t29/zoo8_{fold}.npy"), z5, clipped(f"{OUTD}/t22b/LGBr_{tag}_val.npy")]
        for n in ("CB", "PFN"):
            R, js = load_res(n, fold, tv)
            if R is None:
                print(f"{n} {fold}: missing, member = zoo5 (weight rows of {n} skipped)", flush=True)
                modelled[n] = set()
                Ps.append(z5.copy())
                continue
            vs = set(js["args"]["vars"])
            modelled[n] = vs if n not in modelled else modelled[n] & vs
            M = z5 + R
            M[..., 0] = np.clip(M[..., 0], 0, 100)
            Ps.append(M)
            kinfo[f"{n}_{fold}"] = {k: js.get(k) for k in ("val_zoo5_kernel", f"val_{n}_member", "minutes", "info",
                                                         "tabpfn", "gpu", "catboost")}
            del R
        bj = json.load(open(f"{OUTD}/t45/zoo5base_{tag}.json"))
        ms = hours(tv) % 3 == 0
        loc = z5[ms].astype(np.float64).sum((0, 1, 2))
        base_chk[fold] = {"kernel_heldout_sum": bj["check_sum_per_var"], "local_zoo5_sum": loc.round(3).tolist(),
                          "rel_diff": (np.abs(loc - bj["check_sum_per_var"]) / np.abs(loc)).tolist(),
                          "kernel_heldout_score": bj.get("heldout_score_scored"),
                          "local_zoo5_score": score(z5, Yv, tv)[0], "oof_block_scores": bj["oof_block_scores"],
                          "blocks": bj["blocks_first_last_day_rows"]}
        H0 = np.load(f"{OUTD}/t25/H00_{fold}_val.npy").astype(np.float32)
        m0 = hours(tv) == 0
        for P in Ps + [H0]:
            assert P.shape == Yv.shape
        assert np.isfinite(H0[m0]).all() and all(np.isfinite(P[ms]).all() for P in Ps)
        ST[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        alone[fold] = {n: score(P, Yv, tv)[0] for n, P in zip(NAMES, Ps)}
        alone[fold].update({f"{n}_r": dict(zip(VARS, (score(P, Yv, tv)[1][v] / c for v, c in zip(VARS, F.CNORM))))
                            for n, P in zip(NAMES, Ps)})
        del Ps, H0, z5
        print(fold, "stats done", f"{time.time() - t0:.0f}s", flush=True)

    COMBOS = {REF: {}}
    for n in ("CB", "PFN"):
        if modelled[n]:
            for w in (0.10, 0.20):
                COMBOS[f"{n}{int(w * 100)}"] = {n: w}
    if modelled["CB"] and modelled["PFN"]:
        COMBOS["CB10+PFN10"] = {"CB": 0.10, "PFN": 0.10}
        COMBOS["CB20+PFN20"] = {"CB": 0.20, "PFN": 0.20}       # informational only (not pre-registered)
    INFO_ONLY = {"CB20+PFN20"} & set(COMBOS)
    W = {k: weights(v, modelled) for k, v in COMBOS.items()}
    COEF = {}
    for k, w in W.items():
        C = np.zeros((8, 4, len(NAMES) + 1))
        C[:, :, :-1] = w[None]
        C[0, :, :-1] *= (1 - A13)[:, None]
        C[0, :, -1] = A13
        COEF[k] = C
    nd = {f: ST[f]["n"].sum(1) for f in FOLDS}
    EV = {f: {k: F.evaluate(ST[f], COEF[k]) for k in COMBOS} for f in FOLDS}
    rows = []
    for k in COMBOS:
        o = {"name": k, "adds": COMBOS[k], "W_var_x_" + "_".join(NAMES): W[k].round(4).tolist()}
        for f in FOLDS:
            s, r, sse, _ = EV[f][k]
            sr, rr, sser, _ = EV[f][REF]
            p = {"score": s, "r_RH_T_U_V": r.round(5).tolist(), "gain_vs_C17b": s - sr,
                 "dr_vs_C17b": (r - rr).round(5).tolist()}
            if k != REF:
                p["boot_vs_C17b"] = F.paired_day_bootstrap(sse, sser, nd[f], k=10, draws=10000, seed=0)
                p["blocks_vs_C17b"] = [(b0, b1, round(x - y, 5)) for (b0, b1, x), (_, _, y)
                                       in zip(blocks(sse, nd[f], ST[f]["days"]), blocks(sser, nd[f], ST[f]["days"]))]
                p["gain_vs_C17b_00UTC_only"] = F.evaluate(ST[f], hybrid(COEF[k], COEF[REF]))[0] - sr
            o[f] = p
        o["pre_registered"] = k not in INFO_ONLY
        if k != REF:
            o["pass"] = o["pre_registered"] and bool(all(o[f]["gain_vs_C17b"] >= BAR and o[f]["boot_vs_C17b"]["p5"] > BAR_P5 for f in FOLDS))
        rows.append(o)
    R_ = {o["name"]: o for o in rows}
    t41 = {o["name"]: o for o in json.load(open(f"{OUTD}/t41/t41_eval.json"))["rows"]}
    checks = {"C17b_analog_vs_t41": {f: R_[REF][f]["score"] - t41["C17b"][f]["score"] for f in FOLDS}}
    checks["ok"] = all(abs(v) < 2e-6 for v in checks["C17b_analog_vs_t41"].values())
    assert checks["ok"], checks
    res = {"names": NAMES, "bar": {"gain": BAR, "p5": BAR_P5}, "ref": REF, "checks": checks, "base_check": base_chk,
           "modelled": {k: sorted(v) for k, v in modelled.items()}, "kernel_info": kinfo, "alone": alone,
           "rows": rows, "passing": [o["name"] for o in rows if o.get("pass")],
           "minutes": (time.time() - t0) / 60,
           "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    np.savez(COEF_NPZ, **{f"{k}|C13halpha": COEF[k] for k in COMBOS})
    print("checks:", json.dumps(checks, default=float))
    print("base check:", json.dumps({f: {k: v for k, v in b.items() if k in ("rel_diff", "kernel_heldout_score",
                                                                            "local_zoo5_score")}
                                     for f, b in base_chk.items()}, default=float))
    print("alone:", {f: {n: round(alone[f][n], 5) for n in NAMES} for f in FOLDS})
    for o in rows:
        print(f"{o['name']:12s} " + " | ".join(
            f"{f} {o[f]['score']:.5f} gain {o[f]['gain_vs_C17b']:+.5f} dr {o[f]['dr_vs_C17b']}" for f in FOLDS)
              + f" | pass {o.get('pass')}")
        if o["name"] != REF:
            print("   " + " | ".join(f"{f} 00 {o[f]['gain_vs_C17b_00UTC_only']:+.5f} boot mean {b['mean']:+.5f} "
                                     f"p5 {b['p5']:+.5f} P>0 {b['P(diff>0)']:.3f}"
                                     for f in FOLDS for b in [o[f]["boot_vs_C17b"]])
                  + "  blocks " + " | ".join(f"{f} " + " ".join(f"{x[2]:+.4f}" for x in o[f]["blocks_vs_C17b"])
                                             for f in FOLDS))
    print("passing:", res["passing"])
    print(f"done {res['minutes']:.1f} min, max RSS {res['max_rss_mb']:.0f} MB")
