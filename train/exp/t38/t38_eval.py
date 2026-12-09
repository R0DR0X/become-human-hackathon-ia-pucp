"""T38: validate the out-of-fold stacker (train/exp/t38/stack.py) on V1 (June) and VM (May) with the T25 fitter.

Per fold f (context f of the out-of-fold files; nothing below reads a held-out WRF frame except to score):
  OOF rows   = the scored hours of f's training rows; U = out-of-fold U-Net (out/t38/T38_<f>_b{0..4}_oof.npz, block
               rows), Z = out-of-fold zoo8 (out/t38/zoo8oof_<f>_scored.npz, from T31), G = interpolated GFS
  selection  = inner 5-block CV over the OOF rows on the grid groups {cell, pool} x features {all, own} x
               sig {0, 1.5} x lam {0.001 .. 10} x intercept {free, none} (stack.inner_cv; the pool / own variants
               and the wider lam range were added after a 3-block look at V1's OOF rows only, no held-out month);
               best pooled official score; then one fit on all OOF rows
  held-out   = scored hours of f's validation month; Z = T29's zoo8_<f>.npy (the reference member), G as above, and
               the stacker applied with three U-Net inputs:
                 U5  = mean of the 5 block models' held-out predictions (the same members as the OOF rows)
                 ens = the ens20 analog (t8_eval.BASE[f], 15 / 6 members): the C18 recipe at test time
                 UB  = the T31 matched 2-seed default U-Net trained on all of f's training rows
Members [ens, zoo8, LGBr, U5, UB, S_U5, S_ens, S_UB]; then the 00 UTC model at 00 UTC with the C13h alphas
(out/t25/t25_eval_v2_coef.npz 'C13h|fitV1'), fixed, the same on both folds; RH clip of every member.
Pre-registered combinations (shared weights):
  refB_C15c  0.55 ens + 0.35 zoo8 + 0.10 LGBr            (reference b: C15c analog from the existing files)
  refA_U5    0.60 U5 + 0.40 zoo8                         (reference a: fixed blend of the same members)
  refA_U5_L  0.55 U5 + 0.35 zoo8 + 0.10 LGBr             refA_UB 0.60 UB + 0.40 zoo8     C15a_analog 0.60 ens + 0.40 zoo8
  ST_U5 = S_U5;  ST_U5_L = 0.90 S_U5 + 0.10 LGBr;  ST_ens, ST_ens_L, ST_UB, ST_UB_L likewise
Bar (T38): ST_ens_L (the C18 recipe) - refB_C15c >= +0.003 on both folds with paired 10-day bootstrap p5 > 0;
also reported: every ST vs its matched fixed blend and vs refB, bootstrap and 5-day blocks.

  python train/exp/t38/t38_eval.py --json train/exp/out/t38/t38_eval.json
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25"),
                os.path.join(HERE, "..", "t29")]
import numpy as np
from common import load, splits, scored, score, gfs_to_wrf
from t8_eval import BASE, mean_of
import fitter as F
import stack as ST
from t29_eval import blocks as day_blocks

OUTD = os.path.normpath(os.path.join(HERE, "..", "out"))
TAG = {"V1": "v1", "VM": "vm", "full": "full"}
K = 5
GRID = [{"groups": g, "feat": f, "sig": s, "lam": l, "intercept": i} for g in ("cell", "pool") for f in ("all", "own")
        for s in (0, 1.5) for l in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0) for i in ("free", "none")]
NAMES = ["ens", "zoo8", "LGBr", "U5", "UB", "S_U5", "S_ens", "S_UB"]
W = lambda **kw: [kw.get(n, 0.0) for n in NAMES]
COMBOS = {"refB_C15c": W(ens=.55, zoo8=.35, LGBr=.10), "C15a_analog": W(ens=.60, zoo8=.40),
          "refA_U5": W(U5=.60, zoo8=.40), "refA_U5_L": W(U5=.55, zoo8=.35, LGBr=.10), "refA_UB": W(UB=.60, zoo8=.40),
          "refA_UB_L": W(UB=.55, zoo8=.35, LGBr=.10),
          "ST_U5": W(S_U5=1), "ST_U5_L": W(S_U5=.9, LGBr=.1), "ST_ens": W(S_ens=1), "ST_ens_L": W(S_ens=.9, LGBr=.1),
          "ST_UB": W(S_UB=1), "ST_UB_L": W(S_UB=.9, LGBr=.1)}
MATCHED = {"ST_U5": "refA_U5", "ST_U5_L": "refA_U5_L", "ST_ens": "C15a_analog", "ST_ens_L": "refB_C15c",
           "ST_UB": "refA_UB", "ST_UB_L": "refA_UB_L"}
PASS_ROW, BAR = "ST_ens_L", 0.003


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def clip(P):
    P = P.astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def oof_data(ctx, d, Gtr):
    """Out-of-fold rows of a context: rows, U, Z, G, Y (n, 2450, 4), hour index, block; held-out U5 (mean of the
    5 block models) with its rows; per-block json reports."""
    tag = TAG[ctx]
    z = np.load(f"{OUTD}/t38/zoo8oof_{tag}_scored.npz")
    rows = z["rows"]
    P = 70 * 35
    U = np.full((len(rows), P, 4), np.nan, np.float32)
    pos = {r: i for i, r in enumerate(rows)}
    held, reps, hrows = None, [], None
    for b in range(K):
        u = np.load(f"{OUTD}/t38/T38_{tag}_b{b}_oof.npz")
        assert str(u["ctx"]) == ctx and int(u["block"]) == b and int(u["k"]) == K
        assert (u["blocks"] == z["blocks"]).all(), "U-Net and zoo8 date blocks differ"
        reps.append(json.load(open(f"{OUTD}/t38/T38_{tag}_b{b}_oof.json")))
        ib, ur = u["is_block"], u["rows"]
        assert (z["blk"][[pos[r] for r in ur[ib]]] == b).all()
        idx = np.array([pos[r] for r in ur[ib]])
        U[idx] = Gtr[ur[ib]] + u["D"][ib].astype(np.float32).reshape(-1, P, 4)
        if ctx != "full":
            h = ur[~ib]
            hrows = h if hrows is None else hrows
            assert (hrows == h).all()
            x = u["D"][~ib].astype(np.float32).reshape(-1, P, 4)
            held = x if held is None else held + x
    assert np.isfinite(U).all(), "some OOF rows have no U-Net prediction"
    G = Gtr[rows]
    Z = clip(G + z["D"].astype(np.float32).reshape(-1, P, 4))
    U = clip(U)
    Y = d["Ytr"][rows].reshape(-1, P, 4)
    out = {"rows": rows, "U": U, "Z": Z, "G": G, "Y": Y, "hb": ST.hour_index(d["ttr"][rows]), "blk": z["blk"],
           "reps": reps}
    if ctx != "full":
        out["held_rows"] = hrows
        out["U5"] = clip(Gtr[hrows] + held / K)
    return out


def select_and_fit(o, gid, log):
    F_ = ST.feats(o["U"], o["Z"], o["G"])
    R = o["Y"].astype(np.float64) - ST.anchor(o["U"], o["Z"])
    S = ST.suff_stats(F_, R, o["hb"], o["blk"], gid, K)
    del F_, R
    cv, base = ST.inner_cv(S, o["U"], o["Z"], o["G"], o["Y"], o["hb"], o["blk"], gid, GRID)
    best = max(cv, key=lambda r: r["score"])
    log(f"  inner CV: anchor {base['anchor']:.5f}  " + "  ".join(f"{k} {v:.5f}" for k, v in base.items() if k != "anchor")
        + f"  best {best}")
    coef, g = ST.fit_config(S, ST.pool_groups(S), gid, best)
    return coef, g, best, cv, base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--folds", nargs="+", default=["V1", "VM"], help="V1 VM (default; the pass needs both)")
    a = ap.parse_args()
    COEF_NPZ = a.json.replace(".json", "_coef.npz")
    assert not os.path.exists(a.json) and not os.path.exists(COEF_NPZ), f"{a.json} exists"
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    A13 = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    Gtr = gfs_to_wrf(d["Xtr"], d).reshape(len(t), -1, 4)
    gid = ST.group_ids(d)
    COEF = {}
    for k, w in COMBOS.items():
        Gz = np.zeros((8, 4, len(NAMES) + 1, len(NAMES) + 1))
        Cf, _ = F.fit_coef(Gz, 1.0, len(NAMES), True, "shared", alpha=tuple(A13), w_fixed=w)
        assert np.allclose(Cf.sum(-1), 1) and np.allclose(Cf[1:, :, :-1], w) and np.allclose(Cf[0, :, -1], A13)
        COEF[k] = Cf
    res = {"grid": GRID, "names": NAMES, "combos": COMBOS, "alpha00": A13.round(4).tolist(), "folds": {}}
    STATS, saved = {}, {}
    for fold in a.folds:
        log(f"== {fold}")
        o = oof_data(fold, d, Gtr)
        r = {"n_oof_frames": int(len(o["rows"])), "unet_block_reports": [
            {k: x[k] for k in ("block", "n_train_rows", "block_score_scored", "heldout_score_scored", "minutes")}
            for x in o["reps"]]}
        A = clip(ST.anchor(o["U"], o["Z"]))
        Y4 = o["Y"].reshape(-1, 70, 35, 4)
        r["oof_scores"] = {n: score(P.reshape(Y4.shape), Y4)[0] for n, P in (("U_oof", o["U"]), ("zoo8_oof", o["Z"]), ("anchor_oof", A))}
        del A
        log(f"  OOF alone: {r['oof_scores']}")
        coef, gpred, best, cv, base = select_and_fit(o, gid, log)
        r.update(best=best, inner_cv=cv, inner_cv_base=base)
        saved[fold] = coef
        # held-out month, scored hours
        va = np.flatnonzero(splits(t)[fold][1])
        vs = va[scored(t[va])]
        assert (o["held_rows"] == vs).all(), "U-Net held-out rows != scored validation rows"
        tv, Yv = t[vs], Y[vs]
        ms = scored(t[va])
        Gv = Gtr[vs]
        P_ = 70 * 35
        R = lambda X: X.reshape(len(vs), P_, 4)
        ens = R(mean_of(BASE[fold])[ms])
        zoo = R(clip(np.load(f"{OUTD}/t29/zoo8_{fold}.npy")[ms]))
        lgb = R(clip(np.load(f"{OUTD}/t22b/LGBr_{TAG[fold]}_val.npy")[ms]))
        UB = R(clip(sum(np.load(f"{OUTD}/t31/T31B_{TAG[fold]}_s{s}_val.npy").astype(np.float32) for s in (0, 1))[ms] / 2))
        U5 = o["U5"]
        hbv = ST.hour_index(tv)
        icp = best["intercept"]
        Ms = {"ens": ens, "zoo8": zoo, "LGBr": lgb, "U5": U5, "UB": UB,
              "S_U5": ST.predict(coef, U5, zoo, Gv, hbv, gpred, icp),
              "S_ens": ST.predict(coef, ens, zoo, Gv, hbv, gpred, icp),
              "S_UB": ST.predict(coef, UB, zoo, Gv, hbv, gpred, icp)}
        H0 = np.load(f"{OUTD}/t25/H00_{fold}_val.npy").astype(np.float32)[ms]
        shp = (len(vs), 70, 35, 4)
        Ps = [Ms[n].reshape(shp) for n in NAMES]
        for P in Ps:
            assert np.isfinite(P).all()
        r["alone"] = {n: score(P, Yv)[0] for n, P in zip(NAMES, Ps)}
        log(f"  held-out alone: " + ", ".join(f"{n} {v:.5f}" for n, v in r["alone"].items()))
        STATS[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        # materialized check of ST_ens_L
        w = np.array(COMBOS["ST_ens_L"], np.float32)
        B = sum(w[i] * Ps[i] for i in range(len(Ps)) if w[i] > 0)
        m0 = hbv == 0
        Q = B.copy()
        Q[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * B[m0]
        r["gram_check_ST_ens_L"] = {"gram": F.evaluate(STATS[fold], COEF["ST_ens_L"])[0], "direct": score(Q, Yv)[0]}
        assert abs(r["gram_check_ST_ens_L"]["gram"] - r["gram_check_ST_ens_L"]["direct"]) < 2e-6, r["gram_check_ST_ens_L"]
        res["folds"][fold] = r
        del o, Ms, Ps, B, Q
        log(f"  {fold} done {time.time() - t0:.0f}s rss {rss_mb():.0f} MB")

    nd = {f: STATS[f]["n"].sum(1) for f in STATS}
    EV = {f: {k: F.evaluate(STATS[f], COEF[k]) for k in COMBOS} for f in STATS}
    rows = []
    for k in COMBOS:
        o = {"name": k, "w_" + "_".join(NAMES): COMBOS[k]}
        for f in STATS:
            s, rr, sse, _ = EV[f][k]
            p = {"score": s, "r_RH_T_U_V": rr.round(5).tolist()}
            refs = ["refB_C15c"] + ([MATCHED[k]] if k in MATCHED else [])
            for ref in dict.fromkeys(refs):
                if ref == k:
                    continue
                sr, rref, sser, _ = EV[f][ref]
                p[f"gain_vs_{ref}"] = s - sr
                p[f"dr_vs_{ref}"] = (rr - rref).round(5).tolist()
                p[f"boot_vs_{ref}"] = F.paired_day_bootstrap(sse, sser, nd[f], k=10, draws=10000, seed=0)
                p[f"blocks_vs_{ref}"] = [(b0, b1, round(x - y, 5)) for (b0, b1, x), (_, _, y)
                                         in zip(day_blocks(sse, nd[f], STATS[f]["days"]),
                                                day_blocks(sser, nd[f], STATS[f]["days"]))]
            o[f] = p
        if k.startswith("ST"):
            o["pass_vs_refB"] = bool(all(o[f]["gain_vs_refB_C15c"] >= BAR and o[f]["boot_vs_refB_C15c"]["p5"] > 0
                                         for f in STATS))
        rows.append(o)
    R_ = {o["name"]: o for o in rows}
    res["rows"] = rows
    res["pass_row"] = PASS_ROW
    res["pass"] = R_[PASS_ROW]["pass_vs_refB"] and set(STATS) == {"V1", "VM"}
    res["minutes"] = (time.time() - t0) / 60
    res["max_rss_mb"] = rss_mb()
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    np.savez(COEF_NPZ, **{f"{f}|{k}": v for f, c in saved.items() for k, v in c.items() if k in ("mu", "sd", "beta", "rbar", "groups")},
             **{f"combo|{k}": v for k, v in COEF.items()})
    for f in STATS:
        b = res["folds"][f]["best"]
        log(f"{f}: best {b['groups']} {b['feat']} sig {b['sig']} lam {b['lam']} intercept {b['intercept']} inner-CV {b['score']:.5f} "
            f"(anchor {res['folds'][f]['inner_cv_base']['anchor']:.5f})")
    for o in rows:
        line = f"{o['name']:12s} "
        for f in STATS:
            p = o[f]
            line += f"| {f} {p['score']:.5f} "
            for ref in [x for x in p if x.startswith("gain_vs_")]:
                rn = ref[8:]
                bt = p[f"boot_vs_{rn}"]
                line += f"vs {rn} {p[ref]:+.5f} (p5 {bt['p5']:+.5f}) "
        log(line + (f"| pass {o['pass_vs_refB']}" if "pass_vs_refB" in o else ""))
    for o in rows:
        for f in STATS:
            for x in o[f]:
                if x.startswith("blocks_vs_"):
                    log(f"  blocks {o['name']} {f} {x[10:]}: " + " ".join(f"{b[2]:+.4f}" for b in o[f][x]))
    log(f"PASS ({PASS_ROW} vs refB_C15c, >= +{BAR} both folds, p5 > 0): {res['pass']}")
    log(f"done {res['minutes']:.1f} min, max RSS {res['max_rss_mb']:.0f} MB")
