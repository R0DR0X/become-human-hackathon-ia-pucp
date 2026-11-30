"""T58 validation (private Kaggle CPU kernel bh-t58-val): the T54 (a) rollout member R in its own blend slot of the
C18a analog, weights per variable group chosen leave-one-block-out, judged by the L94 rule.  Pre-registration:
train/exp/t58/PREREG.md; shared code: t58_lib.py (+ t54_lib.py, a byte copy of train/exp/t54/t54_lib.py).

Inputs (read-only, sha256-checked): the V1 / VM U-Net validation files and LGBr (train/exp/t50/inputs_sha256.json,
as bh-t54-val) and the 3 Da seeds of T51/T52 (private dataset bh-t58-da, train/exp/t58/da_sha256.json).  zoo5 and the
00 UTC model are refitted here from the official data (deterministic, as bh-t54-val).

  OPENBLAS_NUM_THREADS=1 python train/exp/t58/t58_val.py --out DIR --workers 4 [--smoke 3]
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t50")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
import fitter as F
from common import splits, hours, C as CNORM

FOLDS = ("V1", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = train/exp/t8_eval.BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in FOLDS}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(HERE, "da_sha256.json")))
# checks (PREREG.md)
T41 = {"V1": 0.49442, "VM": 0.44690}                   # C17b analog (t41_eval.json)
T51_C18A = {"V1": 0.49612, "VM": 0.44803}              # T51 C17b_Da (3-seed Da) = C18a analog
T54_ALONE = {"V1": 0.40670, "VM": 0.35331}             # T54 (a) R alone
CTX, TMP = None, None


def run_task(task):
    fold, name = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    P = L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"]
    path = f"{TMP}/{fold}_{name}.npy"
    np.save(path, P)
    return task, path, round(time.time() - t0, 1)


def clip_rh(P):
    P = P.copy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def mean_members(Ps):
    return clip_rh(sum(clip_rh(P).astype(np.float32) for P in Ps) / np.float32(len(Ps)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t58tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA[f]}}
    bad = {}
    for n, s in need.items():
        try:
            L.find_input(n, s)
        except AssertionError as e:
            bad[n] = str(e)
    assert not bad, json.dumps(bad, indent=1)
    log("all", len(need), "inputs match their sha256")
    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr

    # ------------------------------------------------------------ zoo5 fits (V1, VM; all training days)
    tasks = [(f, n) for f in FOLDS for n in L.Z5]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]])
    files, secs = {}, {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for task, path, s in pool.imap_unordered(run_task, tasks):
            files[task], secs["_".join(task)] = path, s
            log(f"fit {task} {s}s [{len(files)}/{len(tasks)}] rss {L.rss_mb():.0f} MB")

    # ------------------------------------------------------------ fold members (as bh-t54-val, plus Da)
    Xg = ctx.G[:ntr].reshape(ntr, 70, 35, 4)
    hh_tr = hours(d["ttr"])
    S, inputs_used, models = {}, {}, {}
    for fold in FOLDS:
        tag = fold.lower()
        tr, va = splits(d["ttr"])[fold]
        iva = np.flatnonzero(va)
        ms = hh_tr[iva] % 3 == 0
        rs = iva[ms]
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        m0 = hours(tv) == 0
        ens = None
        for n in BASE[fold]:
            p = L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"])
            inputs_used[f"{n}_val.npy"] = p
            x = np.load(p)[ms].astype(np.float32)
            ens = x if ens is None else ens + x
        ens /= len(BASE[fold])
        p = L.find_input(f"LGBr_{tag}_val.npy", SHA[f"LGBr_{tag}_val.npy"])
        inputs_used[f"LGBr_{tag}_val.npy"] = p
        lgb = np.load(p)[ms].astype(np.float32)
        das, da_args = [], {}
        for k, n in enumerate(DA[fold]):
            p = L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])
            inputs_used[f"{n}_val_scored.npy"] = p
            j = json.load(open(p.replace("_val_scored.npy", ".json")))
            assert j["args"]["split"] == fold and j["args"]["seed"] == k and j["args"]["epochs"] == 40, (n, j["args"])
            assert j["args"].get("single_head") is True and j["args"]["width"] == 64 and j["args"]["lr"] == 1e-3, n
            da_args[n] = {"seed": k, "val_score_json": j.get("val_score")}
            x = np.load(p).astype(np.float32)
            assert x.shape == Yv.shape and np.isfinite(x).all(), (n, x.shape)
            das.append(x)
        da = sum(das) / np.float32(len(das))                 # t51_eval: float32 mean of the seeds, then RH clip
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        models[fold] = mdl
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zm = [np.load(files[(fold, n)]) for n in L.Z5]
        S[fold] = dict(t=tv, Y=Yv, rs=rs, ens_c=clip_rh(ens), da_c=clip_rh(da), lgb_c=clip_rh(lgb), h0_c=clip_rh(h0),
                       zc=mean_members(zm), da_args=da_args)
        days = L.day_sse(Yv, Yv, tv)[2]
        S[fold]["days"], S[fold]["blocks"] = days, L.blocks5(days)
        log(fold, "inputs ready", len(tv), "scored rows", len(days), "days, blocks",
            [len(b) for b in S[fold]["blocks"]], f"rss {L.rss_mb():.0f} MB")
    for p in files.values():
        os.remove(p)

    def ev(Q, f):
        sse, nd, _ = L.day_sse(Q, S[f]["Y"], S[f]["t"])
        return sse, nd

    res = {"smoke_groups": a.smoke, "fit_seconds": secs, "inputs_used": inputs_used,
           "da_runs": {f: S[f]["da_args"] for f in FOLDS},
           "prereg": {"GROUPS": R.GROUPS, "GRID": R.GRID, "W18_ens_Da_zoo5_LGBr_R": R.W18.tolist(),
                      "alpha00": L.ALPHA17.tolist(), "AR": {"K_STATE": A.K_STATE, "K_GFS": A.K_GFS,
                                                            "AR_LAGS": A.AR_LAGS, "LAM_GRID": A.LAM_GRID,
                                                            "INNER_DAYS": A.INNER_DAYS},
                      "L94": [A.L94_GAIN, A.L94_P5, A.L94_BLOCKS, A.L94_VETO]}}

    # ------------------------------------------------------------ R (T54 a) per fold
    li = ctx.lag_rows(A.AR_LAGS)
    resA = {}
    for f in FOLDS:
        ta = time.time()
        B, out, info = R.ar_member(ctx, d, Xg, f, models[f], li, H)
        Par, nfill = R.ar_fields(B, out, S[f]["t"], S[f]["zc"])
        S[f]["ar_c"] = clip_rh(Par)
        info["scored_rows_filled_with_zoo5"] = nfill
        alone = L.score_of(*ev(S[f]["ar_c"], f))
        info["alone_score"], info["alone_r"] = alone[0], alone[1].round(5).tolist()
        info["alone_vs_T54"] = alone[0] - T54_ALONE[f]
        info["seconds"] = round(time.time() - ta, 1)
        resA[f] = info
        log("R", f, json.dumps({k: v for k, v in info.items() if k != "inner_days"}, default=float))
    res["R"] = resA

    # ------------------------------------------------------------ Gram stats, references and checks
    st, ref_sse = {}, {}
    alpha = L.ALPHA17
    C18A = R.coef(R.W18, alpha)
    for f in FOLDS:
        s = S[f]
        Ps = [s["ens_c"], s["da_c"], s["zc"], s["lgb_c"], s["ar_c"]]
        st[f] = F.fold_stats(Ps, s["Y"], s["t"], h00=s["h0_c"])
        assert st[f]["days"] == list(s["days"]), (f, "day order")
        ref_sse[f] = (R.day_sse(st[f]["G"], C18A), st[f]["n"].sum(1))
    chk = {}
    for f in FOLDS:
        s = S[f]
        Q17 = clip_rh(L.materialize([s["ens_c"], s["zc"], s["lgb_c"]], s["h0_c"], L.W17, alpha, s["t"]))
        Q18 = clip_rh(L.materialize([s["ens_c"], s["da_c"], s["zc"], s["lgb_c"], s["ar_c"]], s["h0_c"], R.W18, alpha,
                                    s["t"]))
        sc17 = L.score_of(*ev(Q17, f))[0]
        e18, nd18 = ev(Q18, f)
        sc18 = L.score_of(e18, nd18)[0]
        chk[f] = {"C17b_analog": sc17, "C17b_vs_t41": sc17 - T41[f], "C18a_analog": sc18,
                  "C18a_vs_T51": sc18 - T51_C18A[f],
                  "gram_vs_materialised_rel": float(np.abs(ref_sse[f][0] - e18).max() / e18.max()),
                  "selftest_w0_gain": L.score_of(R.day_sse(st[f]["G"], R.coef(R.weights({}), alpha)),
                                                 ref_sse[f][1])[0] - L.score_of(*ref_sse[f])[0],
                  "R_alone_vs_T54": resA[f]["alone_vs_T54"]}
    res["checks"] = chk
    log("checks", json.dumps(chk))
    if not a.smoke:
        for f in FOLDS:
            assert abs(chk[f]["C17b_vs_t41"]) < 5e-5, chk[f]
            assert abs(chk[f]["C18a_vs_T51"]) < 2e-4, chk[f]
            assert abs(chk[f]["R_alone_vs_T54"]) < 1e-4, chk[f]
        assert all(chk[f]["gram_vs_materialised_rel"] < 1e-3 and chk[f]["selftest_w0_gain"] == 0 for f in FOLDS), chk

    def report_sse(sse_d, f):
        nd = ref_sse[f][1]
        sc, r = L.score_of(sse_d, nd)
        sr, rr = L.score_of(*ref_sse[f])
        bs = [L.score_of(sse_d[i], nd[i])[0] for i in S[f]["blocks"]]
        br = [L.score_of(ref_sse[f][0][i], nd[i])[0] for i in S[f]["blocks"]]
        bt = L.boot(sse_d, ref_sse[f][0], nd)
        return {"score": sc, "ref_score": sr, "r_RH_T_U_V": r.round(5).tolist(), "gain": sc - sr,
                "dr": (r - rr).round(5).tolist(), "p5": bt["p5"], "boot": bt,
                "block_gains": [round(x - y, 5) for x, y in zip(bs, br)]}

    # ------------------------------------------------------------ leave-one-block-out weights (PREREG)
    allb = [(f, b) for f in FOLDS for b in range(len(S[f]["blocks"]))]
    dmask = lambda f, b: np.isin(np.arange(len(S[f]["days"])), S[f]["blocks"][b])
    sse = {f: np.zeros((len(S[f]["days"]), 4)) for f in FOLDS}
    chosen = {}
    for f, b in allb:
        parts = [(st[ff]["G"][dmask(ff, bb)], st[ff]["n"][dmask(ff, bb)]) for ff, bb in allb if (ff, bb) != (f, b)]
        w, _ = R.choose(parts, alpha)
        chosen[f"{f}_{b}"] = w
        m = dmask(f, b)
        sse[f][m] = R.day_sse(st[f]["G"][m], R.coef(R.weights(w), alpha))
    w_all, curve_all = R.choose([(st[f]["G"], st[f]["n"]) for f in FOLDS], alpha)
    lobo = {f: report_sse(sse[f], f) for f in FOLDS}
    verdict = A.l94(lobo["V1"]["gain"], lobo["V1"]["p5"], lobo["V1"]["block_gains"], lobo["VM"]["gain"])
    res["lobo"] = {"report": lobo, "w_per_heldout_block": chosen, "w_all_12_blocks": w_all,
                   "objective_curve_all_12_blocks": curve_all, "L94": verdict}
    res["verdict"] = "pass" if verdict["pass"] else "no pass (L94)"
    log("LOBO", json.dumps(chosen), "all 12:", w_all)
    log("LOBO", {f: [round(lobo[f]["gain"], 5), round(lobo[f]["p5"], 5)] for f in FOLDS},
        "V1 blocks", lobo["V1"]["block_gains"], "VM blocks", lobo["VM"]["block_gains"], res["verdict"])

    # ------------------------------------------------------------ diagnostics (not used for the decision)
    diag = {}
    for x in R.GRID:
        for y in R.GRID:
            Cf = R.coef(R.weights({"RH_T": x, "U_V": y}), alpha)
            diag[f"RH_T={x}_U_V={y}"] = {f: {k: v for k, v in report_sse(R.day_sse(st[f]["G"], Cf), f).items()
                                             if k in ("gain", "p5", "dr", "block_gains")} for f in FOLDS}
    res["diag_fixed"] = diag
    corr = {}
    for f in FOLDS:
        s = S[f]
        Q18 = clip_rh(L.materialize([s["ens_c"], s["da_c"], s["zc"], s["lgb_c"], s["ar_c"]], s["h0_c"], R.W18, alpha,
                                    s["t"]))
        cd, cr = A.day_err_corr(s["ar_c"], Q18, s["Y"], s["t"])
        cdd, crd = A.day_err_corr(s["ar_c"], s["da_c"], s["Y"], s["t"])
        corr[f] = {"day_mean_err_vs_C18a": cd, "raw_err_vs_C18a": cr, "day_mean_err_vs_Da": cdd, "raw_err_vs_Da": crd}
    res["corr"] = corr
    log("corr", json.dumps(corr))
    res["minutes"] = round((time.time() - t0) / 60, 2)
    res["max_rss_mb"] = round(L.rss_mb())
    json.dump(res, open(f"{a.out}/t58_val.json", "w"), indent=1, default=float)
    summ = {"checks": chk, "w_all_12": w_all, "lobo": {f: [lobo[f]["gain"], lobo[f]["p5"]] for f in FOLDS},
            "V1_blocks": lobo["V1"]["block_gains"], "L94": verdict, "verdict": res["verdict"],
            "R_alone": {f: resA[f]["alone_score"] for f in FOLDS}, "lam": {f: resA[f]["lam"] for f in FOLDS}}
    log("SUMMARY", json.dumps(summ, default=float))
    log("DONE")
