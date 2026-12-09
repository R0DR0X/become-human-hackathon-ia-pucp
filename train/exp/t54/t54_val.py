"""T54 validation (private Kaggle CPU kernel bh-t54-val): items (a) AR rollout, (b) distance-gated ens/zoo weight,
(c) zoo5 learning curve, all against the C17b analog on V1 (June) and VM (May).  See t54_lib.py for the
pre-registered settings and kill tests.

Inputs (attached read-only, sha256-checked against train/exp/t50/inputs_sha256.json): the V1 / VM U-Net validation
files (bh-sweep1, bh-unet6k, bh-unet7 kernel outputs and the private dataset bh-t50-v1members) and LGBr
(bh-t22b-v1 / bh-t22b-vm).  zoo5 members and the 00 UTC model are refitted here from the official data (deterministic,
as bh-t50-val).

REF ("C17b analog"): [ens, zoo5, LGBr] with the C17b weights, RH clipped per member, 00 UTC model with the C17b alphas,
final RH clip (t41_eval with float32 zoo members; bh-t50-val scored V1 0.49443 / VM 0.44692).

  OPENBLAS_NUM_THREADS=1 python train/exp/t54/t54_val.py --out DIR --workers 4 [--smoke 3]
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t50")]
import numpy as np
import t50_lib as L
import t54_lib as A
import zoo
import h00 as H
import fitter as F
from common import splits, hours, C as CNORM

FOLDS = ("V1", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = train/exp/t8_eval.BASE
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
CTX, TMP = None, None


def fit_rows(fold, frac):
    """Fold training rows restricted to the last `frac` of its training days."""
    tri, pri = CTX.rows(fold)
    if frac >= 1.0:
        return tri, pri, len(set(A.day_of(CTX.t[tri])))
    day = A.day_of(CTX.t[tri])
    days = sorted(set(day))
    keep = days[len(days) - int(round(frac * len(days))):]
    return tri[np.isin(day, keep)], pri, len(keep)


def run_task(task):
    fold, name, frac = task
    t0 = time.time()
    tri, pri, nd = fit_rows(fold, frac)
    P = L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"]
    path = f"{TMP}/{fold}_{name}_{frac}.npy"
    np.save(path, P)
    return task, path, nd, round(time.time() - t0, 1)


def clip_rh(P):
    P = P.copy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def mean_members(Ps, clip_each=True):
    Q = sum((clip_rh(P) if clip_each else P).astype(np.float32) for P in Ps) / np.float32(len(Ps))
    return clip_rh(Q) if clip_each else Q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t54tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    need = [f"{n}_val.npy" for f in FOLDS for n in BASE[f]] + ["LGBr_v1_val.npy", "LGBr_vm_val.npy"]
    bad = {}
    for n in need:
        try:
            L.find_input(n, SHA[n])
        except AssertionError as e:
            bad[n] = str(e)
    assert not bad, json.dumps(bad, indent=1)
    log("all", len(need), "inputs match inputs_sha256.json")
    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr

    # ------------------------------------------------------------ zoo5 fits: V1 at 4 fractions, VM full
    tasks = [("V1", n, fr) for fr in A.FRACS for n in L.Z5] + [("VM", n, 1.0) for n in L.Z5]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]] * x[2])
    files, ndays, secs = {}, {}, {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for task, path, nd, s in pool.imap_unordered(run_task, tasks):
            files[task], secs["_".join(map(str, task))] = path, s
            ndays[(task[0], task[2])] = nd
            log(f"fit {task} {s}s days {nd} [{len(files)}/{len(tasks)}] rss {L.rss_mb():.0f} MB")

    # ------------------------------------------------------------ fold inputs (as bh-t50-val)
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
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        models[fold] = mdl
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zs = {fr: [np.load(files[(fold, n, fr)]) for n in L.Z5] for fr in (A.FRACS if fold == "V1" else (1.0,))}
        S[fold] = dict(t=tv, Y=Yv, rs=rs, ens_c=clip_rh(ens), lgb_c=clip_rh(lgb), h0_c=clip_rh(h0),
                       zmem=zs[1.0], zc={fr: mean_members(v) for fr, v in zs.items()})
        days = L.day_sse(Yv, Yv, tv)[2]
        S[fold]["days"], S[fold]["blocks"] = days, L.blocks5(days)
        log(fold, "inputs ready", len(tv), "scored rows", len(days), "days, blocks",
            [len(b) for b in S[fold]["blocks"]], f"rss {L.rss_mb():.0f} MB")
    for p in files.values():
        os.remove(p)

    def ev(Q, f):
        sse, nd, _ = L.day_sse(Q, S[f]["Y"], S[f]["t"])
        return sse, nd

    def blend(f, zc):
        s = S[f]
        return clip_rh(L.materialize([s["ens_c"], zc, s["lgb_c"]], s["h0_c"], L.W17, L.ALPHA17, s["t"]))

    REF = {f: blend(f, S[f]["zc"][1.0]) for f in FOLDS}
    ref_sse = {f: ev(REF[f], f) for f in FOLDS}

    def report_sse(sse_d, f, extra=None):
        o = dict(extra or {})
        nd = ref_sse[f][1]
        s, r = L.score_of(sse_d, nd)
        sr, rr = L.score_of(*ref_sse[f])
        bs = [L.score_of(sse_d[i], nd[i])[0] for i in S[f]["blocks"]]
        br = [L.score_of(ref_sse[f][0][i], nd[i])[0] for i in S[f]["blocks"]]
        bt = L.boot(sse_d, ref_sse[f][0], nd)
        o.update({"score": s, "r_RH_T_U_V": r.round(5).tolist(), "gain": s - sr, "dr": (r - rr).round(5).tolist(),
                  "p5": bt["p5"], "boot": bt, "block_gains": [round(x - y, 5) for x, y in zip(bs, br)]})
        return o

    def report(Q):
        return {f: report_sse(ev(Q[f], f)[0], f) for f in FOLDS}

    def verdict(rep):
        return A.l94(rep["V1"]["gain"], rep["V1"]["p5"], rep["V1"]["block_gains"], rep["VM"]["gain"])

    res = {"smoke_groups": a.smoke, "fit_seconds": secs, "inputs_used": inputs_used,
           "settings": {"K_STATE": A.K_STATE, "K_GFS": A.K_GFS, "AR_LAGS": A.AR_LAGS, "LAM_GRID": A.LAM_GRID,
                        "INNER_DAYS": A.INNER_DAYS, "zoo_weight_of_AR": "1/6 (6th equal member of zoo5)",
                        "KILL_GAIN_A": A.KILL_GAIN_A, "KILL_CORR_A": A.KILL_CORR_A, "KILL_R_B": A.KILL_R_B,
                        "D0": A.D0, "KAPPA_GRID": [float(A.KAPPA_GRID[0]), float(A.KAPPA_GRID[-1]), 0.01],
                        "FRACS": A.FRACS, "L94": [A.L94_GAIN, A.L94_P5, A.L94_BLOCKS, A.L94_VETO]}}
    res["REF"] = {f: {"score": L.score_of(*ref_sse[f])[0], "vs_t41": L.score_of(*ref_sse[f])[0] - L.C17B_T41[f]}
                  for f in FOLDS}
    log("REF", res["REF"])

    # ------------------------------------------------------------ (a) AR rollout
    li = ctx.lag_rows(A.AR_LAGS)
    resA = {"folds": {}}
    QA = {}
    for f in FOLDS:
        ta = time.time()
        tri, pri = ctx.rows(f)
        B = A.Basis(ctx.Yf[tri])
        gz = B.z(ctx.G, A.K_GFS)                                             # (n_all, 100)
        zf = np.full((ntr, 4 * A.K_STATE), np.nan)
        zf[tri] = B.z(ctx.Yf[tri])
        # inner lambda selection on the last INNER_DAYS training days
        day_tr = A.day_of(ctx.t[tri])
        inner = sorted(set(day_tr))[-A.INNER_DAYS:]
        mi = np.isin(day_tr, inner)
        tra, trb = tri[~mi], tri[mi]
        pa = A.transitions(ctx.t, ctx.hh, tra)
        Xa = A.ar_design(zf[pa[:, 0]], gz, li, pa[:, 1], ctx.hh)
        dza = zf[pa[:, 1]] - zf[pa[:, 0]]
        mdl_a = H.fit_h00(d, Xg, tra[ctx.hh[tra] == 0], lam=0.01, rh_phys=False)
        r0b = trb[ctx.hh[trb] == 0]
        z0b = dict(zip(A.day_of(ctx.t[r0b]), B.z(H.predict_h00(mdl_a, d["Xtr"][r0b], Xg[r0b]).reshape(-1, 2450, 4))))
        scb = trb[np.isin(ctx.hh[trb], A.SCORED[1:])]
        inner_sse = {}
        for lam in A.LAM_GRID:
            m = A.fit_ar(Xa, dza, lam)
            out, _, _ = A.rollout(m, ctx.t, ctx.hh, trb, z0b, gz, li)
            inner_sse[lam] = float(sum(((out[ctx.t[r]] - zf[r]) ** 2).sum() for r in scb if ctx.t[r] in out))
        # persistence of the 00 UTC state (A = I, no forcing) as an inner reference
        pers = float(sum(((z0b[ctx.t[r][:8]] - zf[r]) ** 2).sum() for r in scb if ctx.t[r][:8] in z0b))
        lam = min(inner_sse, key=inner_sse.get)
        pr = A.transitions(ctx.t, ctx.hh, tri)
        m = A.fit_ar(A.ar_design(zf[pr[:, 0]], gz, li, pr[:, 1], ctx.hh), zf[pr[:, 1]] - zf[pr[:, 0]], lam)
        r0 = pri[ctx.hh[pri] == 0]
        z0 = dict(zip(A.day_of(ctx.t[r0]), B.z(H.predict_h00(models[f], d["Xtr"][r0], Xg[r0]).reshape(-1, 2450, 4))))
        out, miss, no0 = A.rollout(m, ctx.t, ctx.hh, pri, z0, gz, li)
        tv = S[f]["t"]
        have = np.array([k in out for k in tv])
        Z = np.stack([out[k] if k in out else np.zeros(4 * A.K_STATE) for k in tv])
        Par = B.back(Z).reshape(-1, 70, 35, 4)
        zc5 = S[f]["zc"][1.0]
        Par[~have] = zc5[~have]                                             # days without a 00 UTC frame: zoo5
        Par_c = clip_rh(Par)
        zc6 = mean_members(S[f]["zmem"] + [Par])
        QA[f] = blend(f, zc6)
        cday, craw = A.day_err_corr(Par_c, REF[f], S[f]["Y"], tv)
        cday_z, craw_z = A.day_err_corr(Par_c, zc5, S[f]["Y"], tv)
        cday_e, craw_e = A.day_err_corr(Par_c, S[f]["ens_c"], S[f]["Y"], tv)
        alone = L.score_of(*ev(Par_c, f))
        rh = {}
        for h in A.SCORED:
            mh = hours(tv) == h
            e = Par_c[mh].astype(np.float64) - S[f]["Y"][mh]
            rh[h] = (np.sqrt((e ** 2).mean((0, 1, 2))) / CNORM).round(4).tolist()
        resA["folds"][f] = {"lam": lam, "inner_zspace_sse": inner_sse, "inner_persistence_sse": pers,
                            "n_transitions": int(len(pr)), "n_inner_fit_transitions": int(len(pa)),
                            "inner_days": inner, "basis_explained_var": [round(x, 4) for x in B.evr],
                            "missing_hours_in_rollout": miss, "days_without_00": no0,
                            "scored_rows_filled_with_zoo5": int((~have).sum()),
                            "alone_score": alone[0], "alone_r": alone[1].round(5).tolist(), "alone_r_by_hour": rh,
                            "corr_day_mean_err_vs_REF": cday, "corr_raw_err_vs_REF": craw,
                            "corr_day_mean_err_vs_zoo5": cday_z, "corr_raw_err_vs_zoo5": craw_z,
                            "corr_day_mean_err_vs_ens": cday_e, "corr_raw_err_vs_ens": craw_e,
                            "seconds": round(time.time() - ta, 1)}
        log("AR", f, json.dumps({k: v for k, v in resA["folds"][f].items()
                                 if k not in ("inner_days", "alone_r_by_hour")}, default=float))
        del gz, zf
    resA["blend"] = report(QA)
    g1 = resA["blend"]["V1"]["gain"]
    c1 = resA["folds"]["V1"]["corr_day_mean_err_vs_REF"]
    resA["kill"] = {"V1_gain<+0.0005": bool(g1 < A.KILL_GAIN_A), "V1_day_corr>=0.92": bool(c1 >= A.KILL_CORR_A)}
    resA["killed"] = bool(any(resA["kill"].values()))
    resA["L94"] = verdict(resA["blend"])
    resA["verdict"] = "killed" if resA["killed"] else ("pass" if resA["L94"]["pass"] else "no pass (L94)")
    res["a"] = resA
    log("a", resA["verdict"], {f: [round(resA["blend"][f]["gain"], 5), round(resA["blend"][f]["p5"], 5)]
                               for f in FOLDS}, resA["blend"]["V1"]["block_gains"], "corr", round(c1, 4))

    # ------------------------------------------------------------ (b) distance-gated ens / zoo weight
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    resB = {"folds": {}, "groups": {}}
    dist, st = {}, {}
    for f in FOLDS:
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        vd = S[f]["days"]
        dist[f] = {}
        e_ens, nd = ev(S[f]["ens_c"], f)
        e_zoo, _ = ev(S[f]["zc"][1.0], f)
        diff = A.per_day_r(e_ens, nd) - A.per_day_r(e_zoo, nd)                    # (D, 4)
        resB["folds"][f] = {"n_train_days": len(trd), "groups": {}}
        for g, vs in A.GROUPS.items():
            trX = np.array([dm[x][list(vs)] for x in trd])
            vX = np.array([dm[x][list(vs)] for x in vd])
            dg = A.mahalanobis(vX, trX)
            dist[f][g] = dg
            y = diff[:, list(vs)].mean(1)
            r = float(np.corrcoef(y, dg)[0, 1])
            resB["folds"][f]["groups"][g] = {"corr_ens_minus_zoo_vs_d": r, "d": dg.round(3).tolist(),
                                             "ens_minus_zoo_r": y.round(5).tolist(),
                                             "n_days_d_gt_D0": int((dg > A.D0).sum()),
                                             "d_train_max": float(A.mahalanobis(trX, trX).max())}
        st[f] = F.fold_stats([S[f]["ens_c"], S[f]["zc"][1.0], S[f]["lgb_c"]], S[f]["Y"], S[f]["t"],
                             h00=S[f]["h0_c"])
        assert st[f]["days"] == list(vd), (f, "day order")
    keep = []
    for g in A.GROUPS:
        rs_ = [resB["folds"][f]["groups"][g]["corr_ens_minus_zoo_vs_d"] for f in FOLDS]
        ok = all(abs(x) >= A.KILL_R_B for x in rs_) and np.sign(rs_[0]) == np.sign(rs_[1])
        resB["groups"][g] = {"r_V1_VM": rs_, "kept": bool(ok)}
        if ok:
            keep.append(g)
    W0 = L.W17
    # check: Gram SSE with kappa 0 == materialised REF
    for f in FOLDS:
        C0 = A.gate_coef(W0, L.ALPHA17, dist[f], {})
        dev = float(np.abs(A.gram_day_sse(st[f]["G"], C0) - ref_sse[f][0]).max() / ref_sse[f][0].max())
        resB.setdefault("check_gram_vs_REF_rel", {})[f] = dev
        assert dev < 1e-3, (f, dev)

    def gate_lobo(groups):
        """Leave-one-block-out kappa per group over the 12 blocks of V1 + VM -> per-fold per-day SSE, kappas."""
        allb = [(f, b) for f in FOLDS for b in range(len(S[f]["blocks"]))]
        dmask = lambda f, b: np.isin(np.arange(len(S[f]["days"])), S[f]["blocks"][b])
        sse = {f: np.zeros((len(S[f]["days"]), 4)) for f in FOLDS}
        kap = {}
        for f, b in allb:
            others = [k for k in allb if k != (f, b)]
            Gl = [st[ff]["G"][dmask(ff, bb)] for ff, bb in others]
            nl = [st[ff]["n"][dmask(ff, bb)] for ff, bb in others]
            dl = [{g: dist[ff][g][dmask(ff, bb)] for g in A.GROUPS} for ff, bb in others]
            kb = {g: A.fit_kappa(Gl, nl, dl, W0, L.ALPHA17, g)[0] for g in groups}
            kap[f"{f}_{b}"] = kb
            m = dmask(f, b)
            Cb = A.gate_coef(W0, L.ALPHA17, {g: dist[f][g][m] for g in A.GROUPS}, kb)
            sse[f][m] = A.gram_day_sse(st[f]["G"][m], Cb)
        Gl = [st[f]["G"] for f in FOLDS]
        nl = [st[f]["n"] for f in FOLDS]
        dl = [dist[f] for f in FOLDS]
        k_all = {g: A.fit_kappa(Gl, nl, dl, W0, L.ALPHA17, g) for g in groups}
        rep = {f: report_sse(sse[f], f) for f in FOLDS}
        return rep, kap, {g: v[0] for g, v in k_all.items()}, {g: [round(x, 6) for x in v[1]] for g, v in k_all.items()}

    if keep:
        rep, kap, k_all, curve = gate_lobo(keep)
        resB["gate"] = {"groups": keep, "lobo": rep, "kappa_lobo": kap, "kappa_all_12_blocks": k_all,
                        "objective_curve_all": curve, "L94": verdict(rep)}
        resB["verdict"] = "pass" if resB["gate"]["L94"]["pass"] else "no pass (L94)"
    else:
        resB["verdict"] = "killed (|r| < 0.2 or sign flip for both groups)"
    # diagnostic only (not the pre-registered path when killed): gate on both groups anyway
    rep, kap, k_all, _ = gate_lobo(list(A.GROUPS))
    resB["diagnostic_gate_both_groups"] = {"lobo": {f: {k: rep[f][k] for k in ("gain", "p5", "block_gains", "dr")}
                                                    for f in FOLDS}, "kappa_all_12_blocks": k_all,
                                           "kappa_lobo": kap}
    # test days vs all training days
    trd = sorted(set(A.day_of(d["ttr"])))
    ted = sorted(set(A.day_of(d["tte"])))
    trX4 = np.array([dm[x] for x in trd])
    teX4 = np.array([dm[x] for x in ted])
    lo, hi = trX4.min(0), trX4.max(0)
    out4 = (teX4 < lo) | (teX4 > hi)
    resB["test"] = {"n_test_days": len(ted), "n_train_days": len(trd),
                    "outside_train_minmax_per_var": dict(zip(["RH", "T", "U", "V"], out4.sum(0).tolist())),
                    "outside_train_minmax_any_var": int(out4.any(1).sum()),
                    "test_mean_minus_train_mean": dict(zip(["RH", "T", "U", "V"],
                                                           (teX4.mean(0) - trX4.mean(0)).round(3).tolist())),
                    "train_sd": dict(zip(["RH", "T", "U", "V"], trX4.std(0, ddof=1).round(3).tolist())),
                    "groups": {}}
    for g, vs in A.GROUPS.items():
        dte = A.mahalanobis(teX4[:, list(vs)], trX4[:, list(vs)])
        dtr = A.mahalanobis(trX4[:, list(vs)], trX4[:, list(vs)])
        resB["test"]["groups"][g] = {"d_test": dte.round(3).tolist(), "n_d_gt_D0": int((dte > A.D0).sum()),
                                     "n_d_gt_train_max": int((dte > dtr.max()).sum()), "train_d_max": float(dtr.max()),
                                     "train_d_p95": float(np.percentile(dtr, 95)),
                                     "n_d_gt_train_p95": int((dte > np.percentile(dtr, 95)).sum()),
                                     "median_d_test": float(np.median(dte))}
    res["b"] = resB
    log("b", resB["verdict"], json.dumps(resB["groups"]), "test", json.dumps(
        {g: {k: v for k, v in x.items() if k != "d_test"} for g, x in resB["test"]["groups"].items()}),
        resB["test"]["outside_train_minmax_per_var"])

    # ------------------------------------------------------------ (c) learning curve on V1
    Ns, rz, rb, sz, sb = [], [], [], [], []
    for fr in A.FRACS:
        zc = S["V1"]["zc"][fr]
        s1, r1 = L.score_of(*ev(zc, "V1"))
        s2, r2 = L.score_of(*ev(blend("V1", zc), "V1"))
        Ns.append(ndays[("V1", fr)])
        rz.append(r1); rb.append(r2); sz.append(s1); sb.append(s2)
    Ns, rz, rb = np.array(Ns, float), np.array(rz), np.array(rb)
    resC = {"N_days": Ns.tolist(), "fracs": A.FRACS, "zoo5_score": sz, "zoo5_r": rz.round(5).tolist(),
            "blend_score": sb, "blend_r": rb.round(5).tolist()}
    Nf = Ns[-1]
    for name, r in (("zoo5", rz), ("blend", rb)):
        Aa, Bb, res_ = A.fit_ab(Ns, r)
        r_now = Aa + Bb / Nf
        r_new = Aa + Bb / (A.EXTRA * Nf)
        resC[f"{name}_fit"] = {"A": Aa.round(5).tolist(), "B": Bb.round(4).tolist(), "rms_resid": res_.round(6).tolist(),
                               "dr_per_var_+25pct": (r_new - r_now).round(6).tolist(),
                               "gain_+25pct": float(-(r_new - r_now).mean()),
                               "gain_infinite_data": float(-(Aa - r_now).mean())}
    res["c"] = resC
    log("c", json.dumps({k: resC[k] for k in ("N_days", "zoo5_score", "blend_score")}),
        json.dumps(resC["zoo5_fit"]), json.dumps(resC["blend_fit"]))

    res["minutes"] = round((time.time() - t0) / 60, 2)
    res["max_rss_mb"] = round(L.rss_mb())
    json.dump(res, open(f"{a.out}/t54_val.json", "w"), indent=1, default=float)
    summ = {"REF": res["REF"],
            "a": {"verdict": resA["verdict"], "kill": resA["kill"], "lam": {f: resA["folds"][f]["lam"] for f in FOLDS},
                  "gain_p5": {f: [resA["blend"][f]["gain"], resA["blend"][f]["p5"]] for f in FOLDS},
                  "V1_blocks": resA["blend"]["V1"]["block_gains"],
                  "corr_day": {f: resA["folds"][f]["corr_day_mean_err_vs_REF"] for f in FOLDS},
                  "alone": {f: resA["folds"][f]["alone_score"] for f in FOLDS}},
            "b": {"verdict": resB["verdict"], "groups": resB["groups"]},
            "c": {"zoo5_gain_+25pct": resC["zoo5_fit"]["gain_+25pct"], "blend_gain_+25pct": resC["blend_fit"]["gain_+25pct"]}}
    log("SUMMARY", json.dumps(summ, default=float))
    log("DONE")
