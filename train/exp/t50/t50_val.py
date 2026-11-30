"""T50 validation (private Kaggle CPU kernel bh-t50-val): levers (a), (b), (c) of t50_lib and their combinations vs
the C17b analog on V1 (June) and VM (May).

Inputs (attached read-only; every member file is checked against train/exp/t50/inputs_sha256.json):
  ens  = equal mean of t8_eval.BASE[fold] U-Net validation files (bh-sweep1, bh-unet6k, bh-unet7 kernel outputs and
         the private dataset bh-t50-v1members);  LGBr = bh-t22b-{v1,vm};  PFN residual = bh-t45-pfn (RH, T);
         causal zoo5 base (sigma of lever a) = bh-t45-base-{v1,vm};  zoo5 members, RFF members and the 00 UTC model
         are refitted here from the official data (deterministic).
Reference (REF, "C17b analog"): [ens, zoo5, LGBr] with the C17b weights, RH clipped per member, 00 UTC model with the
  C17b alphas, final RH clip (convex, so the clip is a no-op) -- t41_eval.py with float32 zoo members.
Variants (scored rows of each fold; pass = gain vs REF >= +0.001 on both folds and paired day-bootstrap p5 > 0 on
both, at the pre-registered settings / protocol):
  A0  diagnostic: no per-member clip, hard clip at the end
  A   lever (a): no per-member clip, censored-normal mean (k, k0 fitted on the other fold)
  B   lever (b): zoo5 with smoothed slopes, setting s* chosen among SMOOTH by minimax regret over the 12 blocks
  C   lever (c): minimax-regret + shrinkage weights; primary protocol = leave-one-block-out (each 5-day block scored
      with weights fitted on the other 11 blocks of V1 + VM); in-sample and leave-one-fold-out reported
  AB, AC, BC, ABC  combinations (C-type ones judged on the leave-one-block-out protocol)
Writes <out>/t50_val.json (all numbers) and <out>/t50_choice.json (settings / weights for the test build).

  OPENBLAS_NUM_THREADS=1 python train/exp/t50/t50_val.py --out DIR --workers 4 [--smoke 3]
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25")]
import numpy as np
import t50_lib as L
import zoo
import h00 as H
import fitter as F
from common import splits, hours, gfs_to_wrf

FOLDS = ("V1", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = train/exp/t8_eval.BASE
SHA = json.load(open(os.path.join(HERE, "inputs_sha256.json")))
CTX, KERN, TMP = None, None, None


def cfg_of(name):
    return dict(zoo.ZOO[name]) if name in zoo.ZOO else dict(L.RFF[name])


def run_task(task):
    fold, name = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    out = L.member50(CTX, tri, pri, kernels=KERN if name in L.Z5 else None, **cfg_of(name))
    paths = {}
    for s, P in out.items():
        paths[s] = f"{TMP}/{fold}_{name}_{s}.npy"
        np.save(paths[s], P)
    return fold, name, paths, round(time.time() - t0, 1)


def clip_rh(P):
    P = P.copy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def mean_members(Ps, clip_each):
    """Equal float32 mean (t41 zoo5 / x5 order); clip_each: RH clipped per member and after the mean."""
    Q = sum((clip_rh(P) if clip_each else P).astype(np.float32) for P in Ps) / np.float32(len(Ps))
    return clip_rh(Q) if clip_each else Q


def blocks_scores(sse, nd, idx):
    return [L.score_of(sse[i], nd[i])[0] for i in idx]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups (other pixels = GFS)")
    ap.add_argument("--tmp", default="/kaggle/working/t50tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    need = [f"{n}_val.npy" for f in FOLDS for n in BASE[f]] + ["LGBr_v1_val.npy", "LGBr_vm_val.npy", "PFN_v1.npz",
                                                              "PFN_vm.npz"]
    bad = {}
    for n in need:                                   # report every sha256 mismatch at once, before any fitting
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
    assert d["dem"].shape == (70, 35), d["dem"].shape
    KERN = {s: L.group_kernels(ctx, d["dem"], c) for s, c in L.SMOOTH.items()}
    tasks = [(f, n) for f in FOLDS for n in L.Z5 + list(L.RFF)]
    cost = {"HLc5": 400, "R1": 150, "R2": 150, "R3": 150, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]])
    files, secs = {}, {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for fold, name, paths, s in pool.imap_unordered(run_task, tasks):
            files[(fold, name)], secs[f"{fold}_{name}"] = paths, s
            log(f"fit {fold} {name} {s}s [{len(files)}/{len(tasks)}] rss {L.rss_mb():.0f} MB")

    # b0 == zoo.member (before its RH clip) on the cheapest member
    tri, pri = ctx.rows("VM")
    ref = zoo.member(ctx, tri, pri, **zoo.ZOO["HLf_lag0"])
    ref = ref[np.isin(ctx.hh[pri], L.SCORED)]
    mine = clip_rh(np.load(files[("VM", "HLf_lag0")]["b0"]))
    checks = {"b0_vs_zoo_member_max_abs": float(np.nanmax(np.abs(mine - ref))), "fit_seconds": secs}
    log("b0 vs zoo.member", checks["b0_vs_zoo_member_max_abs"])
    assert checks["b0_vs_zoo_member_max_abs"] < 1e-4
    del ref, mine

    Xg = gfs_to_wrf(d["Xtr"], d)
    G_all = ctx.G.reshape(-1, 70, 35, 4)
    hh_tr = hours(d["ttr"])
    S = {}
    inputs_used = {}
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
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zm = {s: [np.load(files[(fold, n)][s]) for n in L.Z5] for s in ["b0"] + list(L.SMOOTH)}
        rf = [np.load(files[(fold, n)]["b0"]) for n in L.RFF]
        p = L.find_input(f"PFN_{tag}.npz", SHA[f"PFN_{tag}.npz"])
        inputs_used[f"PFN_{tag}.npz"] = p
        z = np.load(p)
        R = np.zeros(Yv.shape, np.float32)
        pos = {k: i for i, k in enumerate(tv)}
        R[[pos[k] for k in z["t"].astype(str)]] = z["R"].astype(np.float32)
        p = L.find_input(f"zoo5base_{tag}.npz")
        inputs_used[f"zoo5base_{tag}.npz"] = p
        s_rh, s_info = L.sigma_from_base(p, d["Ytr"], G_all, ntr)
        zc = {s: mean_members(v, True) for s, v in zm.items()}
        zr = {s: mean_members(v, False) for s, v in zm.items()}
        S[fold] = dict(t=tv, Y=Yv, ens_c=clip_rh(ens), ens_r=ens, lgb_c=clip_rh(lgb), lgb_r=lgb, h0_c=clip_rh(h0),
                       h0_r=h0, zc=zc, zr=zr, rff_c=mean_members(rf, True), rff_r=mean_members(rf, False),
                       pfn_c=clip_rh(zc["b0"] + R), pfn_r=zr["b0"] + R, s=s_rh, s_info=s_info)
        days = L.day_sse(Yv, Yv, tv)[2]
        S[fold]["days"], S[fold]["blocks"] = days, L.blocks5(days)
        del zm, rf, ens, lgb, h0, R
        log(fold, "inputs ready", len(tv), "scored rows", len(days), "days, blocks",
            [len(b) for b in S[fold]["blocks"]], f"rss {L.rss_mb():.0f} MB")
    for f in FOLDS:
        for k in list(files):
            if k[0] == f:
                for p in files[k].values():
                    os.remove(p)

    # ---------------------------------------------------------------- evaluation helpers
    def ev(Q, f):
        sse, nd, _ = L.day_sse(Q, S[f]["Y"], S[f]["t"])
        return sse, nd

    def members(f, raw, zkey):
        s = S[f]
        if raw:
            return [s["ens_r"], s["zr"][zkey], s["lgb_r"], s["pfn_r"], s["rff_r"]], s["h0_r"]
        return [s["ens_c"], s["zc"][zkey], s["lgb_c"], s["pfn_c"], s["rff_c"]], s["h0_c"]

    W17p = np.c_[L.W17, np.zeros((4, 2))]
    ACTIVE = {0: [0, 1, 2, 3, 4], 1: [0, 1, 2, 3, 4], 2: [0, 1, 2], 3: [0, 1, 2]}

    def fixed(raw, zkey):
        """{fold: mu} with the C17b weights."""
        return {f: L.materialize(members(f, raw, zkey)[0], members(f, raw, zkey)[1], W17p, L.ALPHA17, S[f]["t"])
                for f in FOLDS}

    def fitted(raw, zkey):
        """C-type: {protocol: {fold: mu}}, weights per protocol, info."""
        st = {f: F.fold_stats(*members(f, raw, zkey)[:1], S[f]["Y"], S[f]["t"], h00=members(f, raw, zkey)[1])
              for f in FOLDS}
        allb = [(f, b) for f in FOLDS for b in range(len(S[f]["blocks"]))]
        bl = lambda keys: [(st[f], S[f]["blocks"][b]) for f, b in keys]
        W_all, info_all = L.fit_minimax(bl(allb), ACTIVE, L.ALPHA17, W17p)
        out = {"insample": {}, "lofo": {}, "lobo": {}}
        Ws = {"insample": W_all.round(4).tolist(), "lofo": {}, "lobo": {}}
        for f in FOLDS:
            Ps, h0 = members(f, raw, zkey)
            t = S[f]["t"]
            out["insample"][f] = L.materialize(Ps, h0, W_all, L.ALPHA17, t)
            Wf, _ = L.fit_minimax(bl([k for k in allb if k[0] != f]), ACTIVE, L.ALPHA17, W17p)
            Ws["lofo"][f] = Wf.round(4).tolist()
            out["lofo"][f] = L.materialize(Ps, h0, Wf, L.ALPHA17, t)
            Q = np.empty_like(Ps[0])
            day = np.array([x[:8] for x in t])
            for b, di in enumerate(S[f]["blocks"]):
                Wb, _ = L.fit_minimax(bl([k for k in allb if k != (f, b)]), ACTIVE, L.ALPHA17, W17p)
                Ws["lobo"][f"{f}_{b}"] = Wb.round(4).tolist()
                rows = np.isin(day, [S[f]["days"][i] for i in di])
                Q[rows] = L.materialize([P[rows] for P in Ps], h0[rows], Wb, L.ALPHA17, t[rows])
            out["lobo"][f] = Q
        return out, Ws, W_all, {str(v): i for v, i in info_all.items()}

    def censored(mu):
        """{fold: Q} with k, k0 fitted on the other fold; plus the test (k, k0) fitted on both folds."""
        Q, ks = {}, {}
        for f in FOLDS:
            o = [g for g in FOLDS if g != f][0]
            k, k0, inf = L.fit_k([mu[o]], [S[o]["Y"]], [S[o]["s"]], [S[o]["t"]])
            Q[f], ks[f] = L.censor_rh(mu[f], S[f]["s"], S[f]["t"], k, k0), inf
        k, k0, inf = L.fit_k([mu[f] for f in FOLDS], [S[f]["Y"] for f in FOLDS], [S[f]["s"] for f in FOLDS],
                             [S[f]["t"] for f in FOLDS])
        ks["test_from_V1_VM"] = inf
        return Q, ks

    def clipped(mu):
        return {f: clip_rh(mu[f]) for f in FOLDS}

    REF = clipped(fixed(False, "b0"))
    ref_sse = {f: ev(REF[f], f) for f in FOLDS}

    def report(Q, extra=None):
        o = dict(extra or {})
        for f in FOLDS:
            sse, nd = ev(Q[f], f)
            s, r = L.score_of(sse, nd)
            sr, rr = L.score_of(*ref_sse[f])
            bs = blocks_scores(sse, nd, S[f]["blocks"])
            br = blocks_scores(*ref_sse[f], S[f]["blocks"])
            o[f] = {"score": s, "r_RH_T_U_V": r.round(5).tolist(), "gain": s - sr, "dr": (r - rr).round(5).tolist(),
                    "boot": L.boot(sse, ref_sse[f][0], nd), "block_gains": [round(x - y, 5) for x, y in zip(bs, br)],
                    "block_scores": [round(x, 5) for x in bs]}
        o["pass"] = bool(all(o[f]["gain"] >= L.BAR and o[f]["boot"]["p5"] > L.BAR_P5 for f in FOLDS))
        return o

    res = {"bar": {"gain": L.BAR, "p5": L.BAR_P5}, "smooth_grid": L.SMOOTH, "rff": {k: str(v) for k, v in L.RFF.items()},
           "lambda_c": L.LAMBDA_C, "k_grid": [float(L.K_GRID[0]), float(L.K_GRID[-1]), 0.05],
           "sigma": {f: S[f]["s_info"] for f in FOLDS}, "checks": checks, "inputs_used": inputs_used,
           "smoke_groups": a.smoke, "rows": {}}
    R = res["rows"]
    R["REF"] = report(REF)
    res["checks"]["REF_vs_t41"] = {f: R["REF"][f]["score"] - L.C17B_T41[f] for f in FOLDS}
    log("REF", {f: round(R["REF"][f]["score"], 5) for f in FOLDS}, "vs t41", res["checks"]["REF_vs_t41"])
    # alone scores of members (scored rows, clipped)
    res["alone"] = {f: {n: L.score_of(*ev(P, f))[0] for n, P in
                        zip(["ens", "zoo5", "LGBr", "PFN", "RFF"], members(f, False, "b0")[0])} for f in FOLDS}

    # (a)
    mu_a = fixed(True, "b0")
    R["A0"] = report(clipped(mu_a))
    Qa, ka = censored(mu_a)
    R["A"] = report(Qa, {"k": ka})
    log("A0", {f: round(R["A0"][f]["gain"], 5) for f in FOLDS}, "A", {f: round(R["A"][f]["gain"], 5) for f in FOLDS})

    # (b): setting by minimax regret over the 12 blocks
    bsc = {}
    for s in L.SMOOTH:
        R["B_" + s] = report(clipped(fixed(False, s)))
        bsc[s] = np.array(sum((R["B_" + s][f]["block_scores"] for f in FOLDS), []))
    Mx = np.array([bsc[s] for s in L.SMOOTH])
    regret = (Mx.max(0) - Mx).max(1)
    s_star = list(L.SMOOTH)[int(regret.argmin())]
    R["B"] = dict(R["B_" + s_star], setting=s_star, max_regret={s: float(x) for s, x in zip(L.SMOOTH, regret)})
    log("B", s_star, {s: {f: round(R["B_" + s][f]["gain"], 5) for f in FOLDS} for s in L.SMOOTH})

    # (c) and combinations
    weights = {}
    for name, raw, zkey in (("C", False, "b0"), ("BC", False, s_star), ("AC", True, "b0"), ("ABC", True, s_star)):
        mus, Ws, W_all, info = fitted(raw, zkey)
        weights[name] = {"raw": raw, "zoo": zkey, "W": W_all.round(6).tolist(), "per_protocol": Ws, "info": info}
        for prot in ("lobo", "insample", "lofo"):
            if raw:
                Q, ks = censored(mus[prot])
                row = report(Q, {"k": ks})
            else:
                row = report(clipped(mus[prot]))
            R[f"{name}_{prot}"] = row
        R[name] = dict(R[f"{name}_lobo"], protocol="lobo")
        if raw:
            weights[name]["k_test"] = R[f"{name}_insample"]["k"]["test_from_V1_VM"]
        log(name, {p: {f: round(R[f"{name}_{p}"][f]["gain"], 5) for f in FOLDS} for p in ("lobo", "insample", "lofo")})
    mu_ab = fixed(True, s_star)
    Qab, kab = censored(mu_ab)
    R["AB"] = report(Qab, {"k": kab})
    log("AB", {f: round(R["AB"][f]["gain"], 5) for f in FOLDS})

    choice = {"s_star": s_star, "smooth": L.SMOOTH[s_star], "W17": L.W17.tolist(), "alpha": L.ALPHA17.tolist(),
              "members_order": ["ens", "zoo", "LGBr", "PFN", "RFF"], "variants": {}}
    for name in ("A", "B", "C", "AB", "AC", "BC", "ABC"):
        v = {"pass": R[name]["pass"], "V1_gain": R[name]["V1"]["gain"], "VM_gain": R[name]["VM"]["gain"],
             "V1_p5": R[name]["V1"]["boot"]["p5"], "VM_p5": R[name]["VM"]["boot"]["p5"]}
        raw = "A" in name
        v["raw"] = raw
        v["zoo"] = s_star if "B" in name else "b0"
        if "C" in name:
            v["W"] = weights[name]["W"]
        else:
            v["W"] = W17p.tolist()
        if raw:
            v["k_test"] = (weights[name]["k_test"] if "C" in name else R[name]["k"]["test_from_V1_VM"])
        choice["variants"][name] = v
    res["weights"] = weights
    res["minutes"] = round((time.time() - t0) / 60, 2)
    res["max_rss_mb"] = round(L.rss_mb())
    json.dump(res, open(f"{a.out}/t50_val.json", "w"), indent=1, default=float)
    json.dump(choice, open(f"{a.out}/t50_choice.json", "w"), indent=1, default=float)
    summ = {n: {"pass": R[n]["pass"], **{f: [round(R[n][f]["gain"], 5), round(R[n][f]["boot"]["p5"], 5)] for f in FOLDS}}
            for n in R if n != "REF"}
    log("SUMMARY", json.dumps(summ))
    log("DONE")
