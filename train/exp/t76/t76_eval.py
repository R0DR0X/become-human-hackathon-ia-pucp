"""T76 evaluation (private Kaggle CPU kernel bh-t76-eval; odd/tasks/model-iteration.md T76, S37; rules in
train/exp/t76/PREREG.md, written before any T76 scoring).

Per variable, simplex weights over [ens, Da, D, zoo (C20d slot: zoo5 a1 + DRY_tau10), LGBr, R] with the 00 UTC model
fixed (C17b alphas) and the generalised U/V distance gate; fitted on V1 by least squares with a ridge prior toward the
C20d weights; lambda per variable by leave-one-block-out over the 6 V1 blocks; honest estimate = nested LOBO; VM veto.
Reference = the C20d analog (must reproduce t66 V1 add_tau10 0.4983326); the C19 analog must reproduce bh-t62-val.

  OPENBLAS_NUM_THREADS=1 python train/exp/t76/t76_eval.py --out DIR --workers 4 [--smoke N]
"""
import argparse, glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
T58 = os.path.join(HERE, "..", "t58")
sys.path[:0] = [HERE, T58, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t50"), os.path.join(HERE, "..", "t66")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
import t66_lib as D6
import t76_lib as T
from common import splits, hours, C as CNORM

FOLDS = ("V1", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = t71_eval / t62_val BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in FOLDS}
DRUNS = {f: [f"T46D_{f.lower()}_s0", f"T46D_{f.lower()}_s1", f"T71D_{f.lower()}_s2"] for f in FOLDS}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
SHA_D = json.load(open(os.path.join(HERE, "t76_inputs_sha256.json")))["d_val"]
T62_C19 = {"V1": 0.497852595870631, "VM": 0.4510380767765285}   # bh-t62-val C19 analog
T66_C20D_V1 = 0.4983326306977176                                 # bh-t66-val V1 add_tau10
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
GATE_THR, BAR_LOBO, VETO_VM = 1e-6, 0.0005, -0.0015
CTX, TMP = None, None


def run_task(task):
    fold, name, kind = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    ms = hours(CTX.t[pri]) % 3 == 0
    path = f"{TMP}/{fold}_{name}_{kind}.npz"
    if kind == "b0":
        np.savez(path, b0=L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"])
    else:
        out = D6.member66(CTX, tri, pri, ["base", "tau10"], **dict(zoo.ZOO[name]))
        np.savez(path, **{k: v[ms] for k, v in out.items()})
    return task, path, round(time.time() - t0, 1)


def weights19(wv):
    """t62_val.weights19."""
    W = R.W18.copy()
    for v in range(4):
        W[v] = (1 - wv[v]) * R.W18[v]
        W[v, 4] = wv[v]
    assert np.allclose(W.sum(1), 1)
    return W


def gate19(Q, W, alpha, t, days, dg, zc, slot):
    """t62_val.gate (U/V distance gate, U-Net slot -> zoo)."""
    Q = Q.copy()
    di = {x: i for i, x in enumerate(days)}
    drow = np.array([di[s[:8]] for s in t])
    h0 = hours(t) == 0
    delta = T.KAPPA * np.maximum(0.0, dg - T.D0)
    for v in T.GATE_VARS:
        s = np.minimum(delta[drow], W[v, 0] + W[v, 1])
        s = np.where(h0, s * (1 - alpha[v]), s).astype(np.float32)
        Q[..., v] += s[:, None, None] * (zc[..., v] - slot[..., v])
    return Q


def find_run(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}_val_scored.npy", recursive=True))
    return hits[0] if hits else None


def clip_rh(P):
    return D6.clip_rh(P)


def mean_runs(Ps):
    return clip_rh(sum(P.astype(np.float32) for P in Ps) / np.float32(len(Ps)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t76tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    res = {"smoke_groups": a.smoke, "members": T.NAMES, "W0_C20d": T.W0.tolist(), "lambdas": [str(x) for x in T.LAMBDAS],
           "rule": {"build_if": "nested LOBO V1 gain >= +0.0005 and VM gain of W* >= -0.0015"}}
    dump = lambda: json.dump(res, open(f"{a.out}/t76_eval.json", "w"), indent=1, default=float)

    # ---- inputs (sha256)
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA[f]},
            **SHA_D}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256 (ens, LGBr, Da3, D3)")
    W19 = weights19(W_R19)
    assert np.allclose(T.w19_to_w0(W19), T.W0, atol=1e-12), (W19, T.W0)

    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr
    tasks = [(f, n, "b0") for f in FOLDS for n in D6.Z5] + [(f, n, "m66") for f in FOLDS for n in D6.Z5]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]] * (2 if x[2] == "m66" else 1))
    files = {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for task, path, s in pool.imap_unordered(run_task, tasks):
            files[task] = path
            log(f"fit {task} {s}s [{len(files)}/{len(tasks)}]")

    Xg = ctx.G[:ntr].reshape(ntr, 70, 35, 4)
    hh_tr = hours(d["ttr"])
    li = ctx.lag_rows(A.AR_LAGS)
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    alpha = L.ALPHA17
    S, checks = {}, {}
    for f in FOLDS:
        tag_f = f.lower()
        tr, va = splits(d["ttr"])[f]
        iva = np.flatnonzero(va)
        ms = hh_tr[iva] % 3 == 0
        rs = iva[ms]
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        hv = hours(tv)
        m0, m03 = hv == 0, hv != 0
        ens = None
        for n in BASE[f]:
            x = np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[ms].astype(np.float32)
            ens = x if ens is None else ens + x
        ens /= len(BASE[f])
        lgb = np.load(L.find_input(f"LGBr_{tag_f}_val.npy", SHA[f"LGBr_{tag_f}_val.npy"]))[ms].astype(np.float32)
        das = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
               for n in DA[f]]
        da = sum(das) / np.float32(len(das))
        drs = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_D[f"{n}_val_scored.npy"])).astype(np.float32)
               for n in DRUNS[f]]
        for x in drs:
            assert x.shape == Yv.shape and np.isfinite(x).all(), (x.shape, Yv.shape)
        for n in DRUNS[f]:                                   # every D run must be the T46 default mode
            j = json.load(open(L.find_input(f"{n}_val_scored.npy", SHA_D[f"{n}_val_scored.npy"])
                               .replace("_val_scored.npy", ".json")))
            assert (j["args"]["split"] == f and not j["args"].get("single_head") and not j["args"].get("keep_hours")
                    and j["args"]["seed"] == int(n[-1])), (n, j["args"])
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zb = [np.load(files[(f, n, "b0")])["b0"] for n in D6.Z5]
        M66 = {n: dict(np.load(files[(f, n, "m66")])) for n in D6.Z5}
        base = [M66[n]["base"] for n in D6.Z5]
        dry = {"tau10": [M66[n]["tau10"] for n in D6.Z5]}
        for n in D6.Z5:
            for k, P in M66[n].items():
                assert P.shape == Yv.shape and np.isfinite(P[m03]).all(), (f, n, k, P.shape)
        zc = D6.mean_members(zb)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])
        zd = D6.config_zoo("add_tau10", base, dry, m03, za)
        chk = np.isin(hv, (9, 12, 15))
        checks[f] = {"a1_09_12_15_vs_b0_max_abs": float(np.abs(za[chk] - zc[chk]).max()),
                     "zoo_C20d_minus_C19_mean_abs_03_21": np.abs(zd[m03] - za[m03]).mean((0, 1, 2)).tolist()}
        B, out, info = R.ar_member(ctx, d, Xg, f, mdl, li, H)
        Par, nfill = R.ar_fields(B, out, tv, zc)
        del B, out
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        trX = np.array([dm[x][list(T.GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(T.GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)
        dayv = np.array([s[:8] for s in tv])
        day_rows = [np.flatnonzero(dayv == x) for x in days]
        di = {x: i for i, x in enumerate(days)}
        drow = np.array([di[x] for x in dayv])
        delta = T.KAPPA * np.maximum(0.0, dg - T.D0)
        S[f] = dict(t=tv, hv=hv, Y=Yv, ens=clip_rh(ens), da=clip_rh(da), dd=mean_runs(drs), za=za, zd=zd,
                    lgb=clip_rh(lgb), ar=clip_rh(Par), h0=clip_rh(h0), days=days, blocks=L.blocks5(days), dg=dg,
                    delta=delta, drow=drow, day_rows=day_rows, R_lam=info["lam"], R_fill=nfill)
        del das, drs, zb, M66, base, dry, Par
        log(f, "inputs ready", len(tv), "scored rows", len(days), "days", len(S[f]["blocks"]), "blocks",
            "gated days", int((delta > 0).sum()), json.dumps(checks[f]))
    for p in files.values():
        os.remove(p)
    res["checks"] = checks
    res["R"] = {f: {"lam": S[f]["R_lam"], "filled": S[f]["R_fill"]} for f in FOLDS}

    # ---- reference analogs, direct path
    def direct(f, kind, W=None):
        s = S[f]
        if kind == "C19":
            slot = 0.5 * s["ens"] + 0.5 * s["da"]
            Q = clip_rh(L.materialize([s["ens"], s["da"], s["za"], s["lgb"], s["ar"]], s["h0"], W19, alpha, s["t"]))
            return clip_rh(gate19(Q, W19, alpha, s["t"], s["days"], s["dg"], s["za"], slot))
        if kind == "C20d":
            slot = 0.5 * s["ens"] + 0.5 * s["da"]
            Q = clip_rh(L.materialize([s["ens"], s["da"], s["zd"], s["lgb"], s["ar"]], s["h0"], W19, alpha, s["t"]))
            return clip_rh(gate19(Q, W19, alpha, s["t"], s["days"], s["dg"], s["zd"], slot))
        Ps = [s["ens"], s["da"], s["dd"], s["zd"], s["lgb"], s["ar"]]
        Q = clip_rh(T.materialize6(Ps, s["h0"], W, alpha, s["hv"]))
        return clip_rh(T.gate6(Q, Ps, W, alpha, s["hv"], s["delta"][s["drow"]]))

    ref = {}
    for f in FOLDS:
        s = S[f]
        out = {}
        for kind in ("C19", "C20d"):
            sse, nd, _ = L.day_sse(direct(f, kind), s["Y"], s["t"])
            out[kind] = L.score_of(sse, nd)[0]
        sse6, nd, _ = L.day_sse(direct(f, "W", T.W0), s["Y"], s["t"])
        out["generic_w0_direct"] = L.score_of(sse6, nd)[0]
        s["nd"] = nd
        ref[f] = out
    res["direct"] = ref
    res["C19_vs_t62"] = {f: ref[f]["C19"] - T62_C19[f] for f in FOLDS}
    res["C20d_V1_vs_t66"] = ref["V1"]["C20d"] - T66_C20D_V1
    log("direct analogs", json.dumps(ref), "C19 vs t62", res["C19_vs_t62"], "C20d V1 vs t66", res["C20d_V1_vs_t66"])
    dump()

    # ---- Grams
    for f in FOLDS:
        s = S[f]
        Ps = [s["ens"], s["da"], s["dd"], s["zd"], s["lgb"], s["ar"]]
        s["G"] = T.grams(Ps, s["h0"], s["Y"], s["hv"], s["day_rows"], alpha)
    log("grams ready")

    def dl(f, v):
        return S[f]["delta"] if v in T.GATE_VARS else None

    def day_sse4(f, W, days_idx=None):
        """(D, 4) per-day SSE of the Gram path for weights W (4, 6)."""
        s = S[f]
        idx = np.arange(len(s["days"])) if days_idx is None else days_idx
        out = np.zeros((len(idx), 4))
        for v in range(4):
            dv = dl(f, v)
            out[:, v] = T.sse_days(s["G"][idx, v], W[v], None if dv is None else dv[idx])
        return out

    def score_sse(sse, nd):
        return L.score_of(sse, nd)

    base_sse = {f: day_sse4(f, T.W0) for f in FOLDS}
    gram_ref = {f: score_sse(base_sse[f], S[f]["nd"])[0] for f in FOLDS}
    res["gram_C20d"] = gram_ref
    res["gram_vs_direct_w0"] = {f: gram_ref[f] - ref[f]["C20d"] for f in FOLDS}
    res["generic_w0_vs_C20d_direct"] = {f: ref[f]["generic_w0_direct"] - ref[f]["C20d"] for f in FOLDS}
    log("gram C20d", gram_ref, "gram - direct", res["gram_vs_direct_w0"], "generic - C20d",
        res["generic_w0_vs_C20d_direct"])
    if not a.smoke:
        assert max(abs(x) for x in res["C19_vs_t62"].values()) < 1e-6, res["C19_vs_t62"]
        assert abs(res["C20d_V1_vs_t66"]) < 1e-6, res["C20d_V1_vs_t66"]
    assert max(abs(x) for x in res["gram_vs_direct_w0"].values()) < 1e-6, res["gram_vs_direct_w0"]
    assert max(abs(x) for x in res["generic_w0_vs_C20d_direct"].values()) < 1e-6, res["generic_w0_vs_C20d_direct"]
    dump()

    # ---- fitting on V1
    s1 = S["V1"]
    blocks = s1["blocks"]
    nb = len(blocks)
    assert nb == 6, nb

    def fit_v(v, idx, lam, check=False):
        dv = dl("V1", v)
        return T.fit(s1["G"][idx, v], T.W0[v], lam, None if dv is None else dv[idx], check=check)

    def heldout_sse(v, w, idx):
        dv = dl("V1", v)
        return T.sse_days(s1["G"][idx, v], w, None if dv is None else dv[idx])

    def lobo_curve(v, blist):
        """Pooled held-out r_v for each lambda, leave-one-block-out over the blocks in blist."""
        curve = []
        for lam in T.LAMBDAS:
            sse, n = 0.0, 0.0
            for i, b in enumerate(blist):
                trn = np.concatenate([x for j, x in enumerate(blist) if j != i])
                w, _ = fit_v(v, trn, lam)
                sse += heldout_sse(v, w, b).sum()
                n += s1["nd"][b].sum()
            curve.append((lam, float(np.sqrt(sse / n) / CNORM[v])))
        return curve

    # (2) plain LOBO: curve, chosen lambda, LOBO held-out per-day SSE at the chosen lambda
    lam_star, curves = {}, {}
    lobo_sse = np.zeros((len(s1["days"]), 4))
    for v in range(4):
        curves[v] = lobo_curve(v, blocks)
        lam_star[v] = T.choose_lam(curves[v])
        for i, b in enumerate(blocks):
            trn = np.concatenate([x for j, x in enumerate(blocks) if j != i])
            w, _ = fit_v(v, trn, lam_star[v])
            lobo_sse[b, v] = heldout_sse(v, w, b)
        log("LOBO v", v, "curve", [(l, round(r, 6)) for l, r in curves[v]], "chosen", lam_star[v])
    # (1) nested LOBO
    nested_sse = np.zeros((len(s1["days"]), 4))
    nested_lam, nested_w = {}, {}
    for i, b in enumerate(blocks):
        inner = [x for j, x in enumerate(blocks) if j != i]
        trn = np.concatenate(inner)
        for v in range(4):
            lam = T.choose_lam(lobo_curve(v, inner))
            w, _ = fit_v(v, trn, lam)
            nested_sse[b, v] = heldout_sse(v, w, b)
            nested_lam[(i, v)] = lam
            nested_w[(i, v)] = w
        log("nested outer block", i, "lams", [nested_lam[(i, v)] for v in range(4)])
    # (3) final weights W*
    Wst = np.zeros((4, 6))
    fit_info = {}
    for v in range(4):
        w, inf = fit_v(v, np.arange(len(s1["days"])), lam_star[v], check=True)
        Wst[v] = w
        fit_info[v] = inf
    W0 = T.W0

    def summarize(f, sse, label):
        s = S[f]
        sc, r = score_sse(sse, s["nd"])
        sc0, r0 = score_sse(base_sse[f], s["nd"])
        bl = s["blocks"]
        bg = [score_sse(sse[i], s["nd"][i])[0] - score_sse(base_sse[f][i], s["nd"][i])[0] for i in bl]
        bt = L.boot(sse, base_sse[f], s["nd"])
        return {"what": label, "score": sc, "ref_C20d": sc0, "gain": sc - sc0, "dr": (r - r0).round(6).tolist(),
                "p5": bt["p5"], "P>0": bt["P(diff>0)"], "block_gains": [round(x, 6) for x in bg],
                "blocks_positive": int(sum(x > 0 for x in bg)),
                "gain_vs_C19_analog": sc - ref[f]["C19"]}

    rep = {}
    rep["nested_LOBO_V1"] = summarize("V1", nested_sse, "nested LOBO (honest estimate; gate number)")
    rep["LOBO_V1_chosen_lambda"] = summarize("V1", lobo_sse, "LOBO at the chosen lambda (not nested)")
    rep["in_sample_V1"] = summarize("V1", day_sse4("V1", Wst), "W* in-sample on V1")
    rep["VM"] = summarize("VM", day_sse4("VM", Wst), "W* on VM (veto only)")
    # direct-path check of W*
    dchk = {}
    for f in FOLDS:
        sse, nd, _ = L.day_sse(direct(f, "W", Wst), S[f]["Y"], S[f]["t"])
        dchk[f] = L.score_of(sse, nd)[0] - score_sse(day_sse4(f, Wst), S[f]["nd"])[0]
    rep["W*_direct_minus_gram"] = dchk
    assert max(abs(x) for x in dchk.values()) < 1e-6, dchk
    rep["L94_info"] = A.l94(rep["nested_LOBO_V1"]["gain"], rep["nested_LOBO_V1"]["p5"],
                            rep["nested_LOBO_V1"]["block_gains"], rep["VM"]["gain"])
    VN = ["RH", "T", "U", "V"]
    rep["weights"] = {VN[v]: {"W*": dict(zip(T.NAMES, Wst[v].round(4).tolist())),
                              "C20d": dict(zip(T.NAMES, W0[v].round(4).tolist())),
                              "lambda": str(lam_star[v]), "fit": fit_info[v],
                              "LOBO_curve": [(str(l), r) for l, r in curves[v]],
                              "nested_lambda_per_block": [str(nested_lam[(i, v)]) for i in range(nb)],
                              "nested_w_per_block": [nested_w[(i, v)].round(4).tolist() for i in range(nb)]}
                      for v in range(4)}
    rep["W_star"] = Wst.tolist()
    passed = rep["nested_LOBO_V1"]["gain"] >= BAR_LOBO and rep["VM"]["gain"] >= VETO_VM
    rep["verdict"] = {"build": bool(passed), "nested_LOBO_V1_gain": rep["nested_LOBO_V1"]["gain"],
                      "VM_gain": rep["VM"]["gain"], "rule": res["rule"]["build_if"]}
    res["report"] = rep
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    summ = {k: [round(rep[k]["gain"], 6), round(rep[k]["p5"], 6), rep[k]["blocks_positive"]]
            for k in ("nested_LOBO_V1", "LOBO_V1_chosen_lambda", "in_sample_V1", "VM")}
    log("SUMMARY", json.dumps(summ), "lambda", {VN[v]: str(lam_star[v]) for v in range(4)})
    for v in range(4):
        log(VN[v], "W*", Wst[v].round(4).tolist(), "C20d", W0[v].round(4).tolist())
    log("VERDICT", json.dumps(rep["verdict"]))
    open(f"{a.out}/t76_verdict.txt", "w").write(("BUILD" if passed else "NO_BUILD") + "\n")
    log("DONE")
