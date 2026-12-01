"""T71 evaluation (private Kaggle CPU kernel bh-t71-eval; odd/tasks/model-iteration.md T71, S35): the hour-head dual-grid
net D (train/exp/t46/dualnet.py default mode) in the C19 analog.  Pre-registered in train/exp/t71/PREREG.md (written
before any T71 run was trained or scored); reported, not gating (S32).

C19 analog = train/exp/t67/t67_eval.py's (= train/exp/t62/t62_val.py "C19"; same inputs, members and checks): [ens, Da,
zoo5 a1, LGBr, R] with the noU rollout weights (RH/T 0.15, U 0, V 0.10), C17b 00 UTC alphas, then the U/V distance gate
(kappa 0.12, D0 1.5) from the U-Net slot 0.5 ens + 0.5 Da to zoo5 a1.  Reference: Da = Da3 (bh-t58-da, sha256).
D3 per fold = T46D_<f>_s0, T46D_<f>_s1 (T46 Colab runs, private dataset bh-t71-dval, sha256) + T71D_<f>_s2 (bh-t71-d).
Each candidate only replaces Da by Y (float32 equal-weight per-run mean, RH clipped):
  (a)  Y = mean(Da3 runs + D3 runs)        (b)  Y = mean(D3 runs)
  choice: veto if VM gain < -0.0015; the non-vetoed one with the larger V1 gain (ties -> a); both vetoed -> a.
Diagnostics only: a_s / b_s (one D seed), a2 / b2 (T46 seeds only), plain scored-hour scores of every D run and D3.

  OPENBLAS_NUM_THREADS=1 python train/exp/t71/t71_eval.py --out DIR --workers 4 [--self-test] [--smoke N]
--self-test: every D run := the Da3 mean, so every gain vs the C19 analog must be ~0 (exit 1 otherwise).
"""
import argparse, glob, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
T58 = os.path.join(HERE, "..", "t58")
sys.path[:0] = [HERE, T58, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t50"), os.path.join(HERE, "..", "t43")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
import zoo43
from common import splits, hours

FOLDS = ("V1", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = train/exp/t8_eval.BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in FOLDS}
DRUNS = {f: [f"T46D_{f.lower()}_s0", f"T46D_{f.lower()}_s1", f"T71D_{f.lower()}_s2"] for f in FOLDS}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
SHA_D = json.load(open(os.path.join(HERE, "dval_sha256.json")))      # the 4 T46 D files relayed in bh-t71-dval
T62_C19 = {"V1": 0.497852595870631, "VM": 0.4510380767765285}   # C19 analog of bh-t62-val
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
HL4 = ["HLc5", "HLd_tau30", "HLg_lag6", "HLf_lag0"]
VETO = -0.0015
CTX, TMP = None, None


def run_task(task):
    fold, name, kind = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    if kind == "b0":
        P = L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"]
    else:                                                   # a1: all rows of pri, NaN outside 03..21 UTC
        P = zoo43.member43(CTX, tri, pri, ("a1",), **dict(zoo.ZOO[name]))[0]["a1"]
        P = P[hours(CTX.t[pri]) % 3 == 0]
    path = f"{TMP}/{fold}_{name}_{kind}.npy"
    np.save(path, P)
    return task, path, round(time.time() - t0, 1)


def clip_rh(P):
    P = P.copy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def mean_members(Ps):
    return clip_rh(sum(clip_rh(P).astype(np.float32) for P in Ps) / np.float32(len(Ps)))


def mean_runs(Ps):
    """Da-slot member of a run set: equal-weight float32 mean (as t62_val's Da3), RH clipped."""
    return clip_rh(sum(P.astype(np.float32) for P in Ps) / np.float32(len(Ps)))


def weights19(wv):
    """(4, 5) member weights with a per-variable rollout weight wv (taken proportionally from the other slots)."""
    W = R.W18.copy()
    for v in range(4):
        W[v] = (1 - wv[v]) * R.W18[v]
        W[v, 4] = wv[v]
    assert np.allclose(W.sum(1), 1)
    return W


def gate(Q, W, alpha, t, days, dg, zc, slot):
    """t54_lib.gate_coef on the U-Net slot (ens + Da) -> zoo5 for U and V (copy of t62_val.gate)."""
    Q = Q.copy()
    di = {x: i for i, x in enumerate(days)}
    drow = np.array([di[s[:8]] for s in t])
    h0 = hours(t) == 0
    delta = KAPPA * np.maximum(0.0, dg - D0)
    for v in GATE_VARS:
        s = np.minimum(delta[drow], W[v, 0] + W[v, 1])
        s = np.where(h0, s * (1 - alpha[v]), s).astype(np.float32)
        Q[..., v] += s[:, None, None] * (zc[..., v] - slot[..., v])
    return Q


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_run(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}_val_scored.npy", recursive=True))
    return hits[0] if hits else None


def choose(rep):
    """PREREG rule: veto VM < -0.0015; larger V1 gain among the rest (ties -> a); both vetoed -> a."""
    ok = [k for k in ("a", "b") if rep[k]["VM"]["gain"] >= VETO]
    if not ok:
        return "a", "both vetoed (VM < -0.0015): fallback (a)"
    if len(ok) == 1:
        return ok[0], f"only ({ok[0]}) passes the VM veto"
    pick = "b" if rep["b"]["V1"]["gain"] > rep["a"]["V1"]["gain"] else "a"
    return pick, "both pass the VM veto: larger V1 gain"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--self-test", action="store_true", help="every D run := the Da3 mean (gains must be ~0)")
    ap.add_argument("--tmp", default="/kaggle/working/t71tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    tag = "t71_eval" + ("_selftest" if a.self_test else "") + ("_smoke" if a.smoke else "")
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA[f]},
            **SHA_D}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256 (incl. the 4 T46 D files)")
    runs = {}
    for f in FOLDS:
        for n in DRUNS[f]:
            runs[(f, n)] = (L.find_input(f"{n}_val_scored.npy", SHA_D[f"{n}_val_scored.npy"]) if n.startswith("T46D")
                            else find_run(n))
    miss = [k for k, p in runs.items() if p is None]
    assert not miss or a.self_test, f"missing D runs: {miss}"
    res = {"self_test": a.self_test, "smoke_groups": a.smoke, "D_runs": DRUNS,
           "run_files": {n: (p, sha256(p)) if p else None for (f, n), p in runs.items()}}
    for (f, n), p in runs.items():                          # every D run must be the T46 default mode
        if p is None:
            continue
        j = json.load(open(p.replace("_val_scored.npy", ".json")))
        assert (j["args"]["split"] == f and not j["args"].get("single_head") and not j["args"].get("keep_hours")
                and j["args"]["seed"] == int(n[-1]) and j["args"]["width"] == 64
                and j["args"]["lags"] == "-2,-1,0,1,2" and j["args"]["epochs"] == 40), (n, j["args"])
        res["run_files"][n] = res["run_files"][n] + ({"val_score_in_json": j.get("val_score")},)
    log("D runs found", sum(p is not None for p in runs.values()), "/", len(runs))

    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr
    tasks = [(f, n, "b0") for f in FOLDS for n in L.Z5] + [(f, n, "a1") for f in FOLDS for n in HL4]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]])
    files = {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for task, path, s in pool.imap_unordered(run_task, tasks):
            files[task] = path
            log(f"fit {task} {s}s [{len(files)}/{len(tasks)}]")

    Xg = ctx.G[:ntr].reshape(ntr, 70, 35, 4)
    hh_tr = hours(d["ttr"])
    S, models = {}, {}
    for fold in FOLDS:
        tag_f = fold.lower()
        tr, va = splits(d["ttr"])[fold]
        iva = np.flatnonzero(va)
        ms = hh_tr[iva] % 3 == 0
        rs = iva[ms]
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        m0 = hours(tv) == 0
        ens = None
        for n in BASE[fold]:
            x = np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[ms].astype(np.float32)
            ens = x if ens is None else ens + x
        ens /= len(BASE[fold])
        lgb = np.load(L.find_input(f"LGBr_{tag_f}_val.npy", SHA[f"LGBr_{tag_f}_val.npy"]))[ms].astype(np.float32)
        das = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
               for n in DA[fold]]
        da = sum(das) / np.float32(len(das))
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        models[fold] = mdl
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zm = [np.load(files[(fold, n, "b0")]) for n in L.Z5]
        za = []
        for n, P in zip(L.Z5, zm):
            if n in HL4:
                Pa = np.load(files[(fold, n, "a1")])
                assert Pa.shape == P.shape and np.isfinite(Pa[~m0]).all(), (n, Pa.shape, P.shape)
                P = P.copy()
                P[~m0] = Pa[~m0]
            za.append(P)
        S[fold] = dict(t=tv, Y=Yv, ens_c=clip_rh(ens), da_raw=das, da_c=clip_rh(da), lgb_c=clip_rh(lgb),
                       h0_c=clip_rh(h0), zc=mean_members(zm), za=mean_members(za), tr=tr)
        del za, zm
        days = L.day_sse(Yv, Yv, tv)[2]
        S[fold]["days"], S[fold]["blocks"] = days, L.blocks5(days)
        dr = []
        for n in DRUNS[fold]:
            if a.self_test:
                dr.append(da.copy())
            else:
                x = np.load(runs[(fold, n)]).astype(np.float32)
                assert x.shape == Yv.shape and np.isfinite(x).all(), (n, x.shape, Yv.shape)
                dr.append(x)
        S[fold]["d_raw"] = dr
        log(fold, "inputs ready", len(tv), "scored rows", len(days), "days")
    for p in files.values():
        os.remove(p)

    li = ctx.lag_rows(A.AR_LAGS)
    res["R"] = {}
    for f in FOLDS:
        B, out, info = R.ar_member(ctx, d, Xg, f, models[f], li, H)
        Par, _ = R.ar_fields(B, out, S[f]["t"], S[f]["zc"])
        S[f]["ar_c"] = clip_rh(Par)
        res["R"][f] = {"lam": info["lam"]}
        log("R", f, info["lam"])

    alpha = L.ALPHA17
    W19 = weights19(W_R19)
    res["weights_C19"] = W19.tolist()
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    for f in FOLDS:
        s = S[f]
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in s["days"]])
        s["dg"] = A.mahalanobis(vX, trX)

    def q19(f, Y):
        """C19 analog with the Da member Y (t62_val: g(mat(W19, za), W19, za) with slot 0.5 ens + 0.5 Y)."""
        s = S[f]
        slot = 0.5 * s["ens_c"] + 0.5 * Y
        Q = clip_rh(L.materialize([s["ens_c"], Y, s["za"], s["lgb_c"], s["ar_c"]], s["h0_c"], W19, alpha, s["t"]))
        return clip_rh(gate(Q, W19, alpha, s["t"], s["days"], s["dg"], s["za"], slot))

    ref = {}
    for f in FOLDS:
        s = S[f]
        sse = L.day_sse(q19(f, s["da_c"]), s["Y"], s["t"])[:2]
        sc, r = L.score_of(*sse)
        ref[f] = dict(sse=sse, score=sc, r=r, blocks=[L.score_of(sse[0][i], sse[1][i])[0] for i in s["blocks"]])
    res["C19_analog"] = {f: ref[f]["score"] for f in FOLDS}
    res["C19_analog_r"] = {f: ref[f]["r"].round(5).tolist() for f in FOLDS}
    res["C19_analog_vs_t62"] = {f: ref[f]["score"] - T62_C19[f] for f in FOLDS}
    log("C19 analog", res["C19_analog"], "vs t62", res["C19_analog_vs_t62"])

    def evaluate(f, Y):
        s, rf = S[f], ref[f]
        sse = L.day_sse(q19(f, Y), s["Y"], s["t"])[:2]
        sc, r = L.score_of(*sse)
        bs = [L.score_of(sse[0][i], sse[1][i])[0] for i in s["blocks"]]
        bt = L.boot(sse[0], rf["sse"][0], rf["sse"][1])
        return {"score": sc, "gain": sc - rf["score"], "dr": (r - rf["r"]).round(5).tolist(), "p5": bt["p5"],
                "block_gains": [round(x - y, 5) for x, y in zip(bs, rf["blocks"])]}

    def plain(f, Y):
        return L.score_of(*L.day_sse(clip_rh(Y), S[f]["Y"], S[f]["t"])[:2])[0]

    def cand(members_of):
        out = {}
        for f in FOLDS:
            Ps = members_of(f)
            out[f] = evaluate(f, mean_runs(Ps))
            out[f]["n_runs"] = len(Ps)
        out["L94_info"] = A.l94(out["V1"]["gain"], out["V1"]["p5"], out["V1"]["block_gains"], out["VM"]["gain"])
        return out

    da3 = lambda f: list(S[f]["da_raw"])
    d3 = lambda f, ks=(0, 1, 2): [S[f]["d_raw"][k] for k in ks]
    rep = {"runs_plain": {}}
    for f in FOLDS:
        rep["runs_plain"][f] = {"Da3": plain(f, S[f]["da_c"]), "D3": plain(f, mean_runs(d3(f))),
                                **{n: plain(f, x) for n, x in zip(DRUNS[f], S[f]["d_raw"])}}
    rep["a"] = cand(lambda f: da3(f) + d3(f))
    rep["b"] = cand(lambda f: d3(f))
    pick, why = choose(rep)
    rep["choice"] = {"pick": pick, "why": why,
                     "rule": "veto VM gain < -0.0015; larger V1 gain among the rest (ties -> a); both vetoed -> a"}
    log("(a)", {f: (round(rep["a"][f]["gain"], 5), round(rep["a"][f]["p5"], 5)) for f in FOLDS},
        "(b)", {f: (round(rep["b"][f]["gain"], 5), round(rep["b"][f]["p5"], 5)) for f in FOLDS}, "choice", pick, why)
    diag = {}
    for k in range(3):
        diag[f"a_s{k}"] = cand(lambda f, k=k: da3(f) + d3(f, (k,)))
        diag[f"b_s{k}"] = cand(lambda f, k=k: d3(f, (k,)))
    diag["a2_T46"] = cand(lambda f: da3(f) + d3(f, (0, 1)))
    diag["b2_T46"] = cand(lambda f: d3(f, (0, 1)))
    rep["diag"] = diag
    res["report"] = rep
    if a.self_test:
        gains = [rep[x][f]["gain"] for x in ("a", "b") for f in FOLDS]
        gains += [c[f]["gain"] for c in diag.values() for f in FOLDS]
        res["self_test_max_abs_gain"] = float(np.max(np.abs(gains)))
        res["self_test_pass"] = res["self_test_max_abs_gain"] < 1e-6
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(f"{a.out}/{tag}.json", "w"), indent=1, default=float)
    summ = {k: {f: [round(c[f]["gain"], 5), round(c[f]["p5"], 5), sum(b > 0 for b in c[f]["block_gains"])]
                for f in FOLDS} for k, c in [("a", rep["a"]), ("b", rep["b"]), *diag.items()]}
    summ["choice"] = pick
    summ["plain"] = {f: {k: round(v, 5) for k, v in rep["runs_plain"][f].items()} for f in FOLDS}
    log("SUMMARY", json.dumps(summ))
    open(f"{a.out}/{tag}_choice.txt", "w").write(pick + "\n")
    if not a.smoke:
        assert max(abs(x) for x in res["C19_analog_vs_t62"].values()) < 1e-6, res["C19_analog_vs_t62"]
    if a.self_test:
        log("SELFTEST", "PASS" if res["self_test_pass"] else "FAIL", res["self_test_max_abs_gain"])
        sys.exit(0 if res["self_test_pass"] else 1)
    log("DONE")
