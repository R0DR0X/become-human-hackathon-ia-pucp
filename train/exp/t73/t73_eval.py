"""T73 evaluation (private Kaggle CPU kernel bh-t73-eval; odd/tasks/model-iteration.md T73, S36): the norm-free S nets
(S64, S96, S6; train/exp/t73/snet.py) and Da-NF (train/exp/t73/dualnet_nf.py --single-head) in the C19 analog.
Pre-registered in train/exp/t73/PREREG.md (written before any T73 run was trained or scored).

C19 analog = train/exp/t71/t71_eval.py's (= t62_val "C19"; its helpers are imported, its inputs and checks reused):
[ens, Da3, zoo5 a1, LGBr, R], rollout RH/T 0.15, U 0, V 0.10, C17b 00 UTC alphas, U/V distance gate (kappa 0.12,
D0 1.5) on the U-Net slot.  Member of a variant = equal-weight float32 mean of its 2 seeds (RH clipped).
  (i)  third    slot = (ens + Da3 + S) / 3          (S variants)
  (ii) replace  slot = 0.5 S + 0.5 Da3              (S variants; S replaces ens20)
  (nf)          slot = 0.5 ens + 0.5 DaNF           (Da-NF replaces Da3)
Pass: V1 gain >= +0.001 and VM gain >= -0.0015; a variant passes if one of its configurations passes; its build
configuration = the passing one with the larger V1 gain (ties -> i).  Diagnostics: per-seed configurations, plain
scores, the Da2 control (Da seeds 0,1 replacing Da3).

  OPENBLAS_NUM_THREADS=1 python train/exp/t73/t73_eval.py --out DIR --workers 4 [--self-test] [--smoke N]
--self-test: S runs := the neutral member of each configuration (slot for i, ens for ii, Da3 for nf), so every gain
vs the C19 analog must be ~0 (exit 1 otherwise).
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t71")]
import numpy as np
import t71_eval as E                     # sets the t58/t29/t25/t50/t43 paths; helpers + constants of the C19 analog
from t71_eval import L, A, R, zoo, H, splits, hours, clip_rh, mean_members, mean_runs, weights19, gate, sha256, find_run

FOLDS = ("V1", "VM")
S_VARIANTS = ("S64", "S96", "S6")
VARIANTS = S_VARIANTS + ("DaNF",)
SEEDS = (0, 1)
RUNS = {v: {f: [f"T73{v}_{f.lower()}_s{s}" for s in SEEDS] for f in FOLDS} for v in VARIANTS}
EXPECT = {"S64": (64, "1,2,4,1"), "S96": (96, "1,2,4,1"), "S6": (64, "1,2,4,8,2,1")}
PASS_V1, PASS_VM = 0.001, -0.0015


def check_json(v, f, name, path):
    """The run must be the pre-registered variant (args read from its json)."""
    j = json.load(open(path.replace("_val_scored.npy", ".json")))
    g = j["args"]
    ok = g["split"] == f and g["seed"] == int(name[-1]) and g["epochs"] == 40 and g["lags"] == "-2,-1,0,1,2"
    if v == "DaNF":
        ok = ok and j.get("norm") == "identity" and g.get("single_head") and g["width"] == 64
    else:
        w, dil = EXPECT[v]
        ok = (ok and j.get("norm_layers") == 0 and g["width"] == w and g["dil"] == dil and g["lr"] == 1e-3
              and g["noise"] == 0.05 and g["ema"] == 0.999)
    return bool(ok), j.get("val_score")


def verdict(c):
    return bool(c["V1"]["gain"] >= PASS_V1 and c["VM"]["gain"] >= PASS_VM)


def choose(rep):
    """PREREG: per variant, pass if a configuration passes; build config = passing one with the larger V1 gain."""
    out = {}
    for v in VARIANTS:
        cf = ("i", "ii") if v in S_VARIANTS else ("nf",)
        if rep[v].get("failed"):
            out[v] = {"pass": False, "config": None, "why": "failed run(s): " + ", ".join(rep[v]["failed"])}
            continue
        ok = [k for k in cf if rep[v][k]["pass"]]
        if not ok:
            out[v] = {"pass": False, "config": None, "why": "no configuration with V1 >= +0.001 and VM >= -0.0015"}
            continue
        best = max(ok, key=lambda k: (rep[v][k]["V1"]["gain"], k == "i"))
        out[v] = {"pass": True, "config": best, "why": f"passing configs {ok}; larger V1 gain (ties -> i)"}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tmp", default="/kaggle/working/t73tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    E.TMP = a.tmp
    tag = "t73_eval" + ("_selftest" if a.self_test else "") + ("_smoke" if a.smoke else "")
    need = {**{f"{n}_val.npy": E.SHA[f"{n}_val.npy"] for f in FOLDS for n in E.BASE[f]},
            "LGBr_v1_val.npy": E.SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": E.SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": E.SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in E.DA[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")
    res = {"self_test": a.self_test, "smoke_groups": a.smoke, "runs": RUNS, "run_files": {}, "failed": {}}
    paths = {}
    for v in VARIANTS:
        for f in FOLDS:
            for n in RUNS[v][f]:
                p = None if a.self_test else find_run(n)
                paths[(v, f, n)] = p
                if p is None:
                    if not a.self_test:
                        res["failed"].setdefault(v, []).append(f"{n}: missing")
                    continue
                ok, vs = check_json(v, f, n, p)
                res["run_files"][n] = {"file": p, "sha256": sha256(p), "args_ok": ok, "val_score_in_json": vs}
                if not ok:
                    res["failed"].setdefault(v, []).append(f"{n}: args differ from PREREG")
    log("runs found", sum(p is not None for p in paths.values()), "/", len(paths), "failed", res["failed"])

    E.CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr
    tasks = [(f, n, "b0") for f in FOLDS for n in L.Z5] + [(f, n, "a1") for f in FOLDS for n in E.HL4]
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]])
    files = {}
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        for task, path, s in pool.imap_unordered(E.run_task, tasks):
            files[task] = path
            log(f"fit {task} {s}s [{len(files)}/{len(tasks)}]")

    Xg = ctx.G[:ntr].reshape(ntr, 70, 35, 4)
    hh_tr = hours(d["ttr"])
    S, models = {}, {}
    for fold in FOLDS:
        tf = fold.lower()
        tr, va = splits(d["ttr"])[fold]
        iva = np.flatnonzero(va)
        ms = hh_tr[iva] % 3 == 0
        rs = iva[ms]
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        m0 = hours(tv) == 0
        ens = None
        for n in E.BASE[fold]:
            x = np.load(L.find_input(f"{n}_val.npy", E.SHA[f"{n}_val.npy"]))[ms].astype(np.float32)
            ens = x if ens is None else ens + x
        ens /= len(E.BASE[fold])
        lgb = np.load(L.find_input(f"LGBr_{tf}_val.npy", E.SHA[f"LGBr_{tf}_val.npy"]))[ms].astype(np.float32)
        das = [np.load(L.find_input(f"{n}_val_scored.npy", E.SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
               for n in E.DA[fold]]
        da = sum(das) / np.float32(len(das))
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        models[fold] = mdl
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zm = [np.load(files[(fold, n, "b0")]) for n in L.Z5]
        za = []
        for n, P in zip(L.Z5, zm):
            if n in E.HL4:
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
        runs = {}
        for v in VARIANTS:
            if a.self_test:
                continue
            for n in RUNS[v][fold]:
                p = paths[(v, fold, n)]
                if p is None:
                    continue
                x = np.load(p).astype(np.float32)
                if x.shape != Yv.shape or not np.isfinite(x).all():
                    res["failed"].setdefault(v, []).append(f"{n}: shape {x.shape} or non-finite values")
                    continue
                runs[n] = x
        S[fold]["runs"] = runs
        log(fold, "inputs ready", len(tv), "scored rows", len(days), "days;", len(runs), "T73 runs")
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
    W19 = weights19(E.W_R19)
    res["weights_C19"] = W19.tolist()
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    for f in FOLDS:
        s = S[f]
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        trX = np.array([dm[x][list(E.GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(E.GATE_VARS)] for x in s["days"]])
        s["dg"] = A.mahalanobis(vX, trX)

    def qslot(f, m0, m1):
        """C19 analog with U-Net slot members m0 (ens half) and m1 (Da half); the gate acts on 0.5 m0 + 0.5 m1."""
        s = S[f]
        slot = 0.5 * m0 + 0.5 * m1
        Q = clip_rh(L.materialize([m0, m1, s["za"], s["lgb_c"], s["ar_c"]], s["h0_c"], W19, alpha, s["t"]))
        return clip_rh(gate(Q, W19, alpha, s["t"], s["days"], s["dg"], s["za"], slot))

    ref = {}
    for f in FOLDS:
        s = S[f]
        sse = L.day_sse(qslot(f, s["ens_c"], s["da_c"]), s["Y"], s["t"])[:2]
        sc, r = L.score_of(*sse)
        ref[f] = dict(sse=sse, score=sc, r=r, blocks=[L.score_of(sse[0][i], sse[1][i])[0] for i in s["blocks"]])
    res["C19_analog"] = {f: ref[f]["score"] for f in FOLDS}
    res["C19_analog_r"] = {f: ref[f]["r"].round(5).tolist() for f in FOLDS}
    res["C19_analog_vs_t62"] = {f: ref[f]["score"] - E.T62_C19[f] for f in FOLDS}
    log("C19 analog", res["C19_analog"], "vs t62", res["C19_analog_vs_t62"])

    def evaluate(f, m0, m1):
        s, rf = S[f], ref[f]
        sse = L.day_sse(qslot(f, m0, m1), s["Y"], s["t"])[:2]
        sc, r = L.score_of(*sse)
        bs = [L.score_of(sse[0][i], sse[1][i])[0] for i in s["blocks"]]
        bt = L.boot(sse[0], rf["sse"][0], rf["sse"][1])
        return {"score": sc, "gain": sc - rf["score"], "dr": (r - rf["r"]).round(5).tolist(), "p5": bt["p5"],
                "block_gains": [round(x - y, 5) for x, y in zip(bs, rf["blocks"])]}

    def plain(f, Y):
        return L.score_of(*L.day_sse(clip_rh(Y), S[f]["Y"], S[f]["t"])[:2])[0]

    def slot_pair(f, cfg, X):
        """(m0, m1) of a configuration with the variant member X."""
        s = S[f]
        if cfg == "i":
            t3 = ((s["ens_c"] + s["da_c"] + X) / np.float32(3)).astype(np.float32)
            return t3, t3
        if cfg == "ii":
            return X, s["da_c"]
        return s["ens_c"], X                                        # nf

    def neutral(f, cfg):
        """Self-test member: the X that leaves the C19 slot unchanged."""
        s = S[f]
        return {"i": 0.5 * s["ens_c"] + 0.5 * s["da_c"], "ii": s["ens_c"], "nf": s["da_c"]}[cfg]

    def cand(cfg, member_of):
        out = {}
        for f in FOLDS:
            X = member_of(f)
            out[f] = evaluate(f, *slot_pair(f, cfg, X))
        out["pass"] = verdict(out)
        out["L94_info"] = A.l94(out["V1"]["gain"], out["V1"]["p5"], out["V1"]["block_gains"], out["VM"]["gain"])
        return out

    rep = {"plain": {f: {"ens": plain(f, S[f]["ens_c"]), "Da3": plain(f, S[f]["da_c"])} for f in FOLDS}}
    for v in VARIANTS:
        cfgs = ("i", "ii") if v in S_VARIANTS else ("nf",)
        rv = {}
        if v in res["failed"]:
            rv["failed"] = res["failed"][v]
        if a.self_test:
            for k in cfgs:
                rv[k] = cand(k, lambda f, k=k: neutral(f, k))
            rep[v] = rv
            continue
        if "failed" in rv:
            rep[v] = rv
            log(v, "FAILED", rv["failed"])
            continue
        mem = lambda f, ks=SEEDS: mean_runs([S[f]["runs"][RUNS[v][f][k]] for k in ks])
        for f in FOLDS:
            rep["plain"][f][v] = plain(f, mem(f))
            for k, n in enumerate(RUNS[v][f]):
                rep["plain"][f][n] = plain(f, S[f]["runs"][n])
        for k in cfgs:
            rv[k] = cand(k, mem)
            for sd in SEEDS:
                rv[f"{k}_s{sd}"] = cand(k, lambda f, sd=sd: mem(f, (sd,)))
        rep[v] = rv
        log(v, {k: {f: (round(rv[k][f]["gain"], 5), round(rv[k][f]["p5"], 5),
                        sum(b > 0 for b in rv[k][f]["block_gains"])) for f in FOLDS} for k in cfgs})
    rep["Da2_control"] = cand("nf", lambda f: mean_runs(S[f]["da_raw"][:2]))
    for f in FOLDS:
        rep["plain"][f]["Da2"] = plain(f, mean_runs(S[f]["da_raw"][:2]))
    choice = choose(rep)
    rep["choice"] = choice
    res["report"] = rep
    if a.self_test:
        gains = [rep[v][k][f]["gain"] for v in VARIANTS for k in rep[v] if k != "failed" for f in FOLDS]
        res["self_test_max_abs_gain"] = float(np.max(np.abs(gains)))
        res["self_test_pass"] = res["self_test_max_abs_gain"] < 1e-6
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(f"{a.out}/{tag}.json", "w"), indent=1, default=float)
    summ = {v: {k: {f: [round(c[f]["gain"], 5), round(c[f]["p5"], 5), sum(b > 0 for b in c[f]["block_gains"])]
                    for f in FOLDS} for k, c in rep[v].items() if k != "failed"} for v in VARIANTS}
    summ["Da2_control"] = {f: [round(rep["Da2_control"][f]["gain"], 5), round(rep["Da2_control"][f]["p5"], 5)]
                           for f in FOLDS}
    summ["choice"] = choice
    summ["plain"] = {f: {k: round(x, 5) for k, x in rep["plain"][f].items()} for f in FOLDS}
    log("SUMMARY", json.dumps(summ))
    json.dump(choice, open(f"{a.out}/{tag}_choice.json", "w"), indent=1)
    if not a.smoke:
        assert max(abs(x) for x in res["C19_analog_vs_t62"].values()) < 1e-6, res["C19_analog_vs_t62"]
    if a.self_test:
        log("SELFTEST", "PASS" if res["self_test_pass"] else "FAIL", res["self_test_max_abs_gain"])
        sys.exit(0 if res["self_test_pass"] else 1)
    log("DONE")
