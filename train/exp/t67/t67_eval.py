"""T67 evaluation (private Kaggle CPU kernel bh-t67-eval; odd/tasks/model-iteration.md T67, S32): Da config diversity in
the C19 analog.  Pre-registered in train/exp/t67/PREREG.md (written before any T67 run was scored); reported, not gating
(S32).

C19 analog = train/exp/t62/t62_val.py "C19" (copy of its inputs, members and checks): [ens, Da, zoo5 a1, LGBr, R] with the
noU rollout weights (RH/T 0.15, U 0, V 0.10), C17b 00 UTC alphas, then the U/V distance gate (kappa 0.12, D0 1.5) from the
U-Net slot 0.5 ens + 0.5 Da to zoo5 a1.  Reference: Da = Da3 = mean of the 3 Da runs of C18a/C19 (bh-t58-da, sha256).
Every candidate only replaces Da by Y = the equal-weight per-run mean of a set of runs (float32, RH clipped):
  add_<v>  Y = mean(Da3 runs + the 2 seeds of variant v)                 (5 runs; ranks the variants for B)
  A        Y = mean(Da3 runs + all 12 variant runs)                      (15 runs)
  B        Y = mean(Da3 runs + the 4 runs of the 2 best variants)        (7 runs; best = highest V1 add_<v> gain among
           the variants whose VM add_<v> gain is >= -0.0015, filled by V1 gain if fewer than 2 qualify)
  choice   B if B beats A on BOTH folds (V1 and VM gain), else A.
Diagnostics only: swap_<v> (Y = variant v alone, 2 seeds), same-config controls Ctl5 / Ctl7 / Ctl13 (Da3 + T56 Kaggle Da
readouts s3-4 / s3-6 / s0-9 from the private kernel output bh-t56), plain scored-hour scores of every run.
Per candidate and fold: score, gain vs the C19 analog, per-variable dr, paired day-bootstrap p5, 5-day block gains, and
the L94 verdict for information.

  OPENBLAS_NUM_THREADS=1 python train/exp/t67/t67_eval.py --out DIR --workers 4 [--self-test] [--smoke N]
--self-test: every variant run := the Da3 mean, so every gain vs the C19 analog must be ~0 (exit 1 otherwise).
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
from t67_variants import VARIANTS, SEEDS, FOLDS, run_name

BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = train/exp/t8_eval.BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in FOLDS}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
T62_C19 = {"V1": 0.497852595870631, "VM": 0.4510380767765285}   # C19 analog of bh-t62-val
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
HL4 = ["HLc5", "HLd_tau30", "HLg_lag6", "HLf_lag0"]
VETO = -0.0015
CTRL = {"Ctl5": [3, 4], "Ctl7": [3, 4, 5, 6], "Ctl13": list(range(10))}   # T56 Kaggle Da readouts (same config as Da)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--self-test", action="store_true", help="every variant run := the Da3 mean (gains must be ~0)")
    ap.add_argument("--tmp", default="/kaggle/working/t67tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    tag = "t67_eval" + ("_selftest" if a.self_test else "") + ("_smoke" if a.smoke else "")
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")
    runs = {(v, f, s): find_run(run_name(v, f, s)) for v in VARIANTS for f in FOLDS for s in SEEDS}
    miss = [k for k, p in runs.items() if p is None]
    assert not miss or a.self_test, f"missing variant runs: {miss}"
    ctl = {(f, k): find_run(f"T56Da_{f.lower()}_s{k}") for f in FOLDS for k in range(10)}
    have_ctl = all(ctl.values())
    res = {"self_test": a.self_test, "smoke_groups": a.smoke, "variants": VARIANTS, "seeds": list(SEEDS),
           "run_files": {run_name(*k): (p, sha256(p)) if p else None for k, p in runs.items()},
           "controls_available": have_ctl}
    log("variant runs found", sum(p is not None for p in runs.values()), "/", len(runs), "| T56 controls", have_ctl)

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
        # variant runs (self-test: every run := the Da3 mean)
        rv = {}
        for v in VARIANTS:
            for s in SEEDS:
                if a.self_test:
                    rv[(v, s)] = da.copy()
                else:
                    x = np.load(runs[(v, fold, s)]).astype(np.float32)
                    assert x.shape == Yv.shape and np.isfinite(x).all(), (v, s, x.shape, Yv.shape)
                    rv[(v, s)] = x
        S[fold]["runs"] = rv
        if have_ctl:
            S[fold]["ctl"] = {k: np.load(ctl[(fold, k)]).astype(np.float32) for k in range(10)}
            assert all(x.shape == Yv.shape for x in S[fold]["ctl"].values())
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
        """members_of(f) -> list of run arrays; returns the per-fold report of Y = mean_runs(...)."""
        out = {}
        for f in FOLDS:
            Ps = members_of(f)
            out[f] = evaluate(f, mean_runs(Ps))
            out[f]["n_runs"] = len(Ps)
        out["L94_info"] = A.l94(out["V1"]["gain"], out["V1"]["p5"], out["V1"]["block_gains"], out["VM"]["gain"])
        return out

    da3 = lambda f: list(S[f]["da_raw"])
    vr = lambda f, vs: [S[f]["runs"][(v, k)] for v in vs for k in SEEDS]
    rep = {"runs_plain": {}, "add": {}, "swap": {}}
    for f in FOLDS:
        rep["runs_plain"][f] = {"Da3": plain(f, S[f]["da_c"]),
                                **{f"Da3_{n}": plain(f, x) for n, x in zip(DA[f], S[f]["da_raw"])}}
        for v in VARIANTS:
            for k in SEEDS:
                rep["runs_plain"][f][run_name(v, f, k)] = plain(f, S[f]["runs"][(v, k)])
            rep["runs_plain"][f][f"{v}_mean2"] = plain(f, mean_runs(vr(f, [v])))
    for v in VARIANTS:
        rep["add"][v] = cand(lambda f, v=v: da3(f) + vr(f, [v]))
        rep["swap"][v] = cand(lambda f, v=v: vr(f, [v]))
        log("variant", v, {f: (round(rep["add"][v][f]["gain"], 5), round(rep["add"][v][f]["p5"], 5)) for f in FOLDS},
            "plain mean2", {f: round(rep["runs_plain"][f][f"{v}_mean2"], 5) for f in FOLDS})
    allv = list(VARIANTS)
    rep["A"] = cand(lambda f: da3(f) + vr(f, allv))
    elig = [v for v in allv if rep["add"][v]["VM"]["gain"] >= VETO]
    rank = sorted(elig, key=lambda v: -rep["add"][v]["V1"]["gain"])
    rank += sorted([v for v in allv if v not in elig], key=lambda v: -rep["add"][v]["V1"]["gain"])
    best2 = rank[:2]
    rep["B_variants"] = best2
    rep["B_eligible"] = elig
    rep["B"] = cand(lambda f: da3(f) + vr(f, best2))
    gA, gB = rep["A"], rep["B"]
    pick_b = gB["V1"]["gain"] > gA["V1"]["gain"] and gB["VM"]["gain"] > gA["VM"]["gain"]
    rep["choice"] = {"set": "B" if pick_b else "A", "variants": best2 if pick_b else allv,
                     "rule": "B if B beats A on both V1 and VM gain, else A (PREREG.md)"}
    if have_ctl:
        rep["controls"] = {n: cand(lambda f, ks=ks: da3(f) + [S[f]["ctl"][k] for k in ks]) for n, ks in CTRL.items()}
    res["report"] = rep
    if a.self_test:
        gains = [rep[x][f]["gain"] for x in ("A", "B") for f in FOLDS]
        gains += [rep["add"][v][f]["gain"] for v in VARIANTS for f in FOLDS]
        res["self_test_max_abs_gain"] = float(np.max(np.abs(gains)))
        res["self_test_pass"] = res["self_test_max_abs_gain"] < 1e-6
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(f"{a.out}/{tag}.json", "w"), indent=1, default=float)
    summ = {"A": {f: [round(gA[f]["gain"], 5), round(gA[f]["p5"], 5)] for f in FOLDS},
            "B": {f: [round(gB[f]["gain"], 5), round(gB[f]["p5"], 5)] for f in FOLDS}, "B_variants": best2,
            "choice": rep["choice"]["set"],
            "add": {v: [round(rep["add"][v][f]["gain"], 5) for f in FOLDS] for v in VARIANTS}}
    if have_ctl:
        summ["controls"] = {n: [round(c[f]["gain"], 5) for f in FOLDS] for n, c in rep["controls"].items()}
    log("SUMMARY", json.dumps(summ))
    open(f"{a.out}/{tag}_choice.txt", "w").write(",".join(rep["choice"]["variants"]) + "\n")
    if not a.smoke and not a.self_test:
        assert max(abs(x) for x in res["C19_analog_vs_t62"].values()) < 1e-6, res["C19_analog_vs_t62"]
    if a.self_test:
        log("SELFTEST", "PASS" if res["self_test_pass"] else "FAIL", res["self_test_max_abs_gain"])
        sys.exit(0 if res["self_test_pass"] else 1)
    log("DONE")
