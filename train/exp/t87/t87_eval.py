"""T87 evaluation (private Kaggle CPU kernel bh-t87-eval; odd/tasks/model-iteration.md T87, S41/S42; rules in
train/exp/t87/PREREG.md).  Information for the parent; never submits.

C20d analog on the V2, V1 and VM folds, built as train/exp/t77/t77_eval.py (V2, V1) and train/exp/t80/t80_eval.py (VM):
[ens20, Da, zoo add_tau10, LGBr, rollout] with weights19, the C17b 00 UTC alphas and the U/V distance gate on the U-Net
slot (0.5 ens20 + 0.5 Da); zoo side, 00 UTC model, rollout and gate distance refitted per fold.  On V2, ens20 and LGBr
are the V1-fold predictions restricted to Jun 16-30 (as T66/T77).
Reference checks (T47/T51 Da3 in the slot): C20d V1 0.4983326306977176 / V2 0.49813751159975306 / VM 0.4514645054474772
and C19 V1 0.497852595870631 / V2 0.4974393953894305 / VM 0.4510380767765285, within 1e-6.
Members: base = 3-seed mean of the fold's T87 plain Da runs; per fine-tune window the 3-seed mean of the fine-tuned
runs (paired by seed).  Reported per fold x window: gains vs the base (per variable -dr/4, RH+T, U+V), p5, 5-day blocks,
per-seed paired gains, standalone scores, and the RH/T-only mix (fine-tuned RH/T, base U/V).
Decision (PREREG): pass if gain_RHT(V2, ft) >= +0.0005 and gain_RHT(V1, ft) >= -0.0005; take_UV if gain_UV(V1, ft) >= 0
and gain_UV(VM, ft) >= 0.

  OPENBLAS_NUM_THREADS=1 python train/exp/t87/t87_eval.py --out DIR --workers 4 [--self-test]
--self-test: base and every window := the reference Da3 seeds, so every gain must be exactly 0 (exit 1 otherwise).
"""
import argparse, glob, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..")
sys.path[:0] = [HERE, os.path.join(EXP, "t66"), os.path.join(EXP, "t58"), EXP, os.path.join(EXP, ".."),
                os.path.join(EXP, "t29"), os.path.join(EXP, "t25"), os.path.join(EXP, "t50"), os.path.join(EXP, "t43")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
import t66_lib as D6
from common import splits, hours, VARS
from t87_runs import FOLDS, SEEDS, WINDOWS, PRIMARY, run_name, args_ok

BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = t80_eval.BASE
DA_REF = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in ("V1", "VM")}
SRC_FOLD = {"V2": "V1", "V1": "V1", "VM": "VM"}                                 # fold of the ens20 / LGBr / Da-ref files
SHA = json.load(open(os.path.join(EXP, "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(EXP, "t58", "da_sha256.json")))
REF = {"C20d": {"V1": 0.4983326306977176, "V2": 0.49813751159975306, "VM": 0.4514645054474772},
       "C19": {"V1": 0.497852595870631, "V2": 0.4974393953894305, "VM": 0.4510380767765285}}
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
BAR_V2, VETO_V1 = 0.0005, -0.0005
CTX, TMP = None, None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_task(task):
    """t77_eval / t80_eval run_task."""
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
    """t66_val / t80_eval weights19."""
    W = R.W18.copy()
    for v in range(4):
        W[v] = (1 - wv[v]) * R.W18[v]
        W[v, 4] = wv[v]
    assert np.allclose(W.sum(1), 1)
    return W


def gate(Q, W, alpha, t, days, dg, zc, slot):
    """t66_val / t80_eval gate (U/V distance gate, U-Net slot -> zoo)."""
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


def decide(rep):
    """PREREG decision from the 3-seed C20d-analog gains of the primary window."""
    g = {f: rep[f]["windows"][PRIMARY] for f in FOLDS}
    rht2, rht1 = g["V2"]["gain_RHT"], g["V1"]["gain_RHT"]
    uv1, uvm = g["V1"]["gain_UV"], g["VM"]["gain_UV"]
    ok = bool(rht2 >= BAR_V2 and rht1 >= VETO_V1)
    take_uv = bool(uv1 >= 0 and uvm >= 0)
    return {"pass": ok, "take_UV": take_uv, "build_uv": ("ft" if take_uv else "base") if ok else None,
            "V2_gain_RHT": rht2, "V1_gain_RHT": rht1, "V1_gain_UV": uv1, "VM_gain_UV": uvm,
            "VM_gain_RHT": g["VM"]["gain_RHT"], "V2_gain_UV": g["V2"]["gain_UV"],
            "rule": f"pass: V2 RH+T >= +{BAR_V2} and V1 RH+T >= {VETO_V1}; take_UV: V1 U+V >= 0 and VM U+V >= 0 "
                    f"(window {PRIMARY}, C20d analog, 3-seed means vs the paired plain Da)"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tmp", default="/kaggle/working/t87tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    tag = "t87_eval" + ("_selftest" if a.self_test else "")
    res = {"self_test": a.self_test, "bar_V2_RHT": BAR_V2, "veto_V1_RHT": VETO_V1, "primary_window": PRIMARY,
           "windows": WINDOWS, "analog": "C20d",
           "note": "V2 analog: Da half of the slot = T87 runs trained on <= Jun 15; ens20 and LGBr = V1-fold predictions "
                   "(trained <= May 31) on Jun 16-30, as T66/T77.  V1, VM: everything of the fold."}
    dump = lambda: json.dump(res, open(f"{a.out}/{tag}.json", "w"), indent=1, default=float)

    # ---- inputs (sha256-checked) and T87 runs (sha256 recorded, json args checked)
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in BASE for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in DA_REF for n in DA_REF[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "reference inputs match their sha256")
    runs, rinfo = {}, {}
    if not a.self_test:
        for f in FOLDS:
            for k in SEEDS:
                n = run_name(f, k)
                hits = sorted(glob.glob(f"/kaggle/input/**/{n}_val_scored.npy", recursive=True))
                assert hits, f"missing run {n}"
                j = json.load(open(hits[0].replace("_val_scored.npy", ".json")))
                assert args_ok(j, f, k), (n, j["args"])
                runs[(f, k, "base")] = hits[0]
                rinfo[n] = {"file": hits[0], "sha256": sha256(hits[0]), "val_score_json": j["val_score"],
                            "minutes": j.get("minutes"), "ft": {}}
                for w in WINDOWS[f]:
                    p = hits[0].replace("_val_scored.npy", f"_{w}_val_scored.npy")
                    assert os.path.exists(p), p
                    runs[(f, k, w)] = p
                    fj = j["ft"][w]
                    rinfo[n]["ft"][w] = {"sha256": sha256(p), "val_score_json": fj["val_score"], "rows": fj["rows"],
                                         "steps": fj["steps"], "first_row": fj["first_row"], "last_row": fj["last_row"],
                                         "n_days": fj["n_days"], "loss": [h["loss"] for h in fj["hist"]]}
    res["runs"] = rinfo
    dump()

    CTX = ctx = zoo.Context()
    d, ntr = ctx.d, ctx.ntr
    hh_tr = hours(d["ttr"])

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
    li = ctx.lag_rows(A.AR_LAGS)
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    alpha = L.ALPHA17
    W19 = weights19(W_R19)
    rep, checks = {}, {}
    for f in FOLDS:
        sf = SRC_FOLD[f]
        _, vas = splits(d["ttr"])[sf]
        ivs = np.flatnonzero(vas)
        mss = hh_tr[ivs] % 3 == 0
        rss = ivs[mss]
        tr, va = splits(d["ttr"])[f]
        iv = np.flatnonzero(va)
        rs = iv[hh_tr[iv] % 3 == 0]
        sub = np.isin(rss, rs)
        assert np.array_equal(rss[sub], rs), f
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        hv = hours(tv)
        m0, m03 = hv == 0, hv != 0
        ens = None
        for n in BASE[sf]:
            x = np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[mss][sub].astype(np.float32)
            ens = x if ens is None else ens + x
        ens /= len(BASE[sf])
        lgb = np.load(L.find_input(f"LGBr_{sf.lower()}_val.npy", SHA[f"LGBr_{sf.lower()}_val.npy"]))[mss][sub]
        lgb = lgb.astype(np.float32)
        refs = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"]))[sub].astype(np.float32)
                for n in DA_REF[sf]]
        daref = sum(refs) / np.float32(len(refs))
        assert ens.shape == lgb.shape == daref.shape == Yv.shape, (f, ens.shape, lgb.shape, daref.shape, Yv.shape)
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zb = [np.load(files[(f, n, "b0")])["b0"] for n in D6.Z5]
        M66 = {n: dict(np.load(files[(f, n, "m66")])) for n in D6.Z5}
        base = [M66[n]["base"] for n in D6.Z5]
        dry = {"tau10": [M66[n]["tau10"] for n in D6.Z5]}
        zc = D6.mean_members(zb)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])   # C19 zoo
        Z10 = D6.config_zoo("add_tau10", base, dry, m03, za)                                       # C20d zoo
        del M66, base, dry, zb
        B, out, info = R.ar_member(ctx, d, Xg, f, mdl, li, H)
        Par, nfill = R.ar_fields(B, out, tv, zc)
        ar = D6.clip_rh(Par)
        del Par, B, out
        ens_c, daref_c, lgb_c, h0_c = (D6.clip_rh(x) for x in (ens, daref, lgb, h0))
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        blocks = L.blocks5(days)
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)

        def build(z, da):
            slot = 0.5 * ens_c + 0.5 * da
            Q = D6.clip_rh(L.materialize([ens_c, da, z, lgb_c, ar], h0_c, W19, alpha, tv))
            return D6.clip_rh(gate(Q, W19, alpha, tv, days, dg, z, slot))

        def sse_of(z, da):
            return L.day_sse(build(z, da), Yv, tv)[:2]

        def alone(P):
            return L.score_of(*L.day_sse(D6.clip_rh(P), Yv, tv)[:2])[0]

        ck = {}
        for zn, z in (("C19", za), ("C20d", Z10)):
            s_ref = L.score_of(*sse_of(z, daref_c))[0]
            ck[f"{zn}_analog_Da3ref"] = s_ref
            ck[f"{zn}_minus_ref"] = s_ref - REF[zn][f]
        checks[f] = ck
        log(f, "reference checks", json.dumps(ck))
        assert all(abs(ck[f"{zn}_minus_ref"]) < 1e-6 for zn in ("C19", "C20d")), ck

        # ---- members: base (plain Da) and fine-tuned, per seed and 3-seed mean
        if a.self_test:
            single = {w: [D6.clip_rh(P) for P in refs] for w in ["base", *WINDOWS[f]]}
            mean3 = {w: daref_c for w in single}
        else:
            raw = {w: [np.load(runs[(f, k, w)]).astype(np.float32) for k in SEEDS] for w in ["base", *WINDOWS[f]]}
            for w, Ps in raw.items():
                for P in Ps:
                    assert P.shape == Yv.shape and np.isfinite(P).all(), (f, w, P.shape)
            mean3 = {w: D6.clip_rh(sum(Ps) / np.float32(len(Ps))) for w, Ps in raw.items()}
            single = {w: [D6.clip_rh(P) for P in Ps] for w, Ps in raw.items()}
            del raw
        del refs

        sse0 = sse_of(Z10, mean3["base"])
        nd = sse0[1]
        s0, r0 = L.score_of(*sse0)
        b0s = [L.score_of(sse0[0][i], nd[i])[0] for i in blocks]
        seed0 = [L.score_of(*sse_of(Z10, P)) for P in single["base"]]

        def gains(sc, r, ref_sc, ref_r):
            pv = -(r - ref_r) / 4
            return {"gain": sc - ref_sc, "gain_per_var": dict(zip(VARS, pv.round(7).tolist())),
                    "gain_RHT": float(pv[0] + pv[1]), "gain_UV": float(pv[2] + pv[3])}

        def evaluate(Y):
            sse = sse_of(Z10, Y)
            sc, r = L.score_of(*sse)
            bs = [L.score_of(sse[0][i], nd[i])[0] for i in blocks]
            bt = L.boot(sse[0], sse0[0], nd)
            return {"score": sc, **gains(sc, r, s0, r0), "dr": (r - r0).round(6).tolist(), "p5": bt["p5"],
                    "P>0": bt["P(diff>0)"], "block_gains": [round(x - y, 6) for x, y in zip(bs, b0s)],
                    "blocks_positive": int(sum(x > y for x, y in zip(bs, b0s)))}

        def mix(F_, B_):
            M_ = B_.copy()
            M_[..., :2] = F_[..., :2]
            return M_

        rf = {"base_analog": s0, "r_base": r0.round(6).tolist(), "base_seed_analogs": [s for s, _ in seed0],
              "n_days": len(days), "n_blocks": len(blocks), "rollout_filled": nfill, "R_lam": info["lam"],
              "alone": {"ens": alone(ens_c), "Da3ref": alone(daref_c), "base_mean3": alone(mean3["base"]),
                        "base_seeds": [alone(P) for P in single["base"]]},
              "C20d_analog_Da3ref": ck["C20d_analog_Da3ref"],
              "base_minus_Da3ref_analog": s0 - ck["C20d_analog_Da3ref"], "windows": {}}
        for w in WINDOWS[f]:
            e = evaluate(mean3[w])
            e["mix_RHT_only"] = evaluate(mix(mean3[w], mean3["base"]))
            ps = []
            for P, Pb, (sb, rb) in zip(single[w], single["base"], seed0):
                sc, r = L.score_of(*sse_of(Z10, P))
                g = gains(sc, r, sb, rb)
                ps.append({"gain": g["gain"], "gain_RHT": g["gain_RHT"], "gain_UV": g["gain_UV"]})
            e["seed_gains_paired"] = ps
            e["alone_mean3"] = alone(mean3[w])
            e["alone_seeds"] = [alone(P) for P in single[w]]
            rf["windows"][w] = e
            log(f, w, json.dumps({k: e[k] for k in ("gain", "gain_RHT", "gain_UV", "gain_per_var", "p5",
                                                    "blocks_positive")}, default=float),
                "| mix", round(e["mix_RHT_only"]["gain"], 6), "| seeds RHT",
                [round(x["gain_RHT"], 6) for x in ps], "| alone", round(e["alone_mean3"], 5), "vs",
                round(rf["alone"]["base_mean3"], 5))
        rep[f] = rf
        res["report"], res["checks"] = rep, checks
        dump()
        del single, mean3
    for p in files.values():
        os.remove(p)
    res["decision"] = decide(rep)
    ok = True
    if a.self_test:
        mx = max(abs(rep[f]["windows"][w][k]) for f in FOLDS for w in WINDOWS[f]
                 for k in ("gain", "gain_RHT", "gain_UV"))
        res["self_test_max_abs_gain"] = mx
        res["self_test_pass"] = ok = bool(mx < 1e-12)
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DECISION", json.dumps(res["decision"], default=float))
    if a.self_test:
        log("SELFTEST", "PASS" if ok else "FAIL", res["self_test_max_abs_gain"])
    log("DONE")
    sys.exit(0 if ok else 1)
