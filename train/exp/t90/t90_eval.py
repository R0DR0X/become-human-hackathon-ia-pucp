"""T90 evaluation (private Kaggle CPU kernel bh-t90-eval; odd/tasks/model-iteration.md T90, S41/S42; rules in
train/exp/t90/PREREG.md, fixed before any T90 run).  Information for the parent; never builds or submits.

C26 analog on V1 and VM (train/exp/t83/t83_val.py item 1 with alpha_RH fixed at the shipped alpha_build 0.7049391116252829
on both folds): [ens20, Da, zoo add_tau10, LGBr, rollout] with weights19; at 00 UTC RH the rh_phys 00 UTC model, the zoo
weight moved to the U-Net slot (half ens20, half Da) and alpha_RH = alpha_build; the rollout re-run from the rh_phys
00 UTC frame; the U/V distance gate on the U-Net slot (0.5 ens20 + 0.5 Da, recomputed with the Da under test); zoo,
00 UTC models, rollout and gate distance refitted per fold.
Reference checks (T47/T51 Da3 in the slot), within 1e-6: C20d V1 0.4983326306977176 / VM 0.4514645054474772 (bh-t78-val)
and C26 (alpha_build) V1 0.49878281981442474 / VM 0.4513530248540273 (bh-t83-val).
Members: DA = 3-seed mean of the kernel's plain Da runs (the paired reference); CM / L1 = 3-seed means of the item runs
(same seeds, same kernel).  Per item and fold: gain vs DA (per variable -dr/4, RH+T, U+V), p5, 5-day blocks, per-seed
paired gains, standalone scores, the RH/T-only mix (item RH/T, DA U/V).
Decision per item (PREREG): take_UV if U+V >= 0 on V1 and on VM; pass if V1 RH+T >= +0.0004, VM gain (all variables)
>= -0.0015 and VM gain of the variant that would be built (all variables if take_UV, else the RH/T-only mix) >= -0.0015.

  OPENBLAS_NUM_THREADS=1 python train/exp/t90/t90_eval.py --out DIR --workers 4 [--self-test]
--self-test: every config := the reference Da3 seeds, so every gain must be exactly 0 (exit 1 otherwise).
"""
import argparse, glob, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..")
sys.path[:0] = [HERE, os.path.join(EXP, "t83"), os.path.join(EXP, "t66"), os.path.join(EXP, "t58"), EXP,
                os.path.join(EXP, ".."), os.path.join(EXP, "t29"), os.path.join(EXP, "t25"), os.path.join(EXP, "t50"),
                os.path.join(EXP, "t43")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
import t66_lib as D6
import t83_lib as T83
from common import splits, hours, VARS
from t90_runs import FOLDS, SEEDS, CONFIGS, ITEMS, run_name, args_ok

BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = t83_val.BASE
DA_REF = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in FOLDS}
SHA = json.load(open(os.path.join(EXP, "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(EXP, "t58", "da_sha256.json")))
ALPHA_BUILD = 0.7049391116252829                                               # bh-t83-val item 1, shipped in C26
REF = {"C20d": {"V1": 0.4983326306977176, "VM": 0.4514645054474772},
       "C26": {"V1": 0.49878281981442474, "VM": 0.4513530248540273}}
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
BAR_V1_RHT, VETO_VM = 0.0004, -0.0015
CTX, TMP = None, None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_task(task):
    """t83_val.run_task."""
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
    """t83_val.weights19."""
    W = R.W18.copy()
    for v in range(4):
        W[v] = (1 - wv[v]) * R.W18[v]
        W[v, 4] = wv[v]
    assert np.allclose(W.sum(1), 1)
    return W


def gate(Q, W, alpha, t, days, dg, zc, slot):
    """t83_val.gate (U/V distance gate, U-Net slot -> zoo)."""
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


def decide(rep, cfg):
    """PREREG decision of one item from the 3-seed C26-analog gains vs the paired plain Da."""
    g1, gm = rep["V1"]["items"][cfg], rep["VM"]["items"][cfg]
    take_uv = bool(g1["gain_UV"] >= 0 and gm["gain_UV"] >= 0)
    vm_built = gm["gain"] if take_uv else gm["mix_RHT_only"]["gain"]
    ok = bool(g1["gain_RHT"] >= BAR_V1_RHT and gm["gain"] >= VETO_VM and vm_built >= VETO_VM)
    return {"item": ITEMS[cfg], "config": cfg, "pass": ok, "take_UV": take_uv,
            "build_uv": ("item" if take_uv else "base") if ok else None,
            "V1_gain_RHT": g1["gain_RHT"], "V1_gain_UV": g1["gain_UV"], "V1_gain": g1["gain"],
            "VM_gain": gm["gain"], "VM_gain_RHT": gm["gain_RHT"], "VM_gain_UV": gm["gain_UV"],
            "VM_gain_built_variant": vm_built,
            "rule": f"take_UV: U+V >= 0 on V1 and VM; pass: V1 RH+T >= +{BAR_V1_RHT}, VM >= {VETO_VM} (all variables) "
                    f"and VM of the built variant >= {VETO_VM} (C26 analog, 3-seed means vs the paired plain Da)"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tmp", default="/kaggle/working/t90tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    tag = "t90_eval" + ("_selftest" if a.self_test else "")
    res = {"self_test": a.self_test, "bar_V1_RHT": BAR_V1_RHT, "veto_VM": VETO_VM, "analog": "C26",
           "alpha_RH_00": ALPHA_BUILD, "configs": CONFIGS, "prereg": "train/exp/t90/PREREG.md"}
    dump = lambda: json.dump(res, open(f"{a.out}/{tag}.json", "w"), indent=1, default=float)

    # ---- inputs (sha256-checked) and T90 runs (sha256 recorded, json args checked)
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA_REF[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "reference inputs match their sha256")
    runs, rinfo = {}, {}
    if not a.self_test:
        for f in FOLDS:
            for cfg in CONFIGS:
                for k in SEEDS:
                    n = run_name(cfg, f, k)
                    hits = sorted(glob.glob(f"/kaggle/input/**/{n}_val_scored.npy", recursive=True))
                    assert hits, f"missing run {n}"
                    j = json.load(open(hits[0].replace("_val_scored.npy", ".json")))
                    assert args_ok(j, cfg, f, k), (n, j["args"])
                    runs[(f, cfg, k)] = hits[0]
                    rinfo[n] = {"file": hits[0], "sha256": sha256(hits[0]), "val_score_json": j["val_score"],
                                "minutes": j.get("minutes"), "last_loss": j["hist"][-1]["loss"],
                                **({"cmix": j["cmix"]} if "cmix" in j else {})}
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
    alpha17 = L.ALPHA17
    W19 = weights19(W_R19)
    W00z = T83.w00_zoo0(W19, zoo_idx=2, slot_idx=(0, 1), v=0)                    # [ens, Da, zoo, LGBr, rollout]
    res["weights"] = {"W19": W19.tolist(), "W00_C26": W00z.tolist(), "alpha17": alpha17.tolist()}
    rep, checks = {}, {}
    for f in FOLDS:
        tf = time.time()
        tr, va = splits(d["ttr"])[f]
        iv = np.flatnonzero(va)
        ms = hh_tr[iv] % 3 == 0
        rs = iv[ms]
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        hv = hours(tv)
        m0, m03 = hv == 0, hv != 0
        ens = None
        for n in BASE[f]:
            x = np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[ms].astype(np.float32)
            ens = x if ens is None else ens + x
        ens /= len(BASE[f])
        lgb = np.load(L.find_input(f"LGBr_{f.lower()}_val.npy", SHA[f"LGBr_{f.lower()}_val.npy"]))[ms].astype(np.float32)
        refs = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
                for n in DA_REF[f]]
        daref = sum(refs) / np.float32(len(refs))
        assert ens.shape == lgb.shape == daref.shape == Yv.shape, (f, ens.shape, lgb.shape, daref.shape, Yv.shape)
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        mdlp = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=True)
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0p = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        h0p[m0] = L.predict_h00_raw(mdlp, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zb = [np.load(files[(f, n, "b0")])["b0"] for n in D6.Z5]
        M66 = {n: dict(np.load(files[(f, n, "m66")])) for n in D6.Z5}
        base = [M66[n]["base"] for n in D6.Z5]
        dry = {"tau10": [M66[n]["tau10"] for n in D6.Z5]}
        zc = D6.mean_members(zb)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])   # C19 zoo
        Z10 = D6.config_zoo("add_tau10", base, dry, m03, za)                                       # C20d zoo
        del M66, base, dry, zb
        B, out, info = R.ar_member(ctx, d, Xg, f, mdl, li, H)
        ar = D6.clip_rh(R.ar_fields(B, out, tv, zc)[0])
        Bp, outp, infop = T83.ar_member83(ctx, d, Xg, f, mdlp, li, H, rh_phys=True)
        arp = D6.clip_rh(R.ar_fields(Bp, outp, tv, zc)[0])
        del B, out, Bp, outp
        ens_c, daref_c, lgb_c, h0_c, h0p_c = (D6.clip_rh(x) for x in (ens, daref, lgb, h0, h0p))
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        blocks = L.blocks5(days)
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)
        A_c20 = np.tile(alpha17, (len(tv), 1))
        A_c26 = A_c20.copy()
        A_c26[:, 0] = ALPHA_BUILD

        def build(da, kind="C26"):
            slot = 0.5 * ens_c + 0.5 * da
            if kind == "C26":
                Q = T83.materialize83([ens_c, da, Z10, lgb_c, arp], h0p_c, W19, W00z, A_c26, m0)
            else:
                Q = T83.materialize83([ens_c, da, Z10, lgb_c, ar], h0_c, W19, W19, A_c20, m0)
            return D6.clip_rh(gate(D6.clip_rh(Q), W19, alpha17, tv, days, dg, Z10, slot))

        def sse_of(da, kind="C26"):
            return L.day_sse(build(da, kind), Yv, tv)[:2]

        def alone(P):
            return L.score_of(*L.day_sse(D6.clip_rh(P), Yv, tv)[:2])[0]

        ck = {"rollout_lam": {"orig": info["lam"], "phys": infop["lam"]}}
        for kind in ("C20d", "C26"):
            s_ref = L.score_of(*sse_of(daref_c, kind))[0]
            ck[f"{kind}_analog_Da3ref"] = s_ref
            ck[f"{kind}_minus_ref"] = s_ref - REF[kind][f]
        checks[f] = ck
        log(f, "reference checks", json.dumps(ck, default=float), f"{time.time() - tf:.0f}s")
        assert all(abs(ck[f"{k}_minus_ref"]) < 1e-6 for k in ("C20d", "C26")), ck

        # ---- members: per config the 3 seeds and their mean
        if a.self_test:
            single = {c: [D6.clip_rh(P) for P in refs] for c in CONFIGS}
            mean3 = {c: daref_c for c in CONFIGS}
        else:
            raw = {c: [np.load(runs[(f, c, k)]).astype(np.float32) for k in SEEDS] for c in CONFIGS}
            for c, Ps in raw.items():
                for P in Ps:
                    assert P.shape == Yv.shape and np.isfinite(P).all(), (f, c, P.shape)
            mean3 = {c: D6.clip_rh(sum(Ps) / np.float32(len(Ps))) for c, Ps in raw.items()}
            single = {c: [D6.clip_rh(P) for P in Ps] for c, Ps in raw.items()}
            del raw
        del refs

        sse0 = sse_of(mean3["DA"])
        nd = sse0[1]
        s0, r0 = L.score_of(*sse0)
        b0s = [L.score_of(sse0[0][i], nd[i])[0] for i in blocks]
        seed0 = [L.score_of(*sse_of(P)) for P in single["DA"]]

        def gains(sc, r, ref_sc, ref_r):
            pv = -(r - ref_r) / 4
            return {"gain": sc - ref_sc, "gain_per_var": dict(zip(VARS, pv.round(7).tolist())),
                    "gain_RHT": float(pv[0] + pv[1]), "gain_UV": float(pv[2] + pv[3])}

        def evaluate(Y):
            sse = sse_of(Y)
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

        rf = {"DA_analog": s0, "r_DA": r0.round(6).tolist(), "DA_seed_analogs": [s for s, _ in seed0],
              "n_days": len(days), "n_blocks": len(blocks),
              "alone": {"ens": alone(ens_c), "Da3ref": alone(daref_c), "DA_mean3": alone(mean3["DA"]),
                        "DA_seeds": [alone(P) for P in single["DA"]]},
              "C26_analog_Da3ref": ck["C26_analog_Da3ref"], "DA_minus_Da3ref_analog": s0 - ck["C26_analog_Da3ref"],
              "items": {}}
        for c in ITEMS:
            e = evaluate(mean3[c])
            e["mix_RHT_only"] = evaluate(mix(mean3[c], mean3["DA"]))
            ps = []
            for P, (sb, rb) in zip(single[c], seed0):
                sc, r = L.score_of(*sse_of(P))
                g = gains(sc, r, sb, rb)
                ps.append({"gain": g["gain"], "gain_RHT": g["gain_RHT"], "gain_UV": g["gain_UV"],
                           "gain_per_var": g["gain_per_var"]})
            e["seed_gains_paired"] = ps
            e["alone_mean3"] = alone(mean3[c])
            e["alone_seeds"] = [alone(P) for P in single[c]]
            rf["items"][c] = e
            log(f, c, json.dumps({k: e[k] for k in ("gain", "gain_RHT", "gain_UV", "gain_per_var", "p5",
                                                    "blocks_positive")}, default=float),
                "| mix", round(e["mix_RHT_only"]["gain"], 6), "| seeds RHT",
                [round(x["gain_RHT"], 6) for x in ps], "| alone", round(e["alone_mean3"], 5), "vs DA",
                round(rf["alone"]["DA_mean3"], 5))
        rep[f] = rf
        res["report"], res["checks"] = rep, checks
        dump()
        del single, mean3
    for p in files.values():
        os.remove(p)
    res["decision"] = {c: decide(rep, c) for c in ITEMS}
    ok = True
    if a.self_test:
        mx = max(abs(rep[f]["items"][c][k]) for f in FOLDS for c in ITEMS for k in ("gain", "gain_RHT", "gain_UV"))
        res["self_test_max_abs_gain"] = mx
        res["self_test_pass"] = ok = bool(mx < 1e-12)
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    for c in ITEMS:
        log("DECISION", c, json.dumps(res["decision"][c], default=float))
    if a.self_test:
        log("SELFTEST", "PASS" if ok else "FAIL", res["self_test_max_abs_gain"])
    log("DONE")
    sys.exit(0 if ok else 1)
