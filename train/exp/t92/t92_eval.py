"""T92 evaluation (private Kaggle CPU kernel bh-t92-eval; odd/tasks/model-iteration.md T92, S41/S42; rules in
train/exp/t92/PREREG.md, fixed before any T92 run).  Information for the parent; never builds or submits.

C28l analog on V1 and VM = the T90 C26 analog (train/exp/t90/t90_eval.py: [ens20, Da, zoo add_tau10, LGBr, rollout]
with weights19, rh_phys 00 UTC model, zoo weight at 00 UTC RH moved to the slot, alpha_RH 0.7049391116252829, rollout
re-run from the rh_phys frame, U/V distance gate on the slot) with the Da half = the 3-seed mean of the T90 L1->MSE Da
runs (bh-t90, sha256-checked).  T92 replaces the ens20 half of the slot:
    ENSx = clip(0.5 ens + 0.5 mean3(cfg)),  cfg in {UL (L1->MSE W64), P (plain W64, the paired reference)}
everything else unchanged (the gate acts on the new slot 0.5 ENSx + 0.5 DaL).
Reference checks within 1e-6: C26 analog with the T47/T51 Da3 (V1 0.49878281981442474 / VM 0.4513530248540273) and
C28l analog with the T90 L1 Da (V1 0.49934343378488755 / VM 0.4517243400987019, bh-t90-eval).
Reported per fold: gain UL vs P (per variable -dr/4, RH+T, U+V), p5, 5-day blocks, per-seed paired gains, standalone
scores, the RH/T-only mix (UL RH/T with P U/V), and P vs the C28l analog (what adding 3 W64 seeds does; info only).
Decision (PREREG): take_UV if U+V >= 0 on V1 and on VM; pass if V1 RH+T >= +0.0003, VM gain (all variables) >= -0.0015
and the VM gain of the variant that would be built (all variables if take_UV, else the RH/T-only mix) >= -0.0015.

  OPENBLAS_NUM_THREADS=1 python train/exp/t92/t92_eval.py --out DIR --workers 4 [--self-test]
--self-test: UL and P := the same 3 existing ens20 validation members (no T92 runs needed), so every gain must be
exactly 0 (exit 1 otherwise); the reference checks run as usual.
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
from t92_runs import FOLDS, SEEDS, CONFIGS, ITEM, run_name, args_ok

BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = t90_eval.BASE (ens20 analog)
SELFTEST_STANDIN = {"V1": ["B_w64", "W64_lr1e3", "W64_lr1e3_s1"], "VM": ["B_vm", "TH_vm", "HD_vm"]}
DA_REF = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in FOLDS}
DA_L1 = {f: [f"T90L1_{f.lower()}_s{k}" for k in (0, 1, 2)] for f in FOLDS}
SHA_L1 = {"T90L1_v1_s0": "28251f836262cd3c087d3bead6c5ffa287560e3a00f8cd5c795015e22e906b9b",   # bh-t90-eval runs
          "T90L1_v1_s1": "ccd849759ee4be858c40921cb6d96433913d0f114eadd3e72090977627e101cc",
          "T90L1_v1_s2": "7bab00d36b13be7697f13bd1f0575ffa6ca51513bdb02ed02d80433c1f9e3f7d",
          "T90L1_vm_s0": "1b0673c5bb2bb2aff1e3f3e5ff1b47cba79a82ba3c96ee0a5d3b76381b6620f5",
          "T90L1_vm_s1": "68668b710d74d5a0cdf96839a8bcc8ce79b5ba7a96d2a916cbc3d74ec7ff7129",
          "T90L1_vm_s2": "e97cdf939af4908ba9a1a9616d442b6ee55e5c5a98ecd9fc6a6eda7e37f69a17"}
SHA = json.load(open(os.path.join(EXP, "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(EXP, "t58", "da_sha256.json")))
ALPHA_BUILD = 0.7049391116252829                                               # bh-t83-val item 1, shipped in C26
REF = {"C26": {"V1": 0.49878281981442474, "VM": 0.4513530248540273},
       "C28l": {"V1": 0.49934343378488755, "VM": 0.4517243400987019}}
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
BAR_V1_RHT, VETO_VM = 0.0003, -0.0015
CTX, TMP = None, None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_task(task):
    """t90_eval.run_task."""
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
    """t90_eval.weights19."""
    W = R.W18.copy()
    for v in range(4):
        W[v] = (1 - wv[v]) * R.W18[v]
        W[v, 4] = wv[v]
    assert np.allclose(W.sum(1), 1)
    return W


def gate(Q, W, alpha, t, days, dg, zc, slot):
    """t90_eval.gate (U/V distance gate, U-Net slot -> zoo)."""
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
    """PREREG decision from the 3-seed C28l-analog gains of UL vs the paired plain W64 (P)."""
    g1, gm = rep["V1"]["item"], rep["VM"]["item"]
    take_uv = bool(g1["gain_UV"] >= 0 and gm["gain_UV"] >= 0)
    vm_built = gm["gain"] if take_uv else gm["mix_RHT_only"]["gain"]
    ok = bool(g1["gain_RHT"] >= BAR_V1_RHT and gm["gain"] >= VETO_VM and vm_built >= VETO_VM)
    return {"config": ITEM, "pass": ok, "take_UV": take_uv, "build_uv": ("item" if take_uv else "base") if ok else None,
            "V1_gain_RHT": g1["gain_RHT"], "V1_gain_UV": g1["gain_UV"], "V1_gain": g1["gain"],
            "VM_gain": gm["gain"], "VM_gain_RHT": gm["gain_RHT"], "VM_gain_UV": gm["gain_UV"],
            "VM_gain_built_variant": vm_built,
            "rule": f"take_UV: U+V >= 0 on V1 and VM; pass: V1 RH+T >= +{BAR_V1_RHT}, VM >= {VETO_VM} (all variables) "
                    f"and VM of the built variant >= {VETO_VM} (C28l analog, ens20 half 0.5 ens + 0.5 mean3, "
                    f"3-seed means of UL vs the paired plain W64)"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tmp", default="/kaggle/working/t92tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    tag = "t92_eval" + ("_selftest" if a.self_test else "")
    res = {"self_test": a.self_test, "bar_V1_RHT": BAR_V1_RHT, "veto_VM": VETO_VM, "analog": "C28l",
           "alpha_RH_00": ALPHA_BUILD, "configs": CONFIGS, "prereg": "train/exp/t92/PREREG.md"}
    dump = lambda: json.dump(res, open(f"{a.out}/{tag}.json", "w"), indent=1, default=float)

    # ---- inputs (sha256-checked) and T92 runs (sha256 recorded, json args checked)
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA_REF[f]},
            **{f"{n}_val_scored.npy": SHA_L1[n] for f in FOLDS for n in DA_L1[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "reference inputs match their sha256")
    runs, rinfo = {}, {}
    if not a.self_test:
        for f in FOLDS:
            for cfg in CONFIGS:
                for k in SEEDS:
                    n = run_name(cfg, f, k)
                    hits = sorted(glob.glob(f"/kaggle/input/**/{n}_val.npy", recursive=True))
                    assert hits, f"missing run {n}"
                    j = json.load(open(hits[0].replace("_val.npy", ".json")))
                    assert args_ok(j, cfg, f, k), (n, j["args"])
                    runs[(f, cfg, k)] = hits[0]
                    rinfo[n] = {"file": hits[0], "sha256": sha256(hits[0]), "val_score_json": j["val_score"],
                                "minutes": j.get("minutes"), "last_loss": j["hist"][-1]["loss"],
                                "val_hist": [h.get("val") for h in j["hist"] if "val" in h]}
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
        l1s = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_L1[n])).astype(np.float32) for n in DA_L1[f]]
        dal = sum(l1s) / np.float32(len(l1s))                                     # t90_eval mean3 of L1
        del refs, l1s
        assert ens.shape == lgb.shape == daref.shape == dal.shape == Yv.shape, (f, ens.shape, dal.shape, Yv.shape)
        mdlp = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=True)
        h0p = np.full(Yv.shape, np.nan, np.float32)
        h0p[m0] = L.predict_h00_raw(mdlp, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zb = [np.load(files[(f, n, "b0")])["b0"] for n in D6.Z5]
        M66 = {n: dict(np.load(files[(f, n, "m66")])) for n in D6.Z5}
        base = [M66[n]["base"] for n in D6.Z5]
        dry = {"tau10": [M66[n]["tau10"] for n in D6.Z5]}
        zc = D6.mean_members(zb)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])   # C19 zoo
        Z10 = D6.config_zoo("add_tau10", base, dry, m03, za)                                       # C20d zoo
        del M66, base, dry, zb
        Bp, outp, infop = T83.ar_member83(ctx, d, Xg, f, mdlp, li, H, rh_phys=True)
        arp = D6.clip_rh(R.ar_fields(Bp, outp, tv, zc)[0])
        del Bp, outp
        ens_c, daref_c, dal_c, lgb_c, h0p_c = (D6.clip_rh(x) for x in (ens, daref, dal, lgb, h0p))
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        blocks = L.blocks5(days)
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)
        A_c26 = np.tile(alpha17, (len(tv), 1))
        A_c26[:, 0] = ALPHA_BUILD

        def build(ensx, da):
            slot = 0.5 * ensx + 0.5 * da
            Q = T83.materialize83([ensx, da, Z10, lgb_c, arp], h0p_c, W19, W00z, A_c26, m0)
            return D6.clip_rh(gate(D6.clip_rh(Q), W19, alpha17, tv, days, dg, Z10, slot))

        def sse_of(ensx, da=dal_c):
            return L.day_sse(build(ensx, da), Yv, tv)[:2]

        def alone(P):
            return L.score_of(*L.day_sse(D6.clip_rh(P), Yv, tv)[:2])[0]

        ck = {"rollout_lam_phys": infop["lam"]}
        for kind, da in (("C26", daref_c), ("C28l", dal_c)):
            s_ref = L.score_of(*sse_of(ens_c, da))[0]
            ck[f"{kind}_analog"] = s_ref
            ck[f"{kind}_minus_ref"] = s_ref - REF[kind][f]
        checks[f] = ck
        log(f, "reference checks", json.dumps(ck, default=float), f"{time.time() - tf:.0f}s")
        assert all(abs(ck[f"{k}_minus_ref"]) < 1e-6 for k in ("C26", "C28l")), ck

        # ---- U-Net members: per config the 3 seeds (scored rows, float32) and their mean
        if a.self_test:
            st = [np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[ms].astype(np.float32)
                  for n in SELFTEST_STANDIN[f]]
            raw = {c: [x.copy() for x in st] for c in CONFIGS}
            del st
        else:
            raw = {c: [np.load(runs[(f, c, k)])[ms].astype(np.float32) for k in SEEDS] for c in CONFIGS}
        for c, Ps in raw.items():
            for P in Ps:
                assert P.shape == Yv.shape and np.isfinite(P).all(), (f, c, P.shape)
        mean3 = {c: sum(Ps) / np.float32(len(Ps)) for c, Ps in raw.items()}
        ensx3 = {c: D6.clip_rh(0.5 * ens + 0.5 * m) for c, m in mean3.items()}
        ensx1 = {c: [D6.clip_rh(0.5 * ens + 0.5 * P) for P in Ps] for c, Ps in raw.items()}

        sse0 = sse_of(ensx3["P"])
        nd = sse0[1]
        s0, r0 = L.score_of(*sse0)
        b0s = [L.score_of(sse0[0][i], nd[i])[0] for i in blocks]
        seed0 = [L.score_of(*sse_of(E)) for E in ensx1["P"]]

        def gains(sc, r, ref_sc, ref_r):
            pv = -(r - ref_r) / 4
            return {"gain": sc - ref_sc, "gain_per_var": dict(zip(VARS, pv.round(7).tolist())),
                    "gain_RHT": float(pv[0] + pv[1]), "gain_UV": float(pv[2] + pv[3])}

        def evaluate(E, ref=None):
            sse = sse_of(E)
            sc, r = L.score_of(*sse)
            rsse, rs_, rr = (sse0, s0, r0) if ref is None else ref
            rb = [L.score_of(rsse[0][i], nd[i])[0] for i in blocks]
            bs = [L.score_of(sse[0][i], nd[i])[0] for i in blocks]
            bt = L.boot(sse[0], rsse[0], nd)
            return {"score": sc, **gains(sc, r, rs_, rr), "dr": (r - rr).round(6).tolist(), "p5": bt["p5"],
                    "P>0": bt["P(diff>0)"], "block_gains": [round(x - y, 6) for x, y in zip(bs, rb)],
                    "blocks_positive": int(sum(x > y for x, y in zip(bs, rb)))}

        def mix(F_, B_):
            M_ = B_.copy()
            M_[..., :2] = F_[..., :2]
            return M_

        sseL = sse_of(ens_c)
        sL, rL = L.score_of(*sseL)
        rf = {"P_analog": s0, "r_P": r0.round(6).tolist(), "P_seed_analogs": [s for s, _ in seed0],
              "C28l_analog": sL, "n_days": len(days), "n_blocks": len(blocks), "checks": ck,
              "alone": {"ens": alone(ens_c), "DaL1": alone(dal_c), "P_mean3": alone(mean3["P"]),
                        "P_seeds": [alone(P) for P in raw["P"]], "UL_mean3": alone(mean3["UL"]),
                        "UL_seeds": [alone(P) for P in raw["UL"]], "ensP": alone(ensx3["P"]),
                        "ensUL": alone(ensx3["UL"])}}
        e = evaluate(ensx3["UL"])
        e["mix_RHT_only"] = evaluate(mix(ensx3["UL"], ensx3["P"]))
        ps = []
        for E, (sb, rb) in zip(ensx1["UL"], seed0):
            sc, r = L.score_of(*sse_of(E))
            g = gains(sc, r, sb, rb)
            ps.append({"gain": g["gain"], "gain_RHT": g["gain_RHT"], "gain_UV": g["gain_UV"],
                       "gain_per_var": g["gain_per_var"]})
        e["seed_gains_paired"] = ps
        rf["item"] = e
        rf["info_P_vs_C28l"] = evaluate(ensx3["P"], (sseL, sL, rL))          # adding 3 plain W64 seeds (info)
        rf["info_UL_vs_C28l"] = evaluate(ensx3["UL"], (sseL, sL, rL))        # what the candidate adds (info)
        log(f, "UL vs P", json.dumps({k: e[k] for k in ("gain", "gain_RHT", "gain_UV", "gain_per_var", "p5",
                                                        "blocks_positive")}, default=float),
            "| mix", round(e["mix_RHT_only"]["gain"], 6), "| seeds RHT", [round(x["gain_RHT"], 6) for x in ps],
            "| P vs C28l", round(rf["info_P_vs_C28l"]["gain"], 6), "| UL vs C28l", round(rf["info_UL_vs_C28l"]["gain"], 6),
            "| alone UL", round(rf["alone"]["UL_mean3"], 5), "P", round(rf["alone"]["P_mean3"], 5))
        rep[f] = rf
        res["report"], res["checks"] = rep, checks
        dump()
        del raw, mean3, ensx3, ensx1
    for p in files.values():
        os.remove(p)
    res["decision"] = decide(rep)
    ok = True
    if a.self_test:
        mx = max(abs(rep[f]["item"][k]) for f in FOLDS for k in ("gain", "gain_RHT", "gain_UV"))
        mx = max(mx, max(abs(x["gain"]) for f in FOLDS for x in rep[f]["item"]["seed_gains_paired"]))
        res["self_test_max_abs_gain"] = mx
        res["self_test_pass"] = ok = bool(mx < 1e-12)
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DECISION", json.dumps(res["decision"], default=float))
    if a.self_test:
        log("SELFTEST", "PASS" if ok else "FAIL", res["self_test_max_abs_gain"])
    log("DONE")
    sys.exit(0 if ok else 1)
