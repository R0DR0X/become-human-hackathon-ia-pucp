"""T85 validation (private Kaggle CPU kernel bh-t85-val; T85, S41, S42; rules in train/exp/t85/PREREG.md).

C20d analog per fold (V1, VM: train/exp/t78/t78_val.py "C20d"; V2: train/exp/t66/t66_val.py add_tau10) with the
rollout member R replaced by the T85 options (fixed lambda 0.03 / 0.1 / 0.3, their equal bag, lambda per output
variable, DAgger 3 rounds), each in a full and an RH/T-only version; per-variable gains; PREREG pass rule and choice.

  OPENBLAS_NUM_THREADS=1 python train/exp/t85/t85_val.py --out DIR --workers 4 [--smoke 3]
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
T58 = os.path.join(HERE, "..", "t58")
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t66"), T58, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."),
                os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t50"),
                os.path.join(HERE, "..", "t43")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
import t66_lib as D6
import t85_lib as T
from common import splits, hours, VARS

FOLDS = ("V1", "V2", "VM")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = t78_val.BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in ("V1", "VM")}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
REF = {"V1": 0.4983326306977176, "VM": 0.4514645054474772,      # bh-t78-val C20d analog
       "V2": 0.49813751159975306}                                # bh-t66-val add_tau10 (V2)
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
NAMES = ["base", "tau10"]
DIAG = ("DAg1", "DAg2")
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
        out = D6.member66(CTX, tri, pri, NAMES, **dict(zoo.ZOO[name]))
        np.savez(path, **{k: v[ms] for k, v in out.items()})
    return task, path, round(time.time() - t0, 1)


def weights19(wv):
    """t62_val.weights19: (4, 5) member weights, rollout weight wv taken proportionally from the other slots."""
    W = R.W18.copy()
    for v in range(4):
        W[v] = (1 - wv[v]) * R.W18[v]
        W[v, 4] = wv[v]
    assert np.allclose(W.sum(1), 1)
    return W


def gate(Q, W, alpha, t, days, dg, zc, slot):
    """t62_val.gate (U/V distance gate, U-Net slot -> zoo)."""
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


def load_nets(fold, rs_fold, ms):
    """ens (mean of the fold's U-Net files), Da (float32 mean of 3 seeds), LGBr on the fold's scored rows."""
    tag = fold.lower()
    ens = None
    for n in BASE[fold]:
        x = np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[ms].astype(np.float32)
        ens = x if ens is None else ens + x
    ens /= len(BASE[fold])
    lgb = np.load(L.find_input(f"LGBr_{tag}_val.npy", SHA[f"LGBr_{tag}_val.npy"]))[ms].astype(np.float32)
    das = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
           for n in DA[fold]]
    da = sum(das) / np.float32(len(das))
    assert ens.shape == lgb.shape == da.shape == (len(rs_fold), 70, 35, 4), (ens.shape, lgb.shape, da.shape)
    return dict(ens=ens, da=da, lgb=lgb)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t85tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    res = {"smoke_groups": a.smoke, "options": T.OPTIONS, "fixed": T.FIXED, "dag_rounds": T.DAG_ROUNDS,
           "rule": {"g_RHT_min": T.G_RHT_MIN, "VM_veto": T.VM_VETO, "V_tol": T.V_TOL, "tie_order": T.TIE_ORDER},
           "v2_note": "V2 slot (ens20 + Da) and LGBr = V1-fold predictions (trained <= May 31) on Jun 16-30; zoo, "
                      "00 UTC model, rollout and gate distance refitted on <= Jun 15 (as T66)"}
    dump = lambda: json.dump(res, open(f"{a.out}/t85_val.json", "w"), indent=1, default=float)
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in ("V1", "VM") for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in ("V1", "VM") for n in DA[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")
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
    W19 = weights19(W_R19)
    scored = {}
    for f in FOLDS:
        tr, va = splits(d["ttr"])[f]
        iv = np.flatnonzero(va)
        ms = hh_tr[iv] % 3 == 0
        scored[f] = (tr, iv[ms], ms)
    rep, checks, lams, rollout_info = {}, {}, {}, {}
    full = {o: {"full": {}, "rht": {}} for o in T.OPTIONS + DIAG}
    nets = {}
    for f in FOLDS:
        tf = time.time()
        tr, rs, ms = scored[f]
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        hv = hours(tv)
        m0, m03 = hv == 0, hv != 0
        if f == "V2":
            rs1 = scored["V1"][1]
            sub = np.isin(rs1, rs)
            assert np.array_equal(rs1[sub], rs)
            NI = {k: v[sub] for k, v in nets["V1"].items()}
        else:
            nets[f] = NI = load_nets(f, rs, ms)
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zb = [np.load(files[(f, n, "b0")])["b0"] for n in D6.Z5]
        M66 = {n: dict(np.load(files[(f, n, "m66")])) for n in D6.Z5}
        for n in D6.Z5:
            for k, P in M66[n].items():
                assert P.shape == Yv.shape and np.isfinite(P[m03]).all(), (f, n, k, P.shape)
        base = [M66[n]["base"] for n in D6.Z5]
        dry = {"tau10": [M66[n]["tau10"] for n in D6.Z5]}
        zc = D6.mean_members(zb)                                      # plain zoo5 (rollout fill, as t62_val)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])   # C19 zoo
        Z10 = D6.config_zoo("add_tau10", base, dry, m03, za)
        del zb, M66, base, dry

        # ---- reference rollout (t58_lib.ar_member) and the T85 fold context
        Bref, out_ref, info = R.ar_member(ctx, d, Xg, f, mdl, li, H)
        Par, nfill = R.ar_fields(Bref, out_ref, tv, zc)
        ar_ref = D6.clip_rh(Par)
        FD = T.Fold(ctx, d, Xg, f, li, H, h00_pred_model=mdl)
        lam58 = FD.lam_t58()
        S_ref = FD.predict(FD.model(lam58))
        dz_ref, keys_ok = FD.check_ref(out_ref, S_ref)
        curve = {str(k): v.round(3).tolist() for k, v in FD.inner_curve().items()}
        lv = FD.lam_var()
        ld, dcurve = FD.lam_dagger()
        S = {}
        for lam, o in zip(T.FIXED, ("L003", "L01", "L03")):
            S[o] = FD.predict(FD.model(lam))
        S["Lbag"] = (S["L003"] + S["L01"] + S["L03"]) / 3.0
        S["Lvar"] = FD.predict(FD.model_var(lv))
        dms, dsizes = FD.dagger("all", ld)
        S["DAg"], S["DAg1"], S["DAg2"] = FD.predict(dms[3]), FD.predict(dms[1]), FD.predict(dms[2])
        lams[f] = {"T58_ref": info["lam"], "T58_mine": lam58, "Lvar": lv, "DAg": ld}
        rollout_info[f] = {"ref_lam": info["lam"], "ref_inner_sse": info["inner_zspace_sse"],
                           "inner_curve_per_block": curve, "dagger_inner_curve": dcurve, "dagger_rows": dsizes,
                           "ref_filled": nfill, "pred_days_without_00": FD.days_no0, "pred_missing_hours": FD.miss_pred,
                           "max_abs_z_vs_ar_member": dz_ref, "keys_equal_ar_member": keys_ok}
        checks.setdefault(f, {})["lam_mine_equals_ref"] = bool(lam58 == info["lam"])
        checks[f]["max_abs_z_vs_ar_member"] = dz_ref
        log(f, "rollout lams", json.dumps(lams[f]), "z vs ar_member", dz_ref, keys_ok,
            f"{(time.time() - tf) / 60:.1f} min so far")
        assert keys_ok and dz_ref < 1e-6 and lam58 == info["lam"], (dz_ref, keys_ok, lam58, info["lam"])
        AR = {}
        for o, Sx in S.items():
            P_, nf = R.ar_fields(FD.B, FD.out_dict(Sx), tv, zc)
            AR[o] = D6.clip_rh(P_)
            rollout_info[f].setdefault("filled", {})[o] = nf
        del S, Par, P_

        # ---- analog
        ens_c, da_c, lgb_c, h0_c = (D6.clip_rh(x) for x in (NI["ens"], NI["da"], NI["lgb"], h0))
        slot = 0.5 * ens_c + 0.5 * da_c
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        blocks = L.blocks5(days)
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)

        def build(ar):
            Q = D6.clip_rh(L.materialize([ens_c, da_c, Z10, lgb_c, ar], h0_c, W19, alpha, tv))
            return D6.clip_rh(gate(Q, W19, alpha, tv, days, dg, Z10, slot))

        Q0 = build(ar_ref)
        sse0 = L.day_sse(Q0, Yv, tv)[:2]
        nd = sse0[1]
        s0, r0 = L.score_of(*sse0)
        b0s = [L.score_of(sse0[0][i], nd[i])[0] for i in blocks]
        checks[f]["C20d_analog"] = s0
        checks[f]["C20d_analog_minus_ref"] = s0 - REF[f]
        rep[f] = {"C20d_analog": s0, "r_C20d": r0.round(6).tolist(), "n_days": len(days), "options": {},
                  "R_alone_ref": L.score_of(*L.day_sse(ar_ref, Yv, tv)[:2])[0]}
        log(f, "C20d analog", round(s0, 7), "vs ref", round(s0 - REF[f], 9))

        def report(Q, ar):
            sse = L.day_sse(Q, Yv, tv)[:2]
            sc, r = L.score_of(*sse)
            dr = r - r0
            bs = [L.score_of(sse[0][i], nd[i])[0] for i in blocks]
            bt = L.boot(sse[0], sse0[0], nd)
            rht = sse[0].copy()
            rht[:, 2:] = sse0[0][:, 2:]
            bt_rht = L.boot(rht, sse0[0], nd)
            gpv = dict(zip(VARS, (-dr / 4).round(7).tolist()))
            return {"score": sc, "gain": sc - s0, "gain_per_var": gpv, "g_RHT": float(-(dr[0] + dr[1]) / 4),
                    "dr": dr.round(7).tolist(), "p5": bt["p5"], "P>0": bt["P(diff>0)"], "p5_RHT": bt_rht["p5"],
                    "block_gains": [round(x - y, 6) for x, y in zip(bs, b0s)],
                    "blocks_positive": int(sum(x > y for x, y in zip(bs, b0s))),
                    "R_alone": L.score_of(*L.day_sse(ar, Yv, tv)[:2])[0],
                    "U_identical": bool(np.array_equal(Q[..., 2], Q0[..., 2]))}

        for o, ar in AR.items():
            Qf = build(ar)
            arm = ar.copy()
            arm[..., 2:] = ar_ref[..., 2:]
            Qr = build(arm)
            assert np.array_equal(Qf[..., :2], Qr[..., :2]) and np.array_equal(Qr[..., 2:], Q0[..., 2:]), o
            full[o]["full"][f] = report(Qf, ar)
            full[o]["rht"][f] = report(Qr, arm)
            assert full[o]["full"][f]["U_identical"], (f, o)
            log(f, o, json.dumps({k: full[o]["full"][f][k] for k in ("gain", "g_RHT", "gain_per_var", "p5",
                                                                        "blocks_positive")}, default=float))
            del Qf, Qr, arm
        del AR, Q0, FD
        res.update(report=rep, options_report=full, checks=checks, lams=lams, rollout_info=rollout_info)
        dump()
    for p in files.values():
        os.remove(p)
    if not a.smoke:
        for f in FOLDS:
            assert abs(checks[f]["C20d_analog_minus_ref"]) < 1e-6, checks[f]
    choice, table = T.judge({o: full[o] for o in T.OPTIONS})
    res["judge"], res["choice"] = table, choice
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("SUMMARY", json.dumps({o: {f: [round(full[o]["full"][f]["gain"], 6), round(full[o]["full"][f]["g_RHT"], 6),
                                       full[o]["full"][f]["gain_per_var"]["V"]] for f in FOLDS}
                               for o in T.OPTIONS + DIAG}))
    log("JUDGE", json.dumps(table, default=float))
    log("CHOICE", json.dumps(choice))
    log("DONE")
