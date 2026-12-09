"""T66 validation (private Kaggle CPU kernel bh-t66-val; T66, S32; rules in train/exp/t66/PREREG.md).

C19 analog per fold (= train/exp/t62/t62_val.py "C19") vs the 8 dry-regime configurations add_x / rep_x.
  V1 : train <= May 31, validate June (veto; the C19 analog must reproduce bh-t62-val's 0.497853)
  V2 : train <= Jun 15, validate Jun 16-30.  The U-Net slot (ens20 + Da) and LGBr are the V1-fold predictions
       (trained <= May 31) restricted to Jun 16-30 (no V2 U-Net predictions exist); zoo (base and DRY), 00 UTC model,
       rollout and gate distance are refitted on <= Jun 15.
Choice by t66_lib.choose (V2 gain, V1 veto -0.0005).  Information for the parent; S32: not gating.

  OPENBLAS_NUM_THREADS=1 python train/exp/t66/t66_val.py --out DIR --workers 4
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
T58 = os.path.join(HERE, "..", "t58")
sys.path[:0] = [HERE, T58, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t50"), os.path.join(HERE, "..", "t43")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import zoo43
import h00 as H
import t66_lib as D6
from common import splits, hours

FOLDS = ("V1", "V2")
BASE_V1 = ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
           "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"]          # = t62_val BASE["V1"]
DA_V1 = ["T47Da_v1_s0", "T47Da_v1_s1", "T51Da_v1_s2"]
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
T62_C19_V1 = 0.497852595870631                       # bh-t62-val report V1 C19 score
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
CONFIGS = D6.ORDER
CTX, TMP = None, None


def run_task(task):
    fold, name, kind = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    ms = hours(CTX.t[pri]) % 3 == 0
    path = f"{TMP}/{fold}_{name}_{kind}.npz"
    if kind == "b0":
        np.savez(path, b0=L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"])
    elif kind == "chk":                                  # zoo43 a1 reference for the member66 base
        np.savez(path, a1=zoo43.member43(CTX, tri, pri, ("a1",), **dict(zoo.ZOO[name]))[0]["a1"][ms])
    else:
        out = D6.member66(CTX, tri, pri, list(D6.SPECS), **dict(zoo.ZOO[name]))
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t66tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    res = {"smoke_groups": a.smoke, "configs": CONFIGS, "veto": D6.VETO,
           "v2_note": "V2 slot (ens20 + Da) and LGBr = V1-fold predictions (trained <= May 31) on Jun 16-30; zoo, "
                      "00 UTC model, rollout and gate distance refitted on <= Jun 15"}
    dump = lambda: json.dump(res, open(f"{a.out}/t66_val.json", "w"), indent=1, default=float)

    # ---- cheap inputs first: V1 slot members, LGBr, Da; V1 -> V2 row mapping
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for n in BASE_V1}, "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for n in DA_V1}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")
    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr
    hh_tr = hours(d["ttr"])
    _, va1 = splits(d["ttr"])["V1"]
    iva = np.flatnonzero(va1)
    ms1 = hh_tr[iva] % 3 == 0
    rs1 = iva[ms1]
    ens = None
    for n in BASE_V1:
        x = np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[ms1].astype(np.float32)
        ens = x if ens is None else ens + x
    ens /= len(BASE_V1)
    lgb = np.load(L.find_input("LGBr_v1_val.npy", SHA["LGBr_v1_val.npy"]))[ms1].astype(np.float32)
    das = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
           for n in DA_V1]
    da = sum(das) / np.float32(len(das))
    del das
    assert ens.shape == lgb.shape == da.shape == (len(rs1), 70, 35, 4), (ens.shape, lgb.shape, da.shape)
    V1IN = dict(ens=ens, lgb=lgb, da=da)
    rows = {}
    for f in FOLDS:
        tr, va = splits(d["ttr"])[f]
        iv = np.flatnonzero(va)
        rs = iv[hh_tr[iv] % 3 == 0]
        sub = np.isin(rs1, rs)
        assert np.array_equal(rs1[sub], rs), f
        rows[f] = dict(tr=tr, rs=rs, sub=sub)
    res["rows"] = {f: {"n_train": int(rows[f]["tr"].sum()), "n_scored_val": int(len(rows[f]["rs"])),
                       "first_val": str(d["ttr"][rows[f]["rs"][0]]), "last_val": str(d["ttr"][rows[f]["rs"][-1]]),
                       "last_train": str(d["ttr"][np.flatnonzero(rows[f]["tr"])[-1]])} for f in FOLDS}
    res["dry_weight_share"] = {}
    for f in FOLDS:
        tri, _ = ctx.rows(f)
        res["dry_weight_share"][f] = {k: float((D6.dry_weight(ctx, tri, s) * (ctx.t[tri] >= D6.ONSET)).sum()
                                               / D6.dry_weight(ctx, tri, s).sum()) for k, s in D6.SPECS.items()}
    log("rows", json.dumps(res["rows"]), "dry share (no member recency)", json.dumps(res["dry_weight_share"]))
    dump()

    # ---- zoo fits (b0 for 00 UTC rows and the rollout fill; member66 for base + 4 dry variants at 03..21 UTC)
    tasks = ([(f, n, "b0") for f in FOLDS for n in D6.Z5] + [(f, n, "m66") for f in FOLDS for n in D6.Z5]
             + [("V2", "HLf_lag0", "chk")])
    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    tasks.sort(key=lambda x: -cost[x[1]] * (4 if x[2] == "m66" else 1))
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
    res["weights_C19"] = W19.tolist()
    rep, checks = {}, {}
    for f in FOLDS:
        tr, rs, sub = rows[f]["tr"], rows[f]["rs"], rows[f]["sub"]
        tv, Yv = d["ttr"][rs], d["Ytr"][rs]
        hv = hours(tv)
        m0, m03 = hv == 0, hv != 0
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        h0 = np.full(Yv.shape, np.nan, np.float32)
        h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs[m0]], Xg[rs[m0]])
        zb = [np.load(files[(f, n, "b0")])["b0"] for n in D6.Z5]
        M66 = {n: dict(np.load(files[(f, n, "m66")])) for n in D6.Z5}
        base = [M66[n]["base"] for n in D6.Z5]
        dry = {x: [M66[n][x] for n in D6.Z5] for x in D6.DRY}
        for n in D6.Z5:
            for k, P in M66[n].items():
                assert P.shape == Yv.shape and np.isfinite(P[m03]).all(), (f, n, k, P.shape)
        zc = D6.mean_members(zb)                                      # plain zoo5 (rollout fill, as t62_val)
        # C19 zoo (t62_val "za"): 00 UTC rows from b0, 03..21 from the a1 members (GLtau30 = b0)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])
        ck = {"GLtau30_base_vs_b0_03_21_max_abs": float(np.nanmax(np.abs(
            D6.clip_rh(zb[3])[m03] - base[3][m03])))}
        if f == "V2":
            ref = np.load(files[("V2", "HLf_lag0", "chk")])["a1"]
            ck["HLf_lag0_base_vs_zoo43_a1_max_abs"] = float(np.abs(ref[m03] - base[4][m03]).max())
        chk = np.isin(hv, (9, 12, 15))
        ck["a1_09_12_15_vs_b0_max_abs"] = float(np.abs(za[chk] - zc[chk]).max())
        checks[f] = ck
        log(f, "checks", json.dumps(ck))
        B, out, info = R.ar_member(ctx, d, Xg, f, mdl, li, H)
        Par, nfill = R.ar_fields(B, out, tv, zc)
        ar = D6.clip_rh(Par)
        del Par, B, out
        ens_c, da_c, lgb_c = (D6.clip_rh(V1IN[k][sub]) for k in ("ens", "da", "lgb"))
        h0_c = D6.clip_rh(h0)
        slot = 0.5 * ens_c + 0.5 * da_c
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        blocks = L.blocks5(days)
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)

        def build(z):
            Q = D6.clip_rh(L.materialize([ens_c, da_c, z, lgb_c, ar], h0_c, W19, alpha, tv))
            return D6.clip_rh(gate(Q, W19, alpha, tv, days, dg, z, slot))

        sse0 = L.day_sse(build(za), Yv, tv)[:2]
        nd = sse0[1]
        s0, r0 = L.score_of(*sse0)
        b0s = [L.score_of(sse0[0][i], nd[i])[0] for i in blocks]
        rep[f] = {"C19_analog": s0, "r_C19": r0.round(5).tolist(), "R_lam": info["lam"], "rollout_filled": nfill,
                  "n_days": len(days), "n_d_gt_D0": int((dg > D0).sum()), "configs": {}}
        if f == "V1":
            rep[f]["C19_analog_minus_t62"] = s0 - T62_C19_V1
        for cfg in CONFIGS:
            z = D6.config_zoo(cfg, base, dry, m03, za)
            sse = L.day_sse(build(z), Yv, tv)[:2]
            sc, r = L.score_of(*sse)
            bs = [L.score_of(sse[0][i], nd[i])[0] for i in blocks]
            bt = L.boot(sse[0], sse0[0], nd)
            rep[f]["configs"][cfg] = {"score": sc, "gain": sc - s0, "dr": (r - r0).round(5).tolist(), "p5": bt["p5"],
                                      "P>0": bt["P(diff>0)"], "block_gains": [round(x - y, 5) for x, y in zip(bs, b0s)],
                                      "zoo_mean_abs_change_03_21": np.abs(z[m03] - za[m03]).mean((0, 1, 2)).tolist()}
        log(f, "C19 analog", round(s0, 5), json.dumps({c: [round(v["gain"], 5), round(v["p5"], 5)]
                                                        for c, v in rep[f]["configs"].items()}))
        res["report"], res["checks"] = rep, checks
        dump()
    for p in files.values():
        os.remove(p)

    g2 = {c: rep["V2"]["configs"][c]["gain"] for c in CONFIGS}
    g1 = {c: rep["V1"]["configs"][c]["gain"] for c in CONFIGS}
    pick, info = D6.choose(g2, g1)
    res["choice"] = {"config": pick, **info}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("SUMMARY", json.dumps({c: {"V2": [round(g2[c], 5), round(rep["V2"]["configs"][c]["p5"], 5)],
                                   "V1": [round(g1[c], 5), round(rep["V1"]["configs"][c]["p5"], 5)]} for c in CONFIGS}))
    log("CHOICE", json.dumps(res["choice"]))
    log("DONE")
