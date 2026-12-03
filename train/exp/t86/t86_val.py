"""T86 validation (private Kaggle CPU kernel bh-t86-val; odd/tasks/model-iteration.md T86, S41, S42; rules in
train/exp/t86/PREREG.md, written before this kernel ran).

C20d analog per fold (t78_val build(Z10, W19)) on V1, VM (t78/t74 inputs), V2 (t66_val: V1-fold U-Net slot and LGBr on
Jun 16-30) and the dry-tail fold DT (t74_val: nets from the fold where the day is out of sample).  Zoo, 00 UTC model,
rollout and gate distance refitted per fold.  Items (RH/T channels only; U/V bit-identical to the C20d analog):
  (a) boundary-bias diagnostic on the V1 fits, then (if triggered) local-linear hour members
  (b) DRY_tau10 with the penalty scaled by n_eff(base) / n_eff(variant)
  (c) soft saturation of the zoo inputs (c-sat) and per pixel x hour range clip of the final RH/T (c-clip, m 0.5 / 1)
All 8 zoo-level subsets of {a, b, c-sat} x {no clip, m 0.5, m 1} are scored; verdicts by t86_lib.passes.

  OPENBLAS_NUM_THREADS=1 python train/exp/t86/t86_val.py --out DIR --workers 4 [--smoke N]
"""
import argparse, itertools, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
T58 = os.path.join(HERE, "..", "t58")
sys.path[:0] = [HERE, T58, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t50"), os.path.join(HERE, "..", "t66"),
                os.path.join(HERE, "..", "t74")]
import numpy as np
import t50_lib as L
import t54_lib as A
import t58_lib as R
import zoo
import h00 as H
import t66_lib as D6
import t74_lib as T
import t86_lib as K
from common import splits, hours, VARS

FOLDS = ("V1", "VM", "V2", "DT")
BASE = {"V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
               "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
        "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"]}           # = t62_val.BASE
DA = {f: [f"T47Da_{f.lower()}_s0", f"T47Da_{f.lower()}_s1", f"T51Da_{f.lower()}_s2"] for f in ("V1", "VM")}
SHA = json.load(open(os.path.join(HERE, "..", "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(T58, "da_sha256.json")))
REF_C19 = {"V1": 0.497852595870631, "VM": 0.4510380767765285, "V2": 0.4974393953894305, "DT": 0.5115193732141202}
REF_C20D = {"V1": 0.4983326306977176, "VM": 0.4514645054474772, "V2": 0.4974393953894305 + 0.0006981162103225635}
TOL = 2e-6
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
DT_HELD = ["20240222", "20240223", "20240224", "20240529", "20240530", "20240601", "20240602", "20240603", "20240604",
           "20240605", "20240606", "20240607", "20240608", "20240609", "20240623", "20240624", "20240625", "20240626",
           "20240627"]                                                     # t74 (bh-t74-probe / PREREG)
DT_BUF = ["20240221", "20240225", "20240528", "20240610", "20240628"]
MS = (0.5, 1.0)
CTX, TMP, ROWS = None, None, {}


def run_task(task):
    fold, name, kind, names = task
    t0 = time.time()
    tri, pri = ROWS[fold]
    ms = hours(CTX.t[pri]) % 3 == 0
    path = f"{TMP}/{fold}_{name}_{kind}.npz"
    info = {}
    if kind == "b0":
        np.savez(path, b0=L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"])
    else:
        out, Dg, info = K.member86(CTX, tri, pri, names, diag=(fold == "V1"), **dict(zoo.ZOO[name]))
        save = {k: v[ms] for k, v in out.items()}
        if Dg is not None:
            for k, dd in Dg.items():
                for x, arr in dd.items():
                    save[f"{k}|{x}"] = arr
        np.savez(path, **save)
    return task, path, round(time.time() - t0, 1), info


def weights19(wv):
    """t62_val.weights19."""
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


def runs_of(days):
    """t74_val.runs_of: consecutive-calendar-day runs -> list of index arrays."""
    out, cur = [], [0]
    for i in range(1, len(days)):
        if (T._date(days[i]) - T._date(days[i - 1])).days == 1:
            cur.append(i)
        else:
            out.append(np.array(cur))
            cur = [i]
    out.append(np.array(cur))
    return out


def hour_r(Q, Y, t):
    """(8, 4) RMSE / C per scored hour."""
    hq = hours(t)
    out = np.zeros((8, 4))
    for b in range(8):
        m = hq == 3 * b
        e = Q[m].astype(np.float64) - Y[m].astype(np.float64)
        out[b] = np.sqrt((e ** 2).mean((0, 1, 2))) / L.CNORM
    return out


def key_of(items, m):
    z = "".join(x for x in "abs" if x in items) or "none"
    return z if m is None else f"{z}+k{m}"


def parse_key(key):
    z, _, k = key.partition("+k")
    return ("" if z == "none" else z), (float(k) if k else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/tmp/t86tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    res = {"smoke_groups": a.smoke, "prereg": "train/exp/t86/PREREG.md"}
    dump = lambda: json.dump(res, open(f"{a.out}/t86_val.json", "w"), indent=1, default=float)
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
    # ---- dry-tail fold DT (t74; recomputed and checked)
    dmrh = T.daily_domain_mean_rh(ctx.G, ctx.t)
    tr_days = sorted(set(A.day_of(d["ttr"])))
    held, buf, _ = T.dry_tail(tr_days, np.array([dmrh[x] for x in tr_days]))
    assert held == DT_HELD and buf == DT_BUF, (held, buf)
    day_all = A.day_of(ctx.t)
    tri_dt = np.flatnonzero((np.arange(len(ctx.t)) < ntr) & ~np.isin(day_all, DT_HELD + DT_BUF))
    dt_days = [x for x in DT_HELD if x >= "20240501"]
    pri_dt = np.flatnonzero((np.arange(len(ctx.t)) < ntr) & np.isin(day_all, dt_days))
    for f in ("V1", "VM", "V2"):
        ROWS[f] = ctx.rows(f)
    ROWS["DT"] = (tri_dt, pri_dt)
    _rows = ctx.rows
    ctx.rows = lambda f: ROWS["DT"] if f == "DT" else _rows(f)
    res["rows"] = {f: {"n_train": int(len(ROWS[f][0])), "n_pred": int(len(ROWS[f][1])),
                       "last_train": str(ctx.t[ROWS[f][0][-1]]), "first_pred": str(ctx.t[ROWS[f][1][0]]),
                       "last_pred": str(ctx.t[ROWS[f][1][-1]])} for f in FOLDS}
    log("rows", json.dumps(res["rows"]))
    dump()

    cost = {"HLc5": 400, "HLg_lag6": 90, "HLd_tau30": 64, "GLtau30": 19, "HLf_lag0": 6}
    files, infos = {}, {}
    import multiprocessing as mp

    def run_pool(tasks, tag):
        tasks = sorted(tasks, key=lambda x: -cost[x[1]] * (len(x[3]) if x[3] else 1))
        with mp.get_context("fork").Pool(a.workers) as pool:
            for task, path, s, info in pool.imap_unordered(run_task, tasks):
                files[task[:3]] = path
                if info:
                    infos[f"{task[0]}|{task[1]}|{task[2]}"] = info
                log(f"{tag} fit {task[:3]} {s}s")

    # ---- phase 1: b0 (00 UTC rows, rollout fill) and the non-LL variants (+ the V1 in-sample diagnostic)
    t1 = [(f, n, "b0", None) for f in FOLDS for n in L.Z5]
    t1 += [(f, n, "p1", tuple(K.alias(k, zoo.ZOO[n].get("sig")) for k in K.P1)) for f in FOLDS for n in L.Z5]
    run_pool(t1, "P1")
    pix_fit = np.flatnonzero(np.isin(ctx.gid, ctx.groups))

    def diag_of(phase, names, members):
        out = {}
        for n in members:
            z = np.load(files[("V1", n, phase)])
            out[n] = {}
            for k in names:
                kk = K.alias(k, zoo.ZOO[n].get("sig"))
                if f"{kk}|wr" not in z:
                    continue
                out[n][k] = K.diag_summary({x: z[f"{kk}|{x}"] for x in ("wr", "ur", "ws", "n")}, pix_fit)
        return out

    diag = diag_of("p1", ["base", "tau10"], L.Z5)
    trig, hits = K.triggered(diag)
    res["a_diagnostic"] = {"V1_in_sample_bias": diag, "triggered": trig, "hits": hits,
                           "rule": "any hour-local member (base / tau10) |w_mean| > 0.3 RH or > 0.05 T at 03 or 21 UTC"}
    log("(a) diagnostic triggered", trig, "hits", json.dumps(hits))
    for n in L.Z5:
        log("diag", n, json.dumps({k: {h: [round(x, 3) for x in s["w_mean"][:2]] for h, s in v.items()}
                                   for k, v in diag[n].items()}))
    dump()
    # ---- phase 2: LL variants (only if triggered)
    if trig:
        t2 = [(f, n, "p2", tuple(K.P2)) for f in FOLDS for n in K.HL4]
        run_pool(t2, "P2")
        res["a_diagnostic"]["V1_in_sample_bias_LL"] = diag_of("p2", ["ll", "ll_tau10"], K.HL4)
    res["member_info"] = infos
    dump()

    # ---- per-fold inputs
    Xg = ctx.G[:ntr].reshape(ntr, 70, 35, 4)
    hh_tr = hours(d["ttr"])
    S, models = {}, {}
    for f in ("V1", "VM"):
        tag = f.lower()
        tr, va = splits(d["ttr"])[f]
        iva = np.flatnonzero(va)
        ms = hh_tr[iva] % 3 == 0
        rs = iva[ms]
        ens = None
        for n in BASE[f]:
            x = np.load(L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"]))[ms].astype(np.float32)
            ens = x if ens is None else ens + x
        ens /= len(BASE[f])
        lgb = np.load(L.find_input(f"LGBr_{tag}_val.npy", SHA[f"LGBr_{tag}_val.npy"]))[ms].astype(np.float32)
        das = [np.load(L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])).astype(np.float32)
               for n in DA[f]]
        da = sum(das) / np.float32(len(das))
        del das
        S[f] = dict(rs=rs, ens_c=D6.clip_rh(ens), da_c=D6.clip_rh(da), lgb_c=D6.clip_rh(lgb))
        del ens, lgb, da
    # V2: V1-fold slot / LGBr restricted to Jun 16-30 (t66_val)
    tr2, va2 = splits(d["ttr"])["V2"]
    iv2 = np.flatnonzero(va2)
    rs2 = iv2[hh_tr[iv2] % 3 == 0]
    sub = np.isin(S["V1"]["rs"], rs2)
    assert np.array_equal(S["V1"]["rs"][sub], rs2)
    S["V2"] = dict(rs=rs2, **{k: S["V1"][k][sub] for k in ("ens_c", "da_c", "lgb_c")})
    # DT: nets / LGBr from the fold where the day is out of sample (May -> VM, June -> V1) (t74_val)
    rs_dt = pri_dt[hours(ctx.t[pri_dt]) % 3 == 0]
    src = {}
    for f in ("V1", "VM"):
        for i, r in enumerate(S[f]["rs"]):
            src[r] = (f, i)
    assert all(src[r][0] == ("VM" if d["ttr"][r] < "2024060100" else "V1") for r in rs_dt)
    S["DT"] = dict(rs=rs_dt, **{k: np.stack([S[src[r][0]][k][src[r][1]] for r in rs_dt])
                                for k in ("ens_c", "da_c", "lgb_c")})
    for f in FOLDS:
        tri, pri = ROWS[f]
        tr = np.zeros(ntr, bool)
        tr[tri] = True
        s = S[f]
        s["tr"] = tr
        s["t"], s["Y"] = d["ttr"][s["rs"]], d["Ytr"][s["rs"]]
        hv = hours(s["t"])
        s["m0"], s["m03"] = hv == 0, hv != 0
        assert np.array_equal(s["rs"], pri[hours(ctx.t[pri]) % 3 == 0]), f
        mdl = H.fit_h00(d, Xg, tr & (hh_tr == 0), lam=0.01, rh_phys=False)
        models[f] = mdl
        h0 = np.full(s["Y"].shape, np.nan, np.float32)
        h0[s["m0"]] = L.predict_h00_raw(mdl, d["Xtr"][s["rs"][s["m0"]]], Xg[s["rs"][s["m0"]]])
        s["h0_c"] = D6.clip_rh(h0)
        s["bounds"] = K.range_bounds(d["Ytr"], hh_tr, tri)
        log(f, "inputs ready", len(s["t"]), "scored rows")

    li = ctx.lag_rows(A.AR_LAGS)
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    alpha = L.ALPHA17
    W19 = weights19(W_R19)
    res["weights_C20d"] = W19.tolist()
    subsets = [set(c) for r in range(4) for c in itertools.combinations("abs", r)]
    if not trig:
        subsets = [x for x in subsets if "a" not in x]
    keys = [key_of(x, m) for x in subsets for m in (None,) + MS]
    rep, checks = {}, {}
    for f in FOLDS:
        s = S[f]
        tv, Yv, m0, m03 = s["t"], s["Y"], s["m0"], s["m03"]
        zb = [np.load(files[(f, n, "b0")])["b0"] for n in L.Z5]
        M1 = {n: dict(np.load(files[(f, n, "p1")])) for n in L.Z5}
        M2 = {n: dict(np.load(files[(f, n, "p2")])) for n in K.HL4} if trig else {}

        def mem(n, k):
            kk = K.alias(k, zoo.ZOO[n].get("sig"))
            P = (M2[n] if K.VARIANTS[kk][1] else M1[n])[kk]
            assert P.shape == Yv.shape and np.isfinite(P[m03]).all(), (f, n, kk, P.shape)
            return P

        base = [mem(n, "base") for n in L.Z5]
        zc = D6.mean_members(zb)                                      # plain zoo5 (rollout fill, 00 UTC)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])   # C19 zoo
        Z10 = D6.config_zoo("add_tau10", base, {"tau10": [mem(n, "tau10") for n in L.Z5]}, m03, za)
        B, out, info = R.ar_member(ctx, d, Xg, f, models[f], li, H)
        Par, nfill = R.ar_fields(B, out, tv, zc)
        ar_c = D6.clip_rh(Par)
        del Par, B, out
        slot = 0.5 * s["ens_c"] + 0.5 * s["da_c"]
        days = L.day_sse(Yv, Yv, tv)[2]
        blocks = runs_of(days) if f == "DT" else L.blocks5(days)
        trd = sorted(set(A.day_of(d["ttr"][s["tr"]])))
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)
        hq = hours(tv)

        def build(z, m=None):
            Q = D6.clip_rh(L.materialize([s["ens_c"], s["da_c"], z, s["lgb_c"], ar_c], s["h0_c"], W19, alpha, tv))
            Q = D6.clip_rh(gate(Q, W19, alpha, tv, days, dg, z, slot))
            return Q if m is None else K.range_clip(Q, hq, s["bounds"], m)

        s19 = L.score_of(*L.day_sse(build(za), Yv, tv)[:2])[0]
        Q20 = build(Z10)
        sse0 = L.day_sse(Q20, Yv, tv)[:2]
        nd = sse0[1]
        s0, r0 = L.score_of(*sse0)
        hr0 = hour_r(Q20, Yv, tv)
        b0s = [L.score_of(sse0[0][i], nd[i])[0] for i in blocks]
        checks[f] = {"C19_analog": s19, "C19_minus_ref": s19 - REF_C19[f], "C20d_analog": s0,
                     "C20d_minus_ref": (s0 - REF_C20D[f]) if f in REF_C20D else None,
                     "C20d_minus_C19": s0 - s19, "R_lam": info["lam"], "rollout_filled": nfill,
                     "n_days": len(days), "blocks": [len(b) for b in blocks]}
        log(f, "checks", json.dumps(checks[f], default=float))
        checks[f]["ref_ok"] = bool(abs(checks[f]["C19_minus_ref"]) < TOL
                                    and (f not in REF_C20D or abs(checks[f]["C20d_minus_ref"]) < TOL))
        if not checks[f]["ref_ok"]:
            log(f, "REFERENCE CHECK FAILED (verdicts will be marked invalid)")
        rep[f] = {"C20d_analog": s0, "r_C20d": r0.round(5).tolist(), "configs": {}}
        for key in keys:
            items, m = parse_key(key)
            if items:
                bn, dn = K.names_for(set(items))
                Zs = D6.config_zoo("add_tau10", [mem(n, bn) for n in L.Z5], {"tau10": [mem(n, dn) for n in L.Z5]},
                                   m03, za)
                Zf = Z10.copy()
                Zf[..., :2] = Zs[..., :2]
                del Zs
            else:
                Zf = Z10
            Q = build(Zf, m)
            assert np.array_equal(Q[..., 2:], Q20[..., 2:]), (f, key)
            sse = L.day_sse(Q, Yv, tv)[:2]
            sc, r = L.score_of(*sse)
            bs = [L.score_of(sse[0][i], nd[i])[0] for i in blocks]
            bt = L.boot(sse[0], sse0[0], nd)
            dr = r - r0
            e = {"score": sc, "gain": sc - s0, "gain_per_var": dict(zip(VARS, (-dr / 4).round(6).tolist())),
                 "dr": dr.round(6).tolist(), "p5": bt["p5"], "P>0": bt["P(diff>0)"],
                 "block_gains": [round(x - y, 5) for x, y in zip(bs, b0s)],
                 "blocks_positive": int(sum(x > y for x, y in zip(bs, b0s)))}
            if f in ("V1", "V2"):
                dh = hour_r(Q, Yv, tv) - hr0
                e["dr_per_hour_RH_T"] = {str(3 * b): dh[b, :2].round(6).tolist() for b in range(8)}
            if items:
                zz = Zf[m03][..., :2] - Z10[m03][..., :2]
                e["zoo_RH_T_change_03_21"] = {"mean": zz.mean((0, 1, 2)).round(4).tolist(),
                                              "mean_abs": np.abs(zz).mean((0, 1, 2)).round(4).tolist()}
            if m is not None:
                e["clip_frac_RH_T"] = (Q[..., :2] != Q20[..., :2]).mean((0, 1, 2)).round(5).tolist()
            rep[f]["configs"][key] = e
            del Q
        log(f, "C20d analog", round(s0, 6), json.dumps({k: round(v["gain"], 5) for k, v in rep[f]["configs"].items()}))
        res["report"], res["checks"] = rep, checks
        dump()
        del zb, M1, M2, base, Z10, za, zc, ar_c, Q20
    for p in files.values():
        os.remove(p)

    # ---- verdicts (PREREG)
    G = {k: {f: rep[f]["configs"][k]["gain"] for f in FOLDS} for k in keys}
    mean12 = lambda k: 0.5 * (G[k]["V1"] + G[k]["V2"])
    V = {}
    V["a"] = ({"key": "a", "gains": G["a"], "pass": K.passes(G["a"])} if trig
              else {"key": None, "pass": False, "verdict": "not triggered (no LL member fitted)"})
    V["b"] = {"key": "b", "gains": G["b"], "pass": K.passes(G["b"])}
    m_star = max(MS, key=lambda m: (mean12(key_of(set(), m)), m))
    csat, cclip = "s", key_of(set(), m_star)
    parts = {"c_sat": {"key": csat, "gains": G[csat], "pass": K.passes(G[csat])},
             "c_clip": {"key": cclip, "m_star": m_star, "gains": G[cclip], "pass": K.passes(G[cclip])}}
    if parts["c_sat"]["pass"] and parts["c_clip"]["pass"]:
        kb = key_of({"s"}, m_star)
        ck = kb if K.passes(G[kb]) else max((csat, cclip), key=mean12)
    elif parts["c_sat"]["pass"] or parts["c_clip"]["pass"]:
        ck = csat if parts["c_sat"]["pass"] else cclip
    else:
        ck = None
    V["c"] = {"parts": parts, "key": ck, "pass": ck is not None, "gains": G[ck] if ck else None}
    passing = [x for x in "abc" if V[x]["pass"]]
    build = {x: V[x]["key"] for x in passing}
    if len(passing) >= 2:
        zl, mm = set(), None
        for x in passing:
            it, m = parse_key(V[x]["key"])
            zl |= set(it)
            mm = m if m is not None else mm
        kc = key_of(zl, mm)
        V["combination"] = {"items": passing, "key": kc, "gains": G[kc], "pass": K.passes(G[kc])}
        if V["combination"]["pass"]:
            build["".join(passing)] = kc
    refs_ok = all(checks[f]["ref_ok"] for f in FOLDS)
    res["reference_checks_ok"] = refs_ok
    if not refs_ok and not a.smoke:
        V["invalid"] = "reference check failed: no build"
        build = {}
    res["verdicts"] = V
    res["build_cands"] = build
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("SUMMARY", json.dumps({k: {f: round(v[f], 5) for f in FOLDS} for k, v in G.items()}))
    log("VERDICTS", json.dumps({x: ({"key": V[x].get("key"), "pass": V[x]["pass"]} if isinstance(V[x], dict) else V[x])
                                 for x in V}))
    log("BUILD", ",".join(f"{n}={k}" for n, k in build.items()) or "none")
    log("DONE")
