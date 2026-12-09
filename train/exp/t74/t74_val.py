"""T74 validation (private Kaggle CPU kernel bh-t74-val; odd/tasks/model-iteration.md T74, S36; rules in
train/exp/t74/PREREG.md, written before this kernel ran).

C19 analog per fold = train/exp/t71/t71_eval.py (= t62_val "C19") for V1 and VM, plus the dry-tail fold DT
(t74_lib.dry_tail; zoo, 00 UTC model, rollout and gate distance refitted without the held-out days and buffers; nets and
LGBr from the fold where the day is out of sample).  Items:
  (a) cycle-seam kill test (expanding ridge on the 30 x 21 km block-mean residual at 09-21 UTC) + stage-2 SEAM member
  (b) scale-separated zoo / U-Net-slot weight delta in {-0.15, 0, +0.15} per group, leave-block-out over V1 + VM
  (c) dry-tail RH rule s_d = clip(kappa max(0, -a_d - 1), -w_S, w_Z), kappa chosen on DT

  OPENBLAS_NUM_THREADS=1 python train/exp/t74/t74_val.py --out DIR --workers 4 [--smoke N]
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
import h00 as H
import zoo43
import t74_lib as T
from common import splits, hours

FOLDS = ("V1", "VM")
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
# PREREG constants
DT_HELD = ["20240222", "20240223", "20240224", "20240529", "20240530", "20240601", "20240602", "20240603", "20240604",
           "20240605", "20240606", "20240607", "20240608", "20240609", "20240623", "20240624", "20240625", "20240626",
           "20240627"]                                                     # bh-t74-probe
DT_BUF = ["20240221", "20240225", "20240528", "20240610", "20240628"]
SEAM_MEMBER = "HLd_tau30"
H921 = (9, 12, 15, 18, 21)
DELTAS = (0.0, -0.15, 0.15)                     # tie order: smaller |delta|, then -
GROUPS = {"RH_T": (0, 1), "U_V": (2, 3)}
KAPPAS = tuple(sorted(np.round(np.arange(-0.30, 0.30001, 0.05), 2), key=lambda k: (abs(k), k)))
A0 = 1.0
W_S_RH, W_Z_RH = 0.4675, 0.3825
GATE_V1, GATE_VM = 0.0005, -0.0015
KILL_F, KILL_GAIN = 0.03, 0.0005
CTX, TMP, ROWS, EXTRA = None, None, {}, {}


def run_task(task):
    fold, name, kind = task
    t0 = time.time()
    tri, pri = ROWS[fold]
    msc = hours(CTX.t[pri]) % 3 == 0
    if kind == "b0":
        P = L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"]
    elif kind == "a1":                                      # all rows of pri, NaN outside 03..21 UTC
        P = zoo43.member43(CTX, tri, pri, ("a1",), **dict(zoo.ZOO[name]))[0]["a1"][msc]
    elif kind == "seam":
        P = T.member74(CTX, tri, pri, EXTRA[fold], **dict(zoo.ZOO[name]))[msc]
    else:                                                   # chk: member74 without extra columns == a1
        P = T.member74(CTX, tri, pri, None, **dict(zoo.ZOO[name]))[msc]
    path = f"{TMP}/{fold}_{name}_{kind}.npy"
    np.save(path, P)
    return task, path, round(time.time() - t0, 1)


def clip_rh(P):
    P = P.copy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def mean_members(Ps):
    return clip_rh(sum(clip_rh(P).astype(np.float32) for P in Ps) / np.float32(len(Ps)))


def weights19(wv):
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
    """Consecutive-calendar-day runs of a sorted day list -> list of index arrays."""
    out, cur = [], [0]
    for i in range(1, len(days)):
        if (T._date(days[i]) - T._date(days[i - 1])).days == 1:
            cur.append(i)
        else:
            out.append(np.array(cur))
            cur = [i]
    out.append(np.array(cur))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t74tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    res = {"smoke_groups": a.smoke}
    dump = lambda: json.dump(res, open(f"{a.out}/t74_val.json", "w"), indent=1, default=float)
    need = {**{f"{n}_val.npy": SHA[f"{n}_val.npy"] for f in FOLDS for n in BASE[f]},
            "LGBr_v1_val.npy": SHA["LGBr_v1_val.npy"], "LGBr_vm_val.npy": SHA["LGBr_vm_val.npy"],
            **{f"{n}_val_scored.npy": SHA_DA[f"{n}_val_scored.npy"] for f in FOLDS for n in DA[f]}}
    for n, s in need.items():
        L.find_input(n, s)
    log("all", len(need), "inputs match their sha256")

    CTX = ctx = zoo.Context()
    if a.smoke:
        ctx.groups = ctx.groups[:a.smoke]
    d, ntr = ctx.d, ctx.ntr
    # ---- dry-tail fold DT (recomputed; must equal the probe / PREREG lists)
    dmrh = T.daily_domain_mean_rh(ctx.G, ctx.t)
    tr_days = sorted(set(A.day_of(d["ttr"])))
    held, buf, dinfo = T.dry_tail(tr_days, np.array([dmrh[x] for x in tr_days]))
    assert held == DT_HELD and buf == DT_BUF, (held, buf)
    day_all = A.day_of(ctx.t)
    tri_dt = np.flatnonzero((np.arange(len(ctx.t)) < ntr) & ~np.isin(day_all, DT_HELD + DT_BUF))
    dt_scored_days = [x for x in DT_HELD if x >= "20240501"]
    pri_dt = np.flatnonzero((np.arange(len(ctx.t)) < ntr) & np.isin(day_all, dt_scored_days))
    for f in FOLDS:
        ROWS[f] = ctx.rows(f)
    ROWS["DT"] = (tri_dt, pri_dt)
    _rows = ctx.rows
    ctx.rows = lambda f: ROWS["DT"] if f == "DT" else _rows(f)
    res["DT"] = {**dinfo, "held_out": held, "buffers": buf, "scored_days": dt_scored_days,
                 "n_train_rows": int(len(tri_dt)), "n_pred_rows": int(len(pri_dt))}
    # ---- seam bases (fold training GFS only)
    SB = {}
    for f in FOLDS:
        tri = ROWS[f][0]
        SB[f] = T.SeamBasis(ctx.t[tri], ctx.G[tri])
        EXTRA[f] = SB[f].features(ctx.t, ctx.G)
        log("seam basis", f, "evr", np.round(SB[f].evr, 3).tolist(), "feature sd (all rows)",
            np.round(EXTRA[f].std(0), 2).tolist())
    res["seam_basis_evr"] = {f: SB[f].evr for f in FOLDS}
    dump()

    tasks = ([(f, n, "b0") for f in FOLDS + ("DT",) for n in L.Z5] + [(f, n, "a1") for f in FOLDS + ("DT",) for n in HL4]
             + [(f, SEAM_MEMBER, "seam") for f in FOLDS] + [("V1", "HLf_lag0", "chk")])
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

    def zoo_slots(fold, m0):
        zm = [np.load(files[(fold, n, "b0")]) for n in L.Z5]
        zl = []
        for n, P in zip(L.Z5, zm):
            if n in HL4:
                Pa = np.load(files[(fold, n, "a1")])
                assert Pa.shape == P.shape and np.isfinite(Pa[~m0]).all(), (n, Pa.shape, P.shape)
                P = P.copy()
                P[~m0] = Pa[~m0]
            zl.append(P)
        return mean_members(zm), zl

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
        zc, zl = zoo_slots(fold, m0)
        S[fold] = dict(t=tv, Y=Yv, rs=rs, ens_c=clip_rh(ens), da_c=clip_rh(da), lgb_c=clip_rh(lgb), h0_c=clip_rh(h0),
                       zc=zc, zl=zl, za=mean_members(zl), tr=tr)
        S[fold]["seam"] = np.load(files[(fold, SEAM_MEMBER, "seam")])
        if fold == "V1":
            chk = np.load(files[("V1", "HLf_lag0", "chk")])
            res["check_member74_vs_a1_HLf_lag0_V1_max_abs"] = float(np.abs(chk[~m0] - zl[L.Z5.index("HLf_lag0")][~m0])
                                                                     .max())
        days = L.day_sse(Yv, Yv, tv)[2]
        S[fold]["days"], S[fold]["blocks"] = days, L.blocks5(days)
        log(fold, "inputs ready", len(tv), "scored rows", len(days), "days")
    # DT: nets / LGBr from the fold where the day is out of sample (May -> VM, June -> V1)
    rs_dt = pri_dt[hours(ctx.t[pri_dt]) % 3 == 0]
    tv, Yv = d["ttr"][rs_dt], d["Ytr"][rs_dt]
    m0 = hours(tv) == 0
    src = {}
    for f in FOLDS:
        for i, k in enumerate(S[f]["t"]):
            src[k] = (f, i)
    pick = lambda key: np.stack([S[src[k][0]][key][src[k][1]] for k in tv])
    assert all(src[k][0] == ("VM" if k < "20240601" else "V1") for k in tv)
    tr_dt = np.zeros(ntr, bool)
    tr_dt[tri_dt] = True
    mdl = H.fit_h00(d, Xg, tr_dt & (hh_tr == 0), lam=0.01, rh_phys=False)
    models["DT"] = mdl
    h0 = np.full(Yv.shape, np.nan, np.float32)
    h0[m0] = L.predict_h00_raw(mdl, d["Xtr"][rs_dt[m0]], Xg[rs_dt[m0]])
    zc, zl = zoo_slots("DT", m0)
    S["DT"] = dict(t=tv, Y=Yv, rs=rs_dt, ens_c=pick("ens_c"), da_c=pick("da_c"), lgb_c=pick("lgb_c"), h0_c=clip_rh(h0),
                   zc=zc, zl=zl, za=mean_members(zl), tr=tr_dt)
    days = L.day_sse(Yv, Yv, tv)[2]
    assert days == dt_scored_days, days
    S["DT"]["days"], S["DT"]["blocks"] = days, runs_of(days)
    for p in files.values():
        os.remove(p)
    log("DT inputs ready", len(tv), "scored rows", len(days), "days, blocks", [len(b) for b in S["DT"]["blocks"]])

    li = ctx.lag_rows(A.AR_LAGS)
    res["R"] = {}
    for f in FOLDS + ("DT",):
        B, out, info = R.ar_member(ctx, d, Xg, f, models[f], li, H)
        Par, nfill = R.ar_fields(B, out, S[f]["t"], S[f]["zc"])
        S[f]["ar_c"] = clip_rh(Par)
        res["R"][f] = {"lam": info["lam"], "filled": nfill}
        log("R", f, info["lam"], "filled", nfill)

    alpha = L.ALPHA17
    W19 = weights19(W_R19)
    assert abs(W19[0, 0] + W19[0, 1] - W_S_RH) < 1e-9 and abs(W19[0, 2] - W_Z_RH) < 1e-9, W19[0]
    res["weights_C19"] = W19.tolist()
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    for f in FOLDS + ("DT",):
        s = S[f]
        trd = sorted(set(A.day_of(d["ttr"][s["tr"]])))
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in s["days"]])
        s["dg"] = A.mahalanobis(vX, trX)
        rh_tr = np.array([dmrh[x] for x in trd])
        s["anom"] = np.array([(dmrh[x] - rh_tr.mean()) / rh_tr.std() for x in s["days"]])
        s["slot"] = 0.5 * s["ens_c"] + 0.5 * s["da_c"]
        s["m03"] = hours(s["t"]) != 0
        s["drow"] = np.array([s["days"].index(k[:8]) for k in s["t"]])

    def q19(f, z):
        s = S[f]
        Q = clip_rh(L.materialize([s["ens_c"], s["da_c"], z, s["lgb_c"], s["ar_c"]], s["h0_c"], W19, alpha, s["t"]))
        return clip_rh(gate(Q, W19, alpha, s["t"], s["days"], s["dg"], z, s["slot"]))

    ref = {}
    for f in FOLDS + ("DT",):
        s = S[f]
        s["Q"] = q19(f, s["za"])
        sse = L.day_sse(s["Q"], s["Y"], s["t"])[:2]
        sc, r = L.score_of(*sse)
        ref[f] = dict(sse=sse, score=sc, r=r)
    res["C19_analog"] = {f: ref[f]["score"] for f in ref}
    res["C19_analog_r"] = {f: ref[f]["r"].round(5).tolist() for f in ref}
    res["C19_analog_vs_t62"] = {f: ref[f]["score"] - T62_C19[f] for f in FOLDS}
    log("C19 analog", res["C19_analog"], "vs t62", res["C19_analog_vs_t62"])
    if not a.smoke:
        assert max(abs(x) for x in res["C19_analog_vs_t62"].values()) < 1e-6, res["C19_analog_vs_t62"]
    dump()

    def ev(f, sse, blocks=None):
        rf = ref[f]
        sc, r = L.score_of(*sse)
        blocks = S[f]["blocks"] if blocks is None else blocks
        bs = [L.score_of(sse[0][i], sse[1][i])[0] - L.score_of(rf["sse"][0][i], rf["sse"][1][i])[0] for i in blocks]
        bt = L.boot(sse[0], rf["sse"][0], rf["sse"][1])
        return {"score": sc, "gain": sc - rf["score"], "dr": (r - rf["r"]).round(5).tolist(), "p5": bt["p5"],
                "block_gains": [round(x, 5) for x in bs], "blocks_positive": int(sum(x > 0 for x in bs))}

    sse_of = lambda f, Q: L.day_sse(Q, S[f]["Y"], S[f]["t"])[:2]
    wv = np.tile(1.0 / T.CNORM ** 2, 35)                     # output order (7, 5, 4) flattened: variable fastest

    # =========================================================== (a) cycle seams
    def seam_rows(f, basis_fold):
        s = S[f]
        m = np.isin(hours(s["t"]), H921)
        BE = T.block_means((s["Y"][m] - s["Q"][m]).astype(np.float64)).reshape(m.sum(), -1)
        return m, BE, EXTRA[basis_fold][s["rs"][m]], hours(s["t"][m]), A.day_of(s["t"][m])

    def expanding(Fp, BEp, hp, dp, Ft, BEt, ht, dt_, warm_days=()):
        """Per hour, predict each target day from the pool + earlier target days.  Returns P, P_mean (nan = skipped)."""
        P = np.full(BEt.shape, np.nan)
        Pm = np.full(BEt.shape, np.nan)
        lams = []
        for h in H921:
            for x in sorted(set(dt_)):
                if x in warm_days:
                    continue
                it = np.flatnonzero((ht == h) & (dt_ == x))
                ie = np.flatnonzero((ht == h) & (dt_ < x))
                ip = np.flatnonzero(hp == h)
                Fa, Ra = np.r_[Fp[ip], Ft[ie]], np.r_[BEp[ip], BEt[ie]]
                if len(Fa) < 5 or not len(it):
                    continue
                Bc, g = T.ridge_gcv(Fa, Ra, wv)
                lams.append(g)
                P[it] = Ft[it] @ Bc
                Pm[it] = Ra.mean(0)
        return P, Pm, lams

    def frac(BE, P):
        ok = np.isfinite(P[:, 0])
        e0 = ((BE[ok]) ** 2).reshape(-1, 35, 4).sum((0, 1))
        e1 = ((BE[ok] - P[ok]) ** 2).reshape(-1, 35, 4).sum((0, 1))
        c2 = T.CNORM ** 2
        return float(1 - (e1 / c2).sum() / (e0 / c2).sum()), (1 - e1 / e0).round(4).tolist(), int(ok.sum())

    def apply_block(f, m, P):
        s = S[f]
        Q = s["Q"].copy()
        ok = np.isfinite(P[:, 0])
        idx = np.flatnonzero(m)[ok]
        Q[idx] += T.block_up(P[ok].reshape(-1, 7, 5, 4)).astype(np.float32)
        return clip_rh(Q)

    mV, BEV, FV, hV, dV = seam_rows("V1", "V1")
    mM, BEM, FM, hM, dM = seam_rows("VM", "V1")
    P, Pm, lams = expanding(FM, BEM, hM, dM, FV, BEV, hV, dV)
    f_all, f_v, n_ok = frac(BEV, P)
    g_a = ev("V1", sse_of("V1", apply_block("V1", mV, P)))
    fm_all, fm_v, _ = frac(BEV, Pm)
    # VM-only diagnostic (VM basis, first 5 May days warm-up)
    mM2, BEM2, FM2, hM2, dM2 = seam_rows("VM", "VM")
    warm = sorted(set(dM2))[:5]
    P2, _, lams2 = expanding(FM2[:0], BEM2[:0], hM2[:0], dM2[:0], FM2, BEM2, hM2, dM2, warm_days=warm)
    f2_all, f2_v, n2 = frac(BEM2, P2)
    g_a2 = ev("VM", sse_of("VM", apply_block("VM", mM2, P2)))
    killed = bool(f_all < KILL_F or g_a["gain"] < KILL_GAIN)
    # stage 2: SEAM member as a 6th zoo member at 03..21 UTC
    st2 = {}
    for f in FOLDS:
        s = S[f]
        z6 = s["za"].copy()
        z6[s["m03"]] = mean_members([P_[s["m03"]] for P_ in s["zl"]] + [s["seam"][s["m03"]]])
        st2[f] = ev(f, sse_of(f, q19(f, z6)))
        st2[f]["seam_minus_HLd_tau30_mean_abs_03_21"] = np.abs(
            s["seam"][s["m03"]] - s["zl"][L.Z5.index(SEAM_MEMBER)][s["m03"]]).mean((0, 1, 2)).round(4).tolist()
    st2_pass = bool(st2["V1"]["gain"] >= GATE_V1 and st2["VM"]["gain"] >= GATE_VM)
    res["a"] = {"kill_test": {"explained_fraction_V1": f_all, "explained_fraction_V1_per_var": f_v, "n_rows": n_ok,
                              "blend_gain_V1": g_a, "gcv_g_counts": {str(g): lams.count(g) for g in T.GCV_GRID},
                              "killed": killed, "rule": "killed if f < 0.03 or blend gain < +0.0005"},
                "diag_expanding_mean_fraction_V1": [fm_all, fm_v],
                "diag_VM_only": {"explained_fraction": f2_all, "per_var": f2_v, "n_rows": n2, "blend_gain": g_a2,
                                 "gcv_g_counts": {str(g): lams2.count(g) for g in T.GCV_GRID}},
                "stage2_SEAM_member": st2, "stage2_gate_pass": st2_pass,
                "verdict": "killed" if killed else ("build" if st2_pass else "survives kill test, stage 2 below gate")}
    log("(a)", json.dumps({"f": round(f_all, 4), "f_v": f_v, "gain": round(g_a["gain"], 5), "killed": killed,
                           "stage2": {f: round(st2[f]["gain"], 5) for f in FOLDS}}))
    dump()

    # =========================================================== (b) scale-separated weights
    def q_scale(f, dl):
        """dl: {group: delta}"""
        s = S[f]
        Dz = (s["za"] - s["slot"]).astype(np.float32)
        Dz = 2 * T.block_low(Dz) - Dz
        Q = s["Q"].copy()
        for g, vs in GROUPS.items():
            if dl.get(g, 0.0):
                for v in vs:
                    Q[s["m03"], ..., v] += np.float32(dl[g]) * Dz[s["m03"], ..., v]
        return clip_rh(Q)

    SSE = {f: {dlt: sse_of(f, q_scale(f, {"RH_T": dlt, "U_V": dlt})) for dlt in DELTAS} for f in FOLDS}
    blk = [(f, b) for f in FOLDS for b in S[f]["blocks"]]

    def choose_delta(g, excl):
        vs = list(GROUPS[g])
        best, arg = np.inf, 0.0
        for dlt in DELTAS:
            sse = np.zeros(4)
            n = 0.0
            for k, (f, b) in enumerate(blk):
                if k == excl:
                    continue
                sse += SSE[f][dlt][0][b].sum(0)
                n += SSE[f][dlt][1][b].sum()
            obj = float((np.sqrt(sse[vs] / n) / T.CNORM[vs]).mean())
            if obj < best - 1e-15:
                best, arg = obj, dlt
        return arg

    lbo = {f: np.array(SSE[f][0.0][0]) for f in FOLDS}
    lbo_choice = []
    for k, (f, b) in enumerate(blk):
        ch = {g: choose_delta(g, k) for g in GROUPS}
        lbo_choice.append({"fold": f, "first_day": S[f]["days"][b[0]], **ch})
        for g, vs in GROUPS.items():
            for v in vs:
                lbo[f][b, v] = SSE[f][ch[g]][0][b, v]
    allc = {g: choose_delta(g, -1) for g in GROUPS}
    rb = {"lbo": {f: ev(f, (lbo[f], ref[f]["sse"][1])) for f in FOLDS}, "lbo_choices": lbo_choice,
          "all_blocks_choice": allc,
          "all_blocks_in_sample": {f: ev(f, sse_of(f, q_scale(f, allc))) for f in FOLDS},
          "grid": {f: {g: {str(dlt): ev(f, sse_of(f, q_scale(f, {g: dlt})))["gain"] for dlt in DELTAS[1:]}
                       for g in GROUPS} for f in FOLDS}}
    rb["gate_pass"] = bool(rb["lbo"]["V1"]["gain"] >= GATE_V1 and rb["lbo"]["VM"]["gain"] >= GATE_VM
                           and any(allc.values()))
    res["b"] = rb
    log("(b)", json.dumps({"lbo": {f: round(rb["lbo"][f]["gain"], 5) for f in FOLDS}, "all": allc,
                           "grid": rb["grid"], "pass": rb["gate_pass"]}))
    dump()

    # =========================================================== (c) dry-tail RH rule
    def q_rule(f, kap, days_mask=None):
        s = S[f]
        sd = np.clip(kap * np.maximum(0.0, -s["anom"] - A0), -W_S_RH, W_Z_RH)
        sr = sd[s["drow"]].astype(np.float32)
        Q = s["Q"].copy()
        m = s["m03"]
        Q[m, ..., 0] += sr[m, None, None] * (s["slot"][m, ..., 0] - s["za"][m, ..., 0])
        return clip_rh(Q)

    def best_kappa(f, idx=None):
        """kappa maximising the score of fold f on the day subset idx (None = all); ties -> smaller |kappa|."""
        best, arg = -np.inf, 0.0
        for kap in KAPPAS:
            sse, nd = sse_of(f, q_rule(f, kap))
            if idx is not None:
                sse, nd = sse[idx], nd[idx]
            sc = L.score_of(sse, nd)[0]
            if sc > best + 1e-12:
                best, arg = sc, float(kap)
        return arg

    kap = best_kappa("DT")
    dt_lbo_sse = np.array(ref["DT"]["sse"][0])
    lbo_k = []
    for i, b in enumerate(S["DT"]["blocks"]):
        rest = np.setdiff1d(np.arange(len(S["DT"]["days"])), b)
        kb = best_kappa("DT", rest)
        lbo_k.append(kb)
        dt_lbo_sse[b] = sse_of("DT", q_rule("DT", kb))[0][b]
    rc = {"kappa": kap, "A0": A0, "DT_in_sample": ev("DT", sse_of("DT", q_rule("DT", kap))),
          "DT_lbo": ev("DT", (dt_lbo_sse, ref["DT"]["sse"][1])), "DT_lbo_kappas": lbo_k,
          "V1": ev("V1", sse_of("V1", q_rule("V1", kap))), "VM": ev("VM", sse_of("VM", q_rule("VM", kap))),
          "anomaly": {f: dict(zip(S[f]["days"], S[f]["anom"].round(3).tolist())) for f in S},
          "curve": {f: {str(k): ev(f, sse_of(f, q_rule(f, k)))["gain"] for k in sorted(KAPPAS)} for f in S}}
    outside = [i for i, x in enumerate(S["V1"]["days"]) if x not in DT_HELD]
    sse1 = sse_of("V1", q_rule("V1", kap))
    rc["V1_outside_DT_gain"] = (L.score_of(sse1[0][outside], sse1[1][outside])[0]
                                - L.score_of(ref["V1"]["sse"][0][outside], ref["V1"]["sse"][1][outside])[0])
    rc["V1_outside_DT_days"] = len(outside)
    rc["gate_pass"] = bool(kap != 0 and rc["V1"]["gain"] >= GATE_V1 and rc["VM"]["gain"] >= GATE_VM)
    res["c"] = rc
    log("(c)", json.dumps({"kappa": kap, "DT": round(rc["DT_in_sample"]["gain"], 5),
                           "DT_lbo": round(rc["DT_lbo"]["gain"], 5), "lbo_k": lbo_k,
                           "V1": round(rc["V1"]["gain"], 5), "VM": round(rc["VM"]["gain"], 5),
                           "V1_out": round(rc["V1_outside_DT_gain"], 5), "pass": rc["gate_pass"]}))
    res["build_items"] = [k for k, ok in (("a", not killed and st2_pass), ("b", rb["gate_pass"]),
                                          ("c", rc["gate_pass"])) if ok]
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("SUMMARY", json.dumps({"a": res["a"]["verdict"], "b": rb["gate_pass"], "c": rc["gate_pass"],
                               "build_items": res["build_items"]}))
    log("DONE")
