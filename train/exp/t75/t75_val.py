"""T75 validation (private Kaggle CPU kernel bh-t75-val; odd/tasks/model-iteration.md T75, S37; rules in
train/exp/t75/PREREG.md, written before any T75 scoring).

C19 analog per fold = train/exp/t74/t74_val.py (= t62_val "C19") for V1 and VM; it must reproduce bh-t62-val.
The LGBr slot (C19 weights RH 0, T 0.1275, U 0.15, V 0.09) is changed at 03-21 UTC, T/U/V, by the hour-local
LightGBM LGBh (t75_lgb.py fold outputs LGBh_<fold>_*.npz, attached kernel outputs):
  ADD : slot = 0.5 LGBr + 0.5 LGBh        REP : slot = LGBh
RH and 00 UTC stay LGBr.  Reported per use and fold: gain vs the C19 analog, dr, paired day-bootstrap p05, 5-day block
gains, the L94 check, the build gate (V1 >= +0.0005 and VM >= -0.0015) and standalone LGBh vs LGBr RMSE.

  OPENBLAS_NUM_THREADS=1 python train/exp/t75/t75_val.py --out DIR --workers 4 [--smoke N]
"""
import argparse, glob, json, os, sys, time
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
from common import splits, hours, VARS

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
GATE_V1, GATE_VM = 0.0005, -0.0015
USES = {"ADD": 0.5, "REP": 1.0}                         # share of the LGBr slot given to LGBh at 03-21 UTC
CTX, TMP = None, None


def run_task(task):
    fold, name, kind = task
    t0 = time.time()
    tri, pri = CTX.rows(fold)
    msc = hours(CTX.t[pri]) % 3 == 0
    if kind == "b0":
        P = L.member50(CTX, tri, pri, **dict(zoo.ZOO[name]))["b0"]
    else:                                                   # a1: NaN outside 03..21 UTC
        P = zoo43.member43(CTX, tri, pri, ("a1",), **dict(zoo.ZOO[name]))[0]["a1"][msc]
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


def load_lgbh(fold, t):
    """(len(t), 70, 35, 3) float32 T/U/V of LGBh at the rows of t with hour 03..21 (NaN at 00 UTC); every 03-21 row
    must be covered exactly once by the attached parts."""
    files = sorted(glob.glob(f"/kaggle/input/**/LGBh_{fold.lower()}_*.npz", recursive=True))
    assert files, f"no LGBh parts for {fold}"
    pos = {k: i for i, k in enumerate(t)}
    out = np.full((len(t), 70, 35, 3), np.nan, np.float32)
    seen = np.zeros(len(t), int)
    for f in files:
        z = np.load(f)
        assert list(z["vars"]) == ["T", "U", "V"], (f, z["vars"])
        for k, x in zip(z["t"].astype(str), z["P"]):
            i = pos[k]
            out[i] = x.astype(np.float32)
            seen[i] += 1
    m03 = hours(t) != 0
    assert (seen[m03] == 1).all() and (seen[~m03] == 0).all(), (fold, files, np.bincount(seen))
    assert np.isfinite(out[m03]).all()
    return out, files


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="keep only the first N GFS groups for the zoo")
    ap.add_argument("--tmp", default="/kaggle/working/t75tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    res = {"smoke_groups": a.smoke}
    dump = lambda: json.dump(res, open(f"{a.out}/t75_val.json", "w"), indent=1, default=float)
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
        zl = []
        for n, P in zip(L.Z5, zm):
            if n in HL4:
                Pa = np.load(files[(fold, n, "a1")])
                assert Pa.shape == P.shape and np.isfinite(Pa[~m0]).all(), (n, Pa.shape, P.shape)
                P = P.copy()
                P[~m0] = Pa[~m0]
            zl.append(P)
        lh, lfiles = load_lgbh(fold, tv)
        S[fold] = dict(t=tv, Y=Yv, ens_c=clip_rh(ens), da_c=clip_rh(da), lgb_c=clip_rh(lgb), h0_c=clip_rh(h0),
                       zc=mean_members(zm), za=mean_members(zl), tr=tr, lgbh=lh, m03=~m0)
        days = L.day_sse(Yv, Yv, tv)[2]
        S[fold]["days"], S[fold]["blocks"] = days, L.blocks5(days)
        res.setdefault("lgbh_files", {})[fold] = lfiles
        log(fold, "inputs ready", len(tv), "scored rows", len(days), "days; LGBh parts", lfiles)
    for p in files.values():
        os.remove(p)

    li = ctx.lag_rows(A.AR_LAGS)
    res["R"] = {}
    for f in FOLDS:
        B, out, info = R.ar_member(ctx, d, Xg, f, models[f], li, H)
        Par, nfill = R.ar_fields(B, out, S[f]["t"], S[f]["zc"])
        S[f]["ar_c"] = clip_rh(Par)
        res["R"][f] = {"lam": info["lam"], "filled": nfill}

    alpha = L.ALPHA17
    W19 = weights19(W_R19)
    res["weights_C19"] = W19.tolist()
    res["lgb_slot_C19"] = W19[:, 3].tolist()
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    for f in FOLDS:
        s = S[f]
        trd = sorted(set(A.day_of(d["ttr"][s["tr"]])))
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in s["days"]])
        s["dg"] = A.mahalanobis(vX, trX)
        s["slot"] = 0.5 * s["ens_c"] + 0.5 * s["da_c"]

    def q19(f, lg):
        s = S[f]
        Q = clip_rh(L.materialize([s["ens_c"], s["da_c"], s["za"], lg, s["ar_c"]], s["h0_c"], W19, alpha, s["t"]))
        return clip_rh(gate(Q, W19, alpha, s["t"], s["days"], s["dg"], s["za"], s["slot"]))

    sse_of = lambda f, Q: L.day_sse(Q, S[f]["Y"], S[f]["t"])[:2]
    ref = {}
    for f in FOLDS:
        sse = sse_of(f, q19(f, S[f]["lgb_c"]))
        sc, r = L.score_of(*sse)
        ref[f] = dict(sse=sse, score=sc, r=r)
    res["C19_analog"] = {f: ref[f]["score"] for f in FOLDS}
    res["C19_analog_vs_t62"] = {f: ref[f]["score"] - T62_C19[f] for f in FOLDS}
    log("C19 analog", res["C19_analog"], "vs t62", res["C19_analog_vs_t62"])
    if not a.smoke:
        assert max(abs(x) for x in res["C19_analog_vs_t62"].values()) < 1e-6, res["C19_analog_vs_t62"]
    dump()

    def ev(f, sse):
        rf = ref[f]
        sc, r = L.score_of(*sse)
        bs = [L.score_of(sse[0][i], sse[1][i])[0] - L.score_of(rf["sse"][0][i], rf["sse"][1][i])[0]
              for i in S[f]["blocks"]]
        bt = L.boot(sse[0], rf["sse"][0], rf["sse"][1])
        return {"score": sc, "gain": sc - rf["score"], "dr": (r - rf["r"]).round(5).tolist(), "p5": bt["p5"],
                "block_gains": [round(x, 5) for x in bs], "blocks_positive": int(sum(x > 0 for x in bs))}

    def slot(f, share):
        s = S[f]
        lg = s["lgb_c"].copy()
        m = s["m03"]
        lg[m, ..., 1:] = (1 - share) * s["lgb_c"][m, ..., 1:] + share * s["lgbh"][m]
        return lg

    # standalone diagnostic: RMSE of LGBr and LGBh at 03-21 UTC (T, U, V), and per hour
    res["standalone"] = {}
    for f in FOLDS:
        s = S[f]
        m = s["m03"]
        hv = hours(s["t"])
        rm = lambda P, mm: np.sqrt(((P[mm].astype(np.float64) - s["Y"][mm][..., 1:]) ** 2).mean((0, 1, 2)))
        res["standalone"][f] = {"LGBr_TUV_03_21": rm(s["lgb_c"][..., 1:], m).round(4).tolist(),
                                "LGBh_TUV_03_21": rm(s["lgbh"], m).round(4).tolist(),
                                "per_hour": {int(h): {"LGBr": rm(s["lgb_c"][..., 1:], hv == h).round(4).tolist(),
                                                      "LGBh": rm(s["lgbh"], hv == h).round(4).tolist()}
                                             for h in range(3, 24, 3)}}
    log("standalone", json.dumps({f: [res["standalone"][f]["LGBr_TUV_03_21"], res["standalone"][f]["LGBh_TUV_03_21"]]
                                  for f in FOLDS}))
    rep = {}
    for u, share in USES.items():
        rep[u] = {f: ev(f, sse_of(f, q19(f, slot(f, share)))) for f in FOLDS}
        rep[u]["L94"] = A.l94(rep[u]["V1"]["gain"], rep[u]["V1"]["p5"], rep[u]["V1"]["block_gains"],
                              rep[u]["VM"]["gain"])
        rep[u]["gate_pass"] = bool(rep[u]["V1"]["gain"] >= GATE_V1 and rep[u]["VM"]["gain"] >= GATE_VM)
        log(u, json.dumps({f: (round(rep[u][f]["gain"], 5), round(rep[u][f]["p5"], 5), rep[u][f]["blocks_positive"],
                               rep[u][f]["dr"]) for f in FOLDS}), "gate", rep[u]["gate_pass"])
    res["uses"] = rep
    passing = [u for u in USES if rep[u]["gate_pass"]]
    res["build_uses"] = passing
    res["preferred"] = max(passing, key=lambda u: rep[u]["V1"]["gain"]) if passing else None
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("SUMMARY", json.dumps({u: {f: round(rep[u][f]["gain"], 5) for f in FOLDS} for u in USES}),
        "build", passing, "preferred", res["preferred"])
    log("DONE")
