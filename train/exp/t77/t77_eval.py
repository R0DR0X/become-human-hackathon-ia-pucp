"""T77 evaluation (private Kaggle CPU kernel bh-t77-eval; odd/tasks/model-iteration.md T77, S37; rules in
train/exp/t77/PREREG.md).  Information for the parent; never submits.

V2 and V1 analogs, built exactly as train/exp/t66/t66_val.py (zoo side refitted per fold: zoo5 a1 members, the
DRY_tau10 member, the 00 UTC model, the rollout and the gate distance), with one change: the Da half of the U-Net slot
is the T77 runs of the fold.
  V2 : train <= Jun 15, validate Jun 16-30.  Da = T77 runs trained on the V2 fold.  ens20 and LGBr are the V1-fold
       predictions (trained <= May 31) restricted to Jun 16-30, as in T66: no V2 ens20 / LGBr predictions exist.
  V1 : train <= May 31, validate June (veto).  Da = T77 runs trained on the V1 fold.
Analogs: C20d (primary; = C19 with the add_tau10 zoo slot) and C19 (secondary).
Reference checks: with the T47/T51 Da3 of bh-t58-da (V1-fold) in the slot, the C19 and C20d analogs must reproduce
bh-t66-val (C19: V1 0.497852595870631, V2 0.4974393953894305; add_tau10: V1 0.4983326306977176, V2 0.49813751159975306)
within 1e-6.
Decision (PREREG): per dry config x in (w3, tau10), Y = 3-seed mean; gain = analog(Da-dry_x) - analog(plain Da), C20d
analog; pass if V2 gain >= +0.0005 and V1 gain >= -0.0005; among passing configs the highest V2 gain (tie within 1e-6:
w3).

  OPENBLAS_NUM_THREADS=1 python train/exp/t77/t77_eval.py --out DIR --workers 4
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
from common import splits, hours
from t77_runs import CONFIGS, DRY, SEEDS, FOLDS, run_name

BASE_V1 = ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
           "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"]          # = t66_val BASE_V1
DA_REF = ["T47Da_v1_s0", "T47Da_v1_s1", "T51Da_v1_s2"]
SHA = json.load(open(os.path.join(EXP, "t50", "inputs_sha256.json")))
SHA_DA = json.load(open(os.path.join(EXP, "t58", "da_sha256.json")))
T66 = {"C19": {"V1": 0.497852595870631, "V2": 0.4974393953894305},
       "C20d": {"V1": 0.4983326306977176, "V2": 0.49813751159975306}}
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
BAR_V2, VETO_V1 = 0.0005, -0.0005
ZOOS = ("C20d", "C19")
CTX, TMP = None, None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_task(task):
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
    """t66_val.weights19."""
    W = R.W18.copy()
    for v in range(4):
        W[v] = (1 - wv[v]) * R.W18[v]
        W[v, 4] = wv[v]
    assert np.allclose(W.sum(1), 1)
    return W


def gate(Q, W, alpha, t, days, dg, zc, slot):
    """t66_val.gate (U/V distance gate, U-Net slot -> zoo)."""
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


def decide(g2, g1):
    """PREREG decision on the C20d analog 3-seed gains vs plain Da."""
    passing = [x for x in DRY if g2[x] >= BAR_V2 and g1[x] >= VETO_V1]
    if not passing:
        return None, {"passing": [], "rule": f"V2 >= +{BAR_V2} and V1 >= {VETO_V1} vs plain Da (C20d analog, 3 seeds)"}
    best = max(g2[x] for x in passing)
    pick = next(x for x in DRY if x in passing and g2[x] >= best - 1e-6)
    return pick, {"passing": passing, "V2_gain": g2[pick], "V1_gain": g1[pick]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tmp", default="/kaggle/working/t77tmp")
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    TMP = a.tmp
    res = {"bar_V2": BAR_V2, "veto_V1": VETO_V1, "primary_analog": "C20d",
           "note": "V2 analog: Da half of the slot = T77 runs trained on <= Jun 15; ens20 and LGBr = V1-fold predictions "
                   "(trained <= May 31) on Jun 16-30, as T66 (no V2 ens20/LGBr exist); zoo (zoo5 a1 + DRY_tau10), "
                   "00 UTC model, rollout and gate distance refitted on <= Jun 15.  V1 analog: everything V1-fold."}
    dump = lambda: json.dump(res, open(f"{a.out}/t77_eval.json", "w"), indent=1, default=float)

    # ---- inputs: ens20 / LGBr / reference Da3 (sha256-checked), T77 runs (sha256 recorded, json args checked)
    for n in BASE_V1:
        L.find_input(f"{n}_val.npy", SHA[f"{n}_val.npy"])
    L.find_input("LGBr_v1_val.npy", SHA["LGBr_v1_val.npy"])
    for n in DA_REF:
        L.find_input(f"{n}_val_scored.npy", SHA_DA[f"{n}_val_scored.npy"])
    runs, rj = {}, {}
    for f in FOLDS:
        for c in CONFIGS:
            for k in SEEDS:
                n = run_name(c, f, k)
                hits = sorted(glob.glob(f"/kaggle/input/**/{n}_val_scored.npy", recursive=True))
                assert hits, f"missing run {n}"
                j = json.load(open(hits[0].replace("_val_scored.npy", ".json")))
                assert (j["args"]["split"] == f and j["args"]["single_head"] and j["args"]["seed"] == k
                        and j["args"].get("dry_weight", "") == ("" if c == "Da" else c)), (n, j["args"])
                runs[(f, c, k)] = hits[0]
                rj[n] = {"file": hits[0], "sha256": sha256(hits[0]), "val_score_json": j["val_score"],
                         "minutes": j.get("minutes"), "dry_weight": j.get("dry_weight")}
    res["runs"] = rj
    log("inputs ok:", len(runs), "T77 runs")
    dump()

    CTX = ctx = zoo.Context()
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
           for n in DA_REF]
    daref = sum(das) / np.float32(len(das))
    del das
    assert ens.shape == lgb.shape == daref.shape == (len(rs1), 70, 35, 4)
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
    log("rows", json.dumps(res["rows"]))

    # ---- zoo fits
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
        dry = {"tau10": [M66[n]["tau10"] for n in D6.Z5]}
        zc = D6.mean_members(zb)
        za = D6.mean_members([np.where(m0[:, None, None, None], P, Q) for P, Q in zip(zb, base)])
        Z = {"C19": za, "C20d": D6.config_zoo("add_tau10", base, dry, m03, za)}
        B, out, info = R.ar_member(ctx, d, Xg, f, mdl, li, H)
        Par, nfill = R.ar_fields(B, out, tv, zc)
        ar = D6.clip_rh(Par)
        del Par, B, out
        ens_c, lgb_c, daref_c = (D6.clip_rh(x[sub]) for x in (ens, lgb, daref))
        h0_c = D6.clip_rh(h0)
        tri, _ = ctx.rows(f)
        trd = sorted(set(A.day_of(ctx.t[tri])))
        days = L.day_sse(Yv, Yv, tv)[2]
        blocks = L.blocks5(days)
        trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
        vX = np.array([dm[x][list(GATE_VARS)] for x in days])
        dg = A.mahalanobis(vX, trX)

        def analog(z, da):
            slot = 0.5 * ens_c + 0.5 * da
            Q = D6.clip_rh(L.materialize([ens_c, da, z, lgb_c, ar], h0_c, W19, alpha, tv))
            return L.day_sse(D6.clip_rh(gate(Q, W19, alpha, tv, days, dg, z, slot)), Yv, tv)[:2]

        def alone(P):
            return L.score_of(*L.day_sse(D6.clip_rh(P), Yv, tv)[:2])[0]

        # reference checks (T66 numbers)
        ck = {}
        for zn in ZOOS:
            s_ref = L.score_of(*analog(Z[zn], daref_c))[0]
            ck[f"{zn}_analog_Da3ref"] = s_ref
            ck[f"{zn}_minus_t66"] = s_ref - T66[zn][f]
        checks[f] = ck
        log(f, "reference checks", json.dumps(ck))
        assert all(abs(ck[f"{zn}_minus_t66"]) < 1e-6 for zn in ZOOS), ck

        # T77 Da sets
        single = {c: [np.load(runs[(f, c, k)]).astype(np.float32) for k in SEEDS] for c in CONFIGS}
        for c in CONFIGS:
            for P in single[c]:
                assert P.shape == Yv.shape and np.isfinite(P).all(), (f, c, P.shape)
        mean3 = {c: D6.clip_rh(sum(single[c]) / np.float32(len(SEEDS))) for c in CONFIGS}
        single = {c: [D6.clip_rh(P) for P in single[c]] for c in CONFIGS}
        rf = {"n_days": len(days), "n_d_gt_D0": int((dg > D0).sum()), "rollout_filled": nfill,
              "alone": {c: {"mean3": alone(mean3[c]), "seeds": [alone(P) for P in single[c]]} for c in CONFIGS},
              "alone_Da3ref": alone(daref_c), "analogs": {}}
        for zn in ZOOS:
            z = Z[zn]
            s0 = analog(z, mean3["Da"])
            nd = s0[1]
            sc0, r0 = L.score_of(*s0)
            b0s = [L.score_of(s0[0][i], nd[i])[0] for i in blocks]
            seed0 = [analog(z, P) for P in single["Da"]]
            ra = {"plain_Da_mean3": sc0, "r_plain": r0.round(5).tolist(),
                  "plain_Da_seeds": [L.score_of(*s)[0] for s in seed0], "dry": {}}
            for c in DRY:
                s1 = analog(z, mean3[c])
                sc, r = L.score_of(*s1)
                bs = [L.score_of(s1[0][i], nd[i])[0] for i in blocks]
                bt = L.boot(s1[0], s0[0], nd)
                seeds = [analog(z, P) for P in single[c]]
                ss = [L.score_of(*s)[0] for s in seeds]
                ra["dry"][c] = {"score": sc, "gain": sc - sc0, "dr": (r - r0).round(5).tolist(), "p5": bt["p5"],
                                "P>0": bt["P(diff>0)"], "block_gains": [round(x - y, 5) for x, y in zip(bs, b0s)],
                                "seed_scores": ss,
                                "seed_gains_paired": [x - y for x, y in zip(ss, ra["plain_Da_seeds"])]}
            rf["analogs"][zn] = ra
            log(f, zn, "plain Da3", round(sc0, 5), json.dumps({c: [round(v["gain"], 5), round(v["p5"], 5),
                                                                    [round(g, 5) for g in v["seed_gains_paired"]]]
                                                                for c, v in ra["dry"].items()}))
        rep[f] = rf
        res["report"], res["checks"] = rep, checks
        dump()
        del single, mean3
    for p in files.values():
        os.remove(p)

    g2 = {c: rep["V2"]["analogs"]["C20d"]["dry"][c]["gain"] for c in DRY}
    g1 = {c: rep["V1"]["analogs"]["C20d"]["dry"][c]["gain"] for c in DRY}
    pick, info = decide(g2, g1)
    res["decision"] = {"pick": pick, **info}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("SUMMARY C20d analog gains vs plain Da (3 seeds):",
        json.dumps({c: {"V2": round(g2[c], 5), "V1": round(g1[c], 5)} for c in DRY}))
    log("DECISION", json.dumps(res["decision"]))
    log("DONE")
