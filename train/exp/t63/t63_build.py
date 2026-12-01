"""T63 (private Kaggle CPU kernel; odd/tasks/model-iteration.md T63, S32, S33): period-mean probes on top of C19.
Never submits (the parent submits).  Inputs come from the private kernel output bh-t62-build (attached as a source):
C19.zip (sha256-checked) and t62_members.npz (the scored-row members SLOT, ZOOA1, LGBR, AR, H0, tte, coef, d_test).

1. C19 is rebuilt from the members exactly as train/exp/t62/t62_build.py (assemble_coef with the noU rollout coefficients,
   then the U/V distance gate) and compared with C19.zip (csv sha256 and max |diff|).
2. D_v = mean over the 33 test days of (ZOOA1 - SLOT) per scored hour x pixel, variable v.  ZOOA1 is the zoo5 member
   as assembled in C19 (non-circular a1), SLOT = 0.5 ens20 + 0.5 mean(Da), as in C19.
3. probes (default mode): P_{v,+/-} = C19 (values of C19.zip) + (+/-0.3) D_v on variable v only, broadcast over the test
   days, rounded to 3 decimals like common.write_submission, RH clipped to [0, 100] afterwards.
   combo mode (--lam RH=a,T=b,U=c,V=d, each |lam| <= 0.5): C19m = C19 + sum_v lam_v D_v, same rounding and clip.
4. Sanity checks for every zip (columns, ids and row count = sample_submission.csv, finite, RH in [0, 100]) and sha256.

  python train/exp/t63/t63_build.py --out /kaggle/working/out                       # 8 probe zips
  python train/exp/t63/t63_build.py --out /kaggle/working/out --lam RH=0,T=0,U=0,V=0  # C19m
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
C19_ZIP_SHA = "9852fa6e7d7ce705e134c75bc7bb30bff15b0a6ad57cac500f85fbfcc64c0734"
C19_CSV_SHA = "b84a3320d86f3f45b5cf83353360bdc8c0cfeada3c29406947a14882b46c96f5"
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])          # t62_build.W_R19
KAPPA, D0 = 0.12, 1.5                               # t62_build gate
GATE_VARS = (2, 3)
H = 0.3                                              # probe step
LAM_MAX = 0.5
SIGN = {"pos": +1.0, "neg": -1.0}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None


def rollout_coef(coef, wv):
    """Copy of train/exp/t62/t62_build.rollout_coef."""
    alpha = coef[0, :, 3]
    Cr = np.zeros((8, 4, 5))
    for v in range(4):
        Cr[:, v, :3] = (1 - wv[v]) * coef[:, v, :3]
        Cr[1:, v, 3] = wv[v]
        Cr[0, v, 3] = wv[v] * (1 - alpha[v])
        Cr[:, v, 4] = coef[:, v, 3]
    assert np.allclose(Cr[1:, :, :4].sum(2), 1) and np.allclose(Cr[0].sum(1), 1)
    return Cr


def rebuild_c19(M, R, hours):
    """train/exp/t62/t62_build.py C19 block on the scored rows (members stored scored-only)."""
    tte = M["tte"]
    sc = hours(tte) % 3 == 0
    ts = tte[sc]
    hs = hours(ts)
    coef = M["coef"]
    alpha = coef[0, :, 3]
    SLOT, ZA, LGBR, AR = (M[k] for k in ("SLOT", "ZOOA1", "LGBR", "AR"))
    Cr19 = rollout_coef(coef, W_R19)
    P = R.assemble_coef([SLOT, ZA, LGBR, AR], Cr19, M["H0"], ts)
    days = np.array([s[:8] for s in ts])
    ted = sorted(set(np.array([s[:8] for s in tte])))
    dayi = {x: i for i, x in enumerate(ted)}
    drow = np.array([dayi[x] for x in days])
    dte = M["d_test"]
    assert len(dte) == len(ted), (len(dte), len(ted))
    delta_day = KAPPA * np.maximum(0.0, dte - D0)
    shift = np.zeros((len(ts), 4))
    for b, hh in enumerate(range(0, 24, 3)):
        m = hs == hh
        for v in GATE_VARS:
            w0 = Cr19[b, v, 0] / (1 - alpha[v]) if b == 0 else Cr19[b, v, 0]
            s = np.minimum(delta_day[drow[m]], w0)
            shift[m, v] = s * ((1 - alpha[v]) if b == 0 else 1.0)
    G = ZA - SLOT
    for v in GATE_VARS:
        P[..., v] += (shift[:, v][:, None, None] * G[..., v]).astype(np.float32)
    assert np.isfinite(P).all()
    return P, ts


def parse_lam(s):
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", default="", help="combo mode: RH=a,T=b,U=c,V=d (each |lam| <= 0.5)")
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as R

    lam = None
    if a.lam:
        lam = parse_lam(a.lam)
        assert set(lam) == set(VARS), f"--lam needs exactly {VARS}: {lam}"
        assert all(abs(x) <= LAM_MAX + 1e-12 and np.isfinite(x) for x in lam.values()), lam
    mode = "combo" if lam else "probes"
    rep = {"mode": mode, "h": H, "lam": lam, "D_member_a": "ZOOA1 (C19 zoo slot)", "D_member_b": "SLOT"}
    dump = lambda: json.dump(rep, open(f"{OUT}/t63_{mode}.json", "w"), indent=1, default=float)

    # ---- inputs
    zp, mp = one("C19.zip"), one("t62_members.npz")
    assert zp and sha256(zp) == C19_ZIP_SHA, f"C19.zip missing or wrong: {zp}"
    assert mp, "t62_members.npz missing"
    rep["inputs"] = {"C19_zip": zp, "members": mp, "members_sha256": sha256(mp)}
    M = dict(np.load(mp))
    sample = pd.read_csv(find("sample_submission.csv"))
    with zipfile.ZipFile(zp) as z:
        assert z.namelist() == ["C19.csv"], z.namelist()
        with z.open("C19.csv") as fh:
            c19 = pd.read_csv(fh)
    assert list(c19.columns) == list(sample.columns) and (c19["id"].values == sample["id"].values).all()
    log("inputs ok", {k: v.shape for k, v in M.items()})

    # ---- 1. C19 rebuild check
    P19, ts = rebuild_c19(M, R, hours)
    f = f"{OUT}/C19_rebuilt.csv"
    write_submission(P19, ts, f)
    rb = pd.read_csv(f)
    rep["C19_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C19_CSV_SHA,
                          "max_abs_vs_zip": {v: float(np.abs(rb[v].values - c19[v].values).max()) for v in VARS}}
    os.remove(f)
    del rb, P19
    log("C19 rebuild:", json.dumps(rep["C19_rebuild"]))
    dump()

    # ---- 2. D_v per scored hour x pixel
    hs = hours(ts)
    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)
    Gp = M["ZOO5"].astype(np.float64) - M["SLOT"].astype(np.float64)
    D = np.zeros((8, 70, 35, 4))
    Dp = np.zeros_like(D)
    ndays = []
    for b, hh in enumerate(range(0, 24, 3)):
        m = hs == hh
        ndays.append(int(m.sum()))
        D[b] = G[m].mean(0)
        Dp[b] = Gp[m].mean(0)
    del G, Gp
    assert len(set(ndays)) == 1, ndays
    np.save(f"{OUT}/t63_D.npy", D.astype(np.float32))
    # submission rows -> (hour slot b, r, c), as common.write_submission
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values
    assert not np.isnan(ti.astype(float)).any()
    ti = ti.astype(int)
    rr, cc = parts[1].astype(int).values, parts[2].astype(int).values
    bb = hs[ti] // 3
    N = len(sample)
    Drow = D[bb, rr, cc, :]                          # (N, 4): D broadcast over the test days
    stats = {}
    for k, v in enumerate(VARS):
        d = Drow[:, k]
        stats[v] = {"DD_over_N": float(d @ d / N), "mean_abs_0.3D": float(np.abs(H * d).mean()),
                    "mean_D": float(d.mean()), "rms_D": float(np.sqrt(d @ d / N)), "max_abs_D": float(np.abs(d).max()),
                    "per_hour_mean_D": [float(x) for x in D[..., k].mean((1, 2))],
                    "plain_zoo5_DD_over_N": float((Dp[..., k] ** 2).mean()),
                    "cos_vs_plain_zoo5_D": float((D[..., k] * Dp[..., k]).sum()
                                                 / np.sqrt((D[..., k] ** 2).sum() * (Dp[..., k] ** 2).sum()))}
    rep["n_days_per_hour"] = ndays[0]
    rep["N_per_variable"] = N
    rep["D"] = stats
    log("D stats:", json.dumps({v: {k: round(s[k], 6) for k in ("DD_over_N", "mean_abs_0.3D", "mean_D")}
                                for v, s in stats.items()}))
    dump()

    base = {v: c19[v].to_numpy(np.float64) for v in VARS}

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    def emit(name, lamv):
        """C19 + sum_v lamv[v] D_v; rounded to 3 decimals; RH clipped after; checks, csv/zip with sha256."""
        sub = pd.DataFrame({"id": sample["id"]})
        r = {"lam": lamv, "clip_RH": {"below_0": 0, "above_100": 0}, "realized": {}}
        for k, v in enumerate(VARS):
            x = base[v] + lamv[v] * Drow[:, k] if lamv[v] != 0 else base[v].copy()
            x = np.round(x, 3)
            if v == "RH":
                r["clip_RH"] = {"below_0": int((x < 0).sum()), "above_100": int((x > 100).sum())}
                x = np.clip(x, 0, 100)
            delta = x - base[v]
            r["realized"][v] = {"mean_delta": float(delta.mean()), "mean_abs_delta": float(np.abs(delta).mean()),
                                "delta_sq_over_N": float(delta @ delta / N),
                                "delta_dot_D_over_N": float(delta @ Drow[:, k] / N)}
            sub[v] = x
        r["clip_RH"]["total"] = r["clip_RH"]["below_0"] + r["clip_RH"]["above_100"]
        f = f"{OUT}/{name}.csv"
        sub.to_csv(f, index=False)
        c = pd.read_csv(f)
        ck = checks(c)
        r["checks"] = ck
        r["max_abs_vs_C19"] = {v: float(np.abs(c[v].values - base[v]).max()) for v in VARS}
        r["sha256_csv"] = sha256(f)
        r["sanity_pass"] = all(v for k, v in ck.items() if k != "n_rows")
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        os.remove(f)
        log(name, "sanity", r["sanity_pass"], "clip", r["clip_RH"], "zip", r.get("sha256_zip"))
        return r

    out = {}
    if mode == "probes":
        for v in VARS:
            for s, sg in SIGN.items():
                name = f"P_{v}_{s}"
                lv = {x: 0.0 for x in VARS}
                lv[v] = sg * H
                r = emit(name, lv)
                r["desc"] = (f"C19 + {sg * H:+.1f} * D_{v} on {v} only (D_{v} = test-period mean of ZOOA1 - SLOT per "
                             f"scored hour x pixel, broadcast over days; RH clipped)")
                out[name] = r
                rep["zips"] = out
                dump()
    else:
        r = emit("C19m", lam)
        r["desc"] = ("C19 + sum_v lam_v * D_v, lam = " + ", ".join(f"{v} {lam[v]:+.4f}" for v in VARS)
                     + " (period-mean vertex of the T63 probes; RH clipped)")
        out["C19m"] = r
        rep["zips"] = out
    lines = [f"{k}: {r['desc']} | sanity {r['sanity_pass']} | RH clip {r['clip_RH']['total']} | csv sha256 "
             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}" for k, r in out.items()]
    open(f"{OUT}/t63_{mode}.txt", "w").write("\n".join(lines) + "\n")
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in out.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; all sanity", rep["all_sanity_pass"])
    assert rep["all_sanity_pass"]


if __name__ == "__main__":
    main()
