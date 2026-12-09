"""T68 (private Kaggle CPU kernel; odd/tasks/model-iteration.md T68, S33, S34): per-hour RH probes on top of C20dm.
Never submits (the parent submits).  Inputs, all sha256-checked:
  kernel output bh-t62-build : C19.zip, t62_members.npz (scored-row members SLOT, ZOOA1, tte, ...)
  kernel output bh-t66-build : C20d.zip, C20dm.zip (v2, config add_tau10; C20dm zip sha256 b917e806...)

1. D = test-period mean over the 33 test days of (ZOOA1 - SLOT) per scored hour x pixel (train/exp/t63/t63_build.py,
   the same D as C19m and C20dm).  Checked twice: C19m rebuilt from C19.zip must equal the bh-t63-combo csv, and
   C20dm rebuilt from C20d.zip must equal the C20dm.zip csv (same lambda RH -0.2534, V +0.1102).
2. D_RH,h = D for RH on the rows of scored hour h, zero on the other hours (h in 00, 03, ..., 21 UTC).
   B_h = <D_RH,h, D_RH,h> / N with N = all RH rows (646800); sum_h B_h = B_RH of T63.
3. probes (default mode): P_h+/- = C20dm + (+/-0.3) D_RH,h on RH only, broadcast over the test days; only the rows of
   hour h are touched: rounded to 3 decimals like common.write_submission, then clipped to [0, 100].  16 zips
   P_RH_hHH_pos / P_RH_hHH_neg.
   combo mode (--lam 00=a,03=b,...,21=h, each |lam| <= 0.5): C21 = C20dm + sum_h lam_h D_RH,h, same rounding and clip.
4. Every zip: sanity checks (columns, ids and rows = sample_submission.csv, finite, no NaN, RH in [0, 100]), exact
   unchanged-elsewhere checks (T, U, V and RH outside the probed hours equal to C20dm bit for bit, after the csv round
   trip) and sha256 of csv and zip.

  python train/exp/t68/t68_build.py --out /kaggle/working/out                         # 16 probe zips
  python train/exp/t68/t68_build.py --out /kaggle/working/out --lam 00=0,03=0,...,21=0  # C21
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..")]
C19_ZIP_SHA = "9852fa6e7d7ce705e134c75bc7bb30bff15b0a6ad57cac500f85fbfcc64c0734"
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
C19M_CSV_SHA = "509989b3e17080e0ac4547bc16afde2f7b260e0411b2f690e7024893bcca6315"     # bh-t63-combo v2
C20D_ZIP_SHA = "95290158cd5a0b93fe498d065218aff40a05a05db50a2dfe41ca573b7b24a790"     # bh-t66-build v2 (add_tau10)
C20DM_ZIP_SHA = "b917e806674ab5be5c55331f9d5dee2da24be43185690ff2f442141728b94b96"
C20DM_CSV_SHA = "fa50f3cb2fc5371bdb8faca76835d56ab55b7d126b1f638ad9ec0a2337f8c4f5"
LAM_M = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}                              # C19m / C20dm shift (L110)
HOURS = list(range(0, 24, 3))
HK = [f"{h:02d}" for h in HOURS]
H = 0.3                                                                                # probe step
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
    assert len(hits) <= 1, f"{pattern}: several inputs {hits}"
    return hits[0] if hits else None


def parse_lam(s):
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[f"{int(k):02d}"] = float(v)
    return out


def read_zip(path, name, pd):
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == [f"{name}.csv"], z.namelist()
        with z.open(f"{name}.csv") as fh:
            return pd.read_csv(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", default="", help="combo mode: 00=a,03=b,...,21=h (each |lam| <= 0.5)")
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find

    lam = None
    if a.lam:
        lam = parse_lam(a.lam)
        assert set(lam) == set(HK), f"--lam needs exactly the hours {HK}: {lam}"
        assert all(np.isfinite(x) and abs(x) <= LAM_MAX + 1e-12 for x in lam.values()), lam
    mode = "combo" if lam else "probes"
    rep = {"mode": mode, "h": H, "lam": lam, "base": "C20dm (bh-t66-build v2, add_tau10)",
           "D": "test-period mean of ZOOA1 - SLOT per scored hour x pixel (C19 members, as C19m), RH only, one hour"}
    dump = lambda: json.dump(rep, open(f"{OUT}/t68_{mode}.json", "w"), indent=1, default=float)

    # ---- inputs
    paths = {"C19.zip": C19_ZIP_SHA, "t62_members.npz": MEMBERS_SHA, "C20d.zip": C20D_ZIP_SHA,
             "C20dm.zip": C20DM_ZIP_SHA}
    found = {}
    for n, s in paths.items():
        p = one(n)
        assert p, f"{n} missing"
        got = sha256(p)
        assert got == s, f"{n} sha256 {got} != {s} ({p})"
        found[n] = p
    rep["inputs"] = found
    sample = pd.read_csv(find("sample_submission.csv"))
    N = len(sample)
    c19 = read_zip(found["C19.zip"], "C19", pd)
    c20d = read_zip(found["C20d.zip"], "C20d", pd)
    c20dm = read_zip(found["C20dm.zip"], "C20dm", pd)
    for c in (c19, c20d, c20dm):
        assert list(c.columns) == list(sample.columns) and (c["id"].values == sample["id"].values).all()
    M = np.load(found["t62_members.npz"])
    tte = M["tte"]
    ts = tte[hours(tte) % 3 == 0]
    hs = hours(ts)
    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)
    D = np.stack([G[hs == hh].mean(0) for hh in HOURS])            # (8, 70, 35, 4), as t63_build / t66_build
    ndays = [int((hs == hh).sum()) for hh in HOURS]
    assert len(set(ndays)) == 1, ndays
    del G, M
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values
    assert not np.isnan(ti.astype(float)).any()
    ti = ti.astype(int)
    hrow = hs[ti]                                                    # scored hour of each submission row
    Drow = D[hrow // 3, parts[1].astype(int).values, parts[2].astype(int).values, :]
    log("inputs ok; N", N, "days per hour", ndays[0])

    # ---- 1. D checks: the C19m and C20dm shifts rebuilt with this D
    def shifted(df):
        sub = pd.DataFrame({"id": sample["id"]})
        for k, v in enumerate(VARS):
            x = df[v].to_numpy(np.float64)
            x = np.round(x + LAM_M[v] * Drow[:, k], 3) if LAM_M[v] != 0 else x.copy()
            sub[v] = np.clip(x, 0, 100) if v == "RH" else x
        return sub

    rep["D_checks"] = {}
    for name, df, want in (("C19m", c19, C19M_CSV_SHA), ("C20dm", c20d, C20DM_CSV_SHA)):
        f = f"{OUT}/{name}_rebuilt.csv"
        shifted(df).to_csv(f, index=False)
        got = sha256(f)
        os.remove(f)
        rep["D_checks"][name] = {"csv_sha256": got, "equal": got == want}
        assert got == want, (name, got, want)
    del c19, c20d
    log("D checks:", json.dumps(rep["D_checks"]))
    dump()

    # ---- 2. D_RH,h statistics
    dRH = Drow[:, 0]
    rows = {hk: np.flatnonzero(hrow == hh) for hk, hh in zip(HK, HOURS)}
    stats = {}
    for hk in HK:
        d = dRH[rows[hk]]
        stats[hk] = {"n_rows": int(d.size), "B_h": float(d @ d / N), "mean_abs_0.3D_hour_rows": float(np.abs(H * d).mean()),
                     "mean_abs_0.3D_all_rows": float(np.abs(H * d).sum() / N), "mean_D_hour_rows": float(d.mean()),
                     "rms_D_hour_rows": float(np.sqrt(d @ d / d.size)), "max_abs_D": float(np.abs(d).max())}
    assert sum(s["n_rows"] for s in stats.values()) == N
    rep["N"] = N
    rep["B_RH_total"] = float(dRH @ dRH / N)
    rep["sum_B_h"] = float(sum(s["B_h"] for s in stats.values()))
    rep["per_hour"] = stats
    log("B_h:", json.dumps({hk: round(s["B_h"], 6) for hk, s in stats.items()}), "sum", round(rep["sum_B_h"], 6),
        "B_RH", round(rep["B_RH_total"], 6))
    dump()

    base = {v: c20dm[v].to_numpy(np.float64) for v in VARS}
    del c20dm

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == N,
                "ids": bool(len(c) == N and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all())}

    def emit(name, lamh, desc):
        """C20dm + sum_h lamh[h] D_RH,h on the rows of hour h only; rounded to 3 decimals, RH clipped."""
        x = base["RH"].copy()
        touched = np.zeros(N, bool)
        r = {"lam": lamh, "clip_RH": {}, "realized": {}}
        for hk, l in lamh.items():
            if l == 0:
                continue
            ix = rows[hk]
            y = np.round(base["RH"][ix] + l * dRH[ix], 3)
            r["clip_RH"][hk] = {"below_0": int((y < 0).sum()), "above_100": int((y > 100).sum())}
            x[ix] = np.clip(y, 0, 100)
            touched[ix] = True
        r["clip_RH_total"] = int(sum(c["below_0"] + c["above_100"] for c in r["clip_RH"].values()))
        for hk, l in lamh.items():
            ix = rows[hk]
            dl = x[ix] - base["RH"][ix]
            d = dRH[ix]
            r["realized"][hk] = {"q_over_N": float(dl @ dl / N), "delta_dot_D_over_N": float(dl @ d / N),
                                 "nominal_lam2_B": float(l * l * (d @ d) / N), "mean_delta": float(dl.mean()),
                                 "mean_abs_delta": float(np.abs(dl).mean())}
        sub = pd.DataFrame({"id": sample["id"], "RH": x, "T": base["T"], "U": base["U"], "V": base["V"]})
        sub = sub[list(sample.columns)]
        f = f"{OUT}/{name}.csv"
        sub.to_csv(f, index=False)
        del sub
        c = pd.read_csv(f, float_precision="round_trip")        # exact parse of what was written
        ck = checks(c)
        rh = c["RH"].to_numpy(np.float64)
        un = {v: bool(np.array_equal(c[v].to_numpy(np.float64), base[v])) for v in ("T", "U", "V")}
        un["RH_other_hours"] = bool(np.array_equal(rh[~touched], base["RH"][~touched]))
        un["RH_rows_outside_touched_hours"] = int((~touched).sum())
        un["RH_rows_changed_in_touched_hours"] = int((rh[touched] != base["RH"][touched]).sum())
        un["RH_rows_in_touched_hours"] = int(touched.sum())
        un["csv_roundtrip_RH_exact"] = bool(np.array_equal(rh, x))
        r["checks"] = ck
        r["unchanged"] = un
        r["sha256_csv"] = sha256(f)
        r["sanity_pass"] = all(ck.values()) and all(un[k] for k in ("T", "U", "V", "RH_other_hours",
                                                                     "csv_roundtrip_RH_exact"))
        if r["sanity_pass"]:
            zp = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp)
        os.remove(f)
        r["desc"] = desc
        log(name, "sanity", r["sanity_pass"], "clip", r["clip_RH_total"], "unchanged", json.dumps(un),
            "zip", r.get("sha256_zip"))
        return r

    out = {}
    if mode == "probes":
        for hk in HK:
            for s, sg in SIGN.items():
                name = f"P_RH_h{hk}_{s}"
                out[name] = emit(name, {hk: sg * H},
                                 f"C20dm {sg * H:+.1f} * D_RH,{hk} (RH rows of {hk} UTC only, D broadcast over the test "
                                 f"days, rounded to 3 decimals, RH clipped to [0, 100])")
                rep["zips"] = out
                dump()
    else:
        out["C21"] = emit("C21", lam, "C20dm + sum_h lam_h D_RH,h, lam = "
                          + ", ".join(f"{hk} {lam[hk]:+.4f}" for hk in HK)
                          + " (per-hour RH vertex of the T68 probes; rounded to 3 decimals, RH clipped)")
        rep["zips"] = out
    lines = [f"{k}: {r['desc']} | sanity {r['sanity_pass']} | RH clip {r['clip_RH_total']} | csv sha256 "
             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}" for k, r in out.items()]
    open(f"{OUT}/t68_{mode}.txt", "w").write("\n".join(lines) + "\n")
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in out.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; all sanity", rep["all_sanity_pass"])
    assert rep["all_sanity_pass"]


if __name__ == "__main__":
    main()
