"""T69 addition (1): split-type fingerprint from collinear submitted triples, zero slots (private Kaggle CPU kernel).

For a triple of submitted files on one line, P(w) = P(w1) + (w - w1) Delta, the public RMSE of variable v is exactly
    r_v(w) = sqrt(r_v^2 + 2 (w - w1) A_v + (w - w1)^2 B_v),   B_v = <Delta_v, Delta_v>/N over the PUBLIC rows,
so the curvature of the public score in w depends on which days are public (B_v is computed from the files alone for
any candidate day subset), while A_v (the unknown alignment with the truth) mostly sets the slope.  Statistic: the
second divided difference f of the 3 public scores.  For each candidate subset P we fit the slope with one parameter
(common correlation rho_v = rho, A_v = rho r_v sqrt(B_v); sensitivity: the whole slope in one variable) to the two
observed score differences, and compare the predicted f(P) with the observed f.  r_v (public RMSE per variable) comes
from the T63 probe pairs of C19 (vertex formula, nominal), rescaled so that sum_v r_v/C_v = 4 (1 - S(w1)).
Monte Carlo over the 1e-5 rounding of every score (triple and T63) and over +/-5 % per-variable share noise gives the
spread; the likelihood of each subset is N(f_pred(P) - f_obs; 0, sd) and is averaged over random 10-day subsets and
over the 24 contiguous 10-day windows (chronological family), jointly over both triples.
C19 / C19m / the T63 probes add only a broadcast-over-days direction, whose B_v is the same on every whole-day subset,
so they carry no split information; they are used only for r_v.

  python train/exp/t69/t69_fp.py --out DIR
"""
import argparse, glob, hashlib, json, os, time
import numpy as np
import pandas as pd

VARS = ("RH", "T", "U", "V")
CN = np.array([25.360, 2.0652, 2.6776, 2.0876])
TRIPLES = {   # stem, w, public score, (zip sha256, csv sha256) of train/exp/out/cands (Kaggle datasets unpack zips)
    "C18_Da_share": [("C18a", 0.5, 0.51259, ("7af9ef7824f8b36231b10a9629b7fe808d345699bd2475a4eee81034f28be094",
                                              "d679ae6dc026182e314a43806e5178ef07be654aab1c10951416b9366501d931")),
                     ("C18w7", 0.7, 0.51234, ("890e9ee4c1119014fc830ab1a6ec8c81bb79c58807a508354dc1af488a8a598a",
                                               "424222e1cb223906bf660142b1a1b77f508660be0ea5cdc87421c2db254b21c6")),
                     ("C18w10", 1.0, 0.51128, ("4421685f6ef2b9385bc25f94e7f4a3c7f8498a6336d2952e94dea40fd96bd03a",
                                               "83bde4156f671ddbdbe1ceaba5d6d458ac4cf4abd07fd3810b6f85b86ef684d8"))],
    "C11_ridge_w": [("C11c", 0.15, 0.50006, ("eab2cbc37073af3fb392fd6d49ceaa34038e92960143c1c2f856868adc654259",
                                              "0eabac84386daba8eb0fbc6cf1612cdd5b419ae1f1e916c15108c3fed27c4018")),
                    ("C11b", 0.20, 0.50004, ("6ae23cb01ec1e61bec32010341d7bfd1340f48f17997ece8b2735576e74235fb",
                                              "aa6c0f6d4d5963f072c13caa89e10a5040183ad0139c3b4705d5f06571ec2794")),
                    ("C11a", 0.28, 0.49873, ("acc5b5797ed4dba5de9938f750770f973d5658ec8d4f6e97f228763a389ff298",
                                              "2ae7263e181699aedd31c1f1f9e6e2c2a8f6c7a3434433721e2becaf033c0fee"))]}
T63 = {"s0": 0.51392, "h": 0.3, "RH": (0.51215, 0.51438), "T": (0.51159, 0.51145), "U": (0.51294, 0.51351),
       "V": (0.51371, 0.51255),
       "B": {"RH": 12.139063381288903, "T": 0.3551843066733203, "U": 0.25209389381016056, "V": 0.20551230184023156}}
NPUB, NRAND, NMC, SEED, Q = 10, 2000, 200, 69, 0.5e-5
GRID = np.linspace(-0.995, 0.995, 399)
SYS = (0.0, 0.02, 0.05)
MODELS = ("common_rho", "slope_RH", "slope_T", "slope_U", "slope_V")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find(stem, shas):
    """An attached file whose path mentions `stem` and whose sha256 is the zip's or the csv's."""
    hits = [p for p in sorted(glob.glob("/kaggle/input/**/*", recursive=True))
            if os.path.isfile(p) and stem in p and p.endswith((".zip", ".csv"))]
    for p in hits:
        if sha256(p) in shas:
            return p
    raise AssertionError(f"{stem}: no copy with sha256 {[s[:12] for s in shas]} among {hits}")


def load(path):
    df = pd.read_csv(path).sort_values("id", kind="stable")
    return df["id"].values, df[list(VARS)].values.astype(np.float64)


def t63_r0(sc):
    """Per-variable public RMSE of C19 from the T63 pairs (train/exp/t63/vertex.py, nominal B)."""
    r = np.zeros(4)
    for k, v in enumerate(VARS):
        sp, sm = sc[v]
        dp, dm = -4 * CN[k] * (sp - sc["s0"]), -4 * CN[k] * (sm - sc["s0"])
        r[k] = (2 * T63["h"] ** 2 * T63["B"][v] - dp * dp - dm * dm) / (2 * (dp + dm))
    return r


def divdiff(w, S):
    w1, w2, w3 = w
    return (S[0] / ((w1 - w2) * (w1 - w3)) + S[1] / ((w2 - w1) * (w2 - w3)) + S[2] / ((w3 - w1) * (w3 - w2)))


def predict_f(w, S, r, B):
    """Fit the slope model to the observed differences; returns predicted f for each slope model:
    [common rho, slope only in RH, T, U, V].  r (4,), B (n_sub, 4) -> (n_sub, 5)."""
    w = np.asarray(w)
    dw = w - w[0]                                                             # (3,)
    obs = np.array([S[1] - S[0], S[2] - S[0]])
    out = []
    sB = np.sqrt(B)                                                           # (n, 4)
    for model in range(5):
        # rho per variable on the grid: common (model 0) or only one variable (models 1-4)
        rho = np.zeros((len(GRID), 4))
        if model == 0:
            rho[:] = GRID[:, None]
        else:
            rho[:, model - 1] = GRID
        A = rho[None] * r[None, None] * sB[:, None]                           # (n, g, 4)
        rw = np.sqrt(np.maximum(r[None, None, None] ** 2 + 2 * dw[None, None, :, None] * A[:, :, None]
                                + dw[None, None, :, None] ** 2 * B[:, None, None], 1e-12))     # (n, g, 3, 4)
        Sp = S[0] - 0.25 * ((rw - r) / CN).sum(-1)                            # (n, g, 3)
        err = ((Sp[..., 1:] - S[0] - obs) ** 2).sum(-1)                       # (n, g)
        gi = err.argmin(1)
        Sb = Sp[np.arange(len(B)), gi]                                        # (n, 3)
        out.append(divdiff(w, Sb.T))
    return np.stack(out, 1)


def main(out):
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min] fp", *s, flush=True)
    rng = np.random.default_rng(SEED)
    res = {"settings": dict(NPUB=NPUB, NRAND=NRAND, NMC=NMC, SEED=SEED, share_noise=0.05)}
    data = {}
    ids0 = None
    for tk, items in TRIPLES.items():
        Ps = []
        for name, w, s, sha in items:
            ids, P = load(find(name, sha))
            if ids0 is None:
                ids0 = ids
            assert np.array_equal(ids, ids0), name
            Ps.append(P)
        w = [x[1] for x in items]
        S = [x[2] for x in items]
        lin = Ps[0] + (w[1] - w[0]) / (w[2] - w[0]) * (Ps[2] - Ps[0])
        res_lin = Ps[1] - lin
        Delta = (Ps[2] - Ps[0]) / (w[2] - w[0])
        data[tk] = dict(w=w, S=S, Delta=Delta)
        res[tk] = {"files": [x[0] for x in items], "w": w, "scores": S,
                   "collinearity_max_abs": np.abs(res_lin).max(0).round(4).tolist(),
                   "collinearity_rms": np.sqrt((res_lin ** 2).mean(0)).round(5).tolist(),
                   "Delta_rms": np.sqrt((Delta ** 2).mean(0)).round(4).tolist(),
                   "f_obs": divdiff(w, S)}
        log(tk, json.dumps(res[tk]))
    tstr = np.array([x[:10] for x in ids0])
    hrs = np.array([int(x[8:10]) for x in tstr])
    assert (hrs % 3 == 0).all()
    day = np.array([x[:8] for x in tstr])
    days = sorted(set(day))
    nd = len(days)
    di = np.array([days.index(x) for x in day])
    cnt = np.bincount(di, minlength=nd).astype(float)
    res["test_days"] = {"n": nd, "first": days[0], "last": days[-1], "rows_per_day": sorted(set(cnt.astype(int).tolist()))}
    log("test days", res["test_days"])
    bday = {tk: np.stack([np.bincount(di, weights=d["Delta"][:, v] ** 2, minlength=nd) for v in range(4)], 1)
            for tk, d in data.items()}                                             # (nd, 4) sum of Delta^2 per day
    # ---- candidate subsets
    subs = {"first10": [np.arange(nd) < NPUB], "last10": [np.arange(nd) >= nd - NPUB],
            "windows10": [(np.arange(nd) >= i) & (np.arange(nd) < i + NPUB) for i in range(nd - NPUB + 1)],
            "random10": [np.isin(np.arange(nd), rng.choice(nd, NPUB, replace=False)) for _ in range(NRAND)],
            "first9": [np.arange(nd) < 9], "last9": [np.arange(nd) >= nd - 9],
            "first11": [np.arange(nd) < 11], "last11": [np.arange(nd) >= nd - 11],
            "random9": [np.isin(np.arange(nd), rng.choice(nd, 9, replace=False)) for _ in range(NRAND // 4)],
            "random11": [np.isin(np.arange(nd), rng.choice(nd, 11, replace=False)) for _ in range(NRAND // 4)]}
    # ---- Monte Carlo draws: rounding of every score + per-variable share noise of r
    r_c19 = t63_r0(T63)
    res["r_c19_t63"] = r_c19.round(4).tolist()
    res["r_c19_check_sum_r_over_C"] = [float((r_c19 / CN).sum()), 4 * (1 - T63["s0"])]
    draws = []
    for m in range(NMC):
        sc = {"s0": T63["s0"] + rng.uniform(-Q, Q),
              **{v: (T63[v][0] + rng.uniform(-Q, Q), T63[v][1] + rng.uniform(-Q, Q)) for v in VARS}}
        rc = t63_r0(sc) * (1 + 0.05 * rng.standard_normal(4)) if m else r_c19
        trip = {tk: [s + (rng.uniform(-Q, Q) if m else 0.0) for s in d["S"]] for tk, d in data.items()}
        draws.append((rc, trip))
    out_s = {}
    loglik = {}
    for tk, d in data.items():
        w = d["w"]
        out_s[tk] = {}
        for sk, masks in subs.items():
            M = np.array(masks)                                                    # (ns, nd)
            B = (M.astype(float) @ bday[tk]) / (M.astype(float) @ cnt)[:, None]   # (ns, 4); a csv row = one pixel
            diffs = []                                                             # (NMC, ns, 5) predicted - observed
            nmc = NMC if len(M) <= 24 else 40
            for rc, trip in draws[:nmc]:
                S = trip[tk]
                r = rc * 4 * (1 - S[0]) / (rc / CN).sum()                          # rescale to the triple's base file
                diffs.append(predict_f(w, S, r, B) - divdiff(w, S))
            D = np.array(diffs)
            mean, sd = D[0], D.std(0) + 1e-12                                      # draw 0 = nominal
            for sy in SYS:                                                         # + systematic model error
                sds = np.sqrt(sd ** 2 + (sy * abs(divdiff(w, d["S"]))) ** 2)
                loglik.setdefault(sy, {}).setdefault(sk, {})[tk] = -0.5 * (mean / sds) ** 2 - np.log(sds)
            fp = predict_f(w, d["S"], r_c19 * 4 * (1 - d["S"][0]) / (r_c19 / CN).sum(), B)  # (ns, 5) nominal
            out_s[tk][sk] = {"f_pred_common_rho": {"mean": float(fp[:, 0].mean()), "min": float(fp[:, 0].min()),
                                                   "p05": float(np.percentile(fp[:, 0], 5)),
                                                   "p95": float(np.percentile(fp[:, 0], 95)),
                                                   "max": float(fp[:, 0].max())},
                             "f_pred_model_range_mean": [float(fp.min(1).mean()), float(fp.max(1).mean())],
                             "z_common_rho": {"mean": float((mean[:, 0] / sd[:, 0]).mean()),
                                              "abs_median": float(np.median(np.abs(mean[:, 0] / sd[:, 0])))},
                             "sd_common_rho_mean": float(sd[:, 0].mean()),
                             "B_mean": B.mean(0).round(5).tolist()}
            log(tk, sk, json.dumps(out_s[tk][sk]))
    res["subsets"] = out_s
    # ---- likelihood of each split family: both triples jointly (same public days) and each alone
    lr = {}
    sets = {"joint": list(data), **{tk: [tk] for tk in data}}
    for sy in SYS:
        for setk, tks in sets.items():
            for model, mname in enumerate(MODELS):
                L = {sk: np.exp(sum(loglik[sy][sk][tk][:, model] for tk in tks)) for sk in subs}
                avg = {sk: float(np.mean(v)) for sk, v in L.items()}
                bf = lambda a, b: avg[a] / max(avg[b], 1e-300)
                lr[f"sys{sy}_{setk}_{mname}"] = {
                    "avg_lik": avg, "BF_random10_vs_windows10": bf("random10", "windows10"),
                    "BF_random10_vs_first10": bf("random10", "first10"), "BF_random10_vs_last10": bf("random10", "last10"),
                    "BF_random9_vs_first9": bf("random9", "first9"), "BF_random11_vs_last11": bf("random11", "last11"),
                    "windows_lik": [float(x) for x in L["windows10"]]}
    res["likelihood"] = lr
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(os.path.join(out, "t69_fp.json"), "w"), indent=1, default=float)
    # ---- markdown
    L = ["## Split-type fingerprint (collinear triples)", "",
         "| triple | f_obs | first10 f_pred | last10 f_pred | windows10 f_pred min..max | random10 f_pred p05..p95 | "
         "z first / last / random median |z| |", "|" + "---|" * 7]
    for tk in data:
        s = out_s[tk]
        L.append(f"| {tk} | {res[tk]['f_obs']:+.5f} | {s['first10']['f_pred_common_rho']['mean']:+.5f} | "
                 f"{s['last10']['f_pred_common_rho']['mean']:+.5f} | {s['windows10']['f_pred_common_rho']['min']:+.5f}.."
                 f"{s['windows10']['f_pred_common_rho']['max']:+.5f} | {s['random10']['f_pred_common_rho']['p05']:+.5f}.."
                 f"{s['random10']['f_pred_common_rho']['p95']:+.5f} | {s['first10']['z_common_rho']['mean']:+.2f} / "
                 f"{s['last10']['z_common_rho']['mean']:+.2f} / {s['random10']['z_common_rho']['abs_median']:.2f} |")
    L += ["", "Bayes factors P(scores | random 10-day public) / P(scores | chronological), common-rho slope model "
          "(range over the 5 slope models in brackets); sys = extra systematic model error on f, as a fraction of |f_obs|", "",
          "| sys | triples | BF random vs all 24 windows | vs first10 | vs last10 |", "|---|---|---|---|---|"]
    for sy in SYS:
        for setk in sets:
            row = []
            for key in ("BF_random10_vs_windows10", "BF_random10_vs_first10", "BF_random10_vs_last10"):
                vals = [lr[f"sys{sy}_{setk}_{m}"][key] for m in MODELS]
                row.append(f"{vals[0]:.3g} [{min(vals):.3g}..{max(vals):.3g}]")
            L.append(f"| {sy:.0%} | {setk} | " + " | ".join(row) + " |")
    open(os.path.join(out, "t69_fp.md"), "w").write("\n".join(L) + "\n")
    log("DONE", res["minutes"], "min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    main(ap.parse_args().out)
