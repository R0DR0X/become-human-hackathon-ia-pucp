"""T9 diagnosis (CPU only, no training): where does the V1/VM equal-weight ensemble error live, and which cheap,
fit-on-train-only levers move it.  Uses the saved *_val.npy / *_test.npy of the T8 baseline members.

  .venv/bin/python train/exp/t9_diag.py        # writes train/exp/out/t9/t9_diag.json
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import load, splits, hours, gfs_to_wrf, C, VARS
from t8_eval import BASE, mean_of, fmt, D

OUT = os.path.join(D, "t9")
os.makedirs(OUT, exist_ok=True)
R = {}
r4 = lambda x: float(np.round(x, 5))


def gain(rmse, mse_removed, v):
    """Score gain of an oracle that removes `mse_removed` from variable v (official metric: mean of RMSE_v/C_v)."""
    return (rmse - np.sqrt(max(rmse ** 2 - mse_removed, 0))) / C[v] / 4


d = load()
t, Y = d["ttr"], d["Ytr"]
G = gfs_to_wrf(d["Xtr"], d)
Gte = gfs_to_wrf(d["Xte"], d)
Rr = (Y - G)                                    # raw WRF - interpolated GFS
day = np.array([k[:8] for k in t])
h = hours(t)
dem = d["dem"]
gy, gx = np.gradient(dem, 3000.0)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))

# ---------- 1. periods ----------
R["periods"] = dict(train=[t[0], t[-1], len(t)], test=[d["tte"][0], d["tte"][-1], len(d["tte"])])
for fold in ("V1", "VM"):
    tr, va = splits(t)[fold]
    R["periods"][fold] = dict(train_end=t[tr][-1], val=[t[va][0], t[va][-1]], n_val=int(va.sum()))
gm = lambda X, m: X[m].mean((0, 1, 2))
R["periods"]["gfs_domain_mean"] = {k: dict(zip(VARS, np.round(v, 3).tolist())) for k, v in {
    "May": gm(G, (t >= "2024050100") & (t < "2024060100")), "June": gm(G, t >= "2024060100"),
    "test": Gte.mean((0, 1, 2))}.items()}

# twin ensembles: same configurations trained up to Apr 30 (VM), May 31 (V1), Jun 30 (full); mean test prediction
TW = {"VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"],
      "V1": ["B_lag5_bias", "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1"],
      "full": ["B_lag5_bias_full", "FTH_s0", "FHD_s0", "FDO_s0", "FNL_s0", "FALL_s0"]}
sc_te = hours(d["tte"]) % 3 == 0
twin = {}
for k, names in TW.items():
    m = np.mean([np.load(f"{D}/{n}_test.npy")[sc_te].astype(np.float32).mean((0, 1, 2)) for n in names], 0)
    twin[k] = m
R["twin_test_mean"] = {k: dict(zip(VARS, np.round(v, 3).tolist())) for k, v in twin.items()}

R["folds"] = {}
for fold in ("V1", "VM"):
    tr, va = splits(t)[fold]
    tv, Yv = t[va], Y[va]
    P = mean_of(BASE[fold])
    s0, r0 = fmt(P, Yv, tv)
    F = R["folds"][fold] = dict(baseline=r4(s0), r=r0)
    sm = hours(tv) % 3 == 0
    e = (P[sm] - Yv[sm]).astype(np.float64)                       # (n,70,35,4) scored hours only
    hv, dv = hours(tv)[sm], np.array([k[:8] for k in tv[sm]])
    udays = np.unique(dv)

    # ---------- 2. MSE decomposition ----------
    mse = (e ** 2).mean((0, 1, 2)); rmse = np.sqrt(mse)
    m = e.mean((0, 1, 2))
    bph = np.stack([e[hv == k].mean(0) for k in range(0, 24, 3)])            # (8,70,35,4)
    r1 = e - bph[hv // 3]
    dd = np.stack([r1[dv == u].mean((0, 1, 2)) for u in udays])            # per-day domain offset (ndays,4)
    di = np.searchsorted(udays, dv)
    r2 = r1 - dd[di][:, None, None, :]
    ts_off = r1.mean((1, 2))                                                 # per-timestamp domain offset
    r2t = r1 - ts_off[:, None, None, :]
    dp = np.stack([r1[dv == u].mean(0) for u in udays])                      # per-day per-pixel offset
    r2p = r1 - dp[di]
    comp = dict(a=m ** 2, b=mse - (r1 ** 2).mean((0, 1, 2)) - m ** 2,
                c=(r1 ** 2).mean((0, 1, 2)) - (r2 ** 2).mean((0, 1, 2)), d=(r2 ** 2).mean((0, 1, 2)))
    extra = dict(c_timestamp=(r1 ** 2).mean((0, 1, 2)) - (r2t ** 2).mean((0, 1, 2)),
                 c_day_pixel=(r1 ** 2).mean((0, 1, 2)) - (r2p ** 2).mean((0, 1, 2)))
    dec = {}
    for v, name in enumerate(VARS):
        cum, row = 0.0, {}
        for k in ("a", "b", "c"):
            g_before = gain(rmse[v], cum, v); cum += comp[k][v]
            row[k] = dict(share=r4(comp[k][v] / mse[v]), gain=r4(gain(rmse[v], cum, v) - g_before))
        row["d_share"] = r4(comp["d"][v] / mse[v])
        row["mean_bias"] = r4(m[v]); row["rmse"] = r4(rmse[v])
        for k, x in extra.items():
            row[k] = dict(share=r4(x[v] / mse[v]), gain_after_ab=r4(gain(rmse[v], comp["a"][v] + comp["b"][v] + x[v], v)
                                                                    - gain(rmse[v], comp["a"][v] + comp["b"][v], v)))
        dec[name] = row
    tot = {k: r4(sum(dec[v][k]["gain"] for v in VARS)) for k in ("a", "b", "c")}
    tot.update({k: r4(sum(dec[v][k]["gain_after_ab"] for v in VARS)) for k in extra})
    F["decomp"] = dec; F["decomp_total_gain"] = tot
    # honest (b): per-(pixel,hour) bias fitted on alternate days of the fold, applied to the other half (removes the
    # sampling-noise part of the in-sample oracle; still uses same-month labels, so it is an upper bound for test)
    half = (np.searchsorted(udays, dv) % 2)
    ecf = e.copy()
    for hh_ in (0, 1):
        b_ = np.stack([e[(hv == k) & (half != hh_)].mean(0) for k in range(0, 24, 3)])
        ecf[half == hh_] -= b_[hv[half == hh_] // 3]
    rcf = np.sqrt((ecf ** 2).mean((0, 1, 2)))
    F["b_crossfit_gain"] = dict(zip(VARS + ["total"], [r4(x) for x in ((rmse - rcf) / C / 4).tolist()]
                                    + [r4(((rmse - rcf) / C / 4).sum())]))

    # ---------- 3. drift ----------
    wk = (di // 7)
    F["weekly_bias"] = {f"w{w}": dict(zip(VARS, np.round(dd_w, 3).tolist())) for w, dd_w in
                        ((w, e[wk == w].mean((0, 1, 2))) for w in np.unique(wk))}
    F["weekly_r"] = {f"w{w}": dict(zip(VARS, np.round(np.sqrt((e[wk == w] ** 2).mean((0, 1, 2))) / C, 3).tolist()))
                     for w in np.unique(wk)}
    trd = np.unique(day[tr])
    corr_full = np.stack([Rr[tr & (h == k)].mean(0) for k in range(24)])      # the U-Net base offset
    # raw anomaly vs the base offset in the fold itself (what the network has to learn beyond its base)
    anom_fold = (Rr[va] - corr_full[h[va]]).mean((0, 1, 2))
    F["raw_anom_fold"] = dict(zip(VARS, np.round(anom_fold, 3).tolist()))
    pred = {}
    for k in (7, 14, 30):
        last = tr & np.isin(day, trd[-k:])
        corr_k = np.stack([Rr[last & (h == q)].mean(0) for q in range(24)])
        delta = corr_k - corr_full                                           # (24,70,35,4)
        dsc = delta[0::3]                                                    # scored hours
        pred[k] = delta
        F.setdefault("endbias_vs_fold", {})[f"k{k}"] = {
            v: dict(endbias_domain=r4(dsc[..., i].mean()), fold_bias=r4(m[i]),
                    corr_pixhour=r4(np.corrcoef(dsc[..., i].ravel(), bph[..., i].ravel())[0, 1]),
                    slope_pixhour=r4(np.polyfit(dsc[..., i].ravel(), bph[..., i].ravel(), 1)[0]))
            for i, v in enumerate(VARS)}
    # raw anomaly, weekly over the whole training period (domain mean, all hours)
    if fold == "V1":
        an = Rr - corr_full[h]
        wkall = np.array([(np.datetime64(f"{k[:4]}-{k[4:6]}-{k[6:8]}") - np.datetime64("2024-02-18")).astype(int) // 14
                          for k in t])
        R["raw_anom_biweekly_vsV1base"] = {
            f"{t[wkall == w][0][:8]}": dict(zip(VARS, np.round(an[wkall == w].mean((0, 1, 2)), 3).tolist()))
            for w in np.unique(wkall)}
        del an

    # ---------- 4. concentration ----------
    pe = ((e ** 2).mean(0) / C ** 2)                                         # (70,35,4) normalized per pixel
    pt = pe.sum(-1)
    q = np.quantile(pt, 0.9); top = pt >= q
    F["pixels"] = dict(top10_share=r4(pt[top].sum() / pt.sum()),
                       top10_share_per_var={v: r4(pe[..., i][pe[..., i] >= np.quantile(pe[..., i], .9)].sum()
                                                  / pe[..., i].sum()) for i, v in enumerate(VARS)},
                       dem_top=r4(dem[top].mean()), dem_rest=r4(dem[~top].mean()),
                       slope_top=r4(slope[top].mean()), slope_rest=r4(slope[~top].mean()),
                       lowland_lt500m_top=r4((dem[top] < 500).mean()), lowland_lt500m_all=r4((dem < 500).mean()),
                       west_half_top=r4((np.indices(dem.shape)[1][top] < 17).mean()),
                       corr_err_dem={v: r4(np.corrcoef(pe[..., i].ravel(), dem.ravel())[0, 1]) for i, v in enumerate(VARS)},
                       corr_err_slope={v: r4(np.corrcoef(pe[..., i].ravel(), slope.ravel())[0, 1]) for i, v in enumerate(VARS)})
    de = np.stack([(e[dv == u] ** 2).mean((0, 1, 2)) for u in udays]) / C ** 2       # (ndays,4)
    dt = de.sum(1)
    o = np.argsort(-dt); nw = max(1, int(round(0.1 * len(udays))))
    gdv = G[va][sm]
    ws = np.hypot(gdv[..., 2], gdv[..., 3])
    gday = np.stack([np.r_[gdv[dv == u].mean((0, 1, 2)), ws[dv == u].mean()] for u in udays])   # RH,T,U,V,speed
    z = (gday - gday.mean(0)) / gday.std(0)
    F["days"] = dict(worst10_share=r4(dt[o[:nw]].sum() / dt.sum()), n_days=len(udays),
                     worst10_share_per_var={v: r4(np.sort(de[:, i])[::-1][:nw].sum() / de[:, i].sum()) for i, v in enumerate(VARS)},
                     worst=[dict(day=udays[j], err=r4(dt[j] / dt.mean()),
                                 gfs_z=dict(zip(["RH", "T", "U", "V", "spd"], np.round(z[j], 2).tolist())),
                                 day_bias=dict(zip(VARS, np.round(dd[j], 2).tolist()))) for j in o[:nw]],
                     corr_dayerr_gfs={k: r4(np.corrcoef(dt, gday[:, i])[0, 1]) for i, k in enumerate(["RH", "T", "U", "V", "spd"])})

    # ---------- 5. cheap levers (fitted on the fold's training period only) ----------
    L = F["levers"] = {}
    hva, dva = hours(tv), np.array([k[:8] for k in tv])
    def ev(Pn, key):
        Pn = Pn.copy(); Pn[..., 0] = np.clip(Pn[..., 0], 0, 100)
        s, r = fmt(Pn, Yv, tv); L[key] = dict(delta=r4(s - s0), r=r)
    for k, delta in pred.items():
        for s_ in (0.5, 1.0):
            ev(P + s_ * delta[hva], f"lastk{k}_pixhour_x{s_}")
        ev(P + delta.mean((1, 2))[hva][:, None, None, :], f"lastk{k}_domainhour")
        ev(P + delta.mean((0, 1, 2)), f"lastk{k}_domain")
        for i, v in enumerate(VARS):                                    # per-variable view of the domain version
            Pn = P.copy(); Pn[..., i] += delta[..., i].mean(); ev(Pn, f"lastk{k}_domain_{v}only")
    # linear trend of the raw daily anomaly (domain mean) over the last N training days, extrapolated
    an_d = np.stack([(Rr[tr & (day == u)] - corr_full[h[tr & (day == u)]]).mean((0, 1, 2)) for u in trd])
    dnum = lambda u: (np.datetime64(f"{u[:4]}-{u[4:6]}-{u[6:8]}") - np.datetime64("2024-01-01")).astype(int)
    xtr = np.array([dnum(u) for u in trd]); xva = np.array([dnum(u) for u in dva])
    for N in (30, 60):
        cf = [np.polyfit(xtr[-N:], an_d[-N:, i], 1) for i in range(4)]
        off = np.stack([np.polyval(c, xva) for c in cf], 1).astype(np.float32)
        ev(P + off[:, None, None, :], f"trend{N}")
        F.setdefault("trend_slope_per_30d", {})[f"N{N}"] = dict(zip(VARS, [r4(c[0] * 30) for c in cf]))
    R["folds"][fold]["_bph"] = bph            # kept in memory for the VM->V1 persistence check (not saved)

# persistence of the out-of-sample (pixel, hour) bias from VM (May) to V1 (June), and V1-only recalibration from May
bvm, bv1 = R["folds"]["VM"].pop("_bph"), R["folds"]["V1"].pop("_bph")
R["persist_VM_to_V1"] = {v: dict(corr_pixhour=r4(np.corrcoef(bvm[..., i].ravel(), bv1[..., i].ravel())[0, 1]),
                                 corr_pixel=r4(np.corrcoef(bvm[..., i].mean(0).ravel(), bv1[..., i].mean(0).ravel())[0, 1]))
                         for i, v in enumerate(VARS)}
tr, va = splits(t)["V1"]; tv, Yv = t[va], Y[va]
P = mean_of(BASE["V1"]); s0 = fmt(P, Yv, tv)[0]
vmv = splits(t)["VM"][1]
Pm = mean_of(BASE["VM"])                     # VM members' predictions of May = out-of-sample on V1's training data
em = Pm - Y[vmv]
hm, hva = hours(t[vmv]), hours(tv)
bias_m = np.stack([em[hm == k].mean(0) for k in range(24)])
Lv = R["folds"]["V1"]["levers"]
for s_ in (0.5, 1.0):
    for key, corr in (("pixhour", bias_m[hva]), ("domain", em.mean((0, 1, 2)))):
        Pn = P - s_ * corr; Pn[..., 0] = np.clip(Pn[..., 0], 0, 100)
        s, r = fmt(Pn, Yv, tv); Lv[f"MayOOSbias_{key}_x{s_}"] = dict(delta=r4(s - s0), r=r)
# per-pixel linear recalibration Y = a + b*P (hours pooled), fitted on May out-of-sample predictions, applied to June
Pf, Yf = Pm.astype(np.float64), Y[vmv].astype(np.float64)
mp, my = Pf.mean(0), Yf.mean(0)
b = ((Pf - mp) * (Yf - my)).sum(0) / ((Pf - mp) ** 2).sum(0)
for shrink in (0.5, 1.0):
    bb = 1 + shrink * (b - 1)
    Pn = (my + bb * (P - mp)).astype(np.float32)          # = a + b*P with a, b from May
    Pn[..., 0] = np.clip(Pn[..., 0], 0, 100)
    s, r = fmt(Pn, Yv, tv); Lv[f"MayLinRecal_slope_shrink{shrink}"] = dict(delta=r4(s - s0), r=r)
R["MayLinRecal_slope_median"] = dict(zip(VARS, np.round(np.median(b.reshape(-1, 4), 0), 3).tolist()))

with open(f"{OUT}/t9_diag.json", "w") as f:
    json.dump(R, f, indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
