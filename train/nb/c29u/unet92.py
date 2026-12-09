"""T92 copy of train/exp/unet.py (odd/tasks/model-iteration.md T92, S41/S42; train/exp/t92/PREREG.md).  unet.py is not
edited.  T92 adds one opt-in option; without it (or with --l1-epochs 0) this script behaves as unet.py byte for byte
(same val/test outputs, same json except the timing; proven by train/exp/t92/check92.py):
  --l1-epochs N   two-stage loss (LEAP 7th place, T90 on Da): weighted mean |error| of the C-normalised residual for
                  epochs 1..N, then the default MSE (OneCycle schedule, EMA and readout unchanged).  hist rows gain
                  "loss_kind"; "l1_epochs" enters the json args only when N > 0.

Residual U-Net downscaling experiment (runs on GPU; Colab/Kaggle).

Predicts Y - baseline, where baseline is GFS bilinear-interpolated (+ mean bias per hour/cell).
Usage: python train/exp/unet.py --name A --split V1 --lags=-2,-1,0 --target bias
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # T92: train/ (common.py)
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from common import load, score, splits, hours, gfs_to_wrf, lag_index, C

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--split", default="V1", choices=["VM", "V1", "V2", "full"])
p.add_argument("--lags", default="-2,-1,0,1,2")
p.add_argument("--target", default="bias", choices=["bias", "mos", "clim", "none"])
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--width", type=int, default=48)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=1e-2)
p.add_argument("--drop", type=float, default=0.1)
p.add_argument("--noise", type=float, default=0.05)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="out")
p.add_argument("--pseudo", default="", help="npy of pseudo-labels for the held-out samples (val for V1/V2, test for full)")
p.add_argument("--pseudo-weight", type=float, default=1.0)
p.add_argument("--daily", action="store_true", help="add 24 h mean GFS channels")
p.add_argument("--shiftw", type=float, default=0, help="covariate-shift weights: cap of p/(1-p) from a train-vs-target classifier on GFS (0 = off)")
p.add_argument("--shiftbias", action="store_true", help="estimate the hour/cell bias with the covariate-shift weights")
p.add_argument("--rotframe", action="store_true", help="predict the wind residual in the GFS-wind-aligned frame (along/cross), rotate back")
p.add_argument("--metricloss", action="store_true", help="loss = mean_v sqrt(weighted MSE_v), i.e. the official metric")
p.add_argument("--scoredw", type=float, default=1.0, help="weight of the scored hours (00,03,...,21 UTC)")
p.add_argument("--mos-lam", type=float, default=10.0, help="ridge penalty of the per-pixel MOS base")
p.add_argument("--thermo", action="store_true", help="dewpoint-based RH/T adjusted to DEM height (MicroMet/MeteoIO style) as the interpolated GFS")
p.add_argument("--hdiff", action="store_true", help="add DEM minus GFS-box-mean DEM (model altitude error, MeteoSwiss HDIFF)")
p.add_argument("--doury", action="store_true", help="two-step input standardization: per-map anomaly + domain mean/std channels")
p.add_argument("--nolearned", action="store_true", help="disable the free per-pixel learned static embedding")
p.add_argument("--clstm", type=int, default=0, help="hidden size of a ConvLSTM over the GFS lag sequence at 3 km (0 = off; Carhuancho 2025 style)")
p.add_argument("--runctx", action="store_true", help="WRF-run context: GFS at the daily 00 UTC init, mean GFS since init, lead time (WRF restarts daily at 00 UTC)")
p.add_argument("--wind", action="store_true", help="add flow-dependent terrain channels (Le Toumelin 2024)")
p.add_argument("--swa", type=int, default=0, help="T10: after the default OneCycle run, train this many extra epochs at a constant LR and "
               "read out the uniform average of the end-of-epoch weights (SWA, Izmailov 2018; 0 = off)")
p.add_argument("--swa-lr", type=float, default=0.25, help="T10: constant SWA learning rate as a fraction of --lr")
p.add_argument("--ema-extra", default="", help="T10: comma-separated extra EMA decays tracked alongside the default EMA "
               "on the same trajectory; each is scored on validation and its val predictions saved (diagnostic)")
p.add_argument("--light", action="store_true", help="T10: validation runs only: do not save the test predictions and weights")
p.add_argument("--hourembed", type=int, default=0, help="T14: dimension of a learned 24-hour embedding that FiLM-modulates "
               "(zero-initialised scale and shift) the output of every U-Net block (0 = off)")
p.add_argument("--xbias", type=int, default=0, help="T14: cross-fitted bias: split the training days into K contiguous date "
               "blocks; each block's target and bias channel use the hour/cell bias of the other blocks; validation and "
               "test keep the full-training bias (0 = off; needs --target bias)")
p.add_argument("--extra-input", default="", help="T23: npz (train/exp/t23/ridge_oof.py) with P = 4 extra fields (RH, T, U, V) "
               "for every training + test hour (e.g. out-of-fold FBn3 ridge predictions) added as input channels, "
               "standardized per variable with the training rows' mean/std; its 'split' must equal --split (empty = off)")
p.add_argument("--base-npz", default="", help="T31: npz (train/exp/t31/zoo_oof.py) with D = base - interpolated GFS (float16) "
               "for every training + test hour (e.g. the out-of-fold hour-local ridge zoo8); replaces the base (GFS + "
               "bias), so the target is Y - base and the output is base + residual; the inputs (incl. the bias "
               "channel of --target) are unchanged; its 'split' must equal --split (empty = off)")
p.add_argument("--recency-tau", type=float, default=0, help="T44: loss weight of every training sample max(F, "
               "exp(-age / D)) with D = this value and age = days before the context's last training day; the "
               "per-(hour, cell) bias of --target bias (base and bias channel) uses the same weights (0 = off)")
p.add_argument("--recency-floor", type=float, default=0.15, help="T44: floor F of the --recency-tau weights")
p.add_argument("--skip-hours", default="", help="T44: comma-separated UTC hours left out of the loss (their samples are "
               "not training targets); they stay as inputs / lags and in the bias (empty = off)")
p.add_argument("--var-weights", default="", help="T44: 4 fixed loss weights for RH,T,U,V that multiply the per-variable "
               "MSE of the C-normalised residual, normalised to mean 1 (1/r_v gives the metric-aligned 1/(C_v^2 r_v) "
               "on the raw MSE; empty = off)")
p.add_argument("--l1-epochs", type=int, default=0, help="T92: L1 loss for the first N epochs, then the default MSE "
               "(0 = off: unet.py behaviour)")
a = p.parse_args()
assert 0 <= a.l1_epochs <= a.epochs, "--l1-epochs must be in [0, --epochs]"
assert not (a.l1_epochs and (a.metricloss or a.swa)), "T92: --l1-epochs runs without --metricloss and --swa"
assert a.xbias == 0 or (a.xbias > 1 and a.target == "bias"), "--xbias needs K >= 2 and --target bias"
assert not a.base_npz or not (a.xbias or a.thermo), "--base-npz cannot be combined with --xbias or --thermo"
assert a.recency_tau >= 0, "--recency-tau must be >= 0"
assert not a.recency_tau or a.target == "bias", "--recency-tau needs --target bias"
assert 0 <= a.recency_floor <= 1, "--recency-floor must be in [0, 1]"
skip_h = [int(x) for x in a.skip_hours.split(",")] if a.skip_hours else []
assert all(0 <= x < 24 for x in skip_h), "--skip-hours must be UTC hours 0..23"
vw = [float(x) for x in a.var_weights.split(",")] if a.var_weights else []
assert not a.var_weights or (len(vw) == 4 and min(vw) > 0), "--var-weights needs 4 values > 0"
assert not (a.var_weights and a.metricloss), "--var-weights cannot be combined with --metricloss"

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
lags = [int(x) for x in a.lags.split(",")]
t0 = time.time()

# ---------------- data ----------------
d = load()
Xall = np.concatenate([d["Xtr"], d["Xte"]])
tall = np.concatenate([d["ttr"], d["tte"]])
ntr = len(d["ttr"])
Gall = gfs_to_wrf(Xall, d)                        # (N,70,35,4) WRF orientation
from common import interp_matrix
_dem = d["dem"].astype(np.float64)
_gi = np.abs(d["wlat"][:, None] - d["glat"][None]).argmin(1)          # WRF row -> nearest GFS row
_gj = np.abs(d["wlon"][:, None] - d["glon"][None]).argmin(1)
box = np.full((len(d["glat"]), len(d["glon"])), np.nan)
for i in np.unique(_gi):
    for j in np.unique(_gj):
        m = (_gi[:, None] == i) & (_gj[None, :] == j)
        if m.any():
            box[i, j] = _dem[m].mean()
_ok = np.argwhere(~np.isnan(box))
for i, j in np.argwhere(np.isnan(box)):                                # fill outside cells with the nearest filled cell
    k = _ok[np.abs(_ok - [i, j]).sum(1).argmin()]; box[i, j] = box[k[0], k[1]]
dem_gfs = (interp_matrix(d["glat"], d["glon"], d["wlat"], d["wlon"]) @ box.ravel()).reshape(_dem.shape)
hdiff = (_dem - dem_gfs).astype(np.float32)                            # metres; > 0 where terrain is above the GFS-seen terrain
if a.thermo:
    Tc = Gall[..., 1] - 273.15
    es = lambda t: 6.112 * np.exp(17.62 * t / (243.12 + t))
    e = np.clip(Gall[..., 0], 1, 100) / 100 * es(Tc)
    Td = 243.12 * np.log(e / 6.112) / (17.62 - np.log(e / 6.112))
    T2 = Tc - 0.0065 * hdiff
    Td2 = np.minimum(Td - 0.002 * hdiff, T2)
    Gall[..., 0] = np.clip(100 * es(Td2) / es(T2), 0, 100)
    Gall[..., 1] = T2 + 273.15
    print("thermo base applied; hdiff range", float(hdiff.min()), float(hdiff.max()), flush=True)
Ytr = d["Ytr"]
if a.split == "full":
    tr = np.ones(ntr, bool); va = np.zeros(ntr, bool)
else:
    tr, va = splits(d["ttr"])[a.split]
hall = hours(tall)

# lag indices computed separately per period so train never borrows test hours
idx = np.concatenate([lag_index(d["ttr"], lags), lag_index(d["tte"], lags) + ntr])

# covariate-shift weights: how much each training sample looks like the target period (val for V1/V2, test for full)
sw = np.ones(ntr, np.float32)
if a.shiftw > 0:
    from sklearn.linear_model import LogisticRegression
    from sklearn.decomposition import PCA
    Z = Xall.reshape(len(Xall), -1)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
    target = np.where(va)[0] if a.split != "full" else np.arange(ntr, len(tall))
    src = np.where(tr)[0]
    pca = PCA(20, random_state=0).fit(Z[np.concatenate([src, target])])
    hh_all = hours(tall)
    feats_ = np.concatenate([pca.transform(Z), np.sin(2 * np.pi * hh_all / 24)[:, None], np.cos(2 * np.pi * hh_all / 24)[:, None]], 1)
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(feats_[np.concatenate([src, target])],
                                                       np.r_[np.zeros(len(src)), np.ones(len(target))])
    pr = clf.predict_proba(feats_[src])[:, 1]
    w = pr / (1 - pr) * len(src) / len(target)
    w = np.clip(w / w.mean(), 0.1, a.shiftw)
    sw[src] = w / w.mean()
    print("shift weights: mean %.2f max %.2f  top-month share" % (sw[src].mean(), sw[src].max()),
          {m: round(float(sw[src][np.array([int(k[4:6]) for k in d["ttr"][src]]) == m].mean()), 2) for m in range(2, 7)}, flush=True)

rw = None
if a.recency_tau:
    # T44 (opt-in): smooth bounded recency weights per training day (age 0 = the context's last training day)
    import pandas as pd
    _dd = pd.to_datetime([k[:8] for k in d["ttr"]], format="%Y%m%d")
    _age = np.asarray((_dd[tr].max() - _dd).days, np.float64)
    rw = np.maximum(a.recency_floor, np.exp(-np.maximum(_age, 0) / a.recency_tau)).astype(np.float32)
    _wd = rw[tr][np.unique(np.asarray(_dd[tr]), return_index=True)[1]]
    print("recency weights: last training day", _dd[tr].max().date(), "min %.3f mean %.3f" % (rw[tr].min(), rw[tr].mean()),
          "effective days %.1f of %d" % (_wd.sum() ** 2 / (_wd ** 2).sum(), len(_wd)), flush=True)

# baseline (from training split only)
G_tr = Gall[:ntr]
if a.target == "bias":
    _h = hours(d["ttr"]); _w = sw if a.shiftbias else np.ones(ntr, np.float32)
    if rw is not None:
        _w = _w * rw                                # T44: recency-weighted hour/cell bias
    corr = np.stack([np.average((Ytr - G_tr)[tr & (_h == k)], axis=0, weights=_w[tr & (_h == k)]) for k in range(24)])
    base = Gall + corr[hall]
    if a.xbias:
        # T14 (opt-in): block b of training days gets the bias of the other blocks; every other sample keeps `corr`
        _R = Ytr - G_tr
        _days = np.array([k[:8] for k in d["ttr"]])
        blk = np.full(len(tall), a.xbias, np.int64)
        for b_, chunk in enumerate(np.array_split(np.unique(_days[tr]), a.xbias)):
            blk[:ntr][tr & np.isin(_days, chunk)] = b_
        _bt = blk[:ntr]
        corr_all = np.concatenate([np.stack([np.stack([np.average(_R[tr & (_h == k) & (_bt != b_)], axis=0,
                                                                    weights=_w[tr & (_h == k) & (_bt != b_)])
                                                         for k in range(24)]) for b_ in range(a.xbias)]),
                                   corr[None]]).astype(np.float32)                 # (K+1,24,70,35,4)
        base = Gall + corr_all[blk, hall]
        print("xbias blocks", np.bincount(blk[:ntr][tr]).tolist(), "rms(block bias - full bias)",
              np.sqrt(((corr_all[:-1] - corr[None]) ** 2).mean((0, 1, 2, 3))).round(3).tolist(), flush=True)
        del _R
elif a.target == "mos":
    # Per-pixel ridge MOS of the residual Y - G, so the offset scales with the GFS state (not a fixed wet-season mean).
    # Features per variable: its own GFS lags -1,0,+1 (U and V jointly), the hour/cell mean bias, hour harmonics, 1.
    _h = hours(d["ttr"])
    corr = np.stack([(Ytr - G_tr)[tr & (_h == k)].mean(0) for k in range(24)])
    idx3 = np.concatenate([lag_index(d["ttr"], [-1, 0, 1]), lag_index(d["tte"], [-1, 0, 1]) + ntr])
    ang = 2 * np.pi * hall / 24
    harm = np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1).astype(np.float32)
    N_, P_ = len(Gall), Gall.shape[1] * Gall.shape[2]
    base = Gall.copy()
    tr_rows = np.where(tr)[0]
    for v in range(4):
        vs = [v] if v < 2 else [2, 3]
        cols = [Gall[idx3[:, j]][..., k].reshape(N_, P_) for j in range(3) for k in vs]
        cols.append(corr[hall][..., v].reshape(N_, P_))
        cols += [np.broadcast_to(harm[:, i:i + 1], (N_, P_)) for i in range(4)]
        A = np.stack(cols, -1).astype(np.float32)                       # (N,P,F)
        mu_A, sd_A = A[tr_rows].mean(0), A[tr_rows].std(0) + 1e-6
        A = (A - mu_A) / sd_A
        A = np.concatenate([A, np.ones((N_, P_, 1), np.float32)], -1)
        Fd = A.shape[-1]
        R = a.mos_lam * np.eye(Fd, dtype=np.float32); R[-1, -1] = 0
        At = A[tr_rows]
        y = (Ytr - G_tr)[tr_rows][..., v].reshape(len(tr_rows), P_)
        coef = np.linalg.solve(np.einsum("npf,npg->pfg", At, At) + R[None], np.einsum("npf,np->pf", At, y)[..., None])[..., 0]
        base[..., v] += np.einsum("npf,pf->np", A, coef).reshape(Gall.shape[:3])
        del A, At
    print("MOS base fitted", flush=True)
elif a.target == "clim":
    corr = np.stack([Ytr[tr][hours(d["ttr"])[tr] == k].mean(0) for k in range(24)])
    base = corr[hall]
else:
    corr = np.zeros((24,) + Gall.shape[1:], np.float32)
    base = Gall.copy()
base = base.astype(np.float32)
if a.base_npz:
    # T31 (opt-in): the base is the given per-hour fields (Gall is the plain interpolated GFS here: no --thermo)
    _bp = a.base_npz
    if not os.path.exists(_bp):  # e.g. Kaggle dataset mount paths differ between runtimes
        import glob
        _hits = glob.glob(f"/kaggle/input/**/{os.path.basename(_bp)}", recursive=True)
        assert _hits, f"base-npz file not found: {_bp}"
        _bp = _hits[0]
    _bz = np.load(_bp)
    assert str(_bz["split"]) == a.split, ("base-npz was built for split", str(_bz["split"]), "not", a.split)
    assert _bz["D"].shape == (len(tall), 70, 35, 4) and (_bz["t"].astype(str) == tall).all(), "base-npz rows != hours"
    base = (Gall + _bz["D"].astype(np.float32)).astype(np.float32)
    assert np.isfinite(base).all(), "base-npz has non-finite values"
    _sb = score(base[:ntr][tr], Ytr[tr], d["ttr"][tr])
    print("base-npz", _bp, "train rows (scored hours) score", round(_sb[0], 5), _sb[1],
          "held-out", score(base[:ntr][va], Ytr[va], d["ttr"][va])[0] if va.any() else None, flush=True)
    del _bz

mu_g = G_tr[tr].mean((0, 1, 2)); sd_g = G_tr[tr].std((0, 1, 2))
mu_x = Xall[:ntr][tr].mean((0, 1, 2)); sd_x = Xall[:ntr][tr].std((0, 1, 2))
Gn = (Gall - mu_g) / sd_g
Xn = (Xall - mu_x) / sd_x
corr_n = corr / C.astype(np.float32)               # (24,70,35,4)
if a.xbias:
    corr_n = corr_all.reshape((-1,) + corr.shape[1:]) / C.astype(np.float32)   # ((K+1)*24,70,35,4), key blk*24+hour

# static fine-grid channels
dem = d["dem"]
dz = (dem - dem.mean()) / dem.std()
gy, gx = np.gradient(dem / 3000.0)
lap = gaussian_filter(dem, 1) - gaussian_filter(dem, 4)
anom = dem - gaussian_filter(dem, 4.5)             # sub-grid elevation (~27 km smoothing)
LAT, LON = np.meshgrid(d["wlat"], d["wlon"], indexing="ij")
static_list = [dz, gx * 10, gy * 10, lap / lap.std(), anom / anom.std(),
                   (LAT - LAT.mean()) / LAT.std(), (LON - LON.mean()) / LON.std()]
if a.hdiff:
    static_list.append(hdiff / hdiff.std())
static = np.stack(static_list).astype(np.float32)

# grid_sample coordinates of WRF points inside GFS grid (GFS row 0 = north)
glat, glon = d["glat"], d["glon"]
sy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
sx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
GRID = torch.tensor(np.stack([sx, sy], -1)[None], dtype=torch.float32, device=dev)

_gy, _gx = np.gradient(dem.astype(np.float64), 3000.0)
slope = np.arctan(np.hypot(_gx, _gy)).astype(np.float32)
aspect = np.arctan2(-_gx, -_gy).astype(np.float32)
if a.daily:
    idx24 = np.concatenate([lag_index(d["ttr"], list(range(-23, 1))), lag_index(d["tte"], list(range(-23, 1))) + ntr])
    Dg = np.zeros_like(Gn); Dx = np.zeros_like(Xn)
    for j in range(24):
        Dg += Gn[idx24[:, j]] / 24; Dx += Xn[idx24[:, j]] / 24
if a.runctx:
    import pandas as pd
    def run_context(times, offset):
        """Index of the 00 UTC init sample of the same day and the list of samples since init (consecutive, same day)."""
        ts = pd.to_datetime(times, format="%Y%m%d%H")
        pos = {k: i for i, k in enumerate(ts)}
        init = np.empty(len(ts), np.int64); members = []
        for i, k in enumerate(ts):
            day0 = k.normalize()
            j = next((pos[day0 + pd.Timedelta(hours=q)] for q in range(0, k.hour + 1) if day0 + pd.Timedelta(hours=q) in pos), i)
            init[i] = j + offset
            members.append([pos[day0 + pd.Timedelta(hours=q)] + offset for q in range(0, k.hour + 1) if day0 + pd.Timedelta(hours=q) in pos])
        return init, members
    i1, m1 = run_context(d["ttr"], 0); i2, m2 = run_context(d["tte"], ntr)
    init_idx = np.concatenate([i1, i2]); members = m1 + m2
    Rg = np.stack([Gn[m].mean(0) for m in members]).astype(np.float32)       # mean normalized GFS since init (N,70,35,4)
    lead = (hall / 23.0).astype(np.float32)
if a.extra_input:
    # T23 (opt-in): extra fine-grid fields, one row per training + test hour (same order as tall)
    _ep = a.extra_input
    if not os.path.exists(_ep):  # e.g. Kaggle dataset mount paths differ between runtimes
        import glob
        _hits = glob.glob(f"/kaggle/input/**/{os.path.basename(_ep)}", recursive=True)
        assert _hits, f"extra-input file not found: {_ep}"
        _ep = _hits[0]
    _ez = np.load(_ep)
    assert str(_ez["split"]) == a.split, ("extra-input was built for split", str(_ez["split"]), "not", a.split)
    assert _ez["P"].shape == (len(tall), 70, 35, 4) and (_ez["t"].astype(str) == tall).all(), "extra-input rows != hours"
    En = _ez["P"].astype(np.float32)
    mu_e = En[:ntr][tr].mean((0, 1, 2)); sd_e = En[:ntr][tr].std((0, 1, 2))
    En = (En - mu_e) / sd_e
    print("extra input", _ep, "mean", mu_e.round(3).tolist(), "std", sd_e.round(3).tolist(), flush=True)
    del _ez
T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32, device=dev)
Gn_t = T(Gn).permute(0, 3, 1, 2)                   # (N,4,70,35)
Xn_t = T(Xn).permute(0, 3, 1, 2)                   # (N,4,17,13)
base_t = T(base).permute(0, 3, 1, 2)
corr_t = T(corr_n).permute(0, 3, 1, 2)             # (24,4,70,35)
S_t = T(static)[None]
C_t = T(C)[None, :, None, None]
Yfull = np.concatenate([Ytr, np.zeros((len(tall) - ntr,) + Ytr.shape[1:], np.float32)])
pseudo_i = np.array([], dtype=np.int64)
if a.pseudo:
    held = np.where(va)[0] if a.split != "full" else np.arange(ntr, len(tall))
    _pp = a.pseudo
    if not os.path.exists(_pp):  # e.g. Kaggle dataset mount paths differ between runtimes
        import glob
        _hits = glob.glob(f"/kaggle/input/**/{os.path.basename(_pp)}", recursive=True)
        assert _hits, f"pseudo-label file not found: {_pp}"
        _pp = _hits[0]
    Yp = np.load(_pp).astype(np.float32)
    assert Yp.shape[0] == len(held), (Yp.shape, len(held))
    Yfull[held] = Yp
    pseudo_i = held
Y_t = T(Yfull).permute(0, 3, 1, 2)
del Yfull
idx_t = torch.tensor(idx, device=dev)
h_t = torch.tensor(hall, device=dev)
if a.xbias:
    hk_t = torch.tensor(blk * 24 + hall, device=dev)   # T14: row of corr_t for each sample
L = len(lags)
UV_t = T(Gall[..., 2:]).permute(0, 3, 1, 2)           # raw GFS U,V on the WRF grid
slope_t, aspect_t = T(slope)[None], T(aspect)[None]
NW = (4 if a.wind else 0) + (4 if a.daily else 0) + (9 if a.runctx else 0) + (4 if a.extra_input else 0)
NC = (4 if a.daily else 0) + (4 if a.runctx else 0)
if a.runctx:
    Rg_t = T(Rg).permute(0, 3, 1, 2); init_t = torch.tensor(init_idx, device=dev); lead_t = T(lead)
if a.daily:
    Dg_t = T(Dg).permute(0, 3, 1, 2); Dx_t = T(Dx).permute(0, 3, 1, 2)
if a.extra_input:
    En_t = T(En).permute(0, 3, 1, 2); del En


def make_batch(ii, noise=0.0):
    B = len(ii)
    lag_i = idx_t[ii]                              # (B,L)
    g = Gn_t[lag_i].reshape(B, 4 * L, 70, 35)
    if a.doury:
        gm, gs = g.mean((2, 3), keepdim=True), g.std((2, 3), keepdim=True) + 1e-3
        g = torch.cat([(g - gm) / gs, gm.expand(-1, -1, 70, 35), gs.expand(-1, -1, 70, 35)], 1)
    x = Xn_t[lag_i].reshape(B, 4 * L, 17, 13)
    if noise > 0:
        g = g + noise * torch.randn_like(g); x = x + noise * torch.randn_like(x)
    ang = 2 * np.pi * h_t[ii].float() / 24
    hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
    parts = [g, corr_t[(hk_t if a.xbias else h_t)[ii]], S_t.expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)]
    if a.wind:
        uv = UV_t[ii]
        spd = torch.sqrt(uv[:, 0] ** 2 + uv[:, 1] ** 2 + 1e-6)
        wdir = torch.atan2(uv[:, 0], uv[:, 1])
        rel = wdir - aspect_t
        alpha = torch.atan(torch.tan(slope_t) * torch.cos(rel))
        parts.append(torch.stack([spd / 3, alpha * 3, torch.sin(rel) * slope_t * 3, torch.cos(rel) * slope_t * 3], 1))
    if a.daily:
        parts.append(Dg_t[ii])
    cextra = [Dx_t[ii]] if a.daily else []
    if a.runctx:
        parts += [Gn_t[init_t[ii]], Rg_t[ii], lead_t[ii][:, None, None, None].expand(B, 1, 70, 35)]
        cextra.append(Xn_t[init_t[ii]])
    if a.extra_input:
        parts.append(En_t[ii])                     # T23: no input noise, like the bias channel
    fine = torch.cat(parts, 1)
    coarse = torch.cat([x, hh.expand(B, 2, 17, 13)] + cextra, 1)
    return fine, coarse


def to_uv(out, ii):
    """If rotframe, channels 2,3 are along/cross-wind residuals in the GFS wind frame; rotate to U,V."""
    if not a.rotframe:
        return out
    uv = UV_t[ii]
    spd = torch.sqrt(uv[:, 0] ** 2 + uv[:, 1] ** 2 + 1e-6)
    su, sv = uv[:, 0] / spd, uv[:, 1] / spd                 # unit vector along the GFS wind
    ra, rc = out[:, 2], out[:, 3]
    return torch.cat([out[:, :2], (ra * su - rc * sv)[:, None], (ra * sv + rc * su)[:, None]], 1)


# ---------------- model ----------------
class Block(nn.Module):
    def __init__(s, i, o, p):
        super().__init__()
        s.net = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(), nn.Dropout2d(p),
                              nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        s.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x):
        return s.net(x) + s.skip(x)


class ConvLSTM(nn.Module):
    """ConvLSTM over the lag sequence: input (B, 4*L, H, W) lag-major, returns the last hidden state (B, hid, H, W)."""
    def __init__(s, hid):
        super().__init__()
        s.hid = hid
        s.conv = nn.Conv2d(4 + hid, 4 * hid, 3, padding=1)

    def forward(s, seq):
        B, _, H, W = seq.shape
        h = seq.new_zeros(B, s.hid, H, W); c = torch.zeros_like(h)
        for j in range(seq.shape[1] // 4):
            i, f, o, g = torch.chunk(s.conv(torch.cat([seq[:, 4 * j:4 * j + 4], h], 1)), 4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
        return h


class UNet(nn.Module):
    def __init__(s, cfine, ccoarse, w, p, nstatic=8, hid=0, hemb=0):
        super().__init__()
        s.clstm = ConvLSTM(hid) if hid else None
        s.coarse = nn.Sequential(nn.Conv2d(ccoarse, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.learned = nn.Parameter(torch.zeros(1, nstatic, 70, 35))
        c0 = cfine + w + nstatic + hid
        s.e1, s.e2, s.e3 = Block(c0, w, p), Block(w, 2 * w, p), Block(2 * w, 4 * w, p)
        s.mid = Block(4 * w, 8 * w, p)
        s.u3, s.d3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), Block(8 * w, 4 * w, p)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), Block(4 * w, 2 * w, p)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), Block(2 * w, w, p)
        s.head = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)
        s.hemb = None
        if hemb:                                       # T14 (opt-in): created last, so the other weights init as before
            s.hemb = nn.Embedding(24, hemb)
            s.film = nn.ModuleList([nn.Linear(hemb, 2 * c) for c in (w, 2 * w, 4 * w, 8 * w, 4 * w, 2 * w, w)])
            for l_ in s.film:
                nn.init.zeros_(l_.weight); nn.init.zeros_(l_.bias)

    def fm(s, x, k, e):
        """T14: FiLM of block output k by the hour embedding e (identity when off or at init)."""
        if e is None:
            return x
        g, b = s.film[k](e).chunk(2, 1)
        return x * (1 + g[:, :, None, None]) + b[:, :, None, None]

    def forward(s, fine, coarse, hr=None):
        B = fine.shape[0]
        c = F.grid_sample(s.coarse(coarse), GRID.expand(B, -1, -1, -1), align_corners=True)
        extra = [s.clstm(fine[:, :4 * L])] if s.clstm is not None else []
        x = torch.cat([fine, c, s.learned.expand(B, -1, -1, -1)] + extra, 1)
        x = F.pad(x, (0, 5, 0, 2), mode="replicate")          # 70x35 -> 72x40
        if s.hemb is None:
            e1 = s.e1(x); e2 = s.e2(F.max_pool2d(e1, 2)); e3 = s.e3(F.max_pool2d(e2, 2))
            m = s.mid(F.max_pool2d(e3, 2))
            y = s.d3(torch.cat([s.u3(m), e3], 1))
            y = s.d2(torch.cat([s.u2(y), e2], 1))
            y = s.d1(torch.cat([s.u1(y), e1], 1))
            return s.head(y)[:, :, :70, :35]
        e = s.hemb(hr)
        e1 = s.fm(s.e1(x), 0, e); e2 = s.fm(s.e2(F.max_pool2d(e1, 2)), 1, e); e3 = s.fm(s.e3(F.max_pool2d(e2, 2)), 2, e)
        m = s.fm(s.mid(F.max_pool2d(e3, 2)), 3, e)
        y = s.fm(s.d3(torch.cat([s.u3(m), e3], 1)), 4, e)
        y = s.fm(s.d2(torch.cat([s.u2(y), e2], 1)), 5, e)
        y = s.fm(s.d1(torch.cat([s.u1(y), e1], 1)), 6, e)
        return s.head(y)[:, :, :70, :35]


cfine = 4 * L * (3 if a.doury else 1) + 4 + static.shape[0] + 2 + NW
model = UNet(cfine, 4 * L + 2 + NC, a.width, a.drop, hid=a.clstm, hemb=a.hourembed).to(dev)
ema = UNet(cfine, 4 * L + 2 + NC, a.width, a.drop, hid=a.clstm, hemb=a.hourembed).to(dev); ema.load_state_dict(model.state_dict()); ema.eval()
for q in ema.parameters():
    q.requires_grad_(False)
if a.nolearned:
    for net in (model, ema):
        net.learned.requires_grad_(False)
nparams = sum(q.numel() for q in model.parameters())
ema_x = {}
if a.ema_extra:                                    # T10 (opt-in): deepcopy consumes no RNG, so the trajectory is unchanged
    import copy
    ema_x = {float(x): copy.deepcopy(ema) for x in a.ema_extra.split(",")}

tr_i = np.concatenate([np.where(tr)[0], pseudo_i])
wts_t = torch.ones(len(tall), device=dev)
wts_t[:ntr] = torch.tensor(sw, device=dev)                       # covariate-shift weights first
if rw is not None:
    wts_t[:ntr] *= torch.tensor(rw, device=dev)                  # T44: recency weights
wts_t[torch.tensor(pseudo_i, device=dev, dtype=torch.long)] *= a.pseudo_weight   # then pseudo-label weight
if a.scoredw != 1:
    wts_t[torch.tensor(hall % 3 == 0, device=dev)] *= a.scoredw
if skip_h:
    tr_i = tr_i[~np.isin(hall[tr_i], skip_h)]                    # T44: no training targets at these hours
    print("skip-hours", skip_h, "training rows", len(tr_i), flush=True)
vw_t = None
if vw:
    vw_t = torch.tensor(np.array(vw) / np.mean(vw), dtype=torch.float32, device=dev)   # T44: mean 1
    print("var-weights RH,T,U,V", vw_t.cpu().numpy().round(4).tolist(), flush=True)
steps = a.epochs * int(np.ceil(len(tr_i) / a.bs))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)


@torch.no_grad()
def predict(net, ii):
    out = []
    for k in range(0, len(ii), 64):
        b = torch.tensor(ii[k:k + 64], device=dev)
        fine, coarse = make_batch(b)
        r = to_uv(net(fine, coarse, hr=h_t[b]), b) * C_t
        out.append((base_t[b] + r).permute(0, 2, 3, 1).cpu().numpy())
    P = np.concatenate(out)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


va_i = np.where(va)[0]
hist = []
for ep in range(a.epochs):
    model.train()
    perm = np.random.permutation(tr_i)
    tot = 0.0
    for k in range(0, len(perm), a.bs):
        b = torch.tensor(perm[k:k + a.bs], device=dev)
        fine, coarse = make_batch(b, a.noise)
        target = (Y_t[b] - base_t[b]) / C_t
        if a.l1_epochs and ep < a.l1_epochs:      # T92 (opt-in): L1 stage, same weights and averaging as the MSE
            se = (to_uv(model(fine, coarse, hr=h_t[b]), b) - target).abs().mean((2, 3))
        else:
            se = ((to_uv(model(fine, coarse, hr=h_t[b]), b) - target) ** 2).mean((2, 3))   # (B,4), already divided by C
        mse_v = (se * wts_t[b][:, None]).sum(0) / wts_t[b].sum()
        loss = torch.sqrt(mse_v + 1e-6).mean() if a.metricloss else (mse_v * vw_t).mean() if vw else mse_v.mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
            for dx, ex in ema_x.items():
                for pe, pm in zip(ex.parameters(), model.parameters()):
                    pe.mul_(dx).add_(pm.detach(), alpha=1 - dx)
                for be, bm in zip(ex.buffers(), model.buffers()):
                    be.copy_(bm)
        tot += loss.item() * len(b)
    row = {"ep": ep + 1, "loss": tot / len(perm)}
    if a.l1_epochs:                                # T92 (opt-in)
        row["loss_kind"] = "l1" if ep < a.l1_epochs else "mse"
    if len(va_i) and ((ep + 1) % 5 == 0 or ep + 1 == a.epochs):
        row["val"] = score(predict(ema, va_i), Ytr[va_i], d["ttr"][va_i])[0]
    hist.append(row)
    print(json.dumps(row), flush=True)

final = ema                                        # network that is scored and saved (default: the EMA)
swa_info = {}
if ema_x and len(va_i):
    swa_info["ema_extra_val"] = {}
    for dx, ex in ema_x.items():
        Px = predict(ex, va_i)
        swa_info["ema_extra_val"][str(dx)] = score(Px, Ytr[va_i], d["ttr"][va_i])[0]
        np.save(f"{a.out}/{a.name}_ema{dx}_val.npy", Px.astype(np.float16))
    print("EMA_EXTRA", json.dumps(swa_info["ema_extra_val"]), flush=True)
if a.swa:
    # T10 (opt-in): the default run above is untouched; its EMA readout is logged as the paired baseline.
    import copy
    if len(va_i):
        model.eval()
        swa_info["base_val"] = score(predict(ema, va_i), Ytr[va_i], d["ttr"][va_i])[0]
        swa_info["raw_val"] = score(predict(model, va_i), Ytr[va_i], d["ttr"][va_i])[0]
    for g in opt.param_groups:
        g["lr"] = a.lr * a.swa_lr
    swa_net = copy.deepcopy(model).eval()
    for q in swa_net.parameters():
        q.requires_grad_(False)
    for ep in range(a.swa):
        model.train()
        perm = np.random.permutation(tr_i)
        tot = 0.0
        for k in range(0, len(perm), a.bs):
            b = torch.tensor(perm[k:k + a.bs], device=dev)
            fine, coarse = make_batch(b, a.noise)
            target = (Y_t[b] - base_t[b]) / C_t
            se = ((to_uv(model(fine, coarse, hr=h_t[b]), b) - target) ** 2).mean((2, 3))
            mse_v = (se * wts_t[b][:, None]).sum(0) / wts_t[b].sum()
            loss = torch.sqrt(mse_v + 1e-6).mean() if a.metricloss else (mse_v * vw_t).mean() if vw else mse_v.mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tot += loss.item() * len(b)
        with torch.no_grad():                      # uniform running average of the end-of-epoch weights
            for ps, pm in zip(swa_net.parameters(), model.parameters()):
                if ep == 0:
                    ps.copy_(pm.detach())
                else:
                    ps.mul_(ep / (ep + 1)).add_(pm.detach(), alpha=1 / (ep + 1))
            for bs_, bm in zip(swa_net.buffers(), model.buffers()):
                bs_.copy_(bm)
        row = {"ep": a.epochs + ep + 1, "loss": tot / len(perm), "lr": a.lr * a.swa_lr}
        if len(va_i) and ((ep + 1) % 5 == 0 or ep + 1 == a.swa):
            row["val"] = score(predict(ema, va_i), Ytr[va_i], d["ttr"][va_i])[0]
            row["swa_val"] = score(predict(swa_net, va_i), Ytr[va_i], d["ttr"][va_i])[0]
        hist.append(row)
        print(json.dumps(row), flush=True)
    final = swa_net

_args = vars(a).copy()
if not a.l1_epochs:                                # T92: the option enters the json only when used
    _args.pop("l1_epochs")
res = {"name": a.name, "args": _args, "params": nparams, "minutes": (time.time() - t0) / 60, "hist": hist}
res.update(swa_info)
if len(va_i):
    Pva = predict(final, va_i)
    s, r = score(Pva, Ytr[va_i], d["ttr"][va_i])
    res.update(val_score=s, val_rmse={k: float(v) for k, v in r.items()})
    np.save(f"{a.out}/{a.name}_val.npy", Pva.astype(np.float16))
if not a.light:
    Pte = predict(final, np.arange(ntr, len(tall)))
    np.save(f"{a.out}/{a.name}_test.npy", Pte.astype(np.float16))
    torch.save(final.state_dict(), f"{a.out}/{a.name}.pt")
json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=1)
print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", "val_rmse", "params", "minutes")}), flush=True)
