"""T55 (S29, L97): two GPU levers on the Da net.  A copy of train/exp/t46/dualnet.py (which is NOT edited) restricted to
Da's settings (--single-head: one output head, all 24 hours in the loss, 00 UTC from the model) with two modes.

Shared Da pipeline (verbatim from dualnet.py): fine branch = interpolated GFS lags -2..+2 on the 70x35 WRF grid, the
per-(hour, cell) bias channel, 7 static terrain channels, hour harmonics, 3-layer coarse stem grid-sampled at the input,
8 learned static maps; coarse branch = the full 17x13 GFS (+ divergence, vorticity, dew point per lag) through the
narrow encoder injected at the bottleneck and the first decoder level.  Target (Y - (input interpolated + hour bias))/C.
AdamW (wd 1e-2), OneCycle (pct 0.15) lr 1e-3, batch 32, input noise 0.05, dropout 0.1, grad clip 1, EMA 0.999 readout.

--mode spec  (lever b, per-variable group fine-tune, LEAP 2nd place):
  1. Da trained jointly for 40 epochs exactly as dualnet.py --single-head; the EMA weights are snapshotted after epoch
     --clone-ep (35).  The epoch-40 EMA readout is written as the MATCHED Da baseline  T55Da_<fold>_s<seed>.
  2. Three clones of the epoch-35 EMA weights (model and EMA both start there; fresh AdamW) are fine-tuned for
     --spec-epochs (5) at --ft-lr (1e-4, cosine to 0; the OneCycle lr at epoch 35 is ~5e-5) with EMA --ft-ema (0.99),
     loss restricted to RH, T or U+V, plus --diff-w (0.5) x the MSE of the x and y finite differences of the error
     (prediction - target, i.e. dx/dy of prediction vs target), over the same variables.
     Each variable is read from its specialist:  T55G_<fold>_s<seed>.
  3. Diagnostic control (not a lever): one joint clone fine-tuned the same way on all four variables  T55J_*.
  --spec-continue (variant b2, bh-t55b): instead of step 2's restart, every clone resumes Da's own epoch-35 state
     (raw weights, EMA 0.999, AdamW state and the OneCycle tail ~5e-5 -> 0) and runs epochs 36..40 with the restricted
     loss + difference loss, so a specialist differs from Da only in the loss of its last 5 epochs.
--mode pf  (lever a, perfect-framework pretraining, Kendon 2025 / Miralles 2022):
  1. Coarse WRF: every WRF pixel is assigned to the GFS cell with the nearest centre; cells holding >= 50 % of the
     median pixel count are 'covered' and get the box mean of the WRF targets; uncovered (margin) cells get the GFS value
     plus that row's mean (box - GFS) offset over the covered cells.  Only the fold's training rows use their WRF; every
     other row (validation, test; reached only as lags at the fold edge) is GFS + the mean training offset.  The coarse
     field then goes through EXACTLY the GFS input path (common.gfs_to_wrf, derived_fields, the GFS normalisation).
     Augmentation: 4 copies drawn at random per sample: clean, Gaussian blur (sigma 0.7 cells), additive iid Gaussian
     noise (0.2 x the per-variable sd of coarse WRF - GFS over covered cells), blur + noise (new draw).
     The hour bias channel and base use the coarse-WRF bias (mean Y - interpolated coarse WRF per hour and pixel).
  2. Pretrain --pre-epochs (18) on coarse WRF (+ static + hour) -> WRF, OneCycle lr --lr.
  3. Oracle: the pretrained EMA net fed the TRUE (clean) coarse WRF of the validation rows -> oracle_val_score; also the
     zero-shot score of the same net fed GFS.
  4. Fine-tune --ft-epochs (22) on GFS -> WRF from the pretrained EMA weights, OneCycle lr --lr / 3: T55PF_<fold>_s<seed>.
  Total 40 epochs = the Da budget.
  --pf-ema-fresh (variant a2, bh-t55b): the fine-tune readout is a bias-corrected EMA (0.999) of the fine-tune weights
     only (accumulator started at zero, divided by 1 - 0.999^t), so no pretrained-only weights leak into the readout.

Outputs (validation only; no test predictions, no weights; T55 trains no full-data member):
  <out>/T55<slot>_<fold>_s<seed>_val_scored.npy (float16, scored validation hours, RH clipped) and .json
  python train/exp/t55/dualnet55.py --mode spec --split V1 --seed 0 --out out
  python train/exp/t55/dualnet55.py --mode pf   --split VM --seed 1 --out out
Smoke: --max-train 96 --epochs 2 --clone-ep 1 --spec-epochs 1 --pre-epochs 1 --ft-epochs 1
"""
import argparse, copy, hashlib, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from common import load, score, splits, hours, gfs_to_wrf, lag_index, C

GROUPS = {"RH": (0,), "T": (1,), "UV": (2, 3)}
BLUR_SIGMA, NOISE_FRAC, MIN_COVER = 0.7, 0.2, 0.5


# ---------------------------------------------------------------- verbatim from train/exp/t46/dualnet.py
def derived_fields(X, glat, glon):
    """(N,17,13,4) RH %, T K, U, V m/s on the GFS grid (row 0 = north) -> (N,17,13,3): divergence and relative
    vorticity (1e-5 s-1, centred differences, one-sided at the edges), dew point (K, Magnus as unet.py --thermo)."""
    R = 6.371e6
    lat = np.deg2rad(np.asarray(glat, np.float64)); lon = np.deg2rad(np.asarray(glon, np.float64))
    U, V = X[..., 2].astype(np.float64), X[..., 3].astype(np.float64)
    coslat = np.cos(lat)[None, :, None]
    dx = lambda f: np.gradient(f, lon, axis=2) / (R * coslat)       # d/d(east distance)
    dy = lambda f: np.gradient(f, lat, axis=1) / R                  # d/d(north distance); glat descending is handled
    div = dx(U) + dy(V)
    vort = dx(V) - dy(U)
    Tc = X[..., 1].astype(np.float64) - 273.15
    es = 6.112 * np.exp(17.62 * Tc / (243.12 + Tc))
    e = np.clip(X[..., 0], 1, 100) / 100 * es
    g = np.log(e / 6.112)
    Td = 243.12 * g / (17.62 - g) + 273.15
    return np.stack([div * 1e5, vort * 1e5, Td], -1).astype(np.float32)


def make_grid(glat, glon, wlat, wlon, dev):
    """grid_sample coordinates (1,70,35,2) of WRF points inside the GFS grid, as unet.py / fam_a.py."""
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    sy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    sx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    return torch.tensor(np.stack([sx, sy], -1)[None], dtype=torch.float32, device=dev)


class Block(nn.Module):                          # verbatim from train/exp/unet.py
    def __init__(s, i, o, p):
        super().__init__()
        s.net = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(), nn.Dropout2d(p),
                              nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        s.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x):
        return s.net(x) + s.skip(x)


class CoarseEncoder(nn.Module):
    """Narrow encoder over the full 17x13 GFS grid with a whole-grid receptive field."""
    def __init__(s, cin, wc=48, cout=32, w2=64):
        super().__init__()
        cv = lambda i, o, st=1: nn.Conv2d(i, o, 3, stride=st, padding=1)
        gn = lambda c: nn.GroupNorm(8, c)
        s.s1 = nn.Sequential(cv(cin, wc), gn(wc), nn.GELU(), cv(wc, wc), gn(wc), nn.GELU())              # 17x13
        s.s2 = nn.Sequential(cv(wc, w2, 2), gn(w2), nn.GELU(), cv(w2, w2), gn(w2), nn.GELU())            # 9x7
        s.s3 = nn.Sequential(cv(w2, w2, 2), gn(w2), nn.GELU(), cv(w2, w2), gn(w2), nn.GELU())            # 5x4
        s.glob = nn.Sequential(nn.Linear(w2, w2), nn.GELU())
        s.up2 = nn.Sequential(cv(2 * w2, w2), gn(w2), nn.GELU())
        s.up1 = nn.Sequential(cv(w2 + wc, wc), gn(wc), nn.GELU())
        s.out = nn.Conv2d(wc, cout, 1)

    def forward(s, x):
        a = s.s1(x); b = s.s2(a); c = s.s3(b)
        c = c + s.glob(c.mean((2, 3)))[:, :, None, None]
        u = s.up2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
        u = s.up1(torch.cat([F.interpolate(u, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1))
        return s.out(u)


class DualNet(nn.Module):
    """unet.py's UNet (default path) + the coarse encoder injected at the bottleneck and the first decoder level +
    one 1x1 head per scored hour 03..21 UTC (T55: always one head, as --single-head)."""
    def __init__(s, cfine, ccoarse, cdual, w, p, grid, nstatic=8, wc=48, cc=32, nheads=1):
        super().__init__()
        s.register_buffer("grid", grid, persistent=False)
        s.coarse = nn.Sequential(nn.Conv2d(ccoarse, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.learned = nn.Parameter(torch.zeros(1, nstatic, 70, 35))
        c0 = cfine + w + nstatic
        s.e1, s.e2, s.e3 = Block(c0, w, p), Block(w, 2 * w, p), Block(2 * w, 4 * w, p)
        s.cenc = CoarseEncoder(cdual, wc, cc)
        s.cdrop = nn.Dropout2d(p)
        s.mid = Block(4 * w + cc, 8 * w, p)
        s.u3, s.d3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), Block(8 * w + cc, 4 * w, p)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), Block(4 * w, 2 * w, p)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), Block(2 * w, w, p)
        s.nheads = nheads
        s.heads = nn.Conv2d(w, 4 * nheads, 1)
        nn.init.zeros_(s.heads.weight); nn.init.zeros_(s.heads.bias)

    def forward(s, fine, coarse, dual, head):
        B = fine.shape[0]
        g = s.grid.expand(B, -1, -1, -1)
        c = F.grid_sample(s.coarse(coarse), g, align_corners=True)
        x = torch.cat([fine, c, s.learned.expand(B, -1, -1, -1)], 1)
        x = F.pad(x, (0, 5, 0, 2), mode="replicate")                         # 70x35 -> 72x40
        z = F.grid_sample(s.cdrop(s.cenc(dual)), g, align_corners=True)     # (B,cc,70,35)
        z = F.pad(z, (0, 5, 0, 2), mode="replicate")
        z4, z8 = F.avg_pool2d(z, 4), F.avg_pool2d(z, 8)                      # 18x10, 9x5
        e1 = s.e1(x); e2 = s.e2(F.max_pool2d(e1, 2)); e3 = s.e3(F.max_pool2d(e2, 2))
        m = s.mid(torch.cat([F.max_pool2d(e3, 2), z8], 1))
        y = s.d3(torch.cat([s.u3(m), e3, z4], 1))
        y = s.d2(torch.cat([s.u2(y), e2], 1))
        y = s.d1(torch.cat([s.u1(y), e1], 1))
        o = s.heads(y)[:, :, :70, :35].reshape(B, s.nheads, 4, 70, 35)
        return o[torch.arange(B, device=o.device), head]


# ---------------------------------------------------------------- T55: coarse WRF (lever a)
def coarse_operator(glat, glon, wlat, wlon, min_cover=MIN_COVER):
    """Box-average matrix A (17*13, 70*35): WRF pixel -> GFS cell with the nearest centre.  Cells with fewer than
    min_cover x the median pixel count of non-empty cells are not covered (zero rows).  Returns A, covered (221,), counts."""
    iy = np.abs(np.asarray(wlat, float)[:, None] - np.asarray(glat, float)[None]).argmin(1)     # (70,)
    ix = np.abs(np.asarray(wlon, float)[:, None] - np.asarray(glon, float)[None]).argmin(1)     # (35,)
    cell = (iy[:, None] * len(glon) + ix[None, :]).ravel()          # WRF pixels in (lat, lon) row-major order
    cnt = np.bincount(cell, minlength=len(glat) * len(glon))
    cov = cnt >= min_cover * np.median(cnt[cnt > 0])
    A = np.zeros((len(glat) * len(glon), len(cell)), np.float32)
    for p, c in enumerate(cell):
        if cov[c]:
            A[c, p] = 1.0 / cnt[c]
    return A, cov, cnt


def coarse_wrf(Y, Xg, A, cov):
    """Y (n,70,35,4) -> (n,17,13,4): box means on covered cells; uncovered cells = GFS + the row's mean (box - GFS)
    offset over the covered cells (per variable)."""
    n = len(Y)
    out = np.empty(Xg.shape, np.float32)
    for k in range(0, n, 256):                                      # chunks: bounded memory
        y = Y[k:k + 256].reshape(-1, Y.shape[1] * Y.shape[2], 4).astype(np.float64)
        box = np.einsum("cp,npv->ncv", A.astype(np.float64), y)
        xg = Xg[k:k + 256].reshape(len(y), -1, 4).astype(np.float64)
        off = (box[:, cov] - xg[:, cov]).mean(1, keepdims=True)
        out[k:k + 256] = np.where(cov[None, :, None], box, xg + off).reshape((len(y),) + Xg.shape[1:])
    return out


def dig(x):
    x = x.detach().cpu().contiguous().numpy() if torch.is_tensor(x) else np.ascontiguousarray(x)
    return hashlib.sha256(x.tobytes()).hexdigest()[:16] + str(tuple(x.shape))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["spec", "pf"])
    p.add_argument("--split", default="V1", choices=["VM", "V1"])
    p.add_argument("--lags", default="-2,-1,0,1,2")
    p.add_argument("--epochs", type=int, default=40, help="spec: joint Da epochs")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--wc", type=int, default=48)
    p.add_argument("--cc", type=int, default=32)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out")
    p.add_argument("--max-train", type=int, default=0, help="smoke test only: the first N loss rows")
    # lever b
    p.add_argument("--clone-ep", type=int, default=35)
    p.add_argument("--spec-epochs", type=int, default=5)
    p.add_argument("--ft-lr", type=float, default=1e-4)
    p.add_argument("--ft-ema", type=float, default=0.99)
    p.add_argument("--diff-w", type=float, default=0.5)
    p.add_argument("--no-joint", action="store_true", help="skip the joint fine-tune control")
    p.add_argument("--spec-continue", action="store_true", help="b2: clones resume Da's epoch-35 state (see doc)")
    p.add_argument("--pf-ema-fresh", action="store_true", help="a2: bias-corrected fresh EMA in the fine-tune")
    # lever a
    p.add_argument("--pre-epochs", type=int, default=18)
    p.add_argument("--ft-epochs", type=int, default=22)
    p.add_argument("--ft-lr-div", type=float, default=3.0)
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    lags = [int(x) for x in a.lags.split(",")]
    L = len(lags)
    t0 = time.time()
    fold = a.split.lower()

    # ---------------- data: dualnet.py / unet.py default path ----------------
    d = load()
    Xall = np.concatenate([d["Xtr"], d["Xte"]])
    tall = np.concatenate([d["ttr"], d["tte"]])
    ntr = len(d["ttr"])
    Gall = gfs_to_wrf(Xall, d)
    Ytr = d["Ytr"]
    tr, va = splits(d["ttr"])[a.split]
    hall = hours(tall)
    idx = np.concatenate([lag_index(d["ttr"], lags), lag_index(d["tte"], lags) + ntr])
    G_tr = Gall[:ntr]
    _h = hours(d["ttr"])

    def hour_bias(G):
        return np.stack([(Ytr - G[:ntr])[tr & (_h == k)].mean(0) for k in range(24)]).astype(np.float32)

    corr = hour_bias(Gall)
    mu_g = G_tr[tr].mean((0, 1, 2)); sd_g = G_tr[tr].std((0, 1, 2))
    mu_x = Xall[:ntr][tr].mean((0, 1, 2)); sd_x = Xall[:ntr][tr].std((0, 1, 2))
    dem = d["dem"]
    dz = (dem - dem.mean()) / dem.std()
    gy, gx = np.gradient(dem / 3000.0)
    lap = gaussian_filter(dem, 1) - gaussian_filter(dem, 4)
    anom = dem - gaussian_filter(dem, 4.5)
    LAT, LON = np.meshgrid(d["wlat"], d["wlon"], indexing="ij")
    static = np.stack([dz, gx * 10, gy * 10, lap / lap.std(), anom / anom.std(),
                       (LAT - LAT.mean()) / LAT.std(), (LON - LON.mean()) / LON.std()]).astype(np.float32)
    GRID = make_grid(d["glat"], d["glon"], d["wlat"], d["wlon"], dev)
    Dall = derived_fields(Xall, d["glat"], d["glon"])
    mu_d = Dall[:ntr][tr].mean((0, 1, 2)); sd_d = Dall[:ntr][tr].std((0, 1, 2))

    T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32, device=dev)
    C_t = T(C)[None, :, None, None]
    MU_G, SD_G = T(mu_g)[None, None, :, None, None], T(sd_g)[None, None, :, None, None]
    S_t = T(static)[None]
    Yfull = np.concatenate([Ytr, np.zeros((len(tall) - ntr,) + Ytr.shape[1:], np.float32)])
    Y_t = T(Yfull).permute(0, 3, 1, 2)
    del Yfull
    idx_t = torch.tensor(idx, device=dev)
    h_t = torch.tensor(hall, device=dev)

    class Src:
        """An input source: K copies of the coarse field X (N,17,13,4) through the GFS input path."""
        def __init__(s, Xs, corr_raw, Ds=None):
            s.K = len(Xs)
            s.G = torch.stack([T(gfs_to_wrf(x, d)).permute(0, 3, 1, 2) for x in Xs])          # raw (K,N,4,70,35)
            s.Xn = torch.stack([T((x - mu_x) / sd_x).permute(0, 3, 1, 2) for x in Xs])
            Ds = Ds if Ds is not None else [derived_fields(x, d["glat"], d["glon"]) for x in Xs]
            s.Dn = torch.stack([T((dd - mu_d) / sd_d).permute(0, 3, 1, 2) for dd in Ds])
            s.corr = T(corr_raw).permute(0, 3, 1, 2)                                            # raw (24,4,70,35)
            s.corr_n = s.corr / C_t

    def make_batch(src, ii, kk, noise=0.0):
        B = len(ii)
        lag_i = idx_t[ii]
        k2 = kk[:, None].expand_as(lag_i)
        g = ((src.G[k2, lag_i] - MU_G) / SD_G).reshape(B, 4 * L, 70, 35)
        x = src.Xn[k2, lag_i].reshape(B, 4 * L, 17, 13)
        dd = src.Dn[k2, lag_i].reshape(B, 3 * L, 17, 13)
        if noise > 0:
            g = g + noise * torch.randn_like(g); x = x + noise * torch.randn_like(x); dd = dd + noise * torch.randn_like(dd)
        hh_i = h_t[ii]
        ang = 2 * np.pi * hh_i.float() / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
        fine = torch.cat([g, src.corr_n[hh_i], S_t.expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)], 1)
        coarse = torch.cat([x, hh.expand(B, 2, 17, 13)], 1)
        dual = torch.cat([x, dd, hh.expand(B, 2, 17, 13)], 1)
        base = src.G[kk, ii] + src.corr[hh_i]
        return fine, coarse, dual, base

    cfine = 4 * L + 4 + static.shape[0] + 2
    ccoarse, cdual = 4 * L + 2, 7 * L + 2
    new_net = lambda: DualNet(cfine, ccoarse, cdual, a.width, a.drop, GRID, wc=a.wc, cc=a.cc, nheads=1).to(dev)
    model, ema = new_net(), new_net()
    ema.load_state_dict(model.state_dict()); ema.eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    nparams = sum(q.numel() for q in model.parameters())

    tr_i = np.where(tr)[0]                                   # Da: every training hour is in the loss
    if a.max_train:
        tr_i = tr_i[:a.max_train]
    va_i = np.where(va)[0]
    tv = d["ttr"][va_i]
    ms = hours(tv) % 3 == 0
    print(f"mode {a.mode} split {a.split} seed {a.seed} params {nparams} loss rows {len(tr_i)} device {dev}", flush=True)

    @torch.no_grad()
    def predict(net, src, ii):
        out = []
        for k in range(0, len(ii), 64):
            b = torch.tensor(ii[k:k + 64], device=dev)
            fine, coarse, dual, base = make_batch(src, b, torch.zeros(len(b), dtype=torch.long, device=dev))
            out.append((base + net(fine, coarse, dual, torch.zeros(len(b), dtype=torch.long, device=dev)) * C_t)
                       .permute(0, 2, 3, 1).cpu().numpy())
        P = np.concatenate(out)
        P[..., 0] = np.clip(P[..., 0], 0, 100)
        return P

    def sc(P):
        s, r = score(P, Ytr[va_i], tv)
        return s, {k: float(v) for k, v in r.items()}

    def train(src, rows, epochs, lr, sched, ema_decay, vars_=(0, 1, 2, 3), diff_w=0.0, snap_ep=0, val_src=None, tag="",
              resume=None, fresh_ema=False):
        """One training phase on `model`, EMA into `ema`; returns (history, snapshot after epoch snap_ep or None).
        The snapshot holds the EMA weights ('ema') and the full state to resume ('model', 'opt', 'sch', 'ep').
        resume: such a snapshot; training continues at its epoch with its optimizer and schedule.
        fresh_ema: the readout is a bias-corrected EMA of this phase's weights only."""
        nb = int(np.ceil(len(rows) / a.bs))
        steps = epochs * nb
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.wd)
        if sched == "onecycle":
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
        else:                                                # cosine from lr to 0
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
        ep0 = 0
        if resume is not None:
            model.load_state_dict(resume["model"]); ema.load_state_dict(resume["ema"])
            opt.load_state_dict(resume["opt"]); sch.load_state_dict(resume["sch"])
            ep0 = resume["ep"]
        acc, nstep = None, 0
        if fresh_ema:
            acc = [torch.zeros_like(pe) for pe in ema.parameters()]
        vi = torch.tensor(vars_, device=dev)
        hist, snap = [], None
        for ep in range(ep0, epochs):
            model.train()
            perm = np.random.permutation(rows)
            tot = 0.0
            for k in range(0, len(perm), a.bs):
                b = torch.tensor(perm[k:k + a.bs], device=dev)
                kk = (torch.randint(src.K, (len(b),), device=dev) if src.K > 1
                      else torch.zeros(len(b), dtype=torch.long, device=dev))
                fine, coarse, dual, base = make_batch(src, b, kk, a.noise)
                target = (Y_t[b] - base) / C_t
                e = model(fine, coarse, dual, torch.zeros(len(b), dtype=torch.long, device=dev)) - target
                loss = (e ** 2).mean((2, 3))[:, vi].mean()
                if diff_w:
                    ddx = ((e[..., :, 1:] - e[..., :, :-1]) ** 2).mean((2, 3))[:, vi].mean()
                    ddy = ((e[..., 1:, :] - e[..., :-1, :]) ** 2).mean((2, 3))[:, vi].mean()
                    loss = loss + diff_w * (ddx + ddy)
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step()
                with torch.no_grad():
                    if acc is None:
                        for pe, pm in zip(ema.parameters(), model.parameters()):
                            pe.mul_(ema_decay).add_(pm.detach(), alpha=1 - ema_decay)
                    else:
                        nstep += 1
                        corr_f = 1.0 / (1.0 - ema_decay ** nstep)
                        for ac, pe, pm in zip(acc, ema.parameters(), model.parameters()):
                            ac.mul_(ema_decay).add_(pm.detach(), alpha=1 - ema_decay)
                            pe.copy_(ac * corr_f)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)
                tot += loss.item() * len(b)
            row = {"phase": tag, "ep": ep + 1, "loss": tot / len(perm), "lr_end": sch.get_last_lr()[0]}
            if len(va_i) and ((ep + 1) % 5 == 0 or ep + 1 == epochs):     # logged only, never used to pick anything
                row["val"] = sc(predict(ema, val_src or src, va_i))[0]
            if snap_ep and ep + 1 == snap_ep:
                snap = {"ema": copy.deepcopy(ema.state_dict()), "model": copy.deepcopy(model.state_dict()),
                        "opt": copy.deepcopy(opt.state_dict()), "sch": copy.deepcopy(sch.state_dict()), "ep": ep + 1}
            hist.append(row)
            print(json.dumps(row), flush=True)
        return hist, snap

    def save(slot, P, extra):
        name = f"T55{slot}_{fold}_s{a.seed}"
        s, r = sc(P)
        np.save(f"{a.out}/{name}_val_scored.npy", np.ascontiguousarray(P[ms]).astype(np.float16))
        res = {"name": name, "model": f"T55 {slot}", "slot": slot, "args": vars(a), "params": nparams,
               "loss_rows": int(len(tr_i)), "val_score": s, "val_rmse": r, **extra,
               "minutes": (time.time() - t0) / 60}
        json.dump(res, open(f"{a.out}/{name}.json", "w"), indent=1)
        print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", "val_rmse", "oracle_val_score",
                                                             "zeroshot_val_score", "minutes")}), flush=True)

    gfs = Src([Xall], corr, [Dall])
    if a.mode == "spec":
        hist, snap = train(gfs, tr_i, a.epochs, a.lr, "onecycle", a.ema, snap_ep=a.clone_ep, tag="joint")
        assert snap is not None
        save("Da", predict(ema, gfs, va_i), {"hist": hist, "clone_ep": a.clone_ep})
        ema.load_state_dict(snap["ema"])
        snap_score, snap_rmse = sc(predict(ema, gfs, va_i))
        groups = dict(GROUPS) if a.no_joint else {**GROUPS, "J": (0, 1, 2, 3)}
        Pspec, shist, sscore = {}, {}, {}
        for gi, (g, vs) in enumerate(groups.items()):
            torch.manual_seed(a.seed * 1000 + gi + 1); np.random.seed(a.seed * 1000 + gi + 1)
            if a.spec_continue:
                shist[g], _ = train(gfs, tr_i, a.epochs, a.lr, "onecycle", a.ema, vars_=vs, diff_w=a.diff_w,
                                    tag=f"spec_{g}", resume=snap)
            else:
                model.load_state_dict(snap["ema"]); ema.load_state_dict(snap["ema"])
                shist[g], _ = train(gfs, tr_i, a.spec_epochs, a.ft_lr, "cosine", a.ft_ema, vars_=vs, diff_w=a.diff_w,
                                    tag=f"spec_{g}")
            Pspec[g] = predict(ema, gfs, va_i)
            sscore[g] = sc(Pspec[g])
        PG = Pspec["UV"].copy()
        PG[..., 0], PG[..., 1] = Pspec["RH"][..., 0], Pspec["T"][..., 1]
        extra = {"clone_ep": a.clone_ep, "snapshot_val_score": snap_score, "snapshot_val_rmse": snap_rmse,
                 "specialist_val": {g: {"score": s[0], "rmse": s[1]} for g, s in sscore.items()}, "spec_hist": shist}
        save("G", PG, extra)
        if "J" in Pspec:
            save("J", Pspec["J"], {"clone_ep": a.clone_ep, "snapshot_val_score": snap_score,
                                   "note": "control: joint fine-tune from the same snapshot with the difference loss"})
    else:
        A, cov, cnt = coarse_operator(d["glat"], d["glon"], d["wlat"], d["wlon"])
        tr_rows = np.where(tr)[0]
        cw_tr = coarse_wrf(Ytr[tr_rows], Xall[tr_rows], A, cov)
        dif = (cw_tr - Xall[tr_rows]).reshape(len(tr_rows), -1, 4)
        off_mean = dif.mean((0, 1)).astype(np.float32)                        # rows without usable WRF
        sd_noise = (NOISE_FRAC * dif[:, cov].std((0, 1))).astype(np.float32)
        Xcw = (Xall + off_mean).astype(np.float32)
        Xcw[tr_rows] = cw_tr
        del cw_tr, dif
        rng = np.random.default_rng(1000 + a.seed)
        blur = lambda Z: gaussian_filter(Z, sigma=(0, BLUR_SIGMA, BLUR_SIGMA, 0), mode="nearest").astype(np.float32)
        noisy = lambda Z: (Z + rng.normal(size=Z.shape).astype(np.float32) * sd_noise).astype(np.float32)
        corr_cw = hour_bias(gfs_to_wrf(Xcw, d))
        cwinfo = {"covered_cells": int(cov.sum()), "cell_counts_covered": sorted(set(cnt[cov].tolist())),
                  "off_mean": off_mean.tolist(), "sd_noise": sd_noise.tolist(), "blur_sigma": BLUR_SIGMA,
                  "noise_frac": NOISE_FRAC, "min_cover": MIN_COVER, "A_digest": dig(A)}
        print("coarse WRF", json.dumps(cwinfo), flush=True)
        pre = Src([Xcw, blur(Xcw), noisy(Xcw), noisy(blur(Xcw))], corr_cw)
        Xor = Xcw.copy()                                                     # oracle: true coarse WRF at validation
        Xor[va_i] = coarse_wrf(Ytr[va_i], Xall[va_i], A, cov)
        orc = Src([Xor], corr_cw)
        del Xor, Xcw
        hist_pre, _ = train(pre, tr_i, a.pre_epochs, a.lr, "onecycle", a.ema, val_src=orc, tag="pretrain")
        o_s, o_r = sc(predict(ema, orc, va_i))
        z_s, z_r = sc(predict(ema, gfs, va_i))
        print("ORACLE", json.dumps({"oracle_val_score": o_s, "oracle_rmse": o_r, "zeroshot_val_score": z_s}), flush=True)
        del pre, orc
        if dev == "cuda":
            torch.cuda.empty_cache()
        model.load_state_dict(ema.state_dict())
        hist_ft, _ = train(gfs, tr_i, a.ft_epochs, a.lr / a.ft_lr_div, "onecycle", a.ema, tag="finetune",
                           fresh_ema=a.pf_ema_fresh)
        save("PF", predict(ema, gfs, va_i), {"oracle_val_score": o_s, "oracle_val_rmse": o_r, "zeroshot_val_score": z_s,
                                             "zeroshot_val_rmse": z_r, "coarse_wrf": cwinfo, "hist_pre": hist_pre,
                                             "hist_ft": hist_ft})


if __name__ == "__main__":
    main()
