"""T90 copy of train/exp/t87/dualnet87.py (odd/tasks/model-iteration.md T90, S41/S42; train/exp/t90/PREREG.md).  None of
dualnet87.py, dualnet77.py or train/exp/t46/dualnet.py is edited.  T90 adds two opt-in options (they enter the json only
when used; without them the script is dualnet87.py / dualnet.py byte for byte in behaviour, check: train/exp/t90/check90.py):
  --cmix P           C-Mixup (Yao et al. 2022, arXiv 2210.05775) on the loss rows: each batch row is mixed with
                     probability P with a partner of the SAME UTC hour (never a 00 UTC cold-start frame with a spun-up
                     frame, and both lag windows straddle midnight identically), drawn among the loss rows of that hour
                     (itself excluded) with probability proportional to exp(-|k_i - k_j|^2 / (2 bw^2)), k = (domain-mean
                     WRF RH, domain-mean WRF T) of the row's frame standardised per hour over the loss rows;
                     lam ~ Beta(alpha, alpha); mixed: the normalised GFS lag tensors of both branches, the derived coarse
                     fields and the residual target (Y - base) / C; the bias / static / hour channels are identical for
                     same-hour pairs.  Input noise is added after the mix as in make_batch.  Partner, mask and lam draws
                     use their own numpy RandomState(seed + 9000).  The json gains a "cmix" record.
  --cmix-bw 0.5  --cmix-alpha 0.2
  --l1-epochs N      two-stage loss (LEAP 7th place): mean |error| for epochs 1..N, then the default MSE (schedule, EMA
                     and readout unchanged).  hist rows gain "loss_kind".

T87 copy of train/exp/t77/dualnet77.py (odd/tasks/model-iteration.md T87, S41/S42; train/exp/t87/PREREG.md).  Neither
dualnet77.py nor train/exp/t46/dualnet.py is edited.  T87 adds three opt-in options (they enter the json only when used;
without them the script is dualnet77.py / dualnet.py byte for byte in behaviour, check: train/exp/t87/check87.py):
  --init PT          load this EMA state dict (e.g. bh-t52-da T52Da_full_s0.pt) instead of training; no base .pt is saved.
  --ft TAG:START:END[,TAG:START:END...]
                     after the base outputs are written, fine-tune once per window, each from the base EMA readout:
                     the training rows with START <= t <= END (YYYYMMDDHH), fresh AdamW (wd as --wd), lr = --lr x
                     --ft-lr-frac cosine-annealed to 0 per step, --ft-epochs epochs, batch --bs, noise --noise, dropout,
                     grad clip 1, plain loss; readout = the final weights (no EMA); torch / numpy reseeded with
                     seed + 8700 + window index.  Normalisation, bias base and statics stay those of the base range.
                     Outputs <name>_<TAG>_val_scored.npy, and without --light <name>_<TAG>_test_scored.npy and
                     <name>_<TAG>.pt; the json gains an "ft" record per window.
  --ft-epochs 4  --ft-lr-frac 0.15  (--ft-max-rows N: smoke only, the first N rows of each window)

T77 copy of train/exp/t46/dualnet.py (which is NOT edited; sha256 21fbdd4a...).  Two opt-in changes:
  --split V2         the V2 fold of train/common.py splits (train <= 2024-06-15, validate 2024-06-16..30).
  --dry-weight X     per-sample loss weights on the training rows (T77 PREREG, train/exp/t77/PREREG.md):
                       w3     3 for t >= 2024-05-26 00 UTC (the dry onset, L94), 1 before;
                       tau10  1 for t >= onset, exp(-(onset - t) / 10 d) before (hour resolution);
                     normalised to mean 1 over the loss rows; loss = mean over batch rows of w_i * (mean over the 4
                     variables of the per-row MSE), i.e. (w[:, None] * se).mean(0).mean().  Only the loss changes
                     (bias, normalisation, sampling, schedule and readout are as dualnet.py).  The json gains
                     a dry_weight record (rows, dry rows, weight share of the dry rows, effective rows).
Without the two options the script is dualnet.py byte for byte in behaviour (check: train/exp/t77/check77.py); the
option enters the json args only when used.

T46: dual-grid, hour-specialised residual U-Net (the last neural bet, L80; Gemini lever 1, train/exp/t42).

Fine branch = the train/exp/unet.py default path, unchanged (W64, lags -2..+2, --target bias): interpolated GFS lags on
the 70x35 WRF grid, the per-(hour, cell) bias channel, 7 static terrain channels, hour harmonics, unet.py's 3-layer
coarse stem grid-sampled at the input, and the 8 learned static maps.  `--check-fine` proves the prepared tensors and
the features of every sample equal unet.py's (train/exp/t46/check_dualnet.py fine).  unet.py runs its whole experiment
at import time, so its Block and its data pipeline are copied here verbatim instead of imported.

New coarse branch: the full 17x13 GFS (4 vars x lags -2..+2) + derived coarse fields per lag (divergence, relative
vorticity, dew point; finite differences on the 0.25 deg grid) + hour harmonics, through a narrow encoder (two stride-2
stages 17x13 -> 9x7 -> 5x4, a global context vector, an upsampling path back to 17x13, < 500k parameters) so every
output cell sees the whole grid, including the 181 margin cells around the WRF footprint.  Its 32-channel map is
resampled onto the 70x35 grid with grid_sample (GFS row 0 = north, WRF row 0 = south, the fam_a.py / unet.py
convention), padded like the fine input to 72x40, average-pooled to the bottleneck (9x5) and to the first decoder
level (18x10), and concatenated there.

Target Y - (GFS + bias) / C as unet.py.  Seven zero-initialised 1x1 output heads, one per scored hour 03, 06, ..., 21
UTC; every training hour uses the nearest head by non-circular hour distance (02, 04 -> 03; 22, 23 -> 21).  00 and 01
UTC are not training targets (they stay inputs, lags and in the bias).  At 00 UTC the prediction is the base GFS +
00 UTC bias (zero residual: no head was trained there; the 00 UTC model handles 00 in the blends); the head-03 output
at 00 UTC is saved as a diagnostic.  AdamW (wd 1e-2), OneCycle (pct 0.15), lr 1e-3, 40 epochs, batch 32, input noise
0.05, dropout 0.1, grad clip 1, EMA 0.999 readout: all as unet.py.

  python train/exp/t46/dualnet.py --name T46D_v1_s0 --split V1 --seed 0 --light --out out/t46
Outputs: <name>_val_scored.npy (float16, scored validation hours, RH clipped), <name>_val_h03at00.npy (float16, 00 UTC
validation rows from head 03), <name>.json; without --light (e.g. --split full) also <name>_test_scored.npy and <name>.pt.

T47 opt-in ablations (the default above is unchanged; their args and fields enter the json only when used):
  --single-head      one 1x1 output head for every hour (as unet.py), every training hour in the loss (00/01 UTC
                     included), the 00 UTC prediction taken from the model.
  --keep-hours 0,1   T46's seven hour heads, but the listed hours (a subset of 0,1) stay in the loss, routed to the
                     nearest head (00/01 -> 03); when 00 UTC is in the loss its prediction is taken from the model.
When the 00 UTC prediction comes from the model, the diagnostic file is <name>_val_base00.npy (00 UTC rows = GFS + 00 UTC
bias, float16) instead of <name>_val_h03at00.npy, and the json has val_score_base_at00, loss_hours, loss_skip_hours.
  python train/exp/t46/dualnet.py --name T47Da_v1_s0 --split V1 --seed 0 --single-head --light --out out/t46
  python train/exp/t46/dualnet.py --name T47Db_v1_s0 --split V1 --seed 0 --keep-hours 0,1 --light --out out/t46
"""
import argparse, hashlib, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from common import load, score, splits, hours, gfs_to_wrf, lag_index, find, C

DRY_ONSET = "2024052600"                         # T77: dry onset (L94)
CMIX_SEED = 9000                                 # T90: C-Mixup RNG offset
DRY_KINDS = ("w3", "tau10")
FT_SEED = 8700                                   # T87: fine-tune RNG offset


def parse_ft(spec):
    """T87: 'TAG:START:END,...' -> [(tag, start, end)] with YYYYMMDDHH bounds, START <= END, unique tags."""
    out = []
    for part in [x for x in spec.split(",") if x.strip()]:
        tag, w0, w1 = part.strip().split(":")
        assert tag.isidentifier() and len(w0) == len(w1) == 10 and w0.isdigit() and w1.isdigit() and w0 <= w1, part
        out.append((tag, w0, w1))
    assert len({t for t, _, _ in out}) == len(out), spec
    return out


def dry_weights(t, kind):
    """T77 per-row loss weight before normalisation (t: 'YYYYMMDDHH' strings)."""
    import pandas as pd
    ts = pd.to_datetime(np.asarray(t), format="%Y%m%d%H")
    age = (pd.Timestamp(DRY_ONSET[:8]) - ts).total_seconds().values / 86400.0      # days before the onset (> 0)
    dry = np.asarray(t) >= DRY_ONSET
    assert np.array_equal(dry, age <= 0)
    if kind == "w3":
        return np.where(dry, 3.0, 1.0)
    if kind == "tau10":
        return np.where(dry, 1.0, np.exp(-np.maximum(age, 0.0) / 10.0))
    raise ValueError(kind)


def cmix_tables(rows, hrs, key, bw):
    """T90 C-Mixup partner tables.  rows (n,) loss-row indices, hrs (n,) their UTC hours, key (n, 2) domain-mean WRF RH
    and T.  Returns {row: (candidate rows (m,), cumulative probabilities (m,))} for rows whose hour has >= 2 loss rows,
    and a summary record.  Keys are standardised per hour; self is excluded; Gaussian kernel of bandwidth bw."""
    tab, neff, nh = {}, [], {}
    for h in np.unique(hrs):
        m = hrs == h
        r, k = rows[m], key[m].astype(np.float64)
        nh[int(h)] = int(m.sum())
        if len(r) < 2:
            continue
        sd = k.std(0)
        k = (k - k.mean(0)) / np.where(sd > 0, sd, 1.0)
        d2 = ((k[:, None, :] - k[None, :, :]) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * bw ** 2))
        np.fill_diagonal(w, 0.0)
        zero = w.sum(1) <= 0                     # kernel underflow (never expected at bw 0.5): uniform partner
        w[zero] = 1.0
        w[zero, np.flatnonzero(zero)] = 0.0
        p = w / w.sum(1, keepdims=True)
        neff.extend((1.0 / (p ** 2).sum(1)).tolist())
        c = np.cumsum(p, 1)
        c[:, -1] = 1.0
        for i, row in enumerate(r):
            tab[int(row)] = (r, c[i])
    info = {"rows": int(len(rows)), "mixable_rows": len(tab), "rows_per_hour": nh,
            "eff_partners_mean": float(np.mean(neff)) if neff else 0.0,
            "eff_partners_min": float(np.min(neff)) if neff else 0.0}
    return tab, info


HEAD_HOURS = np.arange(3, 22, 3)                 # 03, 06, ..., 21 UTC
SKIP_HOURS = (0, 1)                              # not training targets


def head_index(h):
    """Nearest scored head (03..21 UTC) by non-circular hour distance."""
    return int(np.abs(HEAD_HOURS - int(h)).argmin())


def loss_skip_hours(keep="", single_head=False):
    """Hours left out of the loss: SKIP_HOURS minus --keep-hours; none with --single-head (T47)."""
    try:
        kept = {int(x) for x in keep.split(",") if x.strip()}
    except ValueError:
        kept = None
    if kept is None or not kept <= set(SKIP_HOURS):
        raise ValueError("--keep-hours: only 0 and 1 are outside the loss by default")
    return () if single_head else tuple(h for h in SKIP_HOURS if h not in kept)


def head_of_hour(single_head=False):
    """Head used at each hour 00..23 UTC: head 0 for all with --single-head, else the nearest scored head."""
    return [0] * 24 if single_head else [head_index(h) for h in range(24)]


def train_rows(tr, hall, skip=SKIP_HOURS):
    """Training rows of the loss: the fold's training hours without the `skip` hours (default 00 and 01 UTC)."""
    return np.where(tr & ~np.isin(hall, skip))[0]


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
    one 1x1 head per scored hour 03..21 UTC."""
    def __init__(s, cfine, ccoarse, cdual, w, p, grid, nstatic=8, wc=48, cc=32, nheads=len(HEAD_HOURS)):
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


def dig(x):
    x = x.detach().cpu().contiguous().numpy() if torch.is_tensor(x) else np.ascontiguousarray(x)
    return hashlib.sha256(x.tobytes()).hexdigest()[:16] + str(tuple(x.shape))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="V1", choices=["VM", "V1", "V2", "full"])
    p.add_argument("--lags", default="-2,-1,0,1,2")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--wc", type=int, default=48, help="coarse encoder width at 17x13")
    p.add_argument("--cc", type=int, default=32, help="coarse channels injected at the bottleneck / first decoder level")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out")
    p.add_argument("--light", action="store_true", help="validation only: no test predictions, no weights")
    p.add_argument("--max-train", type=int, default=0, help="smoke test only: the first N loss rows")
    p.add_argument("--check-fine", action="store_true", help="print digests of the fine-branch tensors and exit")
    p.add_argument("--single-head", action="store_true",
                   help="T47: one output head for all hours, 00/01 UTC in the loss, 00 UTC from the model")
    p.add_argument("--keep-hours", default="",
                   help="T47: comma list from {0,1} kept in the loss (routed to head 03); 00 kept -> 00 UTC from the model")
    p.add_argument("--dry-weight", default="", choices=["", *DRY_KINDS],
                   help="T77: per-sample loss weights, w3 (x3 from 2024-05-26) or tau10 (exp decay before it)")
    p.add_argument("--init", default="", help="T87: load this EMA state dict instead of training")
    p.add_argument("--ft", default="", help="T87: TAG:START:END[,...] fine-tune windows (YYYYMMDDHH, inclusive)")
    p.add_argument("--ft-epochs", type=int, default=4)
    p.add_argument("--ft-lr-frac", type=float, default=0.15)
    p.add_argument("--ft-max-rows", type=int, default=0, help="smoke only: the first N rows of each window")
    p.add_argument("--cmix", type=float, default=0.0, help="T90: C-Mixup probability per row (0 = off)")
    p.add_argument("--cmix-bw", type=float, default=0.5, help="T90: Gaussian kernel bandwidth (standardised key units)")
    p.add_argument("--cmix-alpha", type=float, default=0.2, help="T90: lam ~ Beta(alpha, alpha)")
    p.add_argument("--l1-epochs", type=int, default=0, help="T90: L1 loss for the first N epochs, then MSE")
    a = p.parse_args()
    ft_windows = parse_ft(a.ft) if a.ft else []
    assert not (a.ft and a.dry_weight), "--ft uses the plain loss"
    assert 0.0 <= a.cmix <= 1.0 and a.cmix_bw > 0 and a.cmix_alpha > 0, (a.cmix, a.cmix_bw, a.cmix_alpha)
    assert 0 <= a.l1_epochs <= a.epochs, a.l1_epochs
    assert not ((a.cmix or a.l1_epochs) and (a.dry_weight or a.ft or a.init)), "T90 options run on plain Da only"
    assert a.split != "full" or not a.light, "--split full needs the test outputs (drop --light)"
    try:
        skip = loss_skip_hours(a.keep_hours, a.single_head)
    except ValueError as e:
        p.error(str(e))
    t47 = a.single_head or bool(a.keep_hours)
    model00 = 0 not in skip                      # 00 UTC trained -> its prediction comes from the model

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    lags = [int(x) for x in a.lags.split(",")]
    L = len(lags)
    t0 = time.time()

    # ---------------- data: unet.py default path (W64 / --target bias), verbatim ----------------
    d = load()
    Xall = np.concatenate([d["Xtr"], d["Xte"]])
    tall = np.concatenate([d["ttr"], d["tte"]])
    ntr = len(d["ttr"])
    Gall = gfs_to_wrf(Xall, d)
    Ytr = d["Ytr"]
    if a.split == "full":
        tr = np.ones(ntr, bool); va = np.zeros(ntr, bool)
    else:
        tr, va = splits(d["ttr"])[a.split]
    hall = hours(tall)
    idx = np.concatenate([lag_index(d["ttr"], lags), lag_index(d["tte"], lags) + ntr])
    G_tr = Gall[:ntr]
    _h = hours(d["ttr"]); _w = np.ones(ntr, np.float32)
    corr = np.stack([np.average((Ytr - G_tr)[tr & (_h == k)], axis=0, weights=_w[tr & (_h == k)]) for k in range(24)])
    base = (Gall + corr[hall]).astype(np.float32)
    mu_g = G_tr[tr].mean((0, 1, 2)); sd_g = G_tr[tr].std((0, 1, 2))
    mu_x = Xall[:ntr][tr].mean((0, 1, 2)); sd_x = Xall[:ntr][tr].std((0, 1, 2))
    Gn = (Gall - mu_g) / sd_g
    Xn = (Xall - mu_x) / sd_x
    corr_n = corr / C.astype(np.float32)
    dem = d["dem"]
    dz = (dem - dem.mean()) / dem.std()
    gy, gx = np.gradient(dem / 3000.0)
    lap = gaussian_filter(dem, 1) - gaussian_filter(dem, 4)
    anom = dem - gaussian_filter(dem, 4.5)
    LAT, LON = np.meshgrid(d["wlat"], d["wlon"], indexing="ij")
    static = np.stack([dz, gx * 10, gy * 10, lap / lap.std(), anom / anom.std(),
                       (LAT - LAT.mean()) / LAT.std(), (LON - LON.mean()) / LON.std()]).astype(np.float32)
    GRID = make_grid(d["glat"], d["glon"], d["wlat"], d["wlon"], dev)

    # ---------------- new: derived coarse fields on the full 17x13 grid ----------------
    Dall = derived_fields(Xall, d["glat"], d["glon"])                       # (N,17,13,3)
    mu_d = Dall[:ntr][tr].mean((0, 1, 2)); sd_d = Dall[:ntr][tr].std((0, 1, 2))
    Dn = (Dall - mu_d) / sd_d
    del Dall

    T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32, device=dev)
    Gn_t = T(Gn).permute(0, 3, 1, 2)
    Xn_t = T(Xn).permute(0, 3, 1, 2)
    Dn_t = T(Dn).permute(0, 3, 1, 2)
    base_t = T(base).permute(0, 3, 1, 2)
    corr_t = T(corr_n).permute(0, 3, 1, 2)
    S_t = T(static)[None]
    C_t = T(C)[None, :, None, None]
    Yfull = np.concatenate([Ytr, np.zeros((len(tall) - ntr,) + Ytr.shape[1:], np.float32)])
    Y_t = T(Yfull).permute(0, 3, 1, 2)
    del Yfull, Gn, Xn, Dn
    idx_t = torch.tensor(idx, device=dev)
    h_t = torch.tensor(hall, device=dev)
    HEAD_T = torch.tensor(head_of_hour(a.single_head), device=dev)

    def make_batch(ii, noise=0.0):
        B = len(ii)
        lag_i = idx_t[ii]
        g = Gn_t[lag_i].reshape(B, 4 * L, 70, 35)
        x = Xn_t[lag_i].reshape(B, 4 * L, 17, 13)
        dd = Dn_t[lag_i].reshape(B, 3 * L, 17, 13)
        if noise > 0:
            g = g + noise * torch.randn_like(g); x = x + noise * torch.randn_like(x); dd = dd + noise * torch.randn_like(dd)
        ang = 2 * np.pi * h_t[ii].float() / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
        fine = torch.cat([g, corr_t[h_t[ii]], S_t.expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)], 1)
        coarse = torch.cat([x, hh.expand(B, 2, 17, 13)], 1)
        dual = torch.cat([x, dd, hh.expand(B, 2, 17, 13)], 1)
        return fine, coarse, dual

    if a.check_fine:
        rec = {n: dig(v) for n, v in (("Gn_t", Gn_t), ("Xn_t", Xn_t), ("base_t", base_t), ("corr_t", corr_t),
                                      ("S_t", S_t), ("GRID", GRID), ("idx_t", idx_t), ("h_t", h_t))}
        hf, n = hashlib.sha256(), Gn_t.shape[0]
        with torch.no_grad():
            for k0 in range(0, n, 256):
                f, c, _ = make_batch(torch.arange(k0, min(n, k0 + 256)))
                hf.update(f.numpy().tobytes()); hf.update(c.numpy().tobytes())
        rec["all_features"] = hf.hexdigest()[:16]
        print("CHECKFINE " + json.dumps(rec), flush=True)
        return

    cfine = 4 * L + 4 + static.shape[0] + 2
    ccoarse, cdual = 4 * L + 2, 7 * L + 2
    nheads = 1 if a.single_head else len(HEAD_HOURS)
    model = DualNet(cfine, ccoarse, cdual, a.width, a.drop, GRID, wc=a.wc, cc=a.cc, nheads=nheads).to(dev)
    ema = DualNet(cfine, ccoarse, cdual, a.width, a.drop, GRID, wc=a.wc, cc=a.cc, nheads=nheads).to(dev)
    ema.load_state_dict(model.state_dict()); ema.eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    nparams = sum(q.numel() for q in model.parameters())
    ncoarse = sum(q.numel() for q in model.cenc.parameters())
    assert ncoarse < 500_000, ncoarse

    tr_i = train_rows(tr, hall[:ntr], skip)
    if a.max_train:
        tr_i = tr_i[:a.max_train]
    steps = a.epochs * int(np.ceil(len(tr_i) / a.bs))
    dry_info = None
    if a.dry_weight:                             # T77 (opt-in): no RNG consumed
        w_tr = dry_weights(d["ttr"][tr_i], a.dry_weight)
        w_tr = w_tr / w_tr.mean()
        wfull = np.zeros(len(tall), np.float32)
        wfull[tr_i] = w_tr
        W_t = T(wfull)
        isdry = d["ttr"][tr_i] >= DRY_ONSET
        dry_info = {"kind": a.dry_weight, "onset": DRY_ONSET, "n_rows": int(len(tr_i)), "n_dry_rows": int(isdry.sum()),
                    "weight_share_dry": float(w_tr[isdry].sum() / w_tr.sum()), "w_min": float(w_tr.min()),
                    "w_max": float(w_tr.max()), "eff_rows": float(w_tr.sum() ** 2 / (w_tr ** 2).sum())}
        print("DRYWEIGHT", json.dumps(dry_info), flush=True)
    cmix_info = None
    if a.cmix:                                   # T90 (opt-in): C-Mixup partner tables; own RNG
        key = np.stack([Ytr[tr_i][..., 0].mean((1, 2)), Ytr[tr_i][..., 1].mean((1, 2))], 1)
        CMT, cmix_info = cmix_tables(tr_i, hall[tr_i], key, a.cmix_bw)
        cmix_info.update({"p": a.cmix, "bw": a.cmix_bw, "alpha": a.cmix_alpha, "rng_seed": a.seed + CMIX_SEED,
                          "key": "domain-mean WRF RH, T of the frame, standardised per UTC hour"})
        mrs = np.random.RandomState(a.seed + CMIX_SEED)
        cm_stats = {"batch_rows": 0, "mixed": 0, "lam_sum": 0.0, "lam_abs_dev_sum": 0.0, "hour_mismatch": 0,
                    "self_partner": 0}
        print("CMIX", json.dumps(cmix_info), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    print(f"params {nparams} (coarse encoder {ncoarse}), loss rows {len(tr_i)}, steps {steps}, device {dev}", flush=True)

    @torch.no_grad()
    def predict(net, ii):
        """Predictions (n,70,35,4) with 00 UTC = base (primary) and the head-03 00 UTC rows (diagnostic); when 00 UTC is
        in the loss (model00) the primary 00 UTC rows are the model's and the diagnostic rows are the base."""
        out, o00 = [], []
        for k in range(0, len(ii), 64):
            b = torch.tensor(ii[k:k + 64], device=dev)
            fine, coarse, dual = make_batch(b)
            P = (base_t[b] + net(fine, coarse, dual, HEAD_T[h_t[b]]) * C_t).permute(0, 2, 3, 1).cpu().numpy()
            z = (h_t[b] == 0).cpu().numpy()
            if model00:
                o00.append(base_t[b][torch.tensor(z, device=dev)].permute(0, 2, 3, 1).cpu().numpy())
            else:
                o00.append(P[z].copy())
                P[z] = base_t[b][torch.tensor(z, device=dev)].permute(0, 2, 3, 1).cpu().numpy()
            out.append(P)
        P, P0 = np.concatenate(out), np.concatenate(o00)
        P[..., 0] = np.clip(P[..., 0], 0, 100); P0[..., 0] = np.clip(P0[..., 0], 0, 100)
        return P, P0

    def cmix_batch(bi):
        """T90: partners, lam and the mixed (fine, coarse, dual, target) of the batch rows bi (numpy)."""
        n = len(bi)
        mix = mrs.rand(n) < a.cmix
        part = bi.copy()
        lam = np.ones(n)
        for i in np.flatnonzero(mix):
            if int(bi[i]) not in CMT:
                mix[i] = False
                continue
            r, c = CMT[int(bi[i])]
            part[i] = r[min(int(np.searchsorted(c, mrs.rand(), side="right")), len(r) - 1)]
            lam[i] = mrs.beta(a.cmix_alpha, a.cmix_alpha)
        cm_stats["batch_rows"] += n
        cm_stats["mixed"] += int(mix.sum())
        cm_stats["lam_sum"] += float(lam[mix].sum())
        cm_stats["lam_abs_dev_sum"] += float(np.abs(lam[mix] - 0.5).sum())
        cm_stats["hour_mismatch"] += int((hall[part] != hall[bi]).sum())
        cm_stats["self_partner"] += int((part[mix] == bi[mix]).sum())
        b = torch.tensor(bi, device=dev)
        j = torch.tensor(part, device=dev)
        B = n
        l4 = torch.tensor(lam, dtype=torch.float32, device=dev)[:, None, None, None]
        li, lj = idx_t[b], idx_t[j]
        g = l4 * Gn_t[li].reshape(B, 4 * L, 70, 35) + (1 - l4) * Gn_t[lj].reshape(B, 4 * L, 70, 35)
        x = l4 * Xn_t[li].reshape(B, 4 * L, 17, 13) + (1 - l4) * Xn_t[lj].reshape(B, 4 * L, 17, 13)
        dd = l4 * Dn_t[li].reshape(B, 3 * L, 17, 13) + (1 - l4) * Dn_t[lj].reshape(B, 3 * L, 17, 13)
        if a.noise > 0:
            g = g + a.noise * torch.randn_like(g); x = x + a.noise * torch.randn_like(x); dd = dd + a.noise * torch.randn_like(dd)
        ang = 2 * np.pi * h_t[b].float() / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
        fine = torch.cat([g, corr_t[h_t[b]], S_t.expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)], 1)
        coarse = torch.cat([x, hh.expand(B, 2, 17, 13)], 1)
        dual = torch.cat([x, dd, hh.expand(B, 2, 17, 13)], 1)
        target = l4 * (Y_t[b] - base_t[b]) / C_t + (1 - l4) * (Y_t[j] - base_t[j]) / C_t
        return b, fine, coarse, dual, target

    va_i = np.where(va)[0]
    hist = []
    init_info = None
    if a.init:                                   # T87 (opt-in): the EMA readout of an earlier run, no training
        sd = torch.load(a.init, map_location=dev)
        ema.load_state_dict(sd)
        model.load_state_dict(sd)
        init_info = {"file": a.init, "sha256": hashlib.sha256(open(a.init, "rb").read()).hexdigest()}
        print("INIT", json.dumps(init_info), flush=True)
    for ep in range(0 if a.init else a.epochs):
        model.train()
        perm = np.random.permutation(tr_i)
        tot = 0.0
        for k in range(0, len(perm), a.bs):
            if a.cmix:                           # T90 (opt-in)
                b, fine, coarse, dual, target = cmix_batch(perm[k:k + a.bs])
            else:
                b = torch.tensor(perm[k:k + a.bs], device=dev)
                fine, coarse, dual = make_batch(b, a.noise)
                target = (Y_t[b] - base_t[b]) / C_t
            if a.l1_epochs and ep < a.l1_epochs:  # T90 (opt-in): L1 stage
                se = (model(fine, coarse, dual, HEAD_T[h_t[b]]) - target).abs().mean((2, 3))
            else:
                se = ((model(fine, coarse, dual, HEAD_T[h_t[b]]) - target) ** 2).mean((2, 3))     # (B,4)
            if a.dry_weight:
                loss = (W_t[b][:, None] * se).mean(0).mean()
            else:
                loss = se.mean(0).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tot += loss.item() * len(b)
        row = {"ep": ep + 1, "loss": tot / len(perm)}
        if a.l1_epochs:
            row["loss_kind"] = "l1" if ep < a.l1_epochs else "mse"
        if len(va_i) and ((ep + 1) % 5 == 0 or ep + 1 == a.epochs):     # logged only, never used to pick an epoch
            row["val"] = score(predict(ema, va_i)[0], Ytr[va_i], d["ttr"][va_i])[0]
        hist.append(row)
        print(json.dumps(row), flush=True)

    args = vars(a).copy()
    for k in ("single_head", "keep_hours", "dry_weight"):  # T47/T77 args enter the json only when used
        if not args[k]:
            args.pop(k)
    if not a.init:                                         # T87 args enter the json only when used
        args.pop("init")
    if not a.ft:
        for k in ("ft", "ft_epochs", "ft_lr_frac", "ft_max_rows"):
            args.pop(k)
    if not a.cmix:                                         # T90 args enter the json only when used
        for k in ("cmix", "cmix_bw", "cmix_alpha"):
            args.pop(k)
    if not a.l1_epochs:
        args.pop("l1_epochs")
    model_name = "T46 dualnet"
    if t47:
        model_name = "T47 dualnet " + ("--single-head" if a.single_head else f"--keep-hours {a.keep_hours}")
    if a.dry_weight:
        model_name += f" --dry-weight {a.dry_weight}"
    if a.init:
        model_name += " --init"
    if a.ft:
        model_name += " --ft"
    if a.cmix:
        model_name += f" --cmix {a.cmix}"
    if a.l1_epochs:
        model_name += f" --l1-epochs {a.l1_epochs}"
    res = {"name": a.name, "model": model_name, "args": args, "params": nparams, "coarse_params": ncoarse,
           "loss_rows": int(len(tr_i)), "head_of_hour": HEAD_T.cpu().tolist(), "hist": hist}
    if dry_info:
        res["dry_weight"] = dry_info
    if init_info:
        res["init"] = init_info
    if cmix_info:
        nm = max(cm_stats["mixed"], 1)
        cmix_info.update({"batch_rows": cm_stats["batch_rows"], "mixed": cm_stats["mixed"],
                          "mixed_share": cm_stats["mixed"] / max(cm_stats["batch_rows"], 1),
                          "lam_mean": cm_stats["lam_sum"] / nm, "lam_abs_dev_mean": cm_stats["lam_abs_dev_sum"] / nm,
                          "hour_mismatch": cm_stats["hour_mismatch"], "self_partner": cm_stats["self_partner"]})
        assert cm_stats["hour_mismatch"] == 0 and cm_stats["self_partner"] == 0, cm_stats
        res["cmix"] = cmix_info
    if t47:
        res.update(loss_skip_hours=list(skip), loss_hours=sorted(int(x) for x in np.unique(hall[tr_i])),
                   at00="model" if model00 else "base")
    alt = ("base_at00", "base00") if model00 else ("head03_at00", "h03at00")
    if len(va_i):
        Pva, P00 = predict(ema, va_i)
        tv = d["ttr"][va_i]
        s, r = score(Pva, Ytr[va_i], tv)
        Q = Pva.copy(); Q[hours(tv) == 0] = P00
        res.update({"val_score": s, "val_rmse": {k: float(v) for k, v in r.items()},
                    f"val_score_{alt[0]}": score(Q, Ytr[va_i], tv)[0]})
        ms = hours(tv) % 3 == 0
        np.save(f"{a.out}/{a.name}_val_scored.npy", np.ascontiguousarray(Pva[ms]).astype(np.float16))
        np.save(f"{a.out}/{a.name}_val_{alt[1]}.npy", P00.astype(np.float16))
    if not a.light:
        te_i = np.arange(ntr, len(tall))
        Pte, _ = predict(ema, te_i)
        np.save(f"{a.out}/{a.name}_test_scored.npy", np.ascontiguousarray(Pte[hall[te_i] % 3 == 0]).astype(np.float16))
        if not a.init:
            torch.save(ema.state_dict(), f"{a.out}/{a.name}.pt")

    # ---------------- T87 (opt-in): fine-tune on the latest days, each window from the base EMA readout ----------------
    if ft_windows:
        res["ft"] = {}
        start_sd = {k: v.detach().clone() for k, v in ema.state_dict().items()}
        all_rows = train_rows(tr, hall[:ntr], skip)
        t_rows = np.asarray(d["ttr"])[all_rows]
        for wi, (tag, w0, w1) in enumerate(ft_windows):
            torch.manual_seed(a.seed + FT_SEED + wi)
            rs = np.random.RandomState(a.seed + FT_SEED + wi)
            ft_i = all_rows[(t_rows >= w0) & (t_rows <= w1)]
            if a.ft_max_rows:
                ft_i = ft_i[:a.ft_max_rows]
            assert len(ft_i), (tag, w0, w1)
            net = DualNet(cfine, ccoarse, cdual, a.width, a.drop, GRID, wc=a.wc, cc=a.cc, nheads=nheads).to(dev)
            net.load_state_dict(start_sd)
            net.train()
            lr_ft = a.lr * a.ft_lr_frac
            fopt = torch.optim.AdamW(net.parameters(), lr=lr_ft, weight_decay=a.wd)
            fsteps = a.ft_epochs * int(np.ceil(len(ft_i) / a.bs))
            fsched = torch.optim.lr_scheduler.CosineAnnealingLR(fopt, T_max=fsteps, eta_min=0.0)
            fh = []
            for ep in range(a.ft_epochs):
                net.train()
                perm = rs.permutation(ft_i)
                tot = 0.0
                for k in range(0, len(perm), a.bs):
                    b = torch.tensor(perm[k:k + a.bs], device=dev)
                    fine, coarse, dual = make_batch(b, a.noise)
                    target = (Y_t[b] - base_t[b]) / C_t
                    loss = ((net(fine, coarse, dual, HEAD_T[h_t[b]]) - target) ** 2).mean((2, 3)).mean(0).mean()
                    fopt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    fopt.step(); fsched.step()
                    tot += loss.item() * len(b)
                fh.append({"ep": ep + 1, "loss": tot / len(perm)})
                print(json.dumps({"ft": tag, **fh[-1]}), flush=True)
            net.eval()
            tw = np.asarray(d["ttr"])[ft_i]
            r = {"window": [w0, w1], "rows": int(len(ft_i)), "first_row": str(min(tw)), "last_row": str(max(tw)),
                 "n_days": int(len({s[:8] for s in tw})), "epochs": a.ft_epochs, "lr": lr_ft, "steps": fsteps,
                 "seed": a.seed + FT_SEED + wi, "readout": "final weights (no EMA)", "hist": fh}
            if len(va_i):
                Pf, _ = predict(net, va_i)
                tv = d["ttr"][va_i]
                s, rr = score(Pf, Ytr[va_i], tv)
                r.update({"val_score": s, "val_rmse": {k: float(v) for k, v in rr.items()}})
                np.save(f"{a.out}/{a.name}_{tag}_val_scored.npy",
                        np.ascontiguousarray(Pf[hours(tv) % 3 == 0]).astype(np.float16))
            if not a.light:
                te_i = np.arange(ntr, len(tall))
                Pte, _ = predict(net, te_i)
                np.save(f"{a.out}/{a.name}_{tag}_test_scored.npy",
                        np.ascontiguousarray(Pte[hall[te_i] % 3 == 0]).astype(np.float16))
                torch.save(net.state_dict(), f"{a.out}/{a.name}_{tag}.pt")
            res["ft"][tag] = r
            print("FTRESULT", json.dumps({"name": a.name, "tag": tag, **{k: r.get(k) for k in (
                "window", "rows", "steps", "val_score", "val_rmse")}}), flush=True)
            del net, fopt, fsched
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=1)
    print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", f"val_score_{alt[0]}", "val_rmse",
                                                         "params", "coarse_params", "minutes")}), flush=True)


if __name__ == "__main__":
    main()
