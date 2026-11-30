"""T51: compact (~1M parameters) dual-grid residual net over a causal GLtau30 ridge base (L88 GPU lever).

Derived from train/exp/t46/dualnet.py (T47 `--single-head` = Da, the matched baseline; that file is not edited).  Same
inputs and data pipeline as Da: interpolated GFS lags -2..+2 on the 70x35 WRF grid, the per-(hour, cell) bias channel,
7 static terrain channels, hour harmonics, a 3-conv stem over the 17x13 GFS grid-sampled at the input, 8 learned static
maps, and the coarse encoder over the full 17x13 GFS (4 vars + divergence, vorticity, dew point per lag) injected at the
bottleneck and the first decoder level.  Changes (each from L88 and its sources):

  1. Channel-wise LayerNorm (per pixel, over channels; ConvNeXt-style LayerNorm2d) instead of spatial GroupNorm, in
     the fine U-Net and in the coarse encoder, so a domain-wide shift of a frame is not normalised away.
  2. FiLM conditioning from the domain means of the GFS fields: the 17x13 means of the coarse input (4 vars x lags,
     derived fields x lags, hour harmonics) -> MLP -> a zero-initialised (gamma, beta) per block: h * (1 + g) + b.
  3. Target = (Y - base) / C with base = the causal GLtau30 ridge (train/exp/t51/t51_base.py, --base): expanding
     window for the training days (block 0 = first 14 days has no causal base and is out of the loss), the fold's
     full-training fit for the validation / test rows.  (base - GFS) / C is also an input channel set (4 channels).
  4. Huber loss (delta 1.0 in C units) plus an auxiliary confidence head (softplus, L1 to |pred - target| with the
     prediction detached, weight 0.1; LEAP ClimSim 1st place); the confidence head is discarded at inference.
  5. One shared trunk and output head for every hour (all 24 hours in the loss, as Da) plus a low-rank per-hour
     adapter on the output head: W_out + U_h V_h, rank 4, U zero-initialised.
  6. Same-hour day-mixup: with probability 0.5 a training row (hour != 00 UTC) is mixed with a random loss row of the
     SAME hour from a DIFFERENT day, lambda = max(l, 1 - l), l ~ Beta(0.2, 0.2), inputs and targets alike.  Same hour =
     same lead time inside each day's 00 UTC-initialised WRF run, so a mix never crosses the cold start; the 00 UTC
     cold-start frames themselves are never mixed.  Input noise (0.05) is added after the mix, on the GFS channels.
Training as Da: AdamW (wd 1e-2), OneCycle (lr 1e-3, pct 0.15), 40 epochs, batch 32, dropout 0.1, grad clip 1, EMA
0.999 readout, 00 UTC prediction from the model.

  python train/exp/t51/compactnet.py --name T51N_v1_s0 --split V1 --seed 0 --base out/t51/glbase_v1.npy --light --out out/t51
Outputs: <name>_val_scored.npy (float16, scored validation hours, RH clipped), <name>.json; without --light also
<name>_test_scored.npy and <name>.pt (EMA weights, confidence head included but unused).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from common import load, score, splits, hours, gfs_to_wrf, lag_index, C


def derived_fields(X, glat, glon):          # verbatim from train/exp/t46/dualnet.py
    """(N,17,13,4) RH %, T K, U, V m/s on the GFS grid (row 0 = north) -> (N,17,13,3): divergence and relative
    vorticity (1e-5 s-1, centred differences, one-sided at the edges), dew point (K, Magnus as unet.py --thermo)."""
    R = 6.371e6
    lat = np.deg2rad(np.asarray(glat, np.float64)); lon = np.deg2rad(np.asarray(glon, np.float64))
    U, V = X[..., 2].astype(np.float64), X[..., 3].astype(np.float64)
    coslat = np.cos(lat)[None, :, None]
    dx = lambda f: np.gradient(f, lon, axis=2) / (R * coslat)
    dy = lambda f: np.gradient(f, lat, axis=1) / R
    div = dx(U) + dy(V)
    vort = dx(V) - dy(U)
    Tc = X[..., 1].astype(np.float64) - 273.15
    es = 6.112 * np.exp(17.62 * Tc / (243.12 + Tc))
    e = np.clip(X[..., 0], 1, 100) / 100 * es
    g = np.log(e / 6.112)
    Td = 243.12 * g / (17.62 - g) + 273.15
    return np.stack([div * 1e5, vort * 1e5, Td], -1).astype(np.float32)


def make_grid(glat, glon, wlat, wlon, dev):  # verbatim from train/exp/t46/dualnet.py
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    sy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    sx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    return torch.tensor(np.stack([sx, sy], -1)[None], dtype=torch.float32, device=dev)


class LN2d(nn.Module):
    """LayerNorm over the channels of every pixel separately (no spatial statistics)."""
    def __init__(s, c):
        super().__init__()
        s.w, s.b = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))

    def forward(s, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],), s.w, s.b).permute(0, 3, 1, 2)


class Block(nn.Module):
    """unet.py's Block with LN2d instead of GroupNorm and a zero-initialised FiLM before the last GELU."""
    def __init__(s, i, o, p, cdim):
        super().__init__()
        s.c1, s.n1, s.d = nn.Conv2d(i, o, 3, padding=1), LN2d(o), nn.Dropout2d(p)
        s.c2, s.n2 = nn.Conv2d(o, o, 3, padding=1), LN2d(o)
        s.film = nn.Linear(cdim, 2 * o)
        nn.init.zeros_(s.film.weight); nn.init.zeros_(s.film.bias)
        s.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x, cond):
        h = s.d(F.gelu(s.n1(s.c1(x))))
        h = s.n2(s.c2(h))
        g, b = s.film(cond)[:, :, None, None].chunk(2, 1)
        return F.gelu(h * (1 + g) + b) + s.skip(x)


class CoarseEncoder(nn.Module):
    """dualnet.py's coarse encoder (17x13 -> 9x7 -> 5x4, global context, upsampling path) with LN2d."""
    def __init__(s, cin, wc=32, cout=24, w2=48):
        super().__init__()
        cv = lambda i, o, st=1: nn.Conv2d(i, o, 3, stride=st, padding=1)
        s.s1 = nn.Sequential(cv(cin, wc), LN2d(wc), nn.GELU(), cv(wc, wc), LN2d(wc), nn.GELU())
        s.s2 = nn.Sequential(cv(wc, w2, 2), LN2d(w2), nn.GELU(), cv(w2, w2), LN2d(w2), nn.GELU())
        s.s3 = nn.Sequential(cv(w2, w2, 2), LN2d(w2), nn.GELU(), cv(w2, w2), LN2d(w2), nn.GELU())
        s.glob = nn.Sequential(nn.Linear(w2, w2), nn.GELU())
        s.up2 = nn.Sequential(cv(2 * w2, w2), LN2d(w2), nn.GELU())
        s.up1 = nn.Sequential(cv(w2 + wc, wc), LN2d(wc), nn.GELU())
        s.out = nn.Conv2d(wc, cout, 1)

    def forward(s, x):
        a = s.s1(x); b = s.s2(a); c = s.s3(b)
        c = c + s.glob(c.mean((2, 3)))[:, :, None, None]
        u = s.up2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
        u = s.up1(torch.cat([F.interpolate(u, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1))
        return s.out(u)


class CompactNet(nn.Module):
    def __init__(s, cfine, ccoarse, cdual, w, p, grid, nstatic=8, wc=32, w2=48, cc=24, cdim=64, rank=4, nhours=24):
        super().__init__()
        s.register_buffer("grid", grid, persistent=False)
        s.coarse = nn.Sequential(nn.Conv2d(ccoarse, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.learned = nn.Parameter(torch.zeros(1, nstatic, 70, 35))
        s.cond = nn.Sequential(nn.Linear(cdual, cdim), nn.GELU(), nn.Linear(cdim, cdim), nn.GELU())
        c0 = cfine + w + nstatic
        s.e1, s.e2, s.e3 = Block(c0, w, p, cdim), Block(w, 2 * w, p, cdim), Block(2 * w, 4 * w, p, cdim)
        s.cenc = CoarseEncoder(cdual, wc, cc, w2)
        s.cdrop = nn.Dropout2d(p)
        s.mid = Block(4 * w + cc, 8 * w, p, cdim)
        s.u3, s.d3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), Block(8 * w + cc, 4 * w, p, cdim)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), Block(4 * w, 2 * w, p, cdim)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), Block(2 * w, w, p, cdim)
        s.head = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)
        s.U = nn.Parameter(torch.zeros(nhours, 4, rank))                     # per-hour low-rank adapter, U zero-init
        s.V = nn.Parameter(torch.randn(nhours, rank, w) / np.sqrt(w))
        s.conf = nn.Conv2d(w, 4, 1)                                          # auxiliary confidence head

    def forward(s, fine, coarse, dual, hour):
        B = fine.shape[0]
        g = s.grid.expand(B, -1, -1, -1)
        cond = s.cond(dual.mean((2, 3)))                                     # domain means of the coarse fields
        c = F.grid_sample(s.coarse(coarse), g, align_corners=True)
        x = torch.cat([fine, c, s.learned.expand(B, -1, -1, -1)], 1)
        x = F.pad(x, (0, 5, 0, 2), mode="replicate")                         # 70x35 -> 72x40
        z = F.grid_sample(s.cdrop(s.cenc(dual)), g, align_corners=True)
        z = F.pad(z, (0, 5, 0, 2), mode="replicate")
        z4, z8 = F.avg_pool2d(z, 4), F.avg_pool2d(z, 8)                      # 18x10, 9x5
        e1 = s.e1(x, cond); e2 = s.e2(F.max_pool2d(e1, 2), cond); e3 = s.e3(F.max_pool2d(e2, 2), cond)
        m = s.mid(torch.cat([F.max_pool2d(e3, 2), z8], 1), cond)
        y = s.d3(torch.cat([s.u3(m), e3, z4], 1), cond)
        y = s.d2(torch.cat([s.u2(y), e2], 1), cond)
        y = s.d1(torch.cat([s.u1(y), e1], 1), cond)[:, :, :70, :35]
        a = torch.einsum("brc,bchw->brhw", s.V[hour], y)
        o = s.head(y) + torch.einsum("bor,brhw->bohw", s.U[hour], a)
        return o, F.softplus(s.conf(y))


def mix_partners(rows, hall, day, by_hour, rng, p):
    """Same-hour day-mixup partners: (mask (B,), partner rows (B,)).  Rows at 00 UTC are never mixed; a partner has
    the same hour and a different day (drawn from by_hour[h], the loss rows of hour h)."""
    B = len(rows)
    mix = (rng.random(B) < p) & (hall[rows] != 0)
    part = rows.copy()
    for i in np.flatnonzero(mix):
        cand = by_hour[hall[rows[i]]]
        j = cand[rng.integers(len(cand))]
        if day[j] == day[rows[i]]:                                           # one redraw, else no mix
            j = cand[rng.integers(len(cand))]
        if day[j] == day[rows[i]]:
            mix[i] = False
        else:
            part[i] = j
    return mix, part


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="V1", choices=["VM", "V1", "full"])
    p.add_argument("--base", required=True, help="glbase_<ctx>.npy from t51_base.py for the same split")
    p.add_argument("--lags", default="-2,-1,0,1,2")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--wc", type=int, default=32)
    p.add_argument("--w2", type=int, default=48)
    p.add_argument("--cc", type=int, default=24)
    p.add_argument("--cdim", type=int, default=64)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--huber", type=float, default=1.0)
    p.add_argument("--conf-w", type=float, default=0.1)
    p.add_argument("--mixup-p", type=float, default=0.5)
    p.add_argument("--mixup-alpha", type=float, default=0.2)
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
    a = p.parse_args()
    assert a.split != "full" or not a.light, "--split full needs the test outputs (drop --light)"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed + 1000)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    lags = [int(x) for x in a.lags.split(",")]
    L = len(lags)
    t0 = time.time()

    # ---------------- data: dualnet.py / unet.py default path ----------------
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
    day = np.array([int(s[:8]) for s in tall])
    idx = np.concatenate([lag_index(d["ttr"], lags), lag_index(d["tte"], lags) + ntr])
    G_tr = Gall[:ntr]
    _h = hours(d["ttr"])
    corr = np.stack([(Ytr - G_tr)[tr & (_h == k)].mean(0) for k in range(24)])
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
    Dall = derived_fields(Xall, d["glat"], d["glon"])
    mu_d = Dall[:ntr][tr].mean((0, 1, 2)); sd_d = Dall[:ntr][tr].std((0, 1, 2))
    Dn = (Dall - mu_d) / sd_d
    del Dall

    # ---------------- causal GLtau30 base ----------------
    R = np.load(a.base)
    assert R.shape == Gall.shape, (R.shape, Gall.shape)
    okb = np.isfinite(R).all((1, 2, 3))
    tr_ok = tr & okb[:ntr]
    assert okb[ntr:].all() and okb[:ntr][va].all(), "base missing on validation / test rows"
    assert not (~tr & ~okb[:ntr]).any(), "base NaN outside the training rows"
    n_block0 = int((tr & ~okb[:ntr]).sum())
    R = np.nan_to_num(R, nan=0.0)                                            # block-0 rows: never loss rows
    base = (Gall + R).astype(np.float32)
    Rn = (R / C.astype(np.float32)).astype(np.float32)
    del R

    T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32, device=dev)
    Gn_t = T(Gn).permute(0, 3, 1, 2)
    Xn_t = T(Xn).permute(0, 3, 1, 2)
    Dn_t = T(Dn).permute(0, 3, 1, 2)
    base_t = T(base).permute(0, 3, 1, 2)
    Rn_t = T(Rn).permute(0, 3, 1, 2)
    corr_t = T(corr_n).permute(0, 3, 1, 2)
    S_t = T(static)[None]
    C_t = T(C)[None, :, None, None]
    Yfull = np.concatenate([Ytr, np.zeros((len(tall) - ntr,) + Ytr.shape[1:], np.float32)])
    Y_t = T(Yfull).permute(0, 3, 1, 2)
    del Yfull, Gn, Xn, Dn, base, Rn
    idx_t = torch.tensor(idx, device=dev)
    h_t = torch.tensor(hall, device=dev)

    def make_batch(ii):
        B = len(ii)
        lag_i = idx_t[ii]
        g = Gn_t[lag_i].reshape(B, 4 * L, 70, 35)
        x = Xn_t[lag_i].reshape(B, 4 * L, 17, 13)
        dd = Dn_t[lag_i].reshape(B, 3 * L, 17, 13)
        ang = 2 * np.pi * h_t[ii].float() / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
        fine = torch.cat([g, Rn_t[ii], corr_t[h_t[ii]], S_t.expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)], 1)
        coarse = torch.cat([x, hh.expand(B, 2, 17, 13)], 1)
        dual = torch.cat([x, dd, hh.expand(B, 2, 17, 13)], 1)
        return fine, coarse, dual

    cfine = 4 * L + 4 + 4 + static.shape[0] + 2
    ccoarse, cdual = 4 * L + 2, 7 * L + 2
    mk = lambda: CompactNet(cfine, ccoarse, cdual, a.width, a.drop, GRID, wc=a.wc, w2=a.w2, cc=a.cc, cdim=a.cdim,
                            rank=a.rank).to(dev)
    model, ema = mk(), mk()
    ema.load_state_dict(model.state_dict()); ema.eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    nparams = sum(q.numel() for q in model.parameters())
    nconf = sum(q.numel() for q in model.conf.parameters())

    tr_i = np.flatnonzero(tr_ok)
    if a.max_train:
        tr_i = tr_i[:a.max_train]
    by_hour = {h: tr_i[hall[tr_i] == h] for h in range(24)}
    steps = a.epochs * int(np.ceil(len(tr_i) / a.bs))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    print(f"params {nparams} (confidence head {nconf}), loss rows {len(tr_i)} (block 0 dropped {n_block0}), "
          f"steps {steps}, device {dev}", flush=True)

    @torch.no_grad()
    def predict(net, ii):
        out = []
        for k in range(0, len(ii), 64):
            b = torch.tensor(ii[k:k + 64], device=dev)
            fine, coarse, dual = make_batch(b)
            o, _ = net(fine, coarse, dual, h_t[b])
            out.append((base_t[b] + o * C_t).permute(0, 2, 3, 1).cpu().numpy())
        P = np.concatenate(out)
        P[..., 0] = np.clip(P[..., 0], 0, 100)
        return P

    va_i = np.where(va)[0]
    hist, nmix = [], 0
    ng = 4 * L
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(tr_i)
        tot = totc = 0.0
        for k in range(0, len(perm), a.bs):
            rows = perm[k:k + a.bs]
            b = torch.tensor(rows, device=dev)
            fine, coarse, dual = make_batch(b)
            target = (Y_t[b] - base_t[b]) / C_t
            if a.mixup_p > 0:
                mix, part = mix_partners(rows, hall, day, by_hour, rng, a.mixup_p)
                if mix.any():
                    lam = rng.beta(a.mixup_alpha, a.mixup_alpha, len(rows))
                    lam = np.where(mix, np.maximum(lam, 1 - lam), 1.0).astype(np.float32)
                    pb = torch.tensor(part, device=dev)
                    f2, c2, d2 = make_batch(pb)
                    l4 = torch.tensor(lam, device=dev)[:, None, None, None]
                    fine, coarse, dual = (l4 * u + (1 - l4) * v for u, v in ((fine, f2), (coarse, c2), (dual, d2)))
                    target = l4 * target + (1 - l4) * (Y_t[pb] - base_t[pb]) / C_t
                    nmix += int(mix.sum())
            if a.noise > 0:
                fine = torch.cat([fine[:, :ng] + a.noise * torch.randn_like(fine[:, :ng]), fine[:, ng:]], 1)
                coarse = torch.cat([coarse[:, :ng] + a.noise * torch.randn_like(coarse[:, :ng]), coarse[:, ng:]], 1)
                dual = torch.cat([dual[:, :7 * L] + a.noise * torch.randn_like(dual[:, :7 * L]), dual[:, 7 * L:]], 1)
            o, cf = model(fine, coarse, dual, h_t[b])
            lh = F.huber_loss(o, target, delta=a.huber, reduction="none").mean((2, 3)).mean()
            lc = (cf - (o.detach() - target).abs()).abs().mean()
            loss = lh + a.conf_w * lc
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tot += lh.item() * len(rows); totc += lc.item() * len(rows)
        row = {"ep": ep + 1, "loss": tot / len(perm), "conf": totc / len(perm)}
        if len(va_i) and ((ep + 1) % 5 == 0 or ep + 1 == a.epochs):         # logged only, never used to pick an epoch
            row["val"] = score(predict(ema, va_i), Ytr[va_i], d["ttr"][va_i])[0]
        hist.append(row)
        print(json.dumps(row), flush=True)

    res = {"name": a.name, "model": "T51 compactnet", "args": vars(a), "params": nparams, "params_conf_head": nconf,
           "loss_rows": int(len(tr_i)), "block0_rows_dropped": n_block0, "mixed_rows": nmix, "hist": hist}
    if len(va_i):
        Pva = predict(ema, va_i)
        tv = d["ttr"][va_i]
        s, r = score(Pva, Ytr[va_i], tv)
        bv = (base_t[torch.tensor(va_i, device=dev)]).permute(0, 2, 3, 1).cpu().numpy()
        bv[..., 0] = np.clip(bv[..., 0], 0, 100)
        res.update({"val_score": s, "val_rmse": {k: float(v) for k, v in r.items()},
                    "base_val_score": score(bv, Ytr[va_i], tv)[0]})
        ms = hours(tv) % 3 == 0
        np.save(f"{a.out}/{a.name}_val_scored.npy", np.ascontiguousarray(Pva[ms]).astype(np.float16))
    if not a.light:
        te_i = np.arange(ntr, len(tall))
        Pte = predict(ema, te_i)
        np.save(f"{a.out}/{a.name}_test_scored.npy", np.ascontiguousarray(Pte[hall[te_i] % 3 == 0]).astype(np.float16))
        torch.save(ema.state_dict(), f"{a.out}/{a.name}.pt")
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=1)
    print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", "base_val_score", "val_rmse", "params",
                                                         "loss_rows", "block0_rows_dropped", "minutes")}), flush=True)


if __name__ == "__main__":
    main()
