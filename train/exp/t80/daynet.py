"""T80: DayNet, a whole-day, whole-domain spatio-temporal net trained from scratch (odd/tasks/model-iteration.md T80,
S38; rules in train/exp/t80/PREREG.md).

One sample = one WRF day D (WRF is a daily 00 UTC cold start, L21/L54): 30 GFS frames on the full 17x13 grid
(D-1 18 UTC .. D 23 UTC) -> per-frame conv encoder (17x13 -> 9x7 tokens) -> temporal transformer across the 30 frames
(learned frame embeddings, attention across hours at every 9x7 position, per-frame spatial conv mix) -> per target hour
a decoder (tokens + frame map at 17x13, grid_sample onto 70x35) -> GroupNorm U-Net fine branch with the interpolated
GFS of that hour, the bias channel, terrain and hour -> residual over the bias base for all 24 hours jointly.

Data, bias base, normalisation, static terrain, grid and the U-Net Block are copied from train/exp/t46/dualnet.py
(its unet.py-default path); neither unet.py nor dualnet.py is edited or imported (both run code at import/CLI level).

  python train/exp/t80/daynet.py --name T80N_v1_s0 --split V1 --seed 0 --light --out out/t80
  python train/exp/t80/daynet.py --name T80N_full_s0 --split full --seed 0 --out out/t80
Outputs: <name>_val_scored.npy (float16, scored validation hours in row order, RH clipped, as Da), <name>.json;
without --light also <name>_test_scored.npy (float16, scored test hours in row order) and <name>.pt (EMA weights).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from common import load, score, splits, hours, gfs_to_wrf, C

PREV = 6                       # hours of the previous evening (D-1 18..23 UTC)
NF = 24 + PREV                 # frames per sample


def day_frames(times, offset=0):
    """Days of one period (sorted 'YYYYMMDDHH' strings).  Returns days, frames (nd, NF) row indices (+offset) of D-1 18
    .. D 23 UTC with the nearest available hour of the period for a missing one (ties -> earlier), and present (nd, NF)
    True where the frame's own hour exists.  Targets = frames[:, PREV:] masked by present[:, PREV:]."""
    t = np.asarray(times).astype(str)
    th = np.array([np.datetime64(f"{k[:4]}-{k[4:6]}-{k[6:8]}T{k[8:10]}", "h") for k in t]).astype(np.int64)
    assert (np.diff(th) > 0).all(), "times must be sorted and unique"
    days = sorted(set(k[:8] for k in t))
    fr = np.empty((len(days), NF), np.int64)
    pr = np.empty((len(days), NF), bool)
    for i, dd in enumerate(days):
        h0 = np.datetime64(f"{dd[:4]}-{dd[4:6]}-{dd[6:8]}T00", "h").astype(np.int64)
        want = h0 + np.arange(-PREV, 24)
        j = np.abs(th[None, :] - want[:, None]).argmin(1)          # first minimum -> the earlier hour on ties
        fr[i] = j + offset
        pr[i] = th[j] == want
    return days, fr, pr


def derived_fields(X, glat, glon):
    """Copy of train/exp/t46/dualnet.derived_fields: divergence, vorticity (1e-5 s-1) and dew point (K) on 17x13."""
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


def make_grid(glat, glon, wlat, wlon, dev):
    """Copy of train/exp/t46/dualnet.make_grid (GFS row 0 = north, WRF row 0 = south)."""
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    sy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    sx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    return torch.tensor(np.stack([sx, sy], -1)[None], dtype=torch.float32, device=dev)


class Block(nn.Module):                          # verbatim from train/exp/unet.py (via t46/dualnet.py)
    def __init__(s, i, o, p):
        super().__init__()
        s.net = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(), nn.Dropout2d(p),
                              nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        s.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x):
        return s.net(x) + s.skip(x)


def cgg(i, o, st=1):
    return [nn.Conv2d(i, o, 3, stride=st, padding=1), nn.GroupNorm(8, o), nn.GELU()]


class FrameEncoder(nn.Module):
    """Shared per-frame encoder on the full 17x13 grid -> (frame map at 17x13, tokens at 9x7)."""
    def __init__(s, cin, wc, D):
        super().__init__()
        s.s1 = nn.Sequential(*cgg(cin, wc), *cgg(wc, wc))
        s.s2 = nn.Sequential(*cgg(wc, D, 2), *cgg(D, D))

    def forward(s, x):
        a = s.s1(x)
        return a, s.s2(a)


class TBlock(nn.Module):
    """Pre-LN self-attention across the frames at every token position + MLP, then a per-frame spatial conv mix."""
    def __init__(s, D, heads, p):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.att = nn.MultiheadAttention(D, heads, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(p), nn.Linear(2 * D, D))
        s.sp = nn.Sequential(*cgg(D, D))

    def forward(s, z):                            # z (B, T, D, H, W)
        B, T, D, H, W = z.shape
        q = z.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, D)
        h = s.n1(q)
        q = q + s.att(h, h, h, need_weights=False)[0]
        q = q + s.mlp(s.n2(q))
        y = q.reshape(B, H, W, T, D).permute(0, 3, 4, 1, 2).reshape(B * T, D, H, W)
        y = y + s.sp(y)
        return y.reshape(B, T, D, H, W)


class DayNet(nn.Module):
    def __init__(s, cin, cfine, grid, D=96, wc=48, cc=48, w=48, p=0.1, heads=4, nblocks=3, nstatic=8):
        super().__init__()
        s.register_buffer("grid", grid, persistent=False)
        s.enc = FrameEncoder(cin, wc, D)
        s.tpos = nn.Parameter(torch.randn(1, NF, D, 1, 1) * 0.02)          # learned frame (= hour, lead) embedding
        s.tblocks = nn.ModuleList([TBlock(D, heads, p) for _ in range(nblocks)])
        s.dec = nn.Sequential(*cgg(D + wc, cc), *cgg(cc, cc))
        s.cdrop = nn.Dropout2d(p)
        s.learned = nn.Parameter(torch.zeros(1, nstatic, 70, 35))
        c0 = cfine + cc + nstatic
        s.e1, s.e2, s.e3 = Block(c0, w, p), Block(w, 2 * w, p), Block(2 * w, 4 * w, p)
        s.mid = Block(4 * w + cc, 8 * w, p)
        s.u3, s.d3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), Block(8 * w, 4 * w, p)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), Block(4 * w, 2 * w, p)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), Block(2 * w, w, p)
        s.head = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)

    def forward(s, frames, fine):
        """frames (B, NF, cin, 17, 13); fine (B*24, cfine, 70, 35) -> residual (B*24, 4, 70, 35), day-major."""
        B = frames.shape[0]
        a, z = s.enc(frames.flatten(0, 1))
        z = z.reshape(B, NF, *z.shape[1:]) + s.tpos
        for blk in s.tblocks:
            z = blk(z)
        zt = z[:, PREV:].flatten(0, 1)
        at = a.reshape(B, NF, *a.shape[1:])[:, PREV:].flatten(0, 1)
        u = F.interpolate(zt, size=at.shape[-2:], mode="bilinear", align_corners=True)
        c = s.cdrop(s.dec(torch.cat([u, at], 1)))
        c = F.grid_sample(c, s.grid.expand(c.shape[0], -1, -1, -1), align_corners=True)     # (B*24, cc, 70, 35)
        n = c.shape[0]
        x = torch.cat([fine, c, s.learned.expand(n, -1, -1, -1)], 1)
        x = F.pad(x, (0, 5, 0, 2), mode="replicate")                                         # 70x35 -> 72x40
        c8 = F.avg_pool2d(F.pad(c, (0, 5, 0, 2), mode="replicate"), 8)                       # 9x5
        e1 = s.e1(x); e2 = s.e2(F.max_pool2d(e1, 2)); e3 = s.e3(F.max_pool2d(e2, 2))
        m = s.mid(torch.cat([F.max_pool2d(e3, 2), c8], 1))
        y = s.d3(torch.cat([s.u3(m), e3], 1))
        y = s.d2(torch.cat([s.u2(y), e2], 1))
        y = s.d1(torch.cat([s.u1(y), e1], 1))
        return s.head(y)[:, :, :70, :35]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="V1", choices=["VM", "V1", "full"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=2, help="days per batch")
    p.add_argument("--width", type=int, default=48, help="fine U-Net width")
    p.add_argument("--dmodel", type=int, default=96, help="token width (9x7) of the temporal transformer")
    p.add_argument("--wc", type=int, default=48, help="coarse encoder width at 17x13")
    p.add_argument("--cc", type=int, default=48, help="decoder channels grid-sampled onto 70x35")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--nblocks", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--scoredw", type=float, default=2.0, help="loss weight of the scored hours (00, 03, ..., 21 UTC)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out")
    p.add_argument("--light", action="store_true", help="validation only: no test predictions, no weights")
    p.add_argument("--max-days", type=int, default=0, help="smoke test only: the first N training days")
    a = p.parse_args()
    assert a.split != "full" or not a.light, "--split full needs the test outputs (drop --light)"

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    # ---------------- data: train/exp/t46/dualnet.py (unet.py default path, --target bias) ----------------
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
    G_tr = Gall[:ntr]
    _h = hours(d["ttr"])
    corr = np.stack([(Ytr - G_tr)[tr & (_h == k)].mean(0) for k in range(24)])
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
    Dall = derived_fields(Xall, d["glat"], d["glon"])
    mu_d = Dall[:ntr][tr].mean((0, 1, 2)); sd_d = Dall[:ntr][tr].std((0, 1, 2))
    Dn = (Dall - mu_d) / sd_d
    del Dall

    # ---------------- day samples (train and test periods separately, as lag_index) ----------------
    dtr, ftr, ptr = day_frames(d["ttr"], 0)
    dte, fte, pte = day_frames(d["tte"], ntr)
    days = dtr + dte
    FR = np.concatenate([ftr, fte])
    PR = np.concatenate([ptr, pte])
    TG, OK = FR[:, PREV:], PR[:, PREV:]
    in_tr = np.array([tr[TG[i][OK[i]]].all() if i < len(dtr) else False for i in range(len(days))])
    in_va = np.array([va[TG[i][OK[i]]].all() if i < len(dtr) else False for i in range(len(days))])
    for i in range(len(dtr)):
        assert in_tr[i] or in_va[i] or not (tr[TG[i][OK[i]]].any() or va[TG[i][OK[i]]].any()), days[i]
    tr_d = np.flatnonzero(in_tr)
    if a.max_days:
        tr_d = tr_d[:a.max_days]
    va_d = np.flatnonzero(in_va)
    te_d = np.arange(len(dtr), len(days))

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
    FR_t = torch.tensor(FR, device=dev)
    OK_t = torch.tensor(OK, device=dev)
    fh = (np.arange(NF) - PREV) % 24                                        # hour of day of each frame
    ang = 2 * np.pi * fh / 24
    FHH = T(np.stack([np.sin(ang), np.cos(ang)], 1))                         # (NF, 2)
    WH = T(np.where(np.arange(24) % 3 == 0, a.scoredw, 1.0))                 # (24,) loss weight per target hour
    HR24 = torch.arange(24, device=dev)

    def make_batch(di, noise=0.0):
        B = len(di)
        fr = FR_t[di]                                                        # (B, NF)
        x = Xn_t[fr]                                                         # (B, NF, 4, 17, 13)
        dd = Dn_t[fr]
        tg = fr[:, PREV:].reshape(-1)                                        # (B*24,)
        g = Gn_t[tg]
        if noise > 0:
            x = x + noise * torch.randn_like(x); dd = dd + noise * torch.randn_like(dd); g = g + noise * torch.randn_like(g)
        hh = FHH[None, :, :, None, None].expand(B, NF, 2, 17, 13)
        frames = torch.cat([x, dd, hh], 2)
        h24 = HR24.repeat(B)
        fine = torch.cat([g, corr_t[h24], S_t.expand(len(tg), -1, -1, -1),
                          FHH[PREV:][h24][..., None, None].expand(-1, 2, 70, 35)], 1)
        return frames, fine, tg, h24

    cin, cfine = 4 + 3 + 2, 4 + 4 + static.shape[0] + 2
    mk = lambda: DayNet(cin, cfine, GRID, D=a.dmodel, wc=a.wc, cc=a.cc, w=a.width, p=a.drop, heads=a.heads,
                        nblocks=a.nblocks).to(dev)
    model = mk()
    ema = mk()
    ema.load_state_dict(model.state_dict()); ema.eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    nparams = sum(q.numel() for q in model.parameters())
    parts = {k: sum(q.numel() for q in getattr(model, k).parameters()) for k in ("enc", "tblocks", "dec")}
    parts["fine"] = nparams - sum(parts.values()) - model.tpos.numel()
    steps = a.epochs * int(np.ceil(len(tr_d) / a.bs))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    print(f"params {nparams} {parts}, train days {len(tr_d)} ({days[tr_d[0]]}..{days[tr_d[-1]]}), val days {len(va_d)}, "
          f"steps {steps}, device {dev}", flush=True)

    @torch.no_grad()
    def predict(net, di_all):
        """Predictions for every present target hour of the given days -> (rows, P) with P (n, 70, 35, 4), RH clipped."""
        rows, out = [], []
        for k in range(0, len(di_all), a.bs):
            di = torch.tensor(di_all[k:k + a.bs], device=dev)
            frames, fine, tg, _ = make_batch(di)
            P = base_t[tg] + net(frames, fine) * C_t
            ok = OK_t[di].reshape(-1)
            rows.append(tg[ok].cpu().numpy()); out.append(P[ok].permute(0, 2, 3, 1).cpu().numpy())
        rows, P = np.concatenate(rows), np.concatenate(out)
        P[..., 0] = np.clip(P[..., 0], 0, 100)
        return rows, P

    def ordered(net, di_all, want):
        """Predictions for the rows `want` (in that order)."""
        rows, P = predict(net, di_all)
        pos = {int(r): i for i, r in enumerate(rows)}
        assert len(pos) == len(rows) and all(int(r) in pos for r in want), "prediction rows != wanted rows"
        return P[[pos[int(r)] for r in want]]

    va_i = np.flatnonzero(va)
    hist = []
    for ep in range(a.epochs):
        model.train()
        perm = np.random.permutation(tr_d)
        tot = 0.0
        for k in range(0, len(perm), a.bs):
            di = torch.tensor(perm[k:k + a.bs], device=dev)
            frames, fine, tg, h24 = make_batch(di, a.noise)
            target = (Y_t[tg] - base_t[tg]) / C_t
            se = ((model(frames, fine) - target) ** 2).mean((2, 3))           # (B*24, 4)
            w = WH[h24] * OK_t[di].reshape(-1).float()
            loss = (se.mean(1) * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tot += loss.item() * len(di)
        row = {"ep": ep + 1, "loss": tot / len(perm), "min": round((time.time() - t0) / 60, 2)}
        if len(va_i) and ((ep + 1) % 5 == 0 or ep + 1 == a.epochs):         # logged only, never used to pick
            row["val"] = score(ordered(ema, va_d, va_i), Ytr[va_i], d["ttr"][va_i])[0]
        hist.append(row)
        print(json.dumps(row), flush=True)

    res = {"name": a.name, "model": "T80 DayNet", "args": vars(a), "params": nparams, "param_parts": parts,
           "train_days": int(len(tr_d)), "first_train_day": days[tr_d[0]], "last_train_day": days[tr_d[-1]],
           "val_days": int(len(va_d)), "steps": steps, "hist": hist,
           "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 2 ** 20) if dev == "cuda" else None}
    if len(va_i):
        Pva = ordered(ema, va_d, va_i)
        tv = d["ttr"][va_i]
        s, r = score(Pva, Ytr[va_i], tv)
        res.update(val_score=s, val_rmse={k: float(v) for k, v in r.items()},
                   val_score_all_hours=score(Pva, Ytr[va_i])[0], val_finite=bool(np.isfinite(Pva).all()))
        ms = hours(tv) % 3 == 0
        np.save(f"{a.out}/{a.name}_val_scored.npy", np.ascontiguousarray(Pva[ms]).astype(np.float16))
    if not a.light:
        te_i = np.arange(ntr, len(tall))
        Pte = ordered(ema, te_d, te_i)
        res["test_finite"] = bool(np.isfinite(Pte).all())
        np.save(f"{a.out}/{a.name}_test_scored.npy", np.ascontiguousarray(Pte[hall[te_i] % 3 == 0]).astype(np.float16))
        torch.save(ema.state_dict(), f"{a.out}/{a.name}.pt")
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=1)
    print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", "val_rmse", "params", "minutes",
                                                         "peak_gpu_mb")}), flush=True)


if __name__ == "__main__":
    main()
