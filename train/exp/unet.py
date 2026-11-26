"""Residual U-Net downscaling experiment (runs on GPU; Colab/Kaggle).

Predicts Y - baseline, where baseline is GFS bilinear-interpolated (+ mean bias per hour/cell).
Usage: python train/exp/unet.py --name A --split V1 --lags=-2,-1,0 --target bias
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from common import load, score, splits, hours, gfs_to_wrf, lag_index, C

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--split", default="V1", choices=["V1", "V2", "full"])
p.add_argument("--lags", default="-2,-1,0,1,2")
p.add_argument("--target", default="bias", choices=["bias", "clim", "none"])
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
p.add_argument("--wind", action="store_true", help="add flow-dependent terrain channels (Le Toumelin 2024)")
a = p.parse_args()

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
Ytr = d["Ytr"]
if a.split == "full":
    tr = np.ones(ntr, bool); va = np.zeros(ntr, bool)
else:
    tr, va = splits(d["ttr"])[a.split]
hall = hours(tall)

# lag indices computed separately per period so train never borrows test hours
idx = np.concatenate([lag_index(d["ttr"], lags), lag_index(d["tte"], lags) + ntr])

# baseline (from training split only)
G_tr = Gall[:ntr]
if a.target == "bias":
    corr = np.stack([(Ytr[tr] - G_tr[tr])[hours(d["ttr"])[tr] == k].mean(0) for k in range(24)])
    base = Gall + corr[hall]
elif a.target == "clim":
    corr = np.stack([Ytr[tr][hours(d["ttr"])[tr] == k].mean(0) for k in range(24)])
    base = corr[hall]
else:
    corr = np.zeros((24,) + Gall.shape[1:], np.float32)
    base = Gall.copy()
base = base.astype(np.float32)

mu_g = G_tr[tr].mean((0, 1, 2)); sd_g = G_tr[tr].std((0, 1, 2))
mu_x = Xall[:ntr][tr].mean((0, 1, 2)); sd_x = Xall[:ntr][tr].std((0, 1, 2))
Gn = (Gall - mu_g) / sd_g
Xn = (Xall - mu_x) / sd_x
corr_n = corr / C.astype(np.float32)               # (24,70,35,4)

# static fine-grid channels
dem = d["dem"]
dz = (dem - dem.mean()) / dem.std()
gy, gx = np.gradient(dem / 3000.0)
lap = gaussian_filter(dem, 1) - gaussian_filter(dem, 4)
anom = dem - gaussian_filter(dem, 4.5)             # sub-grid elevation (~27 km smoothing)
LAT, LON = np.meshgrid(d["wlat"], d["wlon"], indexing="ij")
static = np.stack([dz, gx * 10, gy * 10, lap / lap.std(), anom / anom.std(),
                   (LAT - LAT.mean()) / LAT.std(), (LON - LON.mean()) / LON.std()]).astype(np.float32)

# grid_sample coordinates of WRF points inside GFS grid (GFS row 0 = north)
glat, glon = d["glat"], d["glon"]
sy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
sx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
GRID = torch.tensor(np.stack([sx, sy], -1)[None], dtype=torch.float32, device=dev)

_gy, _gx = np.gradient(dem.astype(np.float64), 3000.0)
slope = np.arctan(np.hypot(_gx, _gy)).astype(np.float32)
aspect = np.arctan2(-_gx, -_gy).astype(np.float32)
T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32, device=dev)
Gn_t = T(Gn).permute(0, 3, 1, 2)                   # (N,4,70,35)
Xn_t = T(Xn).permute(0, 3, 1, 2)                   # (N,4,17,13)
base_t = T(base).permute(0, 3, 1, 2)
corr_t = T(corr_n).permute(0, 3, 1, 2)             # (24,4,70,35)
S_t = T(static)[None]
C_t = T(C)[None, :, None, None]
Y_t = T(Ytr).permute(0, 3, 1, 2)
idx_t = torch.tensor(idx, device=dev)
h_t = torch.tensor(hall, device=dev)
L = len(lags)
UV_t = T(Gall[..., 2:]).permute(0, 3, 1, 2)           # raw GFS U,V on the WRF grid
slope_t, aspect_t = T(slope)[None], T(aspect)[None]
NW = 4 if a.wind else 0


def make_batch(ii, noise=0.0):
    B = len(ii)
    lag_i = idx_t[ii]                              # (B,L)
    g = Gn_t[lag_i].reshape(B, 4 * L, 70, 35)
    x = Xn_t[lag_i].reshape(B, 4 * L, 17, 13)
    if noise > 0:
        g = g + noise * torch.randn_like(g); x = x + noise * torch.randn_like(x)
    ang = 2 * np.pi * h_t[ii].float() / 24
    hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
    parts = [g, corr_t[h_t[ii]], S_t.expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)]
    if a.wind:
        uv = UV_t[ii]
        spd = torch.sqrt(uv[:, 0] ** 2 + uv[:, 1] ** 2 + 1e-6)
        wdir = torch.atan2(uv[:, 0], uv[:, 1])
        rel = wdir - aspect_t
        alpha = torch.atan(torch.tan(slope_t) * torch.cos(rel))
        parts.append(torch.stack([spd / 3, alpha * 3, torch.sin(rel) * slope_t * 3, torch.cos(rel) * slope_t * 3], 1))
    fine = torch.cat(parts, 1)
    coarse = torch.cat([x, hh.expand(B, 2, 17, 13)], 1)
    return fine, coarse


# ---------------- model ----------------
class Block(nn.Module):
    def __init__(s, i, o, p):
        super().__init__()
        s.net = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(), nn.Dropout2d(p),
                              nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        s.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(s, x):
        return s.net(x) + s.skip(x)


class UNet(nn.Module):
    def __init__(s, cfine, ccoarse, w, p, nstatic=8):
        super().__init__()
        s.coarse = nn.Sequential(nn.Conv2d(ccoarse, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.learned = nn.Parameter(torch.zeros(1, nstatic, 70, 35))
        c0 = cfine + w + nstatic
        s.e1, s.e2, s.e3 = Block(c0, w, p), Block(w, 2 * w, p), Block(2 * w, 4 * w, p)
        s.mid = Block(4 * w, 8 * w, p)
        s.u3, s.d3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), Block(8 * w, 4 * w, p)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), Block(4 * w, 2 * w, p)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), Block(2 * w, w, p)
        s.head = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)

    def forward(s, fine, coarse):
        B = fine.shape[0]
        c = F.grid_sample(s.coarse(coarse), GRID.expand(B, -1, -1, -1), align_corners=True)
        x = torch.cat([fine, c, s.learned.expand(B, -1, -1, -1)], 1)
        x = F.pad(x, (0, 5, 0, 2), mode="replicate")          # 70x35 -> 72x40
        e1 = s.e1(x); e2 = s.e2(F.max_pool2d(e1, 2)); e3 = s.e3(F.max_pool2d(e2, 2))
        m = s.mid(F.max_pool2d(e3, 2))
        y = s.d3(torch.cat([s.u3(m), e3], 1))
        y = s.d2(torch.cat([s.u2(y), e2], 1))
        y = s.d1(torch.cat([s.u1(y), e1], 1))
        return s.head(y)[:, :, :70, :35]


cfine = 4 * L + 4 + static.shape[0] + 2 + NW
model = UNet(cfine, 4 * L + 2, a.width, a.drop).to(dev)
ema = UNet(cfine, 4 * L + 2, a.width, a.drop).to(dev); ema.load_state_dict(model.state_dict()); ema.eval()
for q in ema.parameters():
    q.requires_grad_(False)
nparams = sum(q.numel() for q in model.parameters())

tr_i = np.where(tr)[0]
steps = a.epochs * int(np.ceil(len(tr_i) / a.bs))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)


@torch.no_grad()
def predict(net, ii):
    out = []
    for k in range(0, len(ii), 64):
        b = torch.tensor(ii[k:k + 64], device=dev)
        fine, coarse = make_batch(b)
        r = net(fine, coarse) * C_t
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
        loss = F.mse_loss(model(fine, coarse), target)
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
    if len(va_i) and ((ep + 1) % 5 == 0 or ep + 1 == a.epochs):
        row["val"] = score(predict(ema, va_i), Ytr[va_i], d["ttr"][va_i])[0]
    hist.append(row)
    print(json.dumps(row), flush=True)

res = {"name": a.name, "args": vars(a), "params": nparams, "minutes": (time.time() - t0) / 60, "hist": hist}
if len(va_i):
    Pva = predict(ema, va_i)
    s, r = score(Pva, Ytr[va_i], d["ttr"][va_i])
    res.update(val_score=s, val_rmse={k: float(v) for k, v in r.items()})
    np.save(f"{a.out}/{a.name}_val.npy", Pva.astype(np.float16))
Pte = predict(ema, np.arange(ntr, len(tall)))
np.save(f"{a.out}/{a.name}_test.npy", Pte.astype(np.float16))
torch.save(ema.state_dict(), f"{a.out}/{a.name}.pt")
json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=1)
print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", "val_rmse", "params", "minutes")}), flush=True)
