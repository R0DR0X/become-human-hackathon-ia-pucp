"""T13 family A: starter-style network (anomaly vs hour-of-day x pixel climatology), improved with our learnings.

Source design: the organizers' public starter notebook "Hackathon IA PUCP 2026 · Starter notebook"
(Kaggle competition hackathon-ia-pucp-2026, starter-notebook.ipynb, section 5 "Baseline 2 · CNN chica con relieve"):
GFS inputs z-scored, small conv encoder at 17x13, F.grid_sample to the WRF grid by coordinates, z-scored DEM +
learned static maps, conv decoder; target = (WRF - clim[hour, pixel]) / anomaly std (per variable); MSE loss.

Changes (odd/tasks/model-iteration.md, U-Net learnings L15-L33): GFS lags -2..+2 instead of t-2..t (common.lag_index,
computed per period so training never borrows test hours), input noise 0.05, AdamW wd 1e-2, OneCycle (pct 0.15),
grad-clip 1, EMA 0.999 readout, fixed 40-epoch budget (no epoch chosen on validation), evaluation on the scored hours
with the official metric (common.score), folds from common.splits (V1 = June, VM = May).  The decoder has one more
3x3 layer and the hour harmonics are also fed at 3 km.

  python train/exp/fam2/fam_a.py --name FA_v1_s0 --split V1 --seed 0 --out train/exp/out/fam2
Outputs (same layout as unet.py): <name>_val.npy (all validation hours, float16), <name>_test.npy, <name>.pt,
<name>.json (args, hist, val_score).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from common import load, score, splits, hours, lag_index

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--split", default="V1", choices=["VM", "V1", "full"])
p.add_argument("--lags", default="-2,-1,0,1,2")
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--width", type=int, default=64)
p.add_argument("--dec", type=int, default=3, help="number of 3x3 decoder layers at 3 km")
p.add_argument("--bs", type=int, default=32)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=1e-2)
p.add_argument("--noise", type=float, default=0.05)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="out")
p.add_argument("--light", action="store_true", help="do not save test predictions and weights")
p.add_argument("--max-train", type=int, default=0, help="smoke test only: use the first N training samples")
a = p.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
lags = [int(x) for x in a.lags.split(",")]
L = len(lags)
t0 = time.time()

d = load()
Xall = np.concatenate([d["Xtr"], d["Xte"]])
tall = np.concatenate([d["ttr"], d["tte"]])
ntr = len(d["ttr"])
Ytr = d["Ytr"]
if a.split == "full":
    tr, va = np.ones(ntr, bool), np.zeros(ntr, bool)
else:
    tr, va = splits(d["ttr"])[a.split]
idx = np.concatenate([lag_index(d["ttr"], lags), lag_index(d["tte"], lags) + ntr])
hall = hours(tall)
htr = hall[:ntr]

# normalization and climatology from the fold's training hours only
mu_x = Xall[:ntr][tr].mean((0, 1, 2)); sd_x = Xall[:ntr][tr].std((0, 1, 2))
clim = np.stack([Ytr[tr & (htr == k)].mean(0) for k in range(24)]).astype(np.float32)        # (24,70,35,4)
asd = np.sqrt(np.mean([((Ytr[tr & (htr == k)] - clim[k]) ** 2).mean((0, 1, 2)) * (tr & (htr == k)).sum()
                       for k in range(24)], 0) * 24 / tr.sum()).astype(np.float32)             # (4,) anomaly std
print("anomaly std", asd.round(3), flush=True)

glat, glon, wlat, wlon = d["glat"], d["glon"], d["wlat"], d["wlon"]                   # GFS row 0 = north
LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")                                       # WRF row 0 = south
gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32, device=dev)
GRID = T(np.stack([gx, gy], -1)[None])                                                  # (1,70,35,2)
dem = d["dem"]
DEM = T((dem - dem.mean()) / dem.std())[None, None]
Xn_t = T((Xall - mu_x) / sd_x).permute(0, 3, 1, 2)                                      # (N,4,17,13)
Y_t = T(Ytr).permute(0, 3, 1, 2)                                                        # (ntr,4,70,35)
CLIM_t = T(clim).permute(0, 3, 1, 2)                                                    # (24,4,70,35)
ASD_t = T(asd)[None, :, None, None]
idx_t = torch.tensor(idx, device=dev)
h_t = torch.tensor(hall, device=dev)


class Net(nn.Module):
    def __init__(s, cin, w, ndec):
        super().__init__()
        s.enc = nn.Sequential(nn.Conv2d(cin, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
                              nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        layers, c = [], w + 1 + 8 + 2
        for _ in range(ndec):
            layers += [nn.Conv2d(c, w, 3, padding=1), nn.GELU()]
            c = w
        s.dec = nn.Sequential(*layers)
        s.head = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(s.head.weight); nn.init.zeros_(s.head.bias)                      # start at climatology

    def forward(s, x, hh):                         # x: (B,4L+2,17,13), hh: (B,2)
        B = x.shape[0]
        f = F.grid_sample(s.enc(x), GRID.expand(B, -1, -1, -1), align_corners=True)     # (B,w,70,35)
        f = torch.cat([f, DEM.expand(B, -1, -1, -1), s.static.expand(B, -1, -1, -1),
                       hh[..., None, None].expand(B, 2, 70, 35)], 1)
        return s.head(s.dec(f))                    # normalized anomaly (B,4,70,35)


def make_batch(ii, noise=0.0):
    B = len(ii)
    x = Xn_t[idx_t[ii]].reshape(B, 4 * L, 17, 13)
    if noise > 0:
        x = x + noise * torch.randn_like(x)
    ang = 2 * np.pi * h_t[ii].float() / 24
    hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)
    return torch.cat([x, hh[..., None, None].expand(B, 2, 17, 13)], 1), hh


model = Net(4 * L + 2, a.width, a.dec).to(dev)
ema = Net(4 * L + 2, a.width, a.dec).to(dev); ema.load_state_dict(model.state_dict()); ema.eval()
for q in ema.parameters():
    q.requires_grad_(False)
nparams = sum(q.numel() for q in model.parameters())


@torch.no_grad()
def predict(net, ii):
    out = []
    for k in range(0, len(ii), 128):
        b = torch.tensor(ii[k:k + 128], device=dev)
        x, hh = make_batch(b)
        out.append((CLIM_t[h_t[b]] + net(x, hh) * ASD_t).permute(0, 2, 3, 1).cpu().numpy())
    P = np.concatenate(out)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


tr_i = np.where(tr)[0]
if a.max_train:
    tr_i = tr_i[:a.max_train]
va_i = np.where(va)[0]
steps = a.epochs * int(np.ceil(len(tr_i) / a.bs))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
hist = []
for ep in range(a.epochs):
    model.train()
    perm = np.random.permutation(tr_i)
    tot = 0.0
    for k in range(0, len(perm), a.bs):
        b = torch.tensor(perm[k:k + a.bs], device=dev)
        x, hh = make_batch(b, a.noise)
        target = (Y_t[b] - CLIM_t[h_t[b]]) / ASD_t
        loss = F.mse_loss(model(x, hh), target)
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
        tot += loss.item() * len(b)
    row = {"ep": ep + 1, "loss": tot / len(perm)}
    if len(va_i) and ((ep + 1) % 5 == 0 or ep + 1 == a.epochs):   # logged only, never used to pick an epoch
        row["val"] = score(predict(ema, va_i), Ytr[va_i], d["ttr"][va_i])[0]
    hist.append(row)
    print(json.dumps(row), flush=True)

res = {"name": a.name, "family": "A (starter-style)", "args": vars(a), "params": nparams,
       "minutes": (time.time() - t0) / 60, "hist": hist, "anom_std": asd.tolist()}
if len(va_i):
    Pva = predict(ema, va_i)
    s, r = score(Pva, Ytr[va_i], d["ttr"][va_i])
    res.update(val_score=s, val_rmse={k: float(v) for k, v in r.items()})
    np.save(f"{a.out}/{a.name}_val.npy", Pva.astype(np.float16))
if not a.light:
    Pte = predict(ema, np.arange(ntr, len(tall)))
    np.save(f"{a.out}/{a.name}_test.npy", Pte.astype(np.float16))
    torch.save(ema.state_dict(), f"{a.out}/{a.name}.pt")
json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=1)
print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", "val_rmse", "params", "minutes")}), flush=True)
