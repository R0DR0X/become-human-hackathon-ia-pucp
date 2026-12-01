"""T73 family S: norm-free starter-lineage net (odd/tasks/model-iteration.md T73, S36; rules in train/exp/t73/PREREG.md).

Architecture re-implemented from the description of the public notebook "intento 1 renzo rettis" (T72, L119):
a small coarse encoder on the 17x13 GFS (lags + hour), grid-sampled onto the 70x35 WRF grid, concatenated with the
interpolated GFS lags, DEM + slopes, a learned static map and the hour, then a stem conv and dilated residual blocks
at full resolution, no normalisation layer anywhere, zero-initialised 1x1 head (the net starts at the base).

Training is ours (Da / unet.py default path): target (Y - (GFS + per-(hour, cell) bias)) / C, MSE, single head, every
training hour in the loss, 00 UTC from the model, AdamW lr 1e-3 wd 1e-2, OneCycle pct 0.15, batch 32, 40 epochs,
grad clip 1, input noise 0.05, EMA 0.999 readout.  The data pipeline matches train/exp/t46/dualnet.py's fine branch
(bias base, normalisation) without the bias input channel and the 7 terrain statics (the S inputs are listed above).

  python train/exp/t73/snet.py --name T73S64_v1_s0 --split V1 --seed 0 --light --out out
  python train/exp/t73/snet.py --name T73S6_full_s0 --split full --seed 0 --dil 1,2,4,8,2,1 --out out
Outputs as dualnet.py: <name>_val_scored.npy (float16, scored validation hours, RH clipped), <name>.json; without
--light also <name>_test_scored.npy (float16) and <name>.pt (EMA weights).
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t46")]
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from common import load, score, splits, hours, gfs_to_wrf, lag_index, C
from dualnet import make_grid           # the unet.py / dualnet.py grid_sample coordinates (t46/dualnet.py unchanged)


class DilatedResidual(nn.Module):
    """x + conv3(drop(gelu(conv3_dilated(gelu(x))))): pre-activation residual unit, no normalisation."""
    def __init__(self, width, dilation, p):
        super().__init__()
        self.wide = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.local = nn.Conv2d(width, width, 3, padding=1)
        self.drop = nn.Dropout2d(p)

    def forward(self, x):
        return x + self.local(self.drop(F.gelu(self.wide(F.gelu(x)))))


class SNet(nn.Module):
    def __init__(self, n_lagch, n_static, grid, width=64, dilations=(1, 2, 4, 1), p=0.1, n_learned=8):
        super().__init__()
        self.register_buffer("grid", grid, persistent=False)
        self.coarse = nn.Sequential(nn.Conv2d(n_lagch + 2, width, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.learned = nn.Parameter(torch.zeros(1, n_learned, 70, 35))
        self.stem = nn.Conv2d(width + n_lagch + n_static + n_learned + 2, width, 3, padding=1)
        self.body = nn.Sequential(*[DilatedResidual(width, d, p) for d in dilations])
        self.head = nn.Conv2d(width, 4, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, coarse, fine, static, hh):
        """coarse (B, 4L, 17, 13), fine (B, 4L, 70, 35), static (1, S, 70, 35), hh (B, 2) -> (B, 4, 70, 35)."""
        B = coarse.shape[0]
        hc = hh[:, :, None, None]
        z = self.coarse(torch.cat([coarse, hc.expand(B, 2, *coarse.shape[2:])], 1))
        z = F.grid_sample(z, self.grid.expand(B, -1, -1, -1), align_corners=True)
        x = torch.cat([z, fine, static.expand(B, -1, -1, -1), self.learned.expand(B, -1, -1, -1),
                       hc.expand(B, 2, 70, 35)], 1)
        return self.head(F.gelu(self.body(self.stem(x))))


def terrain(dem):
    """DEM z-score and its two slopes (np.gradient along rows / columns, each divided by its std): (3, 70, 35)."""
    sy, sx = np.gradient(dem.astype(np.float64))
    return np.stack([(dem - dem.mean()) / dem.std(), sy / (sy.std() + 1e-6), sx / (sx.std() + 1e-6)]).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="V1", choices=["VM", "V1", "full"])
    p.add_argument("--lags", default="-2,-1,0,1,2")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--dil", default="1,2,4,1", help="dilation of each residual block (its length = number of blocks)")
    p.add_argument("--epochs", type=int, default=40)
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
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    lags = [int(x) for x in a.lags.split(",")]
    dil = tuple(int(x) for x in a.dil.split(","))
    L = len(lags)
    t0 = time.time()

    # ---- data: the Da / unet.py bias base and input normalisation (fold training rows only)
    d = load()
    Xall = np.concatenate([d["Xtr"], d["Xte"]])
    tall = np.concatenate([d["ttr"], d["tte"]])
    ntr = len(d["ttr"])
    Gall = gfs_to_wrf(Xall, d)
    Ytr = d["Ytr"]
    if a.split == "full":
        tr, va = np.ones(ntr, bool), np.zeros(ntr, bool)
    else:
        tr, va = splits(d["ttr"])[a.split]
    hall = hours(tall)
    idx = np.concatenate([lag_index(d["ttr"], lags), lag_index(d["tte"], lags) + ntr])
    G_tr = Gall[:ntr]
    htr = hall[:ntr]
    bias = np.stack([(Ytr - G_tr)[tr & (htr == k)].mean(0) for k in range(24)])       # (24, 70, 35, 4)
    base = (Gall + bias[hall]).astype(np.float32)
    mu_g, sd_g = G_tr[tr].mean((0, 1, 2)), G_tr[tr].std((0, 1, 2))
    mu_x, sd_x = Xall[:ntr][tr].mean((0, 1, 2)), Xall[:ntr][tr].std((0, 1, 2))
    static = terrain(d["dem"])
    GRID = make_grid(d["glat"], d["glon"], d["wlat"], d["wlon"], dev)

    T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32, device=dev)
    Gn_t = T((Gall - mu_g) / sd_g).permute(0, 3, 1, 2)
    Xn_t = T((Xall - mu_x) / sd_x).permute(0, 3, 1, 2)
    base_t = T(base).permute(0, 3, 1, 2)
    S_t = T(static)[None]
    C_t = T(C)[None, :, None, None]
    Y_t = T(np.concatenate([Ytr, np.zeros((len(tall) - ntr,) + Ytr.shape[1:], np.float32)])).permute(0, 3, 1, 2)
    del Gall, base
    idx_t = torch.tensor(idx, device=dev)
    h_t = torch.tensor(hall, device=dev)

    def batch(ii, noise=0.0):
        B = len(ii)
        li = idx_t[ii]
        g = Gn_t[li].reshape(B, 4 * L, 70, 35)
        x = Xn_t[li].reshape(B, 4 * L, 17, 13)
        if noise > 0:
            g = g + noise * torch.randn_like(g); x = x + noise * torch.randn_like(x)
        ang = 2 * np.pi * h_t[ii].float() / 24
        return x, g, torch.stack([torch.sin(ang), torch.cos(ang)], 1)

    mk = lambda: SNet(4 * L, static.shape[0], GRID, a.width, dil, a.drop).to(dev)
    model, ema = mk(), mk()
    ema.load_state_dict(model.state_dict()); ema.eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    nparams = sum(q.numel() for q in model.parameters())
    assert not any(isinstance(m, (nn.GroupNorm, nn.BatchNorm2d, nn.LayerNorm, nn.InstanceNorm2d))
                   for m in model.modules()), "S must have no normalisation layer"
    tr_i = np.where(tr)[0]
    if a.max_train:
        tr_i = tr_i[:a.max_train]
    steps = a.epochs * int(np.ceil(len(tr_i) / a.bs))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    print(f"params {nparams}, loss rows {len(tr_i)}, steps {steps}, device {dev}, dil {dil}, width {a.width}", flush=True)

    @torch.no_grad()
    def predict(net, ii):
        out = []
        for k in range(0, len(ii), 64):
            b = torch.tensor(ii[k:k + 64], device=dev)
            x, g, hh = batch(b)
            out.append((base_t[b] + net(x, g, S_t, hh) * C_t).permute(0, 2, 3, 1).cpu().numpy())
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
            x, g, hh = batch(b, a.noise)
            target = (Y_t[b] - base_t[b]) / C_t
            loss = ((model(x, g, S_t, hh) - target) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
            tot += loss.item() * len(b)
        row = {"ep": ep + 1, "loss": tot / len(perm)}
        if len(va_i) and ((ep + 1) % 5 == 0 or ep + 1 == a.epochs):       # logged only, never used to pick an epoch
            row["val"] = score(predict(ema, va_i), Ytr[va_i], d["ttr"][va_i])[0]
        hist.append(row)
        print(json.dumps(row), flush=True)

    res = {"name": a.name, "model": "T73 snet (norm-free S)", "args": vars(a), "dilations": list(dil), "params": nparams,
           "norm_layers": 0, "loss_rows": int(len(tr_i)), "hist": hist}
    if len(va_i):
        Pva = predict(ema, va_i)
        tv = d["ttr"][va_i]
        s, r = score(Pva, Ytr[va_i], tv)
        res.update({"val_score": s, "val_rmse": {k: float(v) for k, v in r.items()},
                    "val_finite": bool(np.isfinite(Pva).all())})
        np.save(f"{a.out}/{a.name}_val_scored.npy", np.ascontiguousarray(Pva[hours(tv) % 3 == 0]).astype(np.float16))
    if not a.light:
        te_i = np.arange(ntr, len(tall))
        Pte = predict(ema, te_i)
        res["test_finite"] = bool(np.isfinite(Pte).all())
        np.save(f"{a.out}/{a.name}_test_scored.npy", np.ascontiguousarray(Pte[hall[te_i] % 3 == 0]).astype(np.float16))
        torch.save(ema.state_dict(), f"{a.out}/{a.name}.pt")
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=1)
    print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", "val_rmse", "params", "minutes")}), flush=True)


if __name__ == "__main__":
    main()
