"""T46: checks of train/exp/t46/dualnet.py (CPU, deterministic).  Each check prints PASS/FAIL; exit code 1 on a failure.

  unit   head routing, derived coarse fields (divergence, vorticity, dew point), grid_sample orientation, coarse
         encoder size, head selection and zero-init output, loss rows (00/01 UTC out)
  fine   the fine branch is the unet.py default path: digests of the prepared tensors and of the features of every
         sample (no noise) from `dualnet.py --check-fine` equal train/exp/t10_check.py on train/exp/unet.py
         (W64 / lr 1e-3 / seed 0, the T31B config); two subprocesses, ~3 min, < 3 GB each
  smoke  `dualnet.py --epochs 1 --max-train 64` writes the scored-hour float16 val file, the 00 UTC diagnostic and
         the json; 00 UTC rows equal the base (GFS + bias)

  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python train/exp/t46/check_dualnet.py [unit] [fine] [smoke]
Scratch goes to a TemporaryDirectory under the system temp dir (removed at exit).
"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..")]
import numpy as np
import torch

FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)
    if not ok:
        FAILS.append(name)


def unit():
    import dualnet as D
    # head routing: nearest scored head among 03..21 UTC, non-circular hour distance
    exp = [0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 6]
    got = [int(D.head_index(h)) for h in range(24)]
    check("head routing 00..23 UTC", got == exp, str(got))
    check("scored heads are 03..21 UTC", list(D.HEAD_HOURS) == [3, 6, 9, 12, 15, 18, 21])

    # derived coarse fields on synthetic winds over the real GFS grid
    glat = np.arange(-7.25, -11.26, -0.25); glon = np.arange(-79.0, -75.99, 0.25)
    R = 6.371e6
    xe = (np.deg2rad(glon)[None, :] * R * np.cos(np.deg2rad(glat))[:, None])       # east distance per row (m)
    yn = np.deg2rad(glat)[:, None] * R + 0 * glon[None, :]                         # north distance (m)
    a = 1e-5
    X = np.zeros((1, 17, 13, 4), np.float32)
    X[..., 0], X[..., 1] = 50.0, 290.0
    X[0, ..., 2] = a * (xe - xe.mean(1, keepdims=True))                            # u = a * x  -> div a, vort 0
    Dv = D.derived_fields(X, glat, glon)
    check("divergence of u = a x is a", np.allclose(Dv[0, 2:-2, 2:-2, 0], a * 1e5, rtol=1e-3, atol=1e-4),
          f"{Dv[0, 8, 6, 0]:.5f} vs {a * 1e5}")
    # u = a R cos(lat) (lon - lon0) also varies with latitude: d/dy = -a (lon - lon0) sin(lat) (analytic)
    dyx = -(np.deg2rad(glon) - np.deg2rad(glon).mean())[None, :] * np.sin(np.deg2rad(glat))[:, None] * a * 1e5
    check("vorticity of u = a x is -du/dy (analytic)", np.allclose(Dv[0, 2:-2, 2:-2, 1], -dyx[2:-2, 2:-2], atol=2e-5),
          f"max err {np.abs(Dv[0, 2:-2, 2:-2, 1] + dyx[2:-2, 2:-2]).max():.1e}")
    X[..., 2] = 0
    X[0, ..., 3] = a * (xe - xe.mean(1, keepdims=True))                            # v = a * x  -> vort a, div 0
    Dv = D.derived_fields(X, glat, glon)
    check("vorticity of v = a x is a", np.allclose(Dv[0, 2:-2, 2:-2, 1], a * 1e5, rtol=1e-3, atol=1e-4))
    check("divergence of v = a x is dv/dy (analytic)", np.allclose(Dv[0, 2:-2, 2:-2, 0], dyx[2:-2, 2:-2], atol=2e-5),
          f"max err {np.abs(Dv[0, 2:-2, 2:-2, 0] - dyx[2:-2, 2:-2]).max():.1e}")
    X[..., 3] = 0
    X[0, ..., 2] = a * (yn - yn.mean())                                            # u = a * y  -> vort -a
    Dv = D.derived_fields(X, glat, glon)
    check("vorticity of u = a y is -a", np.allclose(Dv[0, 2:-2, 2:-2, 1], -a * 1e5, rtol=1e-3, atol=1e-4))
    X[..., 2] = 0
    X[..., 0] = 100.0
    Dv = D.derived_fields(X, glat, glon)
    check("dew point at RH 100 equals T", np.allclose(Dv[..., 2], 290.0, atol=1e-3))
    X[..., 0] = 50.0
    Dv = D.derived_fields(X, glat, glon)
    check("dew point at RH 50, 16.85 C is ~6.35 C", abs(float(Dv[0, 0, 0, 2]) - 273.15 - 6.35) < 0.1,
          f"{float(Dv[0, 0, 0, 2]) - 273.15:.2f} C")

    # grid_sample orientation (fam_a.py / unet.py convention: GFS row 0 = north, WRF row 0 = south)
    st = np.load(D.find("static.npz"))
    gl, go, wl, wo = st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"]
    G = D.make_grid(gl, go, wl, wo, "cpu")
    m = np.stack([np.repeat(gl[:, None], len(go), 1), np.repeat(go[None, :], len(gl), 0)])[None]
    s = torch.nn.functional.grid_sample(torch.tensor(m, dtype=torch.float32), G, align_corners=True)[0].numpy()
    LAT, LON = np.meshgrid(wl, wo, indexing="ij")
    check("grid_sample of GFS lat/lon gives WRF lat/lon", np.abs(s[0] - LAT).max() < 1e-4 and np.abs(s[1] - LON).max() < 1e-4,
          f"max err lat {np.abs(s[0] - LAT).max():.2e} lon {np.abs(s[1] - LON).max():.2e}")

    # model sizes, shapes, heads
    L = 5
    cfine, ccoarse, cdual = 4 * L + 4 + 7 + 2, 4 * L + 2, 7 * L + 2
    torch.manual_seed(0)
    net = D.DualNet(cfine, ccoarse, cdual, 64, 0.1, G).eval()
    nc = sum(q.numel() for q in net.cenc.parameters())
    check("coarse encoder < 500k parameters", nc < 500_000, f"{nc}")
    B = 3
    fine, coarse, dual = torch.randn(B, cfine, 70, 35), torch.randn(B, ccoarse, 17, 13), torch.randn(B, cdual, 17, 13)
    hd = torch.tensor([0, 3, 6])
    with torch.no_grad():
        out = net(fine, coarse, dual, hd)
    check("output shape (B, 4, 70, 35) and zero at init", tuple(out.shape) == (B, 4, 70, 35) and float(out.abs().max()) == 0)
    with torch.no_grad():
        torch.nn.init.normal_(net.heads.weight, std=0.1); torch.nn.init.normal_(net.heads.bias, std=0.1)
        out = net(fine, coarse, dual, hd)
        allh = [net(fine, coarse, dual, torch.full((B,), k)) for k in range(7)]
    check("each sample uses its own head", all(torch.equal(out[i], allh[int(hd[i])][i]) for i in range(B))
          and not torch.equal(allh[0], allh[1]))
    with torch.no_grad():
        dual2 = dual.clone(); dual2[:, :, 0, 0] += 5.0                              # a corner cell outside the WRF box
        out2 = net(fine, coarse, dual2, hd)
    check("a GFS margin cell outside the WRF footprint changes the output", float((out2 - out).abs().max()) > 0)

    # training rows: fold training hours minus 00 and 01 UTC
    h = np.tile(np.arange(24), 3); tr = np.ones(72, bool); tr[60:] = False
    rows = D.train_rows(tr, h)
    check("00/01 UTC out of the loss, other training hours kept",
          set(h[rows]) == set(range(2, 24)) and len(rows) == 2 * 22 + 12 - 2 and tr[rows].all())


def fine():
    """Digests of the prepared tensors and of every sample's fine features: unet.py (t10_check) vs dualnet."""
    args = ["--lags=-2,-1,0,1,2", "--target", "bias", "--width", "64", "--lr", "1e-3", "--seed", "0"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with tempfile.TemporaryDirectory() as td:
        r1 = subprocess.run([sys.executable, os.path.join(ROOT, "train/exp/t10_check.py"), os.path.join(ROOT, "train/exp/unet.py"),
                             "--name", "chk", *args, "--light", "--out", f"{td}/u"], capture_output=True, text=True, env=env, cwd=ROOT)
        r2 = subprocess.run([sys.executable, os.path.join(HERE, "dualnet.py"), "--name", "chk", "--split", "V1", "--seed", "0",
                             "--check-fine", "--out", f"{td}/d"], capture_output=True, text=True, env=env, cwd=ROOT)
    check("t10_check on unet.py ran", r1.returncode == 0, r1.stderr[-400:])
    check("dualnet --check-fine ran", r2.returncode == 0, r2.stderr[-400:])
    if r1.returncode or r2.returncode:
        return
    u = json.loads(r1.stdout[r1.stdout.index("{"):])
    dd = json.loads(r2.stdout[r2.stdout.rindex("CHECKFINE ") + 10:].splitlines()[0])
    for k in ("Gn_t", "Xn_t", "base_t", "corr_t", "S_t", "GRID", "idx_t", "h_t", "all_features"):
        check(f"fine branch == unet.py: {k}", u.get(k) == dd.get(k), f"{u.get(k)} vs {dd.get(k)}")


def smoke():
    from common import load, splits, hours, gfs_to_wrf
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, os.path.join(HERE, "dualnet.py"), "--name", "smk", "--split", "V1", "--seed", "0",
                            "--epochs", "1", "--max-train", "64", "--light", "--out", td],
                           capture_output=True, text=True, env=env, cwd=ROOT)
        check("smoke run exits 0", r.returncode == 0, r.stderr[-600:])
        if r.returncode:
            return
        d = load()
        _, va = splits(d["ttr"])["V1"]
        tv = d["ttr"][va]; ms = hours(tv) % 3 == 0
        P = np.load(f"{td}/smk_val_scored.npy")
        P0 = np.load(f"{td}/smk_val_h03at00.npy")
        j = json.load(open(f"{td}/smk.json"))
        check("val_scored float16 at scored hours", P.dtype == np.float16 and P.shape == (int(ms.sum()), 70, 35, 4), str(P.shape))
        check("00 UTC head-03 diagnostic shape", P0.dtype == np.float16 and P0.shape == (int((hours(tv) == 0).sum()), 70, 35, 4))
        tr = splits(d["ttr"])["V1"][0]
        G = gfs_to_wrf(np.concatenate([d["Xtr"], d["Xte"]]), d)[:len(d["ttr"])]; h = hours(d["ttr"])   # as dualnet
        b0 = np.average((d["Ytr"] - G)[tr & (h == 0)], axis=0, weights=np.ones(int((tr & (h == 0)).sum()), np.float32))
        base00 = G[va][hours(tv) == 0] + b0
        base00[..., 0] = np.clip(base00[..., 0], 0, 100)
        z = hours(tv[ms]) == 0
        check("00 UTC rows = GFS + 00 UTC bias", np.abs(P[z].astype(np.float32) - base00.astype(np.float16)).max() < 1e-6)
        check("json has params, coarse params, val score", all(k in j for k in ("params", "coarse_params", "val_score", "minutes")),
              f"params {j.get('params')} coarse {j.get('coarse_params')}")
        check("no test files in --light", not any(f.endswith(("_test_scored.npy", ".pt")) for f in os.listdir(td)))


if __name__ == "__main__":
    what = sys.argv[1:] or ["unit"]
    for w in what:
        {"unit": unit, "fine": fine, "smoke": smoke}[w]()
    print("FAILED:", FAILS if FAILS else "none")
    sys.exit(1 if FAILS else 0)
