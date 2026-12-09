"""Da for TARGET C18a of train/submission_notebook.ipynb: inference (predict mode) and training (train mode) of the
dual-grid U-Net Da = train/exp/t46/dualnet.py --single-head --split full (the T47 Da settings, T52 seeds 0, 1, 2).

dualnet.py prepares its data, trains and predicts inside main(), so its minimal predict path is copied here:
`prepare` is the data part of main() for --split full (verbatim, without the training targets Y), and `predict_da`
is its make_batch + predict() for --single-head (one head; 00 UTC from the model, which is the primary prediction),
followed by the RH clip and the float16 storage of <name>_test_scored.npy.  The network (DualNet, CoarseEncoder,
Block), derived_fields, make_grid and head_of_hour are imported from the unchanged dualnet.py, so the architecture
is the trained one by construction (the state dict loads strictly).

Weights: T52Da_full_s{0,1,2}.pt (fp32 EMA state dicts, 35 MB each) in the private Kaggle kernel output
rodrigopiantoanton/bh-t52-da (attached as a kernel source), each checked against its sha256 in the "c18a" entry of
models/manifest.json.  The same output holds each seed's GPU test prediction (<name>_test_scored.npy, float16), which
the notebook uses only as a check of this CPU inference.
"""
import glob, importlib.util, os, sys, time
import numpy as np

DUALNET = os.path.join("train", "exp", "t46", "dualnet.py")


def dualnet_module(root):
    """train/exp/t46/dualnet.py imported as a module (its main() only runs as a script)."""
    path = os.path.join(root, DUALNET)
    m = sys.modules.get("dualnet")
    if m is not None and os.path.abspath(getattr(m, "__file__", "")) == os.path.abspath(path):
        return m
    spec = importlib.util.spec_from_file_location("dualnet", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["dualnet"] = m
    spec.loader.exec_module(m)
    return m


def da_name(seed):
    return f"T52Da_full_s{seed}"


def find_da(root, models_dir, files):
    """Paths {file name: path} of the Da weights, each checked against its sha256 in `files` ({file name: sha256}):
    first models_dir, then the repository's models/, then $BH_DA, then any Kaggle input (the private kernel output
    rodrigopiantoanton/bh-t52-da attached as a kernel source, or a dataset)."""
    from bh_repro import sha256
    cands = [models_dir, os.path.join(root, "models")] + ([os.environ["BH_DA"]] if os.environ.get("BH_DA") else [])
    first = next(iter(files))
    cands += sorted(os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{first}", recursive=True))
    for c in cands:
        if all(os.path.isfile(os.path.join(c, f)) for f in files):
            for f, sha in files.items():
                assert sha256(os.path.join(c, f)) == sha, f"{c}/{f}: sha256 mismatch"
            return {f: os.path.join(c, f) for f in files}
    raise FileNotFoundError("Da weights " + ", ".join(files) + " not found (on Kaggle attach the private kernel output "
                            "rodrigopiantoanton/bh-t52-da as an input)")


def train_da(root, args, seeds, out_dir, smoke=False, log=print):
    """Train mode: dualnet.py --split full --single-head with the stored args and fixed seeds (one process per seed,
    one queue per GPU, as bh_repro.train_members does for the U-Nets; ~16 min per seed on a T4, T52).  smoke: 1 epoch
    on 64 loss rows.  Returns {<name>.pt: path} in seed order."""
    import bh_repro as R
    members = []
    for s in seeds:
        a = dict(args, name=da_name(s), seed=s)
        if smoke:
            a.update(epochs=1, max_train=64)
        members.append({"name": da_name(s), "args": a, "minutes_t4": 16})
    codes = R.train_members(root, members, out_dir, script=DUALNET, log=log)
    assert all(c == 0 for c in codes.values()), codes
    return {f"{da_name(s)}.pt": os.path.join(out_dir, f"{da_name(s)}.pt") for s in seeds}


def prepare(root, d, args, dev=None):
    """The data part of dualnet.py main() for --split full (unet.py default path + derived coarse fields), on the
    already loaded official data d.  Returns a namespace dict for predict_da."""
    import torch
    from scipy.ndimage import gaussian_filter
    from common import hours, gfs_to_wrf, lag_index, C
    DN = dualnet_module(root)
    assert args["split"] == "full" and args.get("single_head") and not args.get("keep_hours"), args
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    lags = [int(x) for x in args["lags"].split(",")]
    L = len(lags)

    # ---------------- dualnet.py main(): unet.py default path (W64 / --target bias), split full ----------------
    Xall = np.concatenate([d["Xtr"], d["Xte"]])
    tall = np.concatenate([d["ttr"], d["tte"]])
    ntr = len(d["ttr"])
    Gall = gfs_to_wrf(Xall, d)
    Ytr = d["Ytr"]
    tr = np.ones(ntr, bool)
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
    GRID = DN.make_grid(d["glat"], d["glon"], d["wlat"], d["wlon"], dev)

    # ---------------- dualnet.py main(): derived coarse fields on the full 17x13 grid ----------------
    Dall = DN.derived_fields(Xall, d["glat"], d["glon"])
    mu_d = Dall[:ntr][tr].mean((0, 1, 2)); sd_d = Dall[:ntr][tr].std((0, 1, 2))
    Dn = (Dall - mu_d) / sd_d
    del Dall, Gall

    T = lambda z: torch.tensor(np.ascontiguousarray(z), dtype=torch.float32, device=dev)
    g = {"DN": DN, "dev": dev, "args": dict(args), "L": L, "ntr": ntr, "hall": hall, "GRID": GRID,
         "Gn_t": T(Gn).permute(0, 3, 1, 2), "Xn_t": T(Xn).permute(0, 3, 1, 2), "Dn_t": T(Dn).permute(0, 3, 1, 2),
         "base_t": T(base).permute(0, 3, 1, 2), "corr_t": T(corr_n).permute(0, 3, 1, 2), "S_t": T(static)[None],
         "C_t": T(C)[None, :, None, None], "idx_t": torch.tensor(idx, device=dev), "h_t": torch.tensor(hall, device=dev),
         "HEAD_T": torch.tensor(DN.head_of_hour(True), device=dev), "nstatic": static.shape[0]}
    return g


def make_batch(g, ii):
    """dualnet.py main() make_batch without the training noise."""
    import torch
    B, L = len(ii), g["L"]
    lag_i = g["idx_t"][ii]
    gg = g["Gn_t"][lag_i].reshape(B, 4 * L, 70, 35)
    x = g["Xn_t"][lag_i].reshape(B, 4 * L, 17, 13)
    dd = g["Dn_t"][lag_i].reshape(B, 3 * L, 17, 13)
    ang = 2 * np.pi * g["h_t"][ii].float() / 24
    hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
    fine = torch.cat([gg, g["corr_t"][g["h_t"][ii]], g["S_t"].expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)], 1)
    coarse = torch.cat([x, hh.expand(B, 2, 17, 13)], 1)
    dual = torch.cat([x, dd, hh.expand(B, 2, 17, 13)], 1)
    return fine, coarse, dual


def load_net(g, pt_path):
    """DualNet with --single-head (one output head) and the stored widths, EMA weights loaded strictly, eval mode."""
    import torch
    a, L = g["args"], g["L"]
    cfine = 4 * L + 4 + g["nstatic"] + 2
    ccoarse, cdual = 4 * L + 2, 7 * L + 2
    net = g["DN"].DualNet(cfine, ccoarse, cdual, a["width"], a["drop"], g["GRID"], wc=a["wc"], cc=a["cc"],
                          nheads=1).to(g["dev"])
    net.load_state_dict(torch.load(pt_path, map_location=g["dev"]))
    net.eval()
    return net


def predict_da(g, pt_path, test_rows):
    """Da test prediction on the given test rows (bool mask or indices over the test period): base + net * C with
    the single head (00 UTC from the model, as dualnet.py --single-head), RH clipped, stored in float16 as
    <name>_test_scored.npy and read back as float32.  Returns (n_rows, 70, 35, 4) float32."""
    import torch
    rows = np.arange(len(g["hall"]) - g["ntr"])[test_rows] + g["ntr"]
    net = load_net(g, pt_path)
    out = []
    t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(rows), 64):
            b = torch.tensor(rows[k:k + 64], device=g["dev"])
            fine, coarse, dual = make_batch(g, b)
            P = (g["base_t"][b] + net(fine, coarse, dual, g["HEAD_T"][g["h_t"][b]]) * g["C_t"]).permute(0, 2, 3, 1)
            out.append(P.cpu().numpy())
    P = np.concatenate(out)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    del net
    return np.ascontiguousarray(P).astype(np.float16).astype(np.float32), time.time() - t0
