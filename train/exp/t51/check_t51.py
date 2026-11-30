"""T51 checks (run on the Colab VM, S25).  Each check prints PASS/FAIL; exit 1 on any failure.

  unit   LN2d keeps a domain-wide (spatially constant) shift that GroupNorm removes; FiLM / head / adapter zero-init
         (output 0 at init) and the per-hour adapter separates hours once U != 0; confidence head > 0; parameter
         count in [0.9M, 1.2M]; mix_partners: same hour, different day, never 00 UTC
  base   t51_base.py on VM: causal blocks (fit days < predicted days, block 0 NaN), and gl_all equals zoo.member
         (GLtau30) on the scored hours of the fold's final fit
  smoke  compactnet.py --epochs 1 --max-train 64 (V1, needs out/t51/glbase_v1.npy) writes the scored-hour float16
         val file and the json; scratch in a TemporaryDirectory (removed)
  python train/exp/t51/check_t51.py unit [base] [smoke]
"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "..")]
import numpy as np
import torch

FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {info}" if info else ""), flush=True)
    if not ok:
        FAILS.append(name)


def unit():
    import compactnet as M
    torch.manual_seed(0)
    x = torch.randn(2, 16, 9, 7)
    xs = x.clone(); xs[:, :2] += 3.0                       # a spatially constant shift of the first GroupNorm group
    gn, ln = torch.nn.GroupNorm(8, 16), M.LN2d(16)
    check("GroupNorm removes a domain-wide shift", torch.allclose(gn(x), gn(xs), atol=1e-5))
    check("LN2d keeps a domain-wide shift", (ln(x) - ln(xs)).abs().max().item() > 0.1)
    L = 5
    cfine, ccoarse, cdual = 4 * L + 17, 4 * L + 2, 7 * L + 2
    grid = torch.zeros(1, 70, 35, 2)
    net = M.CompactNet(cfine, ccoarse, cdual, 20, 0.1, grid).eval()
    n = sum(q.numel() for q in net.parameters())
    check("parameter count ~1M", 900_000 <= n <= 1_200_000, str(n))
    fine, coarse, dual = torch.randn(3, cfine, 70, 35), torch.randn(3, ccoarse, 17, 13), torch.randn(3, cdual, 17, 13)
    hr = torch.tensor([3, 5, 6])
    with torch.no_grad():
        o, c = net(fine, coarse, dual, hr)
    check("output is zero at init (zero head, adapter U = 0)", o.abs().max().item() == 0.0)
    check("confidence head is positive", bool((c > 0).all()))
    with torch.no_grad():
        net.head.weight.normal_(0, 0.1)
        o1, _ = net(fine[:1].repeat(2, 1, 1, 1), coarse[:1].repeat(2, 1, 1, 1), dual[:1].repeat(2, 1, 1, 1),
                    torch.tensor([5, 6]))
        same = torch.allclose(o1[0], o1[1])
        net.U[5].normal_(0, 0.1)
        o2, _ = net(fine[:1].repeat(2, 1, 1, 1), coarse[:1].repeat(2, 1, 1, 1), dual[:1].repeat(2, 1, 1, 1),
                    torch.tensor([5, 6]))
        check("shared head: hours equal while U = 0; adapter separates them", same and not torch.allclose(o2[0], o2[1]))
        check("adapter leaves the other hours unchanged", torch.allclose(o2[1], o1[1]))
        d2 = dual[:1].clone(); d2[:, 0] += 1.0                # domain-mean shift of one coarse variable
        c1, c2 = net.cond(dual[:1].mean((2, 3))), net.cond(d2.mean((2, 3)))
        blk = M.Block(8, 8, 0.0, c1.shape[1]).eval()
        h = torch.randn(1, 8, 9, 7)
        same0 = torch.allclose(blk(h, c1), blk(h, c2))
        blk.film.weight.normal_(0, 0.1)
        check("FiLM: identity at init, reacts to a domain-mean shift once trained",
              same0 and not torch.allclose(blk(h, c1), blk(h, c2)) and not torch.allclose(c1, c2))
    hall = np.array([0, 3, 3, 3, 5, 5, 0, 3] * 50)
    day = np.repeat(np.arange(50), 8)
    rows = np.arange(len(hall))
    by_hour = {h: rows[hall == h] for h in range(24)}
    rng = np.random.default_rng(0)
    mix, part = M.mix_partners(rows, hall, day, by_hour, rng, 1.0)
    check("mixup: 00 UTC rows never mixed", not mix[hall == 0].any())
    check("mixup: partner has the same hour", (hall[part[mix]] == hall[rows[mix]]).all())
    check("mixup: partner from a different day", (day[part[mix]] != day[rows[mix]]).all())
    check("mixup: most non-00 rows mixed at p = 1", mix[hall != 0].mean() > 0.9, f"{mix[hall != 0].mean():.3f}")


def base():
    import zoo, t51_base as B
    ctx = zoo.Context()
    for name in ("V1", "VM"):
        trm, blk, info = B.causal_blocks(ctx.d["ttr"], name)
        fits = B.fits_of(len(ctx.t), trm, blk)
        ok = all(ctx.t[tri].astype(np.int64).max() < ctx.t[pri].astype(np.int64).min() for tri, pri in fits[:-1])
        check(f"{name}: causal fits (fit days < predicted days)", ok, str(info))
        days = np.array([s[:8] for s in ctx.d["ttr"]])
        check(f"{name}: block 0 = first 14 training days", len(np.unique(days[blk == 0])) == 14, str(info[0]))
    tri, pri = ctx.rows("VM")
    pri = pri[:96]
    P1 = B.gl_all(ctx, tri, pri)
    P2 = zoo.member(ctx, tri, pri, **zoo.ZOO["GLtau30"])
    sc = ctx.hh[pri] % 3 == 0
    err = float(np.abs(P1[sc] - P2[sc]).max())
    check("gl_all == zoo.member GLtau30 on the scored hours", err < 1e-3, f"max abs {err:.2e}")
    check("gl_all predicts the unscored hours", bool(np.isfinite(P1[~sc]).all()))


def smoke():
    with tempfile.TemporaryDirectory() as td:
        cmd = [sys.executable, os.path.join(HERE, "compactnet.py"), "--name", "smk", "--split", "V1", "--seed", "0",
               "--base", "out/t51/glbase_v1.npy", "--epochs", "1", "--max-train", "64", "--light", "--out", td]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout[-1500:], r.stderr[-1500:])
        ok = r.returncode == 0 and os.path.exists(f"{td}/smk_val_scored.npy") and os.path.exists(f"{td}/smk.json")
        check("smoke run writes outputs", ok)
        if ok:
            P = np.load(f"{td}/smk_val_scored.npy")
            j = json.load(open(f"{td}/smk.json"))
            check("smoke: float16 scored rows (V1 232)", P.dtype == np.float16 and P.shape == (232, 70, 35, 4), str(P.shape))
            check("smoke: finite", bool(np.isfinite(P.astype(np.float32)).all()))
            check("smoke: block 0 dropped and mixup used", j["block0_rows_dropped"] > 0 and j["mixed_rows"] > 0,
                  f"{j['block0_rows_dropped']} {j['mixed_rows']} params {j['params']}")


if __name__ == "__main__":
    for part in sys.argv[1:] or ["unit"]:
        {"unit": unit, "base": base, "smoke": smoke}[part]()
    print("CHECKS", "FAIL " + ",".join(FAILS) if FAILS else "ALL PASS", flush=True)
    sys.exit(1 if FAILS else 0)
