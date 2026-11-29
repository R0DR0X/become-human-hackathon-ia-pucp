"""T44: behaviour checks of the opt-in unet.py flags --recency-tau/--recency-floor, --skip-hours and --var-weights.

Runs the given unet.py in-process on CPU (CUDA hidden by the caller) with the flags under test, stops at the first
backward (like train/exp/t10_check.py) and compares its prepared state with independent recomputations:
  recency : loss weight of every training row = max(F, exp(-age / D)), age = days before the context's last training
            day; the per-(hour, cell) bias (corr, base_t, corr_t) = the same-weighted mean of Y - GFS
  skip    : the training index list holds every training row except those at the skipped hours; the lag indices
            (inputs) are unchanged, so the skipped hours still serve as lags
  var     : first-batch loss = mean_v(w_v * mse_v) with w normalised to mean 1 (mse_v of the C-normalised residual)
  errors  : invalid combinations stop with an AssertionError before any data is loaded
Prints one JSON line per check and exits non-zero if any fails.  Nothing is written (--out points to a temp dir).
The flag run and the default run are separate processes (each holds one unet.py state, about 2.5 GB).

  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python train/exp/t44/check_flags.py train/exp/unet.py <tmpdir>
"""
import json, os, subprocess, sys
import numpy as np
import pandas as pd
import torch

UNET, TMP = os.path.abspath(sys.argv[1]), sys.argv[2]
PART = sys.argv[3] if len(sys.argv) > 3 else "main"
BASE = ["--name", "chk", "--lags=-2,-1,0,1,2", "--target", "bias", "--width", "64", "--lr", "1e-3", "--light",
        "--out", os.path.join(TMP, "chk")]
TAU, FLOOR, SKIP, VW = 45.0, 0.15, (0, 1), np.array([2.0, 1.0, 1.0, 4.0])


class Stop(Exception):
    pass


def run_to_first_backward(extra):
    """exec unet.py with BASE + extra, return its namespace at the first backward (loss included)."""
    NS = {"__name__": "__main__", "__file__": UNET}
    orig = torch.Tensor.backward

    def first_backward(self, *a, **k):
        NS["__loss__"] = float(self.item())
        raise Stop

    torch.Tensor.backward = first_backward
    old_argv = sys.argv
    sys.argv = [UNET] + BASE + extra
    try:
        exec(compile(open(UNET).read(), UNET, "exec"), NS)
    except Stop:
        pass
    finally:
        torch.Tensor.backward, sys.argv = orig, old_argv
    return NS


results = []


def check(name, ok, **info):
    results.append(bool(ok))
    print(json.dumps({"check": name, "ok": bool(ok), **info}, default=float), flush=True)




def hour_bias(NS, w):
    """Independent (hour, cell) mean of Y - GFS over the training rows with weights w, float64, hour by hour."""
    d, ntr, tr, h = NS["d"], NS["ntr"], NS["tr"], NS["hall"][:NS["ntr"]]
    out = []
    for k in range(24):
        m = tr & (h == k)
        Rk = d["Ytr"][m].astype(np.float64) - NS["Gall"][:ntr][m].astype(np.float64)
        out.append(np.average(Rk, axis=0, weights=w[m]))
    return np.stack(out)


if PART == "main":
    # ---- argument errors (subprocess: each must fail fast with an AssertionError naming the problem)
    for extra, needle in [(["--var-weights", "1,1,1"], "4 values"),
                          (["--var-weights", "1,1,1,1", "--metricloss"], "--metricloss"),
                          (["--recency-tau", "45", "--target", "clim"], "--target bias"),
                          (["--recency-tau", "-1"], "--recency-tau"),
                          (["--recency-tau", "45", "--recency-floor", "1.5"], "--recency-floor"),
                          (["--skip-hours", "0,24"], "--skip-hours")]:
        p = subprocess.run([sys.executable, UNET] + BASE + extra, capture_output=True, text=True, timeout=120)
        check("error " + " ".join(extra), p.returncode != 0 and "AssertionError" in p.stderr and needle in p.stderr,
              returncode=p.returncode, stderr_tail=p.stderr.strip().splitlines()[-1:] if p.stderr else [])

    for part in ("flags", "default"):
        p = subprocess.run([sys.executable, os.path.abspath(__file__), UNET, TMP, part], timeout=3600)
        check(f"part {part} (exit code)", p.returncode == 0, returncode=p.returncode)
elif PART == "flags":
    # ---- all three flags in one run (each check below targets one flag's effect)
    NS = run_to_first_backward(["--recency-tau", str(TAU), "--recency-floor", str(FLOOR), "--skip-hours", "0,1",
                                "--var-weights", ",".join(map(str, VW))])
    d, ntr, tr, hall = NS["d"], NS["ntr"], NS["tr"], NS["hall"]
    ttr = d["ttr"]
    days = pd.to_datetime([k[:8] for k in ttr], format="%Y%m%d")
    last = days[tr].max()
    age = np.asarray((last - days).days, np.float64)
    w_exp = np.maximum(FLOOR, np.exp(-np.maximum(age, 0) / TAU))
    w_got = NS["wts_t"][:ntr].cpu().numpy().astype(np.float64)
    check("recency loss weights = max(F, exp(-age/D)) on training rows", np.allclose(w_got[tr], w_exp[tr], rtol=1e-6),
          last_train_day=str(last.date()), min_w=w_got[tr].min(), max_w=w_got[tr].max(),
          n_eff_days=float(pd.Series(w_exp[tr]).groupby(np.asarray(days[tr])).first()
                           .pipe(lambda s: s.sum() ** 2 / (s ** 2).sum())))
    h = hall[:ntr]
    corr_exp, corr_flat = hour_bias(NS, w_exp), hour_bias(NS, np.ones(ntr))
    check("recency-weighted bias (corr) = weighted mean of Y - GFS", np.allclose(NS["corr"], corr_exp, atol=2e-4),
          max_abs_diff=float(np.abs(NS["corr"] - corr_exp).max()),
          rms_vs_unweighted_RH_T_U_V=np.sqrt(((corr_exp - corr_flat) ** 2).mean((0, 1, 2))).round(4).tolist())
    base_exp = (NS["Gall"] + NS["corr"][hall]).astype(np.float32)
    check("base_t = GFS + weighted bias[hour]", torch.equal(NS["base_t"].cpu(), torch.tensor(base_exp).permute(0, 3, 1, 2)))
    check("bias channel corr_t = weighted bias / C",
          torch.allclose(NS["corr_t"].cpu(), torch.tensor(NS["corr"] / NS["C"].astype(np.float32)).permute(0, 3, 1, 2)))
    tr_i = np.sort(NS["tr_i"])
    want = np.where(tr & ~np.isin(h, SKIP))[0]
    check("skip-hours: training rows = all training rows minus hours 0,1", np.array_equal(tr_i, want),
          n_train_rows=int(tr.sum()), n_used=len(tr_i), hours_used=sorted(set(hall[tr_i].tolist())))
    lag_exp = np.concatenate([NS["lag_index"](ttr, NS["lags"]), NS["lag_index"](d["tte"], NS["lags"]) + ntr])
    check("skip-hours: lag indices (inputs) unchanged, hours 0,1 still used as lags",
          np.array_equal(NS["idx_t"].cpu().numpy(), lag_exp)
          and bool(np.isin(hall[lag_exp[tr_i].ravel()], SKIP).any()))
    check("skip-hours: OneCycle steps follow the reduced row count",
          NS["steps"] == NS["a"].epochs * int(np.ceil(len(tr_i) / NS["a"].bs)), steps=NS["steps"])
    vw = VW / VW.mean()
    loss_exp = float((NS["mse_v"].detach().double() * torch.tensor(vw)).mean())
    check("var-weights: first loss = mean_v(w_v * mse_v), w normalised to mean 1",
          abs(NS["__loss__"] - loss_exp) < 1e-6 * max(1.0, abs(loss_exp)) and np.allclose(NS["vw_t"].cpu().numpy(), vw),
          loss=NS["__loss__"], expected=loss_exp, plain_mean=float(NS["mse_v"].detach().mean()))

elif PART == "default":
    # ---- defaults: no flag -> uniform weights, unweighted bias, every training row, plain mean loss
    NS = run_to_first_backward([])
    tr, corr_flat = NS["tr"], hour_bias(NS, np.ones(NS["ntr"]))
    check("default: weights 1, bias unweighted, all training rows, loss = mean(mse_v)",
          bool((NS["wts_t"] == 1).all()) and np.allclose(NS["corr"], corr_flat, atol=2e-4)
          and np.array_equal(np.sort(NS["tr_i"]), np.where(tr)[0])
          and abs(NS["__loss__"] - float(NS["mse_v"].detach().mean())) < 1e-6)
print(json.dumps({"part": PART, "passed": sum(results), "of": len(results)}))
sys.exit(0 if all(results) else 1)
