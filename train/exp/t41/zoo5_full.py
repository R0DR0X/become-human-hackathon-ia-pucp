"""T41: full-data refit of the hour-local ridge zoo (train/exp/t29/zoo.py `fit_zoo`, deterministic) -> zoo5_full.

zoo5 = equal mean of HLc5, HLd_tau30, HLg_lag6, GLtau30, HLf_lag0 (float32 members), RH clipped to [0, 100]
(T39 lever 1, train/exp/t39/f1.py).  fit_zoo also returns zoo8; it is compared with out/t29/zoo8_full_test.npy
(the zoo8 inside C15c) to prove the refit reproduces the members C15c was built from.

Output (disk is short): out/t41/zoo5_full_scored.npy = float32 (n_scored_test_hours, 70, 35, 4), scored test hours
only (hours % 3 == 0, in test order), plus zoo5_full.json (refit report).

  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python train/exp/t41/zoo5_full.py
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "..")]
import numpy as np
import zoo as Z

OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
Z5 = ["HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"]


def zoo5(Ms):
    P = sum(Ms[k].astype(np.float32) for k in Z5) / np.float32(5)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


if __name__ == "__main__":
    od = os.path.join(OUT, "t41")
    os.makedirs(od, exist_ok=True)
    npy, rep_path = f"{od}/zoo5_full_scored.npy", f"{od}/zoo5_full.json"
    assert not os.path.exists(npy) and not os.path.exists(rep_path), "outputs exist"
    t0 = time.time()
    ctx = Z.Context()
    Ms, Z8, secs = Z.fit_zoo(ctx, "full", log=lambda s: print(s, flush=True))
    _, pri = ctx.rows("full")
    m = np.isin(ctx.hh[pri], Z.SCORED)
    ref = np.load(f"{OUT}/t29/zoo8_full_test.npy")
    P5 = zoo5(Ms)
    assert np.isfinite(P5[m]).all()
    rep = {"members": Z5, "seconds_per_member": secs, "n_fit": int(len(ctx.rows("full")[0])), "n_pred": int(len(pri)),
           "n_scored": int(m.sum()),
           "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
           "zoo8_refit_vs_t29": Z.compare(Z8, ref, m),
           "zoo8_refit_bitwise_equal_t29": bool(np.array_equal(Z8[m], ref[m])),
           "zoo5_means_scored_hours": dict(zip(["RH", "T", "U", "V"], P5[m].mean((0, 1, 2)).round(4).tolist())),
           "zoo5_minus_zoo8_mean_abs": dict(zip(["RH", "T", "U", "V"],
                                                np.abs(P5[m] - ref[m]).mean((0, 1, 2)).round(4).tolist()))}
    np.save(npy, P5[m].astype(np.float32))
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["max_rss_mb"] = round(Z.rss_mb())
    json.dump(rep, open(rep_path, "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
