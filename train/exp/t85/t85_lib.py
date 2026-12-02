"""T85 shared code (odd/tasks/model-iteration.md T85, S41, S42; pre-registration in train/exp/t85/PREREG.md).

Rollout fixes on the T54 (a) / T58 member R (train/exp/t58/t58_lib.ar_member):
  fixed lambda, an equal bag of lambdas, lambda per output variable (separate solve per output block) and DAgger.
`Fold` holds everything a fold needs (basis, GFS features, transitions, the T58 inner split) and runs the rollouts
vectorised over days; `Fold.check_ref` compares its T58 path with t58_lib.ar_member's output.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "t58"), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import t54_lib as A  # noqa: E402  (byte copy of train/exp/t54/t54_lib.py in train/exp/t58)

FIXED = (0.03, 0.1, 0.3)
DAG_ROUNDS = 3
CF_BLOCKS = 5
OPTIONS = ("L003", "L01", "L03", "Lbag", "Lvar", "DAg")
TIE_ORDER = ("L01", "L03", "Lbag", "Lvar", "DAg")
G_RHT_MIN, VM_VETO, V_TOL = 0.0001, -0.0015, -0.00002
K = A.K_STATE
NZ = 4 * K


def fit_ar_lams(Xd, dz, lams):
    """t54_lib.fit_ar with one lambda per output block (4 blocks of K columns).  Same standardisation and intercept."""
    mu, sd = Xd.mean(0), Xd.std(0) + 1e-6
    Z = (Xd - mu) / sd
    ym = dz.mean(0)
    n = len(Z)
    ZZ, Zy = Z.T @ Z, Z.T @ (dz - ym)
    coef = np.empty((Z.shape[1], dz.shape[1]))
    for lam in sorted(set(lams)):
        cols = np.concatenate([np.arange(v * K, (v + 1) * K) for v in range(4) if lams[v] == lam])
        coef[:, cols] = np.linalg.solve(ZZ + lam * n * np.eye(Z.shape[1]), Zy[:, cols])
    return {"mu": mu, "sd": sd, "ym": ym, "coef": coef, "lam": list(lams), "n": n}


def day_table(t, hh, rows):
    """Per day of `rows`: the row used at each hour 0..23 (t54_lib.rollout: the exact row, else the nearest row of the
    same day, first on ties) and whether the hour exists.  Returns (days, R (nd, 24), present (nd, 24))."""
    day = A.day_of(t[rows])
    days = sorted(set(day))
    R = np.zeros((len(days), 24), np.int64)
    P = np.zeros((len(days), 24), bool)
    for i, dd in enumerate(days):
        r = rows[day == dd]
        hrs = hh[r]
        for h in range(24):
            if h in hrs:
                R[i, h], P[i, h] = r[hrs == h][0], True
            else:
                R[i, h] = r[np.abs(hrs - h).argmin()]
    return days, R, P


def rollout_vec(model, R, Z0, gz, li, collect=False):
    """Roll every day out from Z0 (nd, NZ) at 00 UTC for hours 1..23 with one AR model (t54_lib.ar_step), all days
    at once (t54_lib.rollout row by row).  Returns the states (nd, 24, NZ) and, with collect, the per-hour designs
    [(h, Xd)] (Xd[:, :NZ] = the state entering hour h)."""
    Z = Z0.copy()
    out = np.empty((len(Z0), 24, NZ))
    out[:, 0] = Z0
    coll = []
    for h in range(1, 24):
        rr = R[:, h]
        O = np.zeros((len(rr), 23))
        O[:, h - 1] = 1.0
        Xd = np.concatenate([Z] + [gz[li[rr, l]] for l in range(li.shape[1])] + [O], 1)
        if collect:
            coll.append((h, Xd))
        Z = A.ar_step(model, Xd, Z)
        out[:, h] = Z
    return (out, coll) if collect else out


class Fold:
    """T58 rollout context of one fold (V1 / V2 / VM: validation rows; full: test rows)."""

    def __init__(self, ctx, d, Xg, fold, li, H, z0_pred=None, h00_pred_model=None):
        self.ctx, self.d, self.Xg, self.li, self.H = ctx, d, Xg, li, H
        t, hh = ctx.t, ctx.hh
        tri, pri = ctx.rows(fold)
        self.tri, self.pri = tri, pri
        self.B = A.Basis(ctx.Yf[tri])
        self.gz = self.B.z(ctx.G, A.K_GFS)
        self.zf = np.full((ctx.ntr, NZ), np.nan)
        self.zf[tri] = self.B.z(ctx.Yf[tri])
        day_tr = A.day_of(t[tri])
        self.inner = sorted(set(day_tr))[-A.INNER_DAYS:]
        mi = np.isin(day_tr, self.inner)
        self.tra, self.trb = tri[~mi], tri[mi]
        # teacher-forced transitions: pre-inner (lambda choice) and all training (final fit)
        pa = A.transitions(t, hh, self.tra)
        self.Xa = A.ar_design(self.zf[pa[:, 0]], self.gz, li, pa[:, 1], hh)
        self.dza = self.zf[pa[:, 1]] - self.zf[pa[:, 0]]
        pr = A.transitions(t, hh, tri)
        self.Xt = A.ar_design(self.zf[pr[:, 0]], self.gz, li, pr[:, 1], hh)
        self.dzt = self.zf[pr[:, 1]] - self.zf[pr[:, 0]]
        self.n_pa, self.n_pr = len(pa), len(pr)
        # inner rollout: start states from the 00 UTC model fitted on the pre-inner days (T58)
        self.mdl_a = H.fit_h00(d, Xg, self.tra[hh[self.tra] == 0], lam=0.01, rh_phys=False)
        self.days_b, self.Rb, self.Pb = day_table(t, hh, self.trb)
        r0b = self._rows00(self.days_b, self.trb)
        self.days_b, self.Rb, self.Pb = self._keep(self.days_b, self.Rb, self.Pb, r0b)
        r0b = [r0b[x] for x in self.days_b]
        self.Z0b = self.B.z(H.predict_h00(self.mdl_a, d["Xtr"][r0b], Xg[r0b]).reshape(-1, 2450, 4))
        self.scb = self.Pb & np.isin(np.arange(24), A.SCORED[1:])[None]
        # prediction rollout: start states from the given 00 UTC model (validation) or given frames (test)
        self.days_p, self.Rp, self.Pp = day_table(t, hh, pri)
        r0p = self._rows00(self.days_p, pri)
        if z0_pred is None:
            keep = [x for x in self.days_p if x in r0p]
            self.days_p, self.Rp, self.Pp = self._keep(self.days_p, self.Rp, self.Pp, r0p)
            r0 = np.array([r0p[x] for x in self.days_p])
            G0 = ctx.G[r0].reshape(-1, 70, 35, 4)
            self.Z0p = self.B.z(H.predict_h00(h00_pred_model, ctx.X[r0], G0).reshape(-1, 2450, 4))
            assert keep == self.days_p
        else:                                   # {day: (70, 35, 4) 00 UTC model frame}
            self.days_p, self.Rp, self.Pp = self._keep(self.days_p, self.Rp, self.Pp, z0_pred)
            self.Z0p = self.B.z(np.stack([z0_pred[x] for x in self.days_p]).reshape(-1, 2450, 4))
        self.days_no0 = sorted(set(A.day_of(t[pri])) - set(self.days_p))
        self.miss_pred = int((~self.Pp).sum())
        self._dag_ctx = {}

    def _rows00(self, days, rows):
        t, hh = self.ctx.t, self.ctx.hh
        r0 = rows[hh[rows] == 0]
        return dict(zip(A.day_of(t[r0]), r0))

    @staticmethod
    def _keep(days, R, P, have):
        k = np.array([x in have for x in days])
        return [x for x, y in zip(days, k) if y], R[k], P[k]

    # ---------------------------------------------------------------- inner lambda choice (T58)
    def inner_sse_blocks(self, model):
        """Per-block z-space SSE (4,) of the inner rollout at 03-21 UTC."""
        S = rollout_vec(model, self.Rb, self.Z0b, self.gz, self.li)
        e = S[self.scb] - self.zf[self.Rb[self.scb]]
        return (e ** 2).reshape(len(e), 4, K).sum((0, 2))

    def inner_curve(self):
        """{lam: per-block inner SSE (4,)} for one lambda in every block (the T58 curve)."""
        if not hasattr(self, "_curve"):
            self._curve = {lam: self.inner_sse_blocks(A.fit_ar(self.Xa, self.dza, lam)) for lam in A.LAM_GRID}
        return self._curve

    def lam_t58(self):
        c = self.inner_curve()
        tot = {lam: float(v.sum()) for lam, v in c.items()}
        return min(tot, key=tot.get)

    def lam_var(self):
        c = self.inner_curve()
        M = np.array([c[lam] for lam in A.LAM_GRID])                       # (grid, 4)
        return [float(A.LAM_GRID[int(np.argmin(M[:, v]))]) for v in range(4)]

    # ---------------------------------------------------------------- models
    def model(self, lam):
        return A.fit_ar(self.Xt, self.dzt, lam)

    def model_var(self, lams):
        return fit_ar_lams(self.Xt, self.dzt, lams)

    # ---------------------------------------------------------------- DAgger
    def _dag_setup(self, which):
        """Training days of `which` ('all' or 'pre') with start states from 00 UTC models cross-fitted over CF_BLOCKS
        contiguous blocks of their 00 UTC frames."""
        if which in self._dag_ctx:
            return self._dag_ctx[which]
        t, hh, d, H = self.ctx.t, self.ctx.hh, self.d, self.H
        rows = self.tri if which == "all" else self.tra
        days, R, P = day_table(t, hh, rows)
        r0 = self._rows00(days, rows)
        days, R, P = self._keep(days, R, P, r0)
        r0 = np.array([r0[x] for x in days])
        Z0 = np.empty((len(days), NZ))
        for idx in np.array_split(np.arange(len(r0)), CF_BLOCKS):
            fit = np.setdiff1d(np.arange(len(r0)), idx)
            m = H.fit_h00(d, self.Xg, r0[fit], lam=0.01, rh_phys=False)
            Z0[idx] = self.B.z(H.predict_h00(m, d["Xtr"][r0[idx]], self.Xg[r0[idx]]).reshape(-1, 2450, 4))
        X0, Y0 = (self.Xt, self.dzt) if which == "all" else (self.Xa, self.dza)
        self._dag_ctx[which] = (R, P, Z0, X0, Y0)
        return self._dag_ctx[which]

    def dagger(self, which, lam, rounds=DAG_ROUNDS):
        """[model round 0 (teacher forced), round 1, ..., round `rounds`] and the aggregated row counts."""
        R, P, Z0, X0, Y0 = self._dag_setup(which)
        Xs, Ys = [X0], [Y0]
        m = A.fit_ar(X0, Y0, lam)
        models, sizes = [m], [len(X0)]
        for _ in range(rounds):
            _, coll = rollout_vec(m, R, Z0, self.gz, self.li, collect=True)
            for h, Xd in coll:
                ok = P[:, h]
                Xs.append(Xd[ok])
                Ys.append(self.zf[R[ok, h]] - Xd[ok, :NZ])
            m = A.fit_ar(np.concatenate(Xs), np.concatenate(Ys), lam)
            models.append(m)
            sizes.append(int(sum(len(x) for x in Xs)))
        return models, sizes

    def lam_dagger(self):
        """T58 choice for DAgger: the 3-round procedure on the pre-inner days, rollout of the inner days."""
        curve = {}
        for lam in A.LAM_GRID:
            ms, _ = self.dagger("pre", lam)
            curve[lam] = float(self.inner_sse_blocks(ms[-1]).sum())
        return min(curve, key=curve.get), curve

    # ---------------------------------------------------------------- prediction
    def predict(self, model):
        """States (nd_pred, 24, NZ) of the prediction days."""
        return rollout_vec(model, self.Rp, self.Z0p, self.gz, self.li)

    def out_dict(self, S):
        """{time string: z} for the scored hours of the prediction rows (t54_lib.rollout layout)."""
        t = self.ctx.t
        out = {}
        for i in range(len(self.days_p)):
            for h in A.SCORED:
                if self.Pp[i, h]:
                    out[t[self.Rp[i, h]]] = S[i, h]
        return out

    def check_ref(self, out_ref, S):
        """Max |z difference| against t58_lib.ar_member's {time: z} on the common keys, and the key-set equality."""
        mine = self.out_dict(S)
        keys = set(mine) == set(out_ref)
        return float(max(np.abs(mine[k] - out_ref[k]).max() for k in out_ref)), keys


def judge(rep):
    """PREREG pass rule.  rep[option][version][fold] = {"g_RHT", "gain", "gain_per_var"} -> (choice, table)."""
    table = {}
    for o in OPTIONS:
        full = rep[o]["full"]
        c1 = full["V1"]["g_RHT"] >= G_RHT_MIN and full["V2"]["g_RHT"] >= G_RHT_MIN
        c2 = full["VM"]["gain"] >= VM_VETO
        c3 = all(full[f]["gain_per_var"]["V"] >= V_TOL for f in ("V1", "VM"))
        ver, ok = "full", c1 and c2 and c3
        if c1 and c2 and not c3:
            r = rep[o]["rht"]
            ok = (r["V1"]["g_RHT"] >= G_RHT_MIN and r["V2"]["g_RHT"] >= G_RHT_MIN and r["VM"]["gain"] >= VM_VETO)
            ver = "rht"
        x = rep[o][ver]
        table[o] = {"version": ver, "pass": bool(ok), "c1_RHT_V1_V2": bool(c1), "c2_VM_veto": bool(c2),
                    "c3_V_not_worse_V1_VM": bool(c3),
                    "rank": (x["V1"]["g_RHT"] + x["V2"]["g_RHT"]) / 2}
    cands = [o for o in TIE_ORDER if table[o]["pass"]]
    if not cands:
        return None, table
    best = max(table[o]["rank"] for o in cands)
    pick = next(o for o in cands if table[o]["rank"] >= best - 1e-6)
    return {"option": pick, "version": table[pick]["version"]}, table
