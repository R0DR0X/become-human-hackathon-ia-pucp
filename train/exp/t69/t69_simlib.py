"""T69 sim stage (imported by t69_sim.py): per-fold probe statistics, the generalised T63/T68 vertex fit, designs
D1-D4 plus the T70 additions (cross-fold blend-residual basis, joint RH-T-U-V modes, shrinkage), tables."""
import json, os, time
import numpy as np

FOLDS = ("V1", "VM")
VARS = ("RH", "T", "U", "V")
CN = np.array([25.360, 2.0652, 2.6776, 2.0876])
KMAX, BLOCK_DAYS, KMAX_J, KX = 20, 3, 40, 9
NPUB, NSPLIT, SEED = 10, 200, 69
STEP, CLIP_D, CLIP_E = 0.3, 0.5, 1.0
KS = (2, 5, 10, 20)


# ================================================================== stage sim
def bincount(idx, w, n):
    return np.bincount(idx, weights=w, minlength=n)


def unit_or_none(e):
    n = np.sqrt((e ** 2).sum())
    return None if n < 1e-9 else e / n


class Fold:
    """Per-day sufficient statistics of the base, every probe and every direction of one fold.
    A direction is (key, variable, pattern (8, 2450), clip, group); joint modes are groups of 4 component directions
    (one per variable) that share one lambda and one probe."""

    def __init__(self, F, f, other, log):
        t = F[f"{f}_t"]
        self.Y = F[f"{f}_Y"].astype(np.float64)
        base = np.round(F[f"{f}_base"].astype(np.float64), 3)
        base[..., 0] = np.clip(base[..., 0], 0, 100)
        self.B0 = base
        self.E0 = base - self.Y
        self.hr = np.array([int(x[-2:]) // 3 for x in t])
        day = np.array([x[:8] for x in t])
        self.days = sorted(set(day))
        self.nd = nd = len(self.days)
        self.dr = np.array([self.days.index(x) for x in day])
        self.cnt = bincount(self.dr, np.full(len(t), 2450.0), nd)
        self.rows_dh = np.zeros((nd, 8))
        np.add.at(self.rows_dh, (self.dr, self.hr), 1)
        self.sse0 = np.stack([bincount(self.dr, (self.E0[..., v] ** 2).sum(1), nd) for v in range(4)])  # (4, nd)
        Dpat = F[f"{f}_Dpat"].astype(np.float64)
        self.Bv = Bv = (Dpat ** 2).mean((0, 1))
        dirs, groups = [], {}
        self.avail = {}

        def add(key, v, p, clip, g=None):
            dirs.append((key, v, p, clip, g))

        def add_scaled(key, v, e, clip):                     # unit pattern scaled to <p, p>/19600 = B_v
            u = unit_or_none(e)
            if u is None:
                return False
            add(key, v, (u * np.sqrt(8 * 2450 * Bv[v])).reshape(8, 2450), clip)
            return True

        def add_joint(key, J):                               # J (8, 2450, 4); scaled so sum_v |J_v|^2/(19600 C_v^2) = sum_v B_v/C_v^2
            n2 = sum((J[..., v] ** 2).sum() / CN[v] ** 2 for v in range(4))
            if n2 < 1e-12:
                return False
            s = np.sqrt(8 * 2450 * (Bv / CN ** 2).sum() / n2)
            groups[key] = []
            for v in range(4):
                groups[key].append(len(dirs))
                add(f"{key}_{VARS[v]}", v, s * J[..., v], CLIP_E, key)
            return True

        for v in range(4):
            add(f"D1_{VARS[v]}", v, Dpat[..., v], CLIP_D)
        for v in range(4):
            for k in range(8):
                p = np.zeros((8, 2450))
                p[k] = Dpat[k, :, v]
                add(f"D2_{VARS[v]}_h{3 * k:02d}", v, p, CLIP_D)
        self.cos = {}
        for name in ("mos", "gfs"):
            E = F[f"{f}_E_{name}"].astype(np.float64)
            for v in range(4):
                self.avail[f"E{name}_{VARS[v]}"] = sum(add_scaled(f"E{name}_{VARS[v]}_{j}", v, E[v, j], CLIP_E)
                                                       for j in range(KMAX))
                dv = Dpat[..., v].ravel()
                Q = E[v] / np.maximum(np.linalg.norm(E[v], axis=1, keepdims=True), 1e-12)
                pr = Q @ dv
                self.cos[f"{name}_{VARS[v]}"] = [float(np.sqrt((pr[:k] ** 2).sum()) / np.linalg.norm(dv)) for k in KS]
        # ---- (3a) cross-fold blend-residual basis: the other fold's C19-analog residual (mean + 3-day block EOFs)
        to = F[f"{other}_t"]
        Ro = (F[f"{other}_base"].astype(np.float64) - F[f"{other}_Y"].astype(np.float64))
        ho = np.array([int(x[-2:]) // 3 for x in to])
        do_ = np.array([x[:8] for x in to])
        od = sorted(set(do_))
        nbo = len(od) // BLOCK_DAYS
        bo = np.array([od.index(x) // BLOCK_DAYS for x in do_])
        mean_o = np.stack([Ro[ho == k].mean(0) for k in range(8)])                   # (8, 2450, 4)
        Mo = np.zeros((nbo, 8, 2450, 4))
        for b in range(nbo):
            for k in range(8):
                m = (bo == b) & (ho == k)
                Mo[b, k] = Ro[m].mean(0) if m.any() else mean_o[k]
        Mo -= Mo.mean(0, keepdims=True)
        self.rx_info = {"other": other, "blocks": nbo}
        for v in range(4):
            add_scaled(f"RxM_{VARS[v]}", v, mean_o[..., v].ravel(), CLIP_E)
            _, _, Vt = np.linalg.svd(Mo[..., v].reshape(nbo, -1), full_matrices=False)
            self.avail[f"Rx_{VARS[v]}"] = sum(add_scaled(f"Rx_{VARS[v]}_{j}", v, Vt[j], CLIP_E)
                                              for j in range(min(KX, Vt.shape[0], nbo - 1)))
        # ---- (3b) joint-variable modes: training MOS block means (prep) and the cross-fold residual
        Jm = F[f"{f}_J_mos"].astype(np.float64)
        self.avail["Jmos"] = sum(add_joint(f"Jmos_{j}", Jm[j].reshape(8, 2450, 4) * CN) for j in range(KMAX_J))
        add_joint("JxM", mean_o)
        _, _, Vj = np.linalg.svd((Mo / CN).reshape(nbo, -1), full_matrices=False)
        self.avail["Jx"] = sum(add_joint(f"Jx_{j}", Vj[j].reshape(8, 2450, 4) * CN)
                               for j in range(min(KX, Vj.shape[0], nbo - 1)))
        self.dirs, self.groups = dirs, groups
        self.key = {k: i for i, (k, *_) in enumerate(dirs)}
        m = len(dirs)
        self.ae = np.zeros((m, nd))
        self.sse = np.zeros((m, 2, nd))
        self.dD = np.zeros((m, 2, nd))
        self.qq = np.zeros((m, 2, nd))
        self.gh = {}
        self.vidx = {v: [i for i, d in enumerate(dirs) if d[1] == v] for v in range(4)}
        self.vloc = {v: {i: c for c, i in enumerate(self.vidx[v])} for v in range(4)}
        for v in range(4):
            P = np.stack([dirs[i][2] for i in self.vidx[v]])  # (m_v, 8, 2450)
            self.gh[v] = np.einsum("ahp,bhp->hab", P, P)
        for i, (k, v, p, *_) in enumerate(dirs):
            pr = p[self.hr]
            self.ae[i] = bincount(self.dr, (pr * self.E0[..., v]).sum(1), nd)
            for si, s in enumerate((1.0, -1.0)):
                x = np.round(self.B0[..., v] + s * STEP * pr, 3)
                if v == 0:
                    x = np.clip(x, 0, 100)
                dl = x - self.B0[..., v]
                self.sse[i, si] = bincount(self.dr, ((x - self.Y[..., v]) ** 2).sum(1), nd)
                self.dD[i, si] = bincount(self.dr, (dl * pr).sum(1), nd)
                self.qq[i, si] = bincount(self.dr, (dl ** 2).sum(1), nd)
        log(f, "stats ready:", nd, "days,", m, "directions,", len(groups), "joint modes; available", self.avail)

    # -------------------------------------------------- helpers on a public day mask
    def gram(self, v, idx, mask):
        loc = [self.vloc[v][i] for i in idx]
        g = np.einsum("h,hab->ab", self.rows_dh[mask].sum(0), self.gh[v])
        return g[np.ix_(loc, loc)]

    def rmse(self, sse_v, mask):
        return np.sqrt(sse_v[mask].sum() / self.cnt[mask].sum())

    def fit(self, design, mask, oracle=False):
        """design: {"pv": {v: [(dir index, two_sided)]}, "joint": [group key]} (joint probes are one-sided '+').
        Returns ({v: (idx list, lam array)}, info)."""
        NP = self.cnt[mask].sum()
        r_b = np.array([self.rmse(self.sse0[v], mask) for v in range(4)])
        S0 = 1 - (r_b / CN).mean()
        S0r = round(S0, 5)
        info = {"fail": 0, "clip": 0, "r0_relerr": []}
        pv, joint = design["pv"], design.get("joint", [])
        A, r0 = {}, {}
        for v, items in pv.items():
            idx = sorted(set(i for i, _ in items))
            if oracle:
                A[v] = (idx, self.ae[idx][:, mask].sum(1) / NP)
                r0[v] = r_b[v]
                continue
            G = self.gram(v, idx, mask)
            col = {i: c for c, i in enumerate(idx)}
            rows, rhs = [], []
            for i, two in items:
                Bj = G[col[i], col[i]]
                for si in ((0, 1) if two else (0,)):
                    r_p = self.rmse(self.sse[i, si], mask)
                    Sp = round(S0 - (r_p - r_b[v]) / (4 * CN[v]), 5)
                    dd = -4 * CN[v] * (Sp - S0r)
                    row = np.zeros(1 + len(idx))
                    row[0] = 2 * dd
                    row[1 + col[i]] = -2 * self.dD[i, si][mask].sum() / Bj
                    rows.append(row)
                    rhs.append(self.qq[i, si][mask].sum() / NP - dd * dd)
            sol = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
            if not (np.isfinite(sol[0]) and sol[0] > 0):
                info["fail"] += 1
                continue
            info["r0_relerr"].append(abs(sol[0] - r_b[v]) / r_b[v])
            A[v], r0[v] = (idx, sol[1:]), sol[0]
        if not joint:                                         # per variable: lam = -G^-1 A
            lam = {}
            for v, (idx, Av) in A.items():
                lv = -np.linalg.lstsq(self.gram(v, idx, mask) / NP, Av, rcond=1e-10)[0]
                lam[v] = (idx, self._clip(idx, lv, info, oracle))
            return lam, info
        if len(r0) < 4:                                       # joint fits need r0 of every variable
            info["fail"] += 1
            return {}, info
        # ---- weighted (metric-aligned, first-order) system over per-variable directions and joint groups
        units, At = [], []                                    # unit: list of (v, dir idx)
        for v, (idx, Av) in A.items():
            for i, a in zip(idx, Av):
                units.append([(v, i)])
                At.append(a / (r0[v] * CN[v]))
        for gk in joint:
            comps = self.groups[gk]
            if oracle:
                At.append(sum(self.ae[c][mask].sum() / NP / (r0[v] * CN[v]) for v, c in enumerate(comps)))
            else:
                r_p = np.array([self.rmse(self.sse[c, 0], mask) for c in comps])
                Sg = round(S0 - ((r_p - r_b) / CN).mean(), 5)
                W = np.array([self.gram(v, [c], mask)[0, 0] / NP / (r0[v] * CN[v]) for v, c in enumerate(comps)])
                cv = np.array([self.dD[c, 0][mask].sum() / self.gram(v, [c], mask)[0, 0] for v, c in enumerate(comps)])
                Qt = sum(self.qq[c, 0][mask].sum() / NP / (2 * r0[v] * CN[v]) for v, c in enumerate(comps))
                cbar = (cv * W).sum() / W.sum()
                At.append((-4 * (Sg - S0r) - Qt) / cbar)
            units.append([(v, c) for v, c in enumerate(comps)])
        nu = len(units)
        Gw = np.zeros((nu, nu))
        for v in range(4):
            mem = [(u, i) for u, un in enumerate(units) for (vv, i) in un if vv == v]
            if not mem:
                continue
            g = self.gram(v, [i for _, i in mem], mask) / NP / (r0[v] * CN[v])
            us = [u for u, _ in mem]
            Gw[np.ix_(us, us)] += g
        lu = -np.linalg.lstsq(Gw, np.array(At), rcond=1e-10)[0]
        if not oracle:
            cl = np.array([self.dirs[un[0][1]][3] for un in units])
            info["clip"] += int((np.abs(lu) > cl).sum())
            lu = np.clip(lu, -cl, cl)
        lam = {}
        for u, un in enumerate(units):
            for v, i in un:
                lam.setdefault(v, ([], []))
                lam[v][0].append(i)
                lam[v][1].append(lu[u])
        return {v: (idx, np.array(l)) for v, (idx, l) in lam.items()}, info

    def _clip(self, idx, lv, info, oracle):
        if oracle:
            return lv
        cl = np.array([self.dirs[i][3] for i in idx])
        info["clip"] += int((np.abs(lv) > cl).sum())
        return np.clip(lv, -cl, cl)

    def apply_sse(self, lam, alpha=1.0):
        """Per-day SSE (4, nd) of base + alpha sum lam_j D_j, exact quadratic form (no clip / rounding)."""
        out = self.sse0.copy()
        for v, (idx, lv) in lam.items():
            lv = alpha * np.asarray(lv)
            loc = [self.vloc[v][i] for i in idx]
            g = self.gh[v][:, loc][:, :, loc]
            quad = self.rows_dh @ np.einsum("hab,a,b->h", g, lv, lv)
            out[v] = out[v] + 2 * (lv @ self.ae[idx]) + quad
        return out

    def apply_sse_exact(self, lam):
        out = self.sse0.copy()
        for v, (idx, lv) in lam.items():
            pat = sum(l * self.dirs[i][2] for i, l in zip(idx, lv))
            x = np.round(self.B0[..., v] + pat[self.hr], 3)
            if v == 0:
                x = np.clip(x, 0, 100)
            out[v] = bincount(self.dr, ((x - self.Y[..., v]) ** 2).sum(1), self.nd)
        return out

    def gains(self, sse, mask):
        g = []
        for m in (mask, ~mask):
            r0 = np.array([self.rmse(self.sse0[v], m) for v in range(4)])
            r1 = np.array([self.rmse(sse[v], m) for v in range(4)])
            g.append(float(-((r1 - r0) / CN).mean()))
        return g

    def pxh_oracle(self, mask):
        """Subtract the exact public-day mean error per hour x pixel x variable."""
        rm = mask[self.dr]
        out = np.zeros((4, self.nd))
        for k in range(8):
            m = rm & (self.hr == k)
            rk = self.hr == k
            corr = self.E0[m].mean(0) if m.any() else np.zeros((2450, 4))
            out += np.stack([bincount(self.dr[rk], ((self.E0[rk][..., v] - corr[..., v]) ** 2).sum(1), self.nd)
                             for v in range(4)])
        return out


def designs(fd):
    K = fd.key
    D1 = {v: [(K[f"D1_{VARS[v]}"], True)] for v in range(4)}
    D2 = {v: [(K[f"D2_{VARS[v]}_h{3 * k:02d}"], True) for k in range(8)] for v in range(4)}

    def E(b, v, k, two=True):
        assert k <= fd.avail[f"E{b}_{VARS[v]}"], (b, v, k)
        return [(K[f"E{b}_{VARS[v]}_{j}"], two) for j in range(k)]

    pv = lambda d: {"pv": d, "joint": []}
    out = {"D1": pv(D1), "D2": pv(D2)}
    for b in ("mos", "gfs"):
        for k in KS:
            out[f"D3{b}_k{k}"] = pv({v: E(b, v, k) for v in range(4)})
        out[f"D4a{b}"] = pv({v: D1[v] + E(b, v, 5) for v in range(4)})                        # 8 + 40 = 48
        out[f"D4b{b}"] = pv({v: D1[v] + E(b, v, 10, False) for v in range(4)})                # 8 + 40 one-sided = 48
        out[f"D4c{b}"] = pv({v: E(b, v, 6) for v in range(4)})                                 # 48
        out[f"D4d{b}"] = pv({0: D2[0], **{v: D1[v] + E(b, v, 4) for v in (1, 2, 3)}})          # 16 + 6 + 24 = 46
    extra = {}
    # (3a) cross-fold blend-residual basis, per variable (pairs)
    RxM = {v: [(K[f"RxM_{VARS[v]}"], True)] for v in range(4)}
    extra["X_RxM"] = pv(RxM)                                                                    # 8
    for k in (2, 5):
        kk = {v: min(k, fd.avail[f"Rx_{VARS[v]}"]) for v in range(4)}
        extra[f"X_RxM+k{k}"] = pv({v: RxM[v] + [(K[f"Rx_{VARS[v]}_{j}"], True) for j in range(kk[v])]
                                   for v in range(4)})                                          # 8 + 16 / 8 + 40
    extra["X_RxM+D1"] = pv({v: RxM[v] + D1[v] for v in range(4)})                              # 16
    # (3b) joint-variable modes (one '+' probe each); D1 pairs give r0 and their own lambda
    for k in (10, 20, 40):
        kk = min(k, fd.avail["Jmos"])
        extra[f"X_Jmos_k{k}"] = {"pv": D1, "joint": [f"Jmos_{j}" for j in range(kk)]}           # 8 + k
    extra["X_JxM"] = {"pv": D1, "joint": ["JxM"]}                                               # 9
    for k in (5, 8):
        kk = min(k, fd.avail["Jx"])
        extra[f"X_JxM+k{k}"] = {"pv": D1, "joint": ["JxM"] + [f"Jx_{j}" for j in range(kk)]}   # 9 + k
    return out, extra


def nprobes(des):
    return sum(2 if two else 1 for items in des["pv"].values() for _, two in items) + len(des.get("joint", []))


def pct(a, p):
    return float(np.percentile(a, p))


ALPHAS = (0.25, 0.5, 0.75, 1.0)


def run_design(fd, dz, splits, chk):
    out = {"probes": nprobes(dz)}
    for sk, masks in splits.items():
        pub, prv, opub, oprv, fails, clips, r0e = [], [], [], [], 0, 0, []
        shr = {a: [] for a in ALPHAS}
        for si, mk in enumerate(masks):
            lam, info = fd.fit(dz, mk)
            g = fd.gains(fd.apply_sse(lam), mk)
            if sk == "random" and si < 3:
                ge = fd.gains(fd.apply_sse_exact(lam), mk)
                chk.append(max(abs(g[0] - ge[0]), abs(g[1] - ge[1])))
            for a in ALPHAS:
                shr[a].append(fd.gains(fd.apply_sse(lam, a), mk))
            pub.append(g[0]); prv.append(g[1])
            fails += info["fail"]; clips += info["clip"]; r0e += info["r0_relerr"]
            lo, _ = fd.fit(dz, mk, oracle=True)
            go = fd.gains(fd.apply_sse(lo), mk)
            opub.append(go[0]); oprv.append(go[1])
        pub, prv = np.array(pub), np.array(prv)
        st = {"pub_mean": pub.mean(), "pub_p10": pct(pub, 10), "pub_p90": pct(pub, 90),
              "prv_mean": prv.mean(), "prv_p10": pct(prv, 10), "prv_p90": pct(prv, 90),
              "frac_pub_ge_0.015": float((pub >= 0.015).mean()), "frac_prv_gt_0": float((prv > 0).mean()),
              "transfer": float(prv.mean() / pub.mean()) if pub.mean() > 0 else None,
              "oracle_pub_mean": float(np.mean(opub)), "oracle_prv_mean": float(np.mean(oprv)),
              "fit_fail": fails, "lam_clipped": clips, "r0_relerr_mean": float(np.mean(r0e)) if r0e else None,
              "shrink": {str(a): {"pub_mean": float(np.mean([x[0] for x in shr[a]])),
                                  "prv_mean": float(np.mean([x[1] for x in shr[a]])),
                                  "prv_p10": pct([x[1] for x in shr[a]], 10)} for a in ALPHAS}}
        st["best_alpha_prv"] = float(max(ALPHAS, key=lambda a: st["shrink"][str(a)]["prv_mean"]))
        if sk == "chrono":
            st["first10"] = [pub[0], prv[0]]
            st["last10"] = [pub[1], prv[1]]
        out[sk] = st
    return out


def row_md(f, sk, lab, d):
    s = d[sk]
    if sk == "chrono":
        return (f"| {f} | chrono | {lab} | {d['probes']} | {s['pub_mean']:+.5f} | first {s['first10'][0]:+.5f} "
                f"| last {s['last10'][0]:+.5f} | {s['prv_mean']:+.5f} | first {s['first10'][1]:+.5f} | "
                f"last {s['last10'][1]:+.5f} | {s['frac_pub_ge_0.015']:.2f} | "
                f"{s['oracle_pub_mean']:+.5f} / {s['oracle_prv_mean']:+.5f} |")
    return (f"| {f} | random | {lab} | {d['probes']} | {s['pub_mean']:+.5f} | {s['pub_p10']:+.5f} | "
            f"{s['pub_p90']:+.5f} | {s['prv_mean']:+.5f} | {s['prv_p10']:+.5f} | {s['prv_p90']:+.5f} | "
            f"{s['frac_pub_ge_0.015']:.2f} | {s['oracle_pub_mean']:+.5f} / {s['oracle_prv_mean']:+.5f} |")


HEAD = ["| fold | split | design | probes | pub mean | pub p10 | pub p90 | prv mean | prv p10 | prv p90 | "
        "P(pub≥.015) | oracle pub / prv |", "|" + "---|" * 12]


def sim(npz, out):
    t0 = time.time()
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min] sim", *s, flush=True)
    F = np.load(npz)
    res = {"settings": dict(NPUB=NPUB, NSPLIT=NSPLIT, SEED=SEED, STEP=STEP, CLIP_D=CLIP_D, CLIP_E=CLIP_E,
                            KS=KS, BLOCK_DAYS=BLOCK_DAYS, ALPHAS=ALPHAS, KX=KX)}
    for f in FOLDS:
        other = [x for x in FOLDS if x != f][0]
        fd = Fold(F, f, other, log)
        des, extra = designs(fd)
        rng = np.random.default_rng(SEED)
        splits = {"random": [np.isin(np.arange(fd.nd), rng.choice(fd.nd, NPUB, replace=False)) for _ in range(NSPLIT)],
                  "chrono": [np.arange(fd.nd) < NPUB, np.arange(fd.nd) >= fd.nd - NPUB]}
        R = {"days": fd.nd, "Bv": fd.Bv.tolist(), "cos_Dv_in_eof_span": fd.cos, "available_modes": fd.avail,
             "rx": fd.rx_info, "designs": {}, "extra": {}}
        chk = []
        for part, dd in (("designs", des), ("extra", extra)):
            for name, dz in dd.items():
                R[part][name] = run_design(fd, dz, splits, chk)
                r = R[part][name]["random"]
                log(f, name, R[part][name]["probes"], "probes | random pub %+.5f prv %+.5f | oracle %+.5f / %+.5f | "
                    "best alpha %.2f" % (r["pub_mean"], r["prv_mean"], r["oracle_pub_mean"], r["oracle_prv_mean"],
                                         r["best_alpha_prv"]))
        for sk, masks in splits.items():
            g = np.array([fd.gains(fd.pxh_oracle(mk), mk) for mk in masks])
            R[f"pxh_oracle_{sk}"] = {"pub_mean": g[:, 0].mean(), "pub_p10": pct(g[:, 0], 10), "pub_p90": pct(g[:, 0], 90),
                                     "prv_mean": g[:, 1].mean(), "prv_p10": pct(g[:, 1], 10), "prv_p90": pct(g[:, 1], 90)}
        allm = np.ones(fd.nd, bool)
        R["pxh_oracle_all_days_insample"] = fd.gains(fd.pxh_oracle(allm), allm)[0]
        R["exact_vs_quadratic_max_abs"] = float(max(chk))
        res[f] = R
        log(f, "done; exact-vs-quadratic gain check max |diff|", R["exact_vs_quadratic_max_abs"])
    d4 = [n for n in res["V1"]["designs"] if n.startswith("D4")]
    best = max(d4, key=lambda n: res["V1"]["designs"][n]["random"]["prv_mean"])
    res["D4_choice"] = best
    ex50 = [n for n in res["V1"]["extra"] if res["V1"]["extra"][n]["probes"] <= 50]
    res["extra_best_le50_V1_random_prv"] = max(ex50, key=lambda n: res["V1"]["extra"][n]["random"]["prv_mean"])
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(os.path.join(out, "t69_sim.json"), "w"), indent=1, default=float)
    # ---- markdown: original table, extra bases, shrinkage
    L = ["## Original designs (D1-D4)", ""] + HEAD
    order = ["D1", "D2"] + [f"D3mos_k{k}" for k in KS] + [f"D3gfs_k{k}" for k in KS] + sorted(d4)
    for f in FOLDS:
        for sk in ("random", "chrono"):
            for n in order:
                L.append(row_md(f, sk, n + (" (D4 pick)" if n == best else ""), res[f]["designs"][n]))
            o = res[f][f"pxh_oracle_{sk}"]
            L.append(f"| {f} | {sk} | pxh oracle (exact public mean, every pixel×hour) | — | {o['pub_mean']:+.5f} | "
                     f"{o['pub_p10']:+.5f} | {o['pub_p90']:+.5f} | {o['prv_mean']:+.5f} | {o['prv_p10']:+.5f} | "
                     f"{o['prv_p90']:+.5f} | | |")
    L += ["", "## Extra bases (T70 additions): X_Rx* = cross-fold C19-analog residual (mean + 3-day block EOFs, per "
          "variable, pairs); X_J* = joint RH-T-U-V modes (one '+' probe each, plus the 8 D1 pairs)", ""] + HEAD
    for f in FOLDS:
        for sk in ("random", "chrono"):
            for n in res[f]["extra"]:
                L.append(row_md(f, sk, n, res[f]["extra"][n]))
    L += ["", "## Shrinkage: mean pseudo-private gain with the fitted constants scaled by alpha", "",
          "| fold | split | design | probes | α=0.25 | α=0.5 | α=0.75 | α=1 | best α |", "|" + "---|" * 9]
    for f in FOLDS:
        for sk in ("random", "chrono"):
            for part in ("designs", "extra"):
                for n, d in res[f][part].items():
                    s = d[sk]["shrink"]
                    L.append(f"| {f} | {sk} | {n} | {d['probes']} | " + " | ".join(
                        f"{s[str(a)]['prv_mean']:+.5f}" for a in ALPHAS) + f" | {d[sk]['best_alpha_prv']:.2f} |")
    open(os.path.join(out, "t69_table.md"), "w").write("\n".join(L) + "\n")
    log("D4 choice", best, "| best extra <= 50 probes", res["extra_best_le50_V1_random_prv"], "| minutes", res["minutes"])
    log("DONE")


