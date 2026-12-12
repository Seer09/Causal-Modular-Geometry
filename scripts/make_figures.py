"""Regenerate every figure in ``latex/figs/`` from computation.

Each figure function below recomputes its data (no hand-drawn curves),
writes the PDF to ``latex/figs/`` and the underlying numbers to
``results/figdata/<figure>.csv``.  Sources per figure (phase script whose
algorithm is followed):

- fig_dim2      Phase 27 (2D Ulam-corrected longest-chain fit)
- fig_dim3      Phase 27 (3D wide-N longest chains; N=20000 point dropped for runtime)
- fig_dim4      Phases 5/27 (4D L ~ N^{1/4} (ln N)^{0.302}; guide coefficient 0.99 as published)
- fig_sliced    Phase 2 (stacked-slice spectral dimension per seed)
- fig_bw_traj   Phase 4 (XX wavepacket vs continuum modular flow, sigma=7)
- fig_thermal   Phase 29 (thermal kernel velocity vs vF*beta*tanh(piR/vF beta))
- fig_xxzvel    Phase 65 Gap 1 (XXZ twist stiffness + gap velocity, N=16, vs Bethe)
- fig_persist   Phase 13 (T^2 spatial-slice persistence, rho=120, hw=2, k=10, seed 555)
- fig_ballcoeff Phases 21 (diamond) and 23 (flat torus) height-1 boundary coefficients
- fig_heightcorr Phases 38 (flat) and 40 (diamond) height-residual correlations
- fig_kpz       Phase 50 (1+1D ensemble height fluctuations, 300 seeds per T)
- fig_kpz2      Phase 50 + KPZ T^{1/3} reference line
- fig_palm      Summary of Phases 36-73 as tabulated in Paper III (CMG_Paper3_Entropy.tex);
                the two "Direct" bars are recomputed by fig_ballcoeff in the same run
                when available (fall back to the tabulated Phase 21/23 values otherwise).

Usage (from the repository root):
    python scripts/make_figures.py                 # all figures
    python scripts/make_figures.py --only fig_dim2,fig_thermal
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import sys as _cmg_sys
_cmg_sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cmg.causets import gen2, gen4, heights_longest, heights_nd  # noqa: E402
from cmg.xxz import bethe_v, build_periodic  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "latex" / "figs"
DATADIR = ROOT / "results" / "figdata"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # noqa: E402
from scipy.sparse.linalg import eigsh  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy import stats  # noqa: E402


def save(fig, name, rows, header):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    DATADIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGDIR / f"{name}.pdf")
    plt.close(fig)
    with open(DATADIR / f"{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {name}.pdf ({len(rows)} data rows)")


# ---------------------------------------------------------------- dim2 (Ph.27)
def fig_dim2():
    def longest2d(u, v):
        return heights_longest(u, v)[1]

    def gen2_exact(Lbox, Nt, seed):
        r = np.random.default_rng(seed)
        pts = r.random((Nt, 2)) * Lbox
        idx = np.lexsort((pts[:, 1], pts[:, 0]))
        pts = pts[idx]
        return pts[:, 0].copy(), pts[:, 1].copy()

    rows, Ns, Lms, per_seed = [], [], [], []
    for Nt in [250, 500, 1000, 2000, 4000, 8000]:
        Ls = []
        for sd in [31000, 31001]:
            u, v = gen2_exact(4.0, Nt, sd + Nt)
            Ls.append(longest2d(u, v))
        per_seed.append(Ls)
        Ns.append(Nt); Lms.append(float(np.mean(Ls)))
        rows.append([Nt, Ls[0], Ls[1], float(np.mean(Ls))])
    Ns = np.array(Ns, float); Lms = np.array(Lms, float)
    x = Ns ** (-1 / 3); y = Lms / np.sqrt(Ns)
    b, a = np.polyfit(x, y, 1)
    print(f"fig_dim2: L/sqrtN = {a:.3f} + {b:.3f} N^(-1/3)")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    xs = np.array([p[0] for p in per_seed]); ys = np.array(per_seed) / np.sqrt(Ns)[:, None]
    ax.plot(x[None, :].repeat(2, 0).ravel(), ys.ravel(), "o", ms=4, label="measured")
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(xx, a + b * xx, "-", label=f"fit a={a:.3f}")
    ax.set_xlabel(r"$N^{-1/3}$"); ax.set_ylabel(r"$L_{\max}/\sqrt{N}$"); ax.legend()
    save(fig, "fig_dim2", rows, ["N", "L_seed31000", "L_seed31001", "L_mean"])


# ---------------------------------------------------------------- dim3 (Ph.27)
def fig_dim3():
    def gen3_exact(T, Nt, seed):
        r = np.random.default_rng(seed)
        pts = []; got = 0
        while got < Nt:
            m = 16384
            t = r.random(m) * T
            xy = (r.random((m, 2)) - 0.5) * T
            rad2 = np.sum(xy * xy, axis=1)
            lim = np.minimum(t, T - t)
            keep = rad2 <= lim * lim
            pts.append(np.column_stack([t[keep], xy[keep]])); got += int(np.sum(keep))
        P = np.vstack(pts)[:Nt]
        return P[np.argsort(P[:, 0])]

    rows, Ns, Lms = [], [], []
    for Nt, nseed in [(500, 2), (1500, 2), (4000, 2), (10000, 1)]:
        Ls = []
        for sd in range(nseed):
            P = gen3_exact(5.0, Nt, 32000 + Nt // 100 + sd)
            Ls.append(int(heights_nd(P).max()))
        Ns.append(Nt); Lms.append(float(np.mean(Ls)))
        rows.append([Nt, ";".join(map(str, Ls)), float(np.mean(Ls))])
        print(f"fig_dim3: N={Nt} L={Ls}")
    Ns = np.array(Ns, float); Lms = np.array(Lms, float)
    c = float(np.median(Lms[-2:] / Ns[-2:] ** (1 / 3)))
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.loglog(Ns, Lms, "o-", label="measured")
    nn = np.logspace(np.log10(Ns.min() * 0.8), np.log10(Ns.max() * 1.2), 50)
    ax.loglog(nn, c * nn ** (1 / 3), "--", label=fr"{c:.2f} $N^{{1/3}}$")
    ax.set_xlabel("N"); ax.set_ylabel(r"$L_{\max}$"); ax.legend()
    save(fig, "fig_dim3", rows, ["N", "L_seeds", "L_mean"])


# ---------------------------------------------------------------- dim4 (Ph.5/27)
def fig_dim4():
    rows, Ns, Lms = [], [], []
    T = 12.0
    for Nt in [2000, 4000, 8000, 16000]:
        rho = Nt / (np.pi * T**4 / 24)
        P, N = gen4(T, rho, 33000 + Nt)
        L = int(heights_nd(P).max())
        Ns.append(N); Lms.append(L)
        rows.append([N, L])
        print(f"fig_dim4: N={N} Lmax={L}")
    Ns = np.array(Ns, float); Lms = np.array(Lms, float)
    guide = 0.99 * Ns ** 0.25 * (np.log(Ns)) ** 0.302
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.loglog(Ns, Lms, "o-", label="measured")
    nn = np.logspace(np.log10(Ns.min() * 0.8), np.log10(Ns.max() * 1.2), 50)
    ax.loglog(nn, 0.99 * nn ** 0.25 * (np.log(nn)) ** 0.302, "--",
              label=r"0.99$N^{1/4}(\ln N)^{0.302}$")
    ax.set_xlabel("N"); ax.set_ylabel(r"$L_{\max}$"); ax.legend()
    save(fig, "fig_dim4", rows, ["N", "Lmax"])


# ---------------------------------------------------------------- sliced (Ph.2)
def fig_sliced():
    def stacked_ds(L, rho, seed):
        u, v, N = gen2(L, rho, seed)
        h, hmax = heights_longest(u, v)
        x = (u - v) / 2
        dh = 4
        layer = h // dh
        nl = int(layer.max()) + 1
        layers = [np.where(layer == k)[0] for k in range(nl)]
        rws = []; cls = []
        for idxs in layers:
            if len(idxs) < 2:
                continue
            order = idxs[np.argsort(x[idxs])]; xs = x[order]
            for a, b in zip(order[:-1], order[1:]):
                rws.append(a); cls.append(b)
        for k in range(nl - 1):
            A = layers[k]; B = layers[k + 1]
            if len(A) == 0 or len(B) == 0:
                continue
            oa = np.argsort(x[A]); ob = np.argsort(x[B])
            A = A[oa]; B = B[ob]; xa = x[A]; xb = x[B]
            pos = np.searchsorted(xa, xb)
            for jj, p in enumerate(B):
                cand = []
                if pos[jj] < len(A):
                    cand.append(A[pos[jj]])
                if pos[jj] > 0:
                    cand.append(A[pos[jj] - 1])
                q = min(cand, key=lambda qq: abs(x[qq] - x[p])); rws.append(p); cls.append(q)
            pos = np.searchsorted(xb, xa)
            for ii, p in enumerate(A):
                cand = []
                if pos[ii] < len(B):
                    cand.append(B[pos[ii]])
                if pos[ii] > 0:
                    cand.append(B[pos[ii] - 1])
                q = min(cand, key=lambda qq: abs(x[qq] - x[p])); rws.append(p); cls.append(q)
        rws = np.array(rws); cls = np.array(cls)
        Amat = sp.csr_matrix((np.ones(len(rws)), (rws, cls)), shape=(N, N))
        Amat = Amat + Amat.T; Amat.data[:] = 1.0; Amat.setdiag(0); Amat.eliminate_zeros()
        deg = np.asarray(Amat.sum(axis=1)).ravel(); deg[deg == 0] = 1
        Dm12 = sp.diags(1 / np.sqrt(deg))
        R = 24
        r = np.random.default_rng(99)
        Z = r.choice([-1.0, 1.0], size=(N, R)); V = Z.copy(); traces = {}
        rec = [5, 8, 12, 20, 30, 50, 80, 120]
        for step in range(1, 121):
            V = (V + Dm12 @ (Amat @ (Dm12 @ V))) / 2
            if step in rec:
                traces[step] = float(np.mean(np.sum(Z * V, axis=0)) / N)
        steps = np.array(rec, float); pt = np.array([traces[int(s)] for s in rec])
        sel = pt > 5.0 / N
        slope = np.polyfit(np.log(steps[sel]), np.log(pt[sel]), 1)[0]
        return -2 * slope

    rows = []
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for Lbox, seeds in [(3.0, [310, 311, 312]), (4.0, [410, 411, 412])]:
        vals = []
        for sd in seeds:
            ds = stacked_ds(Lbox, 120.0, sd); vals.append(ds)
            rows.append([Lbox, sd, ds])
            print(f"fig_sliced: L={Lbox} seed={sd} ds={ds:.3f}")
        xs = Lbox + np.linspace(-0.12, 0.12, len(vals))
        ax.plot(xs, vals, "o", label=f"L={int(Lbox)}")
    ax.axhline(2.0, linestyle="--", color="k", lw=1, label=r"$d_s=2$")
    ax.set_xlabel("L"); ax.set_ylabel(r"$d_s$"); ax.set_ylim(1.7, 2.05); ax.legend()
    save(fig, "fig_sliced", rows, ["L", "seed", "ds"])


# ---------------------------------------------------------------- bw_traj (Ph.4)
def fig_bw_traj():
    def xx_K(N, L):
        start = (N - L) // 2
        H1 = np.zeros((N, N)); idx = np.arange(N - 1)
        H1[idx, idx + 1] = -1; H1[idx + 1, idx] = -1
        ev, vec = np.linalg.eigh(H1); occ = vec[:, :N // 2]; C = occ @ occ.T
        A = np.arange(start, start + L); CA = C[np.ix_(A, A)]
        nu, V = np.linalg.eigh(CA); nuc = np.clip(nu, 1e-13, 1 - 1e-13)
        return V @ np.diag(np.log((1 - nuc) / nuc)) @ V.T

    N = 800; L = 80; K = xx_K(N, L); evals, V = np.linalg.eigh(K)
    R = L / 2; xs = np.arange(L) - (L - 1) / 2; j0 = L // 2; x0 = xs[j0]
    sigma = 7.0; kF = np.pi / 2
    psi0 = np.exp(-(xs - x0) ** 2 / (2 * sigma * sigma)) * np.exp(1j * kF * np.arange(L))
    psi0 = psi0 / np.linalg.norm(psi0); coeff = V.T @ psi0
    rows = []
    taus = np.array([0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14])
    means = []
    for tau in taus:
        psi = V @ (np.exp(1j * tau * evals) * coeff)
        p = np.abs(psi) ** 2; p = p / p.sum()
        mean = float(np.sum(p * xs)); means.append(abs(mean))
        pred = abs(R * np.tanh(np.pi * tau + np.arctanh(x0 / R)))
        rows.append([tau, abs(mean), pred])
    means = np.array(means)
    cont = np.abs(R * np.tanh(np.pi * taus + np.arctanh(x0 / R)))
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(taus, means, "o-", label=r"$|\langle x\rangle|$ lattice")
    ax.plot(taus, cont, "--", label="continuum flow (magnitude)")
    ax.set_xlabel(r"$\tau$"); ax.set_ylabel(r"$|\langle x\rangle|$"); ax.legend()
    save(fig, "fig_bw_traj", rows, ["tau", "abs_mean_x", "continuum_abs"])


# ---------------------------------------------------------------- thermal (Ph.29)
def fig_thermal():
    N = 800; L = 80; R = L / 2; vF = 2.0
    H1 = np.zeros((N, N)); idx = np.arange(N - 1)
    H1[idx, idx + 1] = -1; H1[idx + 1, idx] = -1
    evals, vec = np.linalg.eigh(H1)
    start = (N - L) // 2; A = np.arange(start, start + L); j0 = L // 2
    rows = []
    betas = [80.0, 60.0, 40.0, 30.0, 20.0, 15.0, 10.0, 7.0, 5.0, 3.0, 2.0, 1.0]
    vs = []
    for beta in betas:
        f = 1.0 / (np.exp(np.clip(beta * evals, -60, 60)) + 1.0)
        pred = vF * beta * np.tanh(np.pi * R / (vF * beta))
        C = (vec * f) @ vec.T; CA = C[np.ix_(A, A)]
        nu, V = np.linalg.eigh(CA); nuc = np.clip(nu, 1e-12, 1 - 1e-12)
        K = V @ np.diag(np.log((1 - nuc) / nuc)) @ V.T
        v = 0.0
        for d in range(1, L, 2):
            if j0 + d < L:
                v += -2 * d * K[j0, j0 + d] * np.sin(d * np.pi / 2)
        vs.append(v); rows.append([beta, v, pred])
        print(f"fig_thermal: beta={beta} v={v:.3f} pred={pred:.3f}")
    betas = np.array(betas); vs = np.array(vs)
    bb = np.linspace(0, 80, 100)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(betas, vs, "o", label="lattice")
    ax.plot(bb[1:], vF * bb[1:] * np.tanh(np.pi * R / (vF * bb[1:])), "-",
            label=r"$v_F\beta\tanh(\pi R/v_F\beta)$")
    ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$v_{\rm kernel}$"); ax.legend()
    save(fig, "fig_thermal", rows, ["beta", "v_kernel", "formula"])


# ---------------------------------------------------------------- xxzvel (Ph.65)
def fig_xxzvel():
    rows = []
    N = 16
    deltas = [0.0, 0.5, 1.0]
    vt_twist = []
    for Delta in deltas:
        Ephis = []
        for phi in [-0.4, -0.2, 0.0, 0.2, 0.4]:
            H = build_periodic(N, Delta, phi=phi)
            val = eigsh(H, k=1, which="SA", tol=1e-10, maxiter=5000, return_eigenvectors=False)
            Ephis.append(float(val[0]))
        phis = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])
        a2 = np.polyfit(phis, Ephis, 2)[0]
        rho_s = N * 2 * a2
        H0 = build_periodic(N, Delta, phi=0.0)
        vals2 = eigsh(H0, k=2, which="SA", tol=1e-10, maxiter=5000, return_eigenvectors=False)
        gap = float(abs(vals2[1] - vals2[0]))
        v = float(np.sqrt(2 * N * gap * rho_s))
        vt_twist.append(v)
        rows.append([Delta, v, bethe_v(Delta)])
        print(f"fig_xxzvel: Delta={Delta} v={v:.3f} Bethe={bethe_v(Delta):.3f}")
    vt_bethe = [bethe_v(d) for d in deltas]
    x = np.arange(len(deltas)); w = 0.35
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(x - w / 2, vt_twist, w, label="twist+gap")
    ax.bar(x + w / 2, vt_bethe, w, label="Bethe ansatz")
    ax.set_xticks(x); ax.set_xticklabels([rf"$\Delta={d:g}$" for d in deltas])
    ax.set_ylabel("velocity"); ax.legend()
    save(fig, "fig_xxzvel", rows, ["Delta", "v_twist_gap", "v_bethe"])


# ---------------------------------------------------------------- persist (Ph.13)
def fig_persist():
    from ripser import ripser

    def run_config(seed, rho, hw, k, sample_max=520):
        r = np.random.default_rng(seed); Tt = 3.5; C = 2.5
        N = r.poisson(rho * Tt * C * C)
        t = r.random(N) * Tt; x = r.random(N) * C; y = r.random(N) * C
        order = np.argsort(t); t = t[order]; x = x[order]; y = y[order]
        H = np.empty(N, dtype=int)
        for i in range(N):
            if i == 0:
                H[i] = 1; continue
            dx = np.abs(x[:i] - x[i]); dx = np.minimum(dx, C - dx)
            dy = np.abs(y[:i] - y[i]); dy = np.minimum(dy, C - dy)
            m = (t[i] - t[:i]) ** 2 >= dx * dx + dy * dy
            H[i] = (np.max(H[:i][m]) + 1) if np.any(m) else 1
        kmid = int(H.max()) // 2
        subset = np.where(np.abs(H - kmid) <= hw)[0]
        coords = np.column_stack([x[subset], y[subset]]); layers = H[subset]
        Msub = len(subset)
        dx = np.abs(coords[:, None, 0] - coords[None, :, 0]); dx = np.minimum(dx, C - dx)
        dy = np.abs(coords[:, None, 1] - coords[None, :, 1]); dy = np.minimum(dy, C - dy)
        Dsp = np.sqrt(dx * dx + dy * dy)
        rws = []; cls = []; dat = []
        for lev in range(kmid - hw, kmid + hw + 1):
            idxs = np.where(layers == lev)[0]
            if len(idxs) < 2:
                continue
            sub = Dsp[np.ix_(idxs, idxs)].copy(); np.fill_diagonal(sub, np.inf)
            kk = min(k, len(idxs) - 1)
            for ii, a in enumerate(idxs):
                for b in idxs[np.argsort(sub[ii])[:kk]]:
                    rws.append(a); cls.append(int(b)); dat.append(Dsp[a, b])
        for lev in range(kmid - hw, kmid + hw):
            A = np.where(layers == lev)[0]; B = np.where(layers == lev + 1)[0]
            sub = Dsp[np.ix_(A, B)]
            for ii, a in enumerate(A):
                b = int(B[np.argmin(sub[ii])]); rws.append(a); cls.append(b); dat.append(Dsp[a, b])
            for jj, b in enumerate(B):
                a = int(A[np.argmin(sub[:, jj])]); rws.append(a); cls.append(b); dat.append(Dsp[a, b])
        G = sp.csr_matrix((dat, (rws, cls)), shape=(Msub, Msub)); G = G.maximum(G.T)
        Dg = dijkstra(G, directed=False)
        if Msub > sample_max:
            pick = np.sort(r.choice(Msub, size=sample_max, replace=False))
            Duse = Dg[np.ix_(pick, pick)]
        else:
            Duse = Dg
        res = ripser(Duse, distance_matrix=True, maxdim=2, thresh=1.3)
        out = {}
        for dim in [1, 2]:
            bars = res["dgms"][dim]
            fin = bars[np.isfinite(bars[:, 1])]
            pers = fin[:, 1] - fin[:, 0]
            o = np.argsort(pers)[::-1]
            out[dim] = [float(pers[i]) for i in o[:4]]
        return out

    tops = run_config(555, 120.0, 2, 10)
    rows = []
    labels = []
    vals = []
    for dim in [1, 2]:
        for rank, p in enumerate(tops[dim], 1):
            rows.append([dim, rank, p]); labels.append(rf"$H_{dim}$ #{rank}"); vals.append(p)
    print(f"fig_persist: {tops}")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(np.arange(len(vals)), vals)
    ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("persistence")
    save(fig, "fig_persist", rows, ["dim", "rank", "persistence"])


# ---------------------------------------------------------------- ballcoeff (Ph.21/23)
def _height1_coeffs_diamond(T=9.0, Ntarget=15000, seed=8600):
    V = np.pi * T**4 / 24; rho = Ntarget / V; ell = rho ** -0.25
    P, N = gen4(T, rho, seed + int(T * 100)); H = heights_nd(P)
    nl = int(H.max()) + 1; kmid = nl // 2
    t = P[:, 0]; X = P[:, 1:]; rad = np.linalg.norm(X, axis=1)
    edges = []
    for lev in [kmid - 1, kmid]:
        A = np.where(H == lev)[0]; B = np.where(H == lev + 1)[0]
        treeB = cKDTree(X[B]); pairs = treeB.query_ball_point(X[A], r=4 * ell)
        for ii, p in enumerate(A):
            for jj in pairs[ii]:
                q = B[jj]
                if (t[q] - t[p]) ** 2 >= np.sum((X[q] - X[p]) ** 2):
                    edges.append((int(p), int(q)))
    out = []
    # r=3.0 (r/ell~6.1) is truncated by the slab layer extent (coeff collapses);
    # it is excluded, as flagged in Paper III, and the largest retained point
    # (r/ell~4.9, coeff~1.93) is the direct-counting reference value.
    for rb in [1.2, 1.8, 2.4]:
        inside = rad <= rb
        c = sum(1 for a, b in edges if inside[a] != inside[b])
        coeff = c / (4 * np.pi * rb * rb / ell**2) / 2
        out.append((rb / ell, coeff))
    return out


def _flat_heights(seed, Tt=12.0, C=10.0, N=20000):
    r = np.random.default_rng(seed)
    t = r.random(N) * Tt; X = r.random((N, 3)) * C
    order = np.argsort(t); t = t[order]; X = X[order]
    H = np.empty(N, dtype=int)
    for i in range(N):
        if i == 0:
            H[i] = 1; continue
        dx = np.abs(X[:i] - X[i]); dx = np.minimum(dx, C - dx)
        dsp = np.sqrt(np.sum(dx * dx, axis=1))
        m = (t[i] - t[:i]) >= dsp
        H[i] = (np.max(H[:i][m]) + 1) if np.any(m) else 1
    rho = N / (Tt * C**3); ell = rho ** -0.25
    return t, X, H, ell, rho


def _height1_coeffs_flat(seed=8600):
    t, X, H, ell, rho = _flat_heights(seed)
    C = 10.0
    nl = int(H.max()) + 1; kmid = nl // 2
    d0 = np.minimum(X, C - X); rad = np.sqrt(np.sum(d0 * d0, axis=1))
    edges = []
    for lev in [kmid - 1, kmid]:
        A = np.where(H == lev)[0]; B = np.where(H == lev + 1)[0]
        dx = np.abs(X[B][None, :, :] - X[A][:, None, :]); dx = np.minimum(dx, C - dx)
        dsp = np.sqrt(np.sum(dx * dx, axis=2)); dt = t[B][None, :] - t[A][:, None]
        m = (dsp <= 4 * ell) & (dt >= dsp)
        ii, jj = np.where(m)
        for a, b in zip(A[ii], B[jj]):
            edges.append((int(a), int(b)))
    out = []
    for rb in [1.8, 2.7, 3.6, 4.5]:
        inside = rad <= rb
        c = sum(1 for a, b in edges if inside[a] != inside[b])
        coeff = c / (4 * np.pi * rb * rb / ell**2) / 2
        out.append((rb / ell, coeff))
    return out


def fig_ballcoeff():
    dia = _height1_coeffs_diamond()
    flat = _height1_coeffs_flat()
    rows = [["diamond", r, c] for r, c in dia] + [["flat", r, c] for r, c in flat]
    print(f"fig_ballcoeff: diamond={dia} flat={flat}")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot([r for r, _ in dia], [c for _, c in dia], "o-", label="diamond")
    ax.plot([r for r, _ in flat], [c for _, c in flat], "s-", label="flat")
    ax.set_xlabel(r"$r/\ell_0$"); ax.set_ylabel("coeff. per interface"); ax.legend()
    save(fig, "fig_ballcoeff", rows, ["geometry", "r_over_ell", "coeff_per_interface"])
    return {"diamond_large_r": dia[-1][1], "flat_large_r": flat[-1][1]}


# ---------------------------------------------------------------- heightcorr (Ph.38/40)
def fig_heightcorr():
    bins = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 8)]
    # flat (Phase 38)
    t, X, H, ell, rho = _flat_heights(8600)
    C = 10.0
    slope, intercept = np.polyfit(t, H, 1)
    res = H - (slope * t + intercept)
    sl = np.where(np.abs(t - 6.0) < 0.1)[0]
    Xs = X[sl]; rs = res[sl]
    dx = np.abs(Xs[:, None, :] - Xs[None, :, :]); dx = np.minimum(dx, C - dx)
    D = np.sqrt(np.sum(dx * dx, axis=2))
    iu = np.triu_indices(len(sl), k=1)
    d = D[iu] / ell; prod = rs[iu[0]] * rs[iu[1]]; var = np.var(rs)
    flat_corr = []
    for lo, hi in bins:
        m = (d >= lo) & (d < hi)
        flat_corr.append(float(np.mean(prod[m]) / var) if np.sum(m) > 20 else np.nan)
    # diamond (Phase 40)
    T = 9.0
    rho_d = 15000 / (np.pi * T**4 / 24); ell_d = rho_d ** -0.25
    P, N = gen4(T, rho_d, 9500); Hd = heights_nd(P)
    td = P[:, 0]; Xd = P[:, 1:]
    tau = np.sqrt(np.maximum(td**2 - np.sum(Xd * Xd, axis=1), 0.0))
    slope_d, intercept_d = np.polyfit(tau / ell_d, Hd, 1)
    res_d = Hd - (slope_d * (tau / ell_d) + intercept_d)
    sl2 = np.where((tau / ell_d >= 8.5) & (tau / ell_d < 9.5))[0]
    Xs2 = Xd[sl2]; rs2 = res_d[sl2]
    D2 = np.sqrt(np.sum((Xs2[:, None, :] - Xs2[None, :, :]) ** 2, axis=2))
    iu2 = np.triu_indices(len(sl2), k=1)
    d2 = D2[iu2] / ell_d; prod2 = rs2[iu2[0]] * rs2[iu2[1]]; var2 = np.var(rs2)
    dia_corr = []
    for lo, hi in bins:
        m = (d2 >= lo) & (d2 < hi)
        dia_corr.append(float(np.mean(prod2[m]) / var2) if np.sum(m) > 20 else np.nan)
    centers = [(lo + hi) / 2 for lo, hi in bins]
    rows = [[c, f, dd] for c, f, dd in zip(centers, flat_corr, dia_corr)]
    print(f"fig_heightcorr: flat={flat_corr} diamond={dia_corr}")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(centers, flat_corr, "o-", label="flat box")
    ax.plot(centers, dia_corr, "s-", label="diamond")
    ax.set_xlabel(r"separation / $\ell$"); ax.set_ylabel("residual correlation"); ax.legend()
    save(fig, "fig_heightcorr", rows, ["bin_center_over_ell", "flat_corr", "diamond_corr"])


# ---------------------------------------------------------------- kpz / kpz2 (Ph.50)
def _top_height_fast(T, seed, rho=25.0, W=12.0):
    r = np.random.default_rng(seed)
    N = r.poisson(rho * T * W)
    t = r.random(N) * T; x = (r.random(N) - 0.5) * W
    u = t + x; v = t - x
    order = np.argsort(u); u = u[order]; v = v[order]; tt = t[order]; xx = x[order]
    comp = {val: i for i, val in enumerate(np.unique(v))}
    size = len(comp) + 2; bit = [0] * size

    def bit_query(i):
        i += 1; res = 0
        while i > 0:
            res = max(res, bit[i]); i -= i & -i
        return res

    def bit_update(i, val):
        i += 1
        while i < size:
            if val > bit[i]:
                bit[i] = val
            i += i & -i

    H = np.empty(N, dtype=int); i = 0
    while i < N:
        j = i
        while j < N and u[j] == u[i]:
            j += 1
        vals = []
        for k in range(i, j):
            cur = bit_query(comp[v[k]]) + 1; H[k] = cur; vals.append((comp[v[k]], cur))
        for idx, val in vals:
            bit_update(idx, val)
        i = j
    m = (tt > T - 0.2) & (np.abs(xx) < 0.4)
    if not np.any(m):
        m = (tt > T - 0.5) & (np.abs(xx) < 0.6)
    return int(H[m].max()) if np.any(m) else 0


def _kpz_data():
    Ts = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
    rows = []
    for T in Ts:
        vals = np.array([_top_height_fast(T, 61000 + int(T * 10) * 1000 + s) for s in range(300)], float)
        rows.append([T, float(vals.mean()), float(vals.std(ddof=1)), float(stats.skew(vals))])
        print(f"kpz: T={T} mean={vals.mean():.2f} std={vals.std(ddof=1):.3f}")
    return rows


def fig_kpz(rows=None):
    if rows is None:
        rows = _kpz_data()
    Ts = np.array([r[0] for r in rows]); stds = np.array([r[2] for r in rows])
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.loglog(Ts, stds, "o-")
    ax.set_xlabel("T"); ax.set_ylabel("std of H")
    save(fig, "fig_kpz", rows, ["T", "mean_H", "std_H", "skew_H"])
    return rows


def fig_kpz2(rows=None):
    if rows is None:
        rows = _kpz_data()
    Ts = np.array([r[0] for r in rows]); stds = np.array([r[2] for r in rows])
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.loglog(Ts, stds, "o-", label="measured")
    ref = stds[2] * (Ts / Ts[2]) ** (1 / 3)
    ax.loglog(Ts, ref, "--", label=r"KPZ $T^{1/3}$ ref")
    ax.set_xlabel("T"); ax.set_ylabel("std of H"); ax.legend()
    save(fig, "fig_kpz2", rows, ["T", "mean_H", "std_H", "skew_H"])
    return rows


# ---------------------------------------------------------------- palm (summary)
# Published Phase 36-73 values as tabulated in Paper III (flat / diamond per interface).
_PALM_TABLE = {
    "Gaussian indep.": (2.15, None),        # Phase 36; diamond diverges
    "Joint step-binned": (1.50, 0.99),      # Phases 57, 68 (corrected)
    "m=0 factorized": (1.53, None),         # Phase 73
    "Synthetic height field": (2.26, 1.39),  # Phases 70, 67 (full slab)
}


def fig_palm(direct=None):
    direct = direct or {"diamond_large_r": 1.93, "flat_large_r": 1.42}
    methods = list(_PALM_TABLE) + ["Direct"]
    flat_vals = [v[0] for v in _PALM_TABLE.values()] + [direct["flat_large_r"]]
    dia_vals = [v[1] for v in _PALM_TABLE.values()] + [direct["diamond_large_r"]]
    rows = []
    for mth, fv, dv in zip(methods, flat_vals, dia_vals):
        rows.append([mth, fv if fv is not None else "", dv if dv is not None else ""])
    x = np.arange(len(methods)); w = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.bar(x - w / 2, [0 if v is None else v for v in flat_vals], w, label="flat")
    ax.bar(x + w / 2, [0 if v is None else v for v in dia_vals], w, label="diamond")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha="right")
    ax.set_ylabel(r"$C_1$ per interface"); ax.legend()
    save(fig, "fig_palm", rows, ["method", "flat_C1", "diamond_C1"])


FIGURES = {
    "fig_dim2": fig_dim2,
    "fig_dim3": fig_dim3,
    "fig_dim4": fig_dim4,
    "fig_sliced": fig_sliced,
    "fig_bw_traj": fig_bw_traj,
    "fig_thermal": fig_thermal,
    "fig_xxzvel": fig_xxzvel,
    "fig_persist": fig_persist,
    "fig_ballcoeff": fig_ballcoeff,
    "fig_heightcorr": fig_heightcorr,
    "fig_kpz": fig_kpz,
    "fig_kpz2": fig_kpz2,
    "fig_palm": fig_palm,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None, help="comma-separated figure names (default: all)")
    args = ap.parse_args()
    names = list(FIGURES) if not args.only else [s.strip() for s in args.only.split(",")]
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        raise SystemExit(f"unknown figures: {unknown}; known: {list(FIGURES)}")
    direct = None
    kpz_rows = None
    for name in names:
        if name == "fig_ballcoeff":
            direct = fig_ballcoeff()
        elif name in ("fig_kpz", "fig_kpz2"):
            if kpz_rows is None and ("fig_kpz" in names or "fig_kpz2" in names):
                # compute once, share between the two figures
                if name == "fig_kpz":
                    kpz_rows = fig_kpz()
                else:
                    kpz_rows = fig_kpz2()
            elif name == "fig_kpz":
                fig_kpz(kpz_rows)
            else:
                fig_kpz2(kpz_rows)
        elif name == "fig_palm":
            fig_palm(direct)
        else:
            FIGURES[name]()
    print("done:", ", ".join(names))


if __name__ == "__main__":
    main()
