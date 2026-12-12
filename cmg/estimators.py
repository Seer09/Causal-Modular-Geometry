"""Dimension / spectral estimators.

Canonical implementations extracted from ``phase27_dimfit.py`` (Ulam
longest-chain fit), ``phase1_2d.py`` (comparable-pair fractions),
``phase2_all.py`` (stacked-slice spectral dimension) and the ND
comparable-fraction checks used across the phase scripts.
"""

import numpy as np
import scipy.sparse as sp

from cmg.causets import gen2, heights_longest


def longest_chain_2d(u, v):
    """Longest-chain length for 2D light-cone coordinates (u, v)."""
    return heights_longest(u, v)[1]


def ulam_fit(Ns, Ls):
    """Ulam-corrected fit L/sqrt(N) = a + b*N^(-1/3), plus pure-power slope.

    Returns (a, b, pure_slope) where a is the intercept (exact value 2
    in 2D).  Algorithm as in phase27_dimfit.py.
    """
    Ns = np.asarray(Ns, float)
    Ls = np.asarray(Ls, float)
    pure_slope = np.polyfit(np.log(Ns), np.log(Ls), 1)[0]
    b, a = np.polyfit(Ns ** (-1 / 3), Ls / np.sqrt(Ns), 1)
    return float(a), float(b), float(pure_slope)


class _BITSum:
    def __init__(self, n):
        self.n = n
        self.a = [0] * (n + 1)

    def add(self, i, delta=1):
        i += 1
        while i <= self.n:
            self.a[i] += delta
            i += i & -i

    def sum(self, i):
        """Sum over [0, i] inclusive; i<0 gives 0."""
        if i < 0:
            return 0
        i += 1
        s = 0
        while i > 0:
            s += self.a[i]
            i -= i & -i
        return s


def comparable_fraction_2d(u, v):
    """Fraction of unordered pairs comparable in 2D light-cone coordinates.

    Points are comparable iff (u_i-u_j)*(v_i-v_j) > 0 (strict; ties have
    measure zero for continuous sprinklings).  Expected value 1/2 for
    iid points in a square.  O(N log N) via Fenwick counting of concordant
    pairs after sorting by u.
    """
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    N = len(u)
    if N < 2:
        return 0.0
    order = np.argsort(u)
    vv = v[order]
    comp = {val: i for i, val in enumerate(np.unique(vv))}
    bit = _BITSum(len(comp))
    concordant = 0
    for k, val in enumerate(vv):
        idx = comp[val]
        concordant += bit.sum(idx)  # earlier u, v <= current v
        bit.add(idx)
    return concordant / (N * (N - 1) / 2)


def comparable_fraction_nd(P):
    """Fraction of unordered comparable pairs for ND points P (t, x, ...)."""
    P = np.asarray(P, float)
    N = len(P)
    if N < 2:
        return 0.0
    t = P[:, 0]
    X = P[:, 1:]
    count = 0
    for i in range(N):
        dt = t[i + 1:] - t[i]
        d2 = np.sum((X[i + 1:] - X[i]) ** 2, axis=1)
        count += int(np.sum((dt * dt) >= d2))
    return count / (N * (N - 1) / 2)


def stacked_spectral_dimension(L, rho, seed):
    """Stacked-slice spectral dimension d_s for a 2D sprinkling (Phase 2).

    Builds the stacked graph (spatial neighbours within height bands of
    width 4 plus nearest temporal links between bands), runs a lazy
    random walk, and fits the return-probability decay p(t) ~ t^(-d_s/2)
    over recorded steps with p(t) > 5/N (trace estimator, R=24 probes,
    evaluation steps [5,8,12,20,30,50,80,120] — identical to phase2_all).
    """
    u, v, N = gen2(L, rho, seed)
    h, hmax = heights_longest(u, v)
    x = (u - v) / 2
    dh = 4
    layer = h // dh
    nl = int(layer.max()) + 1
    layers = [np.where(layer == k)[0] for k in range(nl)]
    rows = []
    cols = []
    for idxs in layers:
        if len(idxs) < 2:
            continue
        order = idxs[np.argsort(x[idxs])]
        xs = x[order]
        gaps = np.diff(xs)
        med = np.median(gaps)
        for a, b, g in zip(order[:-1], order[1:], gaps):
            if med == 0 or g < 6 * med:
                rows.append(a)
                cols.append(b)
    for k in range(nl - 1):
        A = layers[k]
        B = layers[k + 1]
        if len(A) == 0 or len(B) == 0:
            continue
        oa = np.argsort(x[A])
        ob = np.argsort(x[B])
        A = A[oa]
        B = B[ob]
        xa = x[A]
        xb = x[B]
        pos = np.searchsorted(xa, xb)
        for jj, p in enumerate(B):
            cand = []
            if pos[jj] < len(A):
                cand.append(A[pos[jj]])
            if pos[jj] > 0:
                cand.append(A[pos[jj] - 1])
            q = min(cand, key=lambda qq: abs(x[qq] - x[p]))
            rows.append(p)
            cols.append(q)
        pos = np.searchsorted(xb, xa)
        for ii, p in enumerate(A):
            cand = []
            if pos[ii] < len(B):
                cand.append(B[pos[ii]])
            if pos[ii] > 0:
                cand.append(B[pos[ii] - 1])
            q = min(cand, key=lambda qq: abs(x[qq] - x[p]))
            rows.append(p)
            cols.append(q)
    rows = np.array(rows)
    cols = np.array(cols)
    Amat = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N))
    Amat = Amat + Amat.T
    Amat.data[:] = 1.0
    Amat.setdiag(0)
    Amat.eliminate_zeros()
    deg = np.asarray(Amat.sum(axis=1)).ravel()
    deg[deg == 0] = 1
    Dm12 = sp.diags(1 / np.sqrt(deg))
    R = 24
    r = np.random.default_rng(99)
    Z = r.choice([-1.0, 1.0], size=(N, R))
    V = Z.copy()
    traces = {}
    rec = [5, 8, 12, 20, 30, 50, 80, 120]
    for step in range(1, 121):
        V = (V + Dm12 @ (Amat @ (Dm12 @ V))) / 2
        if step in rec:
            traces[step] = float(np.mean(np.sum(Z * V, axis=0)) / N)
    steps = np.array(rec, float)
    pt = np.array([traces[int(s)] for s in rec])
    sel = pt > 5.0 / N
    slope = np.polyfit(np.log(steps[sel]), np.log(pt[sel]), 1)[0]
    return float(-2 * slope)
