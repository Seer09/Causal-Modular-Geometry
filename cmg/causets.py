"""Causal-set sprinklings, heights and stacked slices.

Extracted verbatim (algorithm-identical) from the prefixes of
``phase19_links.py`` (``gen4``), ``phase10_all.py`` (``gen_diamond``,
``heights_nd``) and ``phase7_slice_mincut.py`` (``BITMax``, ``gen2``,
``heights_longest``, ``stacked_edges``), which phase scripts previously
loaded via ``exec(open(...).read().split(...)[0])``.
"""

import numpy as np


def gen4(T, rho, seed):
    """Poisson sprinkling in a 4D Minkowski diamond of height T, density rho."""
    r = np.random.default_rng(seed)
    V = np.pi * T**4 / 24
    Nt = int(round(rho * V))
    pts = []
    got = 0
    while got < Nt:
        m = 16384
        t = r.random(m) * T
        xyz = (r.random((m, 3)) - 0.5) * T
        rad2 = np.sum(xyz * xyz, axis=1)
        lim = np.minimum(t, T - t)
        keep = rad2 <= lim * lim
        block = np.column_stack([t[keep], xyz[keep]])
        pts.append(block)
        got += len(block)
    P = np.vstack(pts)[:Nt]
    return P[np.argsort(P[:, 0])], Nt


def gen_diamond(T, rho, seed, dim):
    """Poisson sprinkling in a diamond; dim = spatial dims (2 for 3D, 3 for 4D)."""
    r = np.random.default_rng(seed)
    if dim == 3:
        V = np.pi * T**4 / 24
    else:
        V = np.pi * T**3 / 12
    Nt = int(round(rho * V))
    pts = []
    got = 0
    while got < Nt:
        m = 16384
        t = r.random(m) * T
        xyz = (r.random((m, dim)) - 0.5) * T
        rad2 = np.sum(xyz * xyz, axis=1)
        lim = np.minimum(t, T - t)
        keep = rad2 <= lim * lim
        block = np.column_stack([t[keep], xyz[keep]])
        pts.append(block)
        got += len(block)
    P = np.vstack(pts)[:Nt]
    return P[np.argsort(P[:, 0])], Nt


def heights_nd(P):
    """Longest-chain height of every point of an ND sprinkling P (sorted by t)."""
    N = len(P)
    t = P[:, 0].astype(np.float64)
    X = P[:, 1:].astype(np.float64)
    H = np.empty(N, dtype=int)
    for i in range(N):
        if i == 0:
            H[i] = 1
            continue
        d2 = np.sum((X[:i] - X[i]) ** 2, axis=1)
        dt = t[i] - t[:i]
        m = (dt * dt) >= d2
        H[i] = (np.max(H[:i][m]) + 1) if np.any(m) else 1
    return H


class BITMax:
    """Fenwick tree for prefix maxima (used by heights_longest)."""

    def __init__(self, n):
        self.n = n
        self.a = [0] * (n + 1)

    def query(self, i):
        if i < 0:
            return 0
        i += 1
        r = 0
        while i > 0:
            if self.a[i] > r:
                r = self.a[i]
            i -= i & -i
        return r

    def update(self, i, val):
        i += 1
        while i <= self.n:
            if val > self.a[i]:
                self.a[i] = val
            i += i & -i


def gen2(L, rho, seed):
    """Poisson sprinkling in a 2D box [0,L]^2, sorted lexicographically by (t,x)."""
    r = np.random.default_rng(seed)
    N = r.poisson(rho * L * L)
    pts = r.random((N, 2)) * L
    idx = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[idx]
    return pts[:, 0].copy(), pts[:, 1].copy(), N


def heights_longest(u, v):
    """Longest-chain heights for 2D points (u=t, v=x) via coordinate compression."""
    comp = {val: i for i, val in enumerate(np.unique(v))}
    bit = BITMax(len(comp))
    h = np.empty(len(u), dtype=int)
    N = len(u)
    i = 0
    while i < N:
        j = i
        while j < N and u[j] == u[i]:
            j += 1
        vals = []
        for k in range(i, j):
            cur = bit.query(comp[v[k]]) + 1
            h[k] = cur
            vals.append((comp[v[k]], cur))
        for idx, val in vals:
            bit.update(idx, val)
        i = j
    return h, int(h.max())


def stacked_edges(u, v, rho_seed=0):
    """Stacked-slice graph edges (spatial neighbours + nearest temporal links)."""
    N = len(u)
    h, hmax = heights_longest(u, v)
    x = (u - v) / 2
    dh = 4
    layer = h // dh
    nl = int(layer.max()) + 1
    layers = [np.where(layer == k)[0] for k in range(nl)]
    edges = set()
    for idxs in layers:
        if len(idxs) < 2:
            continue
        order = idxs[np.argsort(x[idxs])]
        xs = x[order]
        gaps = np.diff(xs)
        med = np.median(gaps)
        for a, b, g in zip(order[:-1], order[1:], gaps):
            if med == 0 or g < 6 * med:
                edges.add((int(min(a, b)), int(max(a, b))))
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
            edges.add((int(min(p, q)), int(max(p, q))))
        pos = np.searchsorted(xb, xa)
        for ii, p in enumerate(A):
            cand = []
            if pos[ii] < len(B):
                cand.append(B[pos[ii]])
            if pos[ii] > 0:
                cand.append(B[pos[ii] - 1])
            q = min(cand, key=lambda qq: abs(x[qq] - x[p]))
            edges.add((int(min(p, q)), int(max(p, q))))
    return sorted(edges), layer, nl, h


def gen2_exact(Lbox, Nt, seed):
    """Exactly Nt uniform points in [0, Lbox]^2, sorted lexicographically.

    From phase27_dimfit.py (wide-N Ulam fits use fixed-N ensembles,
    unlike gen2 which Poissonises N).
    """
    r = np.random.default_rng(seed)
    pts = r.random((Nt, 2)) * Lbox
    idx = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[idx]
    return pts[:, 0].copy(), pts[:, 1].copy()


def gen3_exact(T, Nt, seed):
    """Exactly Nt points in a 3D diamond (2 spatial dims) by rejection.

    From phase27_dimfit.py.
    """
    r = np.random.default_rng(seed)
    pts = []
    got = 0
    while got < Nt:
        m = 16384
        t = r.random(m) * T
        xy = (r.random((m, 2)) - 0.5) * T
        rad2 = np.sum(xy * xy, axis=1)
        lim = np.minimum(t, T - t)
        keep = rad2 <= lim * lim
        pts.append(np.column_stack([t[keep], xy[keep]]))
        got += int(np.sum(keep))
    P = np.vstack(pts)[:Nt]
    return P[np.argsort(P[:, 0])]
