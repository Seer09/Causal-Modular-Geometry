"""Slab persistence diagrams and bottleneck distance.

Extracted verbatim (algorithm-identical) from the prefix of
``phase64_bottleneck.py`` (``slab_Dg``, ``diagram``, ``bottleneck``),
previously loaded via ``exec(open(...).read().split(...)[0])``.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra, maximum_bipartite_matching
from ripser import ripser


def slab_Dg(seed):
    """Graph-distance matrix of a middle slab of a 2+1D toroidal sprinkling."""
    r = np.random.default_rng(seed)
    Tt = 3.5
    C = 2.5
    rho = 60.0
    N = r.poisson(rho * Tt * C * C)
    t = r.random(N) * Tt
    x = r.random(N) * C
    y = r.random(N) * C
    order = np.argsort(t)
    t = t[order]
    x = x[order]
    y = y[order]
    H = np.empty(N, dtype=int)
    for i in range(N):
        if i == 0:
            H[i] = 1
            continue
        dx = np.abs(x[:i] - x[i])
        dx = np.minimum(dx, C - dx)
        dy = np.abs(y[:i] - y[i])
        dy = np.minimum(dy, C - dy)
        m = (t[i] - t[:i]) ** 2 >= dx * dx + dy * dy
        H[i] = (np.max(H[:i][m]) + 1) if np.any(m) else 1
    kmid = int(H.max()) // 2
    subset = np.where(np.abs(H - kmid) <= 2)[0]
    coords = np.column_stack([x[subset], y[subset]])
    layers = H[subset]
    M = len(subset)
    dx = np.abs(coords[:, None, 0] - coords[None, :, 0])
    dx = np.minimum(dx, C - dx)
    dy = np.abs(coords[:, None, 1] - coords[None, :, 1])
    dy = np.minimum(dy, C - dy)
    Dsp = np.sqrt(dx * dx + dy * dy)
    rows = []
    cols = []
    data = []
    for lev in range(kmid - 2, kmid + 3):
        idxs = np.where(layers == lev)[0]
        if len(idxs) < 2:
            continue
        sub = Dsp[np.ix_(idxs, idxs)].copy()
        np.fill_diagonal(sub, np.inf)
        for ii, a in enumerate(idxs):
            for b in idxs[np.argsort(sub[ii])[:6]]:
                rows.append(a)
                cols.append(int(b))
                data.append(Dsp[a, b])
    for lev in range(kmid - 2, kmid + 2):
        A = np.where(layers == lev)[0]
        B = np.where(layers == lev + 1)[0]
        sub = Dsp[np.ix_(A, B)]
        for ii, a in enumerate(A):
            b = int(B[np.argmin(sub[ii])])
            rows.append(a)
            cols.append(b)
            data.append(Dsp[a, b])
        for jj, b in enumerate(B):
            a = int(A[np.argmin(sub[:, jj])])
            rows.append(a)
            cols.append(b)
            data.append(Dsp[a, b])
    G = sp.csr_matrix((data, (rows, cols)), shape=(M, M))
    G = G.maximum(G.T)
    return dijkstra(G, directed=False)


def diagram(D):
    """H1 persistence bars of length > 0.03 from a distance matrix D."""
    res = ripser(D, distance_matrix=True, maxdim=1, thresh=1.3)
    bars = res["dgms"][1]
    fin = bars[np.isfinite(bars[:, 1])]
    return fin[(fin[:, 1] - fin[:, 0]) > 0.03]


def bottleneck(D1, D2):
    """Bottleneck distance between two persistence diagrams (binary search + matching)."""
    n1, n2 = len(D1), len(D2)
    N = n1 + n2
    if N == 0:
        return 0.0

    def feasible(T):
        rows = []
        cols = []
        # real-real block
        for i in range(n1):
            for j in range(n2):
                if max(abs(D1[i, 0] - D2[j, 0]), abs(D1[i, 1] - D2[j, 1])) <= T:
                    rows.append(i)
                    cols.append(j)
        # real -> diagonal (right side offset n2)
        for i in range(n1):
            if (D1[i, 1] - D1[i, 0]) / 2 <= T:
                rows.append(i)
                cols.append(n2 + i)
        # diagonal -> real
        for j in range(n2):
            if (D2[j, 1] - D2[j, 0]) / 2 <= T:
                rows.append(n1 + j)
                cols.append(j)
        # diagonal -> diagonal
        for i in range(n2):
            for j in range(n1):
                rows.append(n1 + i)
                cols.append(n2 + j)
        g = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N))
        match = maximum_bipartite_matching(g, perm_type="row")
        return np.all(match >= 0)

    lo, hi = 0.0, 1.0
    for _ in range(24):
        mid = (lo + hi) / 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    return hi
