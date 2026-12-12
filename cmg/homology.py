"""Thickened-antichain nerve homology (2D interval slices).

Canonical implementation extracted from ``phase2_all.py`` section B
(``nerve_seed``): antichain points near the anti-diagonal u+v=L, thickened
by height distance r, nerve sets U_a = {p in thickening : p comparable
with a}, Betti numbers from the nerve's 1-skeleton/triangles over GF(2)
(see cmg.graphs.homology_from_U).
"""

import numpy as np

from cmg.causets import heights_longest
from cmg.graphs import homology_from_U


def betti_from_U(U):
    """(b0, b1, E) of the nerve complex of bitmask sets U (cmg.graphs)."""
    return homology_from_U(U)


def thickened_antichain_U(u, v, Lbox, r):
    """Nerve bitmasks U at thickening r for a 2D sprinkling (phase2).

    Returns (U, A, distA<=r mask) where A are the antichain point indices.
    """
    u = np.asarray(u)
    v = np.asarray(v)
    N = len(u)
    h, hmax = heights_longest(u, v)
    band = np.where(np.abs((u + v) - Lbox) < 0.08)[0]
    band = band[np.argsort(u[band])]
    A = []
    lastv = np.inf
    for p in band:
        if v[p] < lastv:
            A.append(int(p))
            lastv = v[p]
    if len(A) > 48:
        pick = np.linspace(0, len(A) - 1, 48).round().astype(int)
        A = [A[i] for i in sorted(set(pick))]
    A = np.array(A)

    def le(p, q):
        return (u[p] <= u[q]) and (v[p] <= v[q])

    distA = np.full(N, 10**9)
    for a in A:
        comp = ((u <= u[a]) & (v <= v[a])) | ((u >= u[a]) & (v >= v[a]))
        d = np.abs(h - h[a])
        distA[comp] = np.minimum(distA[comp], d[comp])
    thick = np.where(distA <= r)[0]
    pos = {int(p): i for i, p in enumerate(thick)}
    U = []
    for a in A:
        mask = 0
        for p in thick:
            if le(p, a) or le(a, p):
                mask |= (1 << pos[int(p)])
        U.append(mask)
    return U, A, thick


def thickened_nerve_plateau(u, v, Lbox, radii=(0, 1, 2, 4, 8, 16, 32)):
    """[(r, b0, b1, E), ...] over thickening radii (phase2 nerve_seed)."""
    out = []
    for r in radii:
        U, A, thick = thickened_antichain_U(u, v, Lbox, r)
        b0, b1, E = homology_from_U(U)
        out.append((r, b0, b1, E))
    return out
