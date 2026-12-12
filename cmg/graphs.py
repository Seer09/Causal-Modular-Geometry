"""Graph algorithms: Dinic max-flow, GF(2) rank, nerve-complex homology.

Extracted verbatim (algorithm-identical) from the prefix of
``phase10_all.py`` (also present in ``phase7_slice_mincut.py``), which phase
scripts previously loaded via ``exec(open(...).read().split(...)[0])``.
"""


class Dinic:
    """Dinic maximum-flow on a small integer-capacitated graph."""

    def __init__(self, n):
        self.n = n
        self.g = [[] for _ in range(n)]

    def add_edge(self, fr, to, cap):
        fwd = [to, cap, None]
        rev = [fr, 0, fwd]
        fwd[2] = rev
        self.g[fr].append(fwd)
        self.g[to].append(rev)

    def bfs(self, s, t):
        self.level = [-1] * self.n
        self.level[s] = 0
        q = [s]
        for v in q:
            for to, cap, rev in self.g[v]:
                if cap > 0 and self.level[to] < 0:
                    self.level[to] = self.level[v] + 1
                    q.append(to)
        return self.level[t] >= 0

    def dfs(self, v, t, f):
        if v == t:
            return f
        for i in range(self.it[v], len(self.g[v])):
            self.it[v] = i
            e = self.g[v][i]
            to, cap, rev = e
            if cap > 0 and self.level[v] < self.level[to]:
                ret = self.dfs(to, t, f if f < cap else cap)
                if ret:
                    e[1] -= ret
                    rev[1] += ret
                    return ret
        return 0

    def maxflow(self, s, t):
        flow = 0
        while self.bfs(s, t):
            self.it = [0] * self.n
            while True:
                f = self.dfs(s, t, 10**9)
                if not f:
                    break
                flow += f
        return flow


def gf2_rank(cols):
    """Rank over GF(2) of a list of bitmask columns."""
    basis = {}
    rank = 0
    for c0 in cols:
        c = c0
        while c:
            p = c.bit_length() - 1
            if p in basis:
                c ^= basis[p]
            else:
                basis[p] = c
                rank += 1
                break
    return rank


def homology_from_U(U):
    """Betti numbers (b0, b1, E) of the nerve complex of bitmask sets U."""
    M = len(U)
    parent = list(range(M))

    def find(z):
        while parent[z] != z:
            parent[z] = parent[parent[z]]
            z = parent[z]
        return z

    edges = []
    eidx = {}
    for i in range(M):
        for j in range(i + 1, M):
            if U[i] & U[j]:
                eidx[(i, j)] = len(edges)
                edges.append((i, j))
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    b0 = len(set(find(i) for i in range(M)))
    E = len(edges)
    # NOTE (Audit 3): the original phase10 code short-circuited complete
    # graphs to b1=0.  That is wrong when the 1-skeleton is complete but
    # some triple has empty common intersection (hollow triangle: b1=1).
    # Always build the triangle columns instead; cost is O(M^3) bitmask ops.
    cols = []
    for i in range(M):
        for j in range(i + 1, M):
            if (i, j) not in eidx:
                continue
            for k in range(j + 1, M):
                if (i, k) in eidx and (j, k) in eidx and (U[i] & U[j] & U[k]):
                    cm = 0
                    for e in [(j, k), (i, k), (i, j)]:
                        cm |= 1 << eidx[e]
                    cols.append(cm)
    return b0, E - M + b0 - gf2_rank(cols), E
