"""XXZ/XX lattice Hamiltonians and modular-Hamiltonian locality diagnostics.

Extracted verbatim (algorithm-identical) from the prefixes of
``phase30_xxz.py`` (open chain: ``build_H``, ``entropy_profile``,
``interval_weight``) and ``phase65_twist_noise.py`` (periodic chain with
twist: ``build_periodic``, ``bethe_v``), previously loaded via
``exec(open(...).read().split(...)[0])``.
"""

import numpy as np
import scipy.sparse as sp


def build_H(N, Delta):
    """Open-chain XXZ Hamiltonian (Delta=0 is the XX chain), dimension 2^N."""
    dim = 1 << N
    s = np.arange(dim)
    diag = np.zeros(dim)
    rows = []
    cols = []
    data = []
    for j in range(N - 1):
        bj = (s >> (N - 1 - j)) & 1
        bj1 = (s >> (N - 2 - j)) & 1
        szj = 2 * bj - 1
        szj1 = 2 * bj1 - 1
        diag += (Delta / 4.0) * (szj * szj1)
        unlike = bj != bj1
        src = s[unlike]
        dst = src ^ ((1 << (N - 1 - j)) | (1 << (N - 2 - j)))
        rows.append(src)
        cols.append(dst)
        data.append(np.full(len(src), 0.5))
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.concatenate(data)
    H = sp.csr_matrix((data, (rows, cols)), shape=(dim, dim))
    H = H + sp.diags(diag)
    return H


def entropy_profile(psi, N):
    """Entanglement entropy S(L) for contiguous blocks L=1..N-1."""
    out = []
    for L in range(1, N):
        Psi = psi.reshape(1 << L, 1 << (N - L))
        sv = np.linalg.svd(Psi, compute_uv=False)
        p = sv * sv
        p = p[p > 1e-15]
        out.append(float(-np.sum(p * np.log(p))))
    return np.array(out)


def interval_weight(K, L, center, Rad):
    """Fraction of ||K||_F^2 supported (as Pauli strings) within [center-Rad, center+Rad]."""
    a = max(0, center - Rad)
    b = min(L - 1, center + Rad)
    I = set(range(a, b + 1))
    T = K.reshape([2] * L + [2] * L)
    perm = []
    for kk in range(L):
        perm += [kk, L + kk]
    T = np.transpose(T, perm)
    for k in range(L - 1, -1, -1):
        if k not in I:
            T = np.trace(T, axis1=2 * k, axis2=2 * k + 1)
    dcomp = 2 ** (L - len(I))
    pnorm2 = np.linalg.norm(T) ** 2 / dcomp
    return float(pnorm2 / np.linalg.norm(K) ** 2)


def build_periodic(N, Delta, phi=0.0, hfield=0.0):
    """Periodic XXZ Hamiltonian with boundary twist phi (complex at the seam)."""
    dim = 1 << N
    s = np.arange(dim)
    diag = np.zeros(dim)
    rows = []
    cols = []
    data = []
    for j in range(N):
        j1 = (j + 1) % N
        bj = (s >> (N - 1 - j)) & 1
        bj1 = (s >> (N - 1 - j1)) & 1
        diag += (Delta / 4.0) * ((2 * bj - 1) * (2 * bj1 - 1))
        unlike = bj != bj1
        src = s[unlike]
        dst = src ^ ((1 << (N - 1 - j)) | (1 << (N - 1 - j1)))
        if j < N - 1:
            vals = np.full(len(src), 0.5, dtype=complex)
        else:
            # boundary bond (N-1,0): phase e^{+i phi} if src has bit_{N-1}=0, else e^{-i phi}
            b_last = (src >> (N - 1 - (N - 1))) & 1
            vals = 0.5 * np.where(b_last == 0, np.exp(1j * phi), np.exp(-1j * phi))
        rows.append(src)
        cols.append(dst)
        data.append(vals)
    if hfield != 0.0:
        popcount = np.zeros(dim)
        for j in range(N):
            popcount += (s >> (N - 1 - j)) & 1
        diag += -hfield * (popcount - N / 2)
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.concatenate(data)
    H = sp.csr_matrix((data, (rows, cols)), shape=(dim, dim)) + sp.diags(diag.astype(complex))
    return H


def bethe_v(Delta):
    """Exact XXZ spin velocity from the Bethe ansatz."""
    mu = np.arccos(np.clip(Delta, -1, 1))
    return (np.pi / 2) * (np.sin(mu) / mu) if mu > 1e-9 else np.pi / 2
