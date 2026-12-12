"""XX-chain modular flow: correlators, modular Hamiltonian, kernel velocity.

Canonical implementations extracted from ``phase22_scaling.py`` (XX
correlator convergence to the infinite-chain Dirac form),
``phase4_wavepacket.py`` (wavepacket trajectory under modular flow) and
``phase29_thermal_formula.py`` (finite-temperature kernel velocity
v(beta) = vF*beta*tanh(pi*R/(vF*beta))).
"""

import numpy as np


def xx_correlator_centre(N, rmax=20):
    """Centre-site Fermi-sea correlator C_N(r) for the half-filled XX chain."""
    modes = np.arange(1, N // 2 + 1)
    j0 = N // 2
    sites = np.arange(j0 - rmax, j0 + rmax + 1)
    Phi = np.sqrt(2 / (N + 1)) * np.sin(np.pi * np.outer(modes, sites) / (N + 1))
    phi0 = np.sqrt(2 / (N + 1)) * np.sin(np.pi * modes * j0 / (N + 1))
    C = Phi.T @ phi0
    r = np.arange(-rmax, rmax + 1)
    return r, C


def c_infinity(r):
    """Infinite-chain correlator sin(pi r/2)/(pi r) (r != 0), 1/2 (r = 0)."""
    r = np.asarray(r)
    out = np.full(r.shape, 0.5, dtype=float)
    nz = r != 0
    out[nz] = np.sin(np.pi * r[nz] / 2) / (np.pi * r[nz])
    return out


def xx_modular_K(N, L, beta=np.inf, clip=1e-13):
    """Modular Hamiltonian K = -log rho_A for an interval of length L in XX.

    beta=inf: zero-temperature Fermi sea.  Finite beta: thermal state with
    Fermi factors 1/(exp(beta*eps)+1) (phase29).  Interval is centred.

    Eigenvalues of the restricted correlation matrix are clipped to
    [clip, 1-clip] before taking logs.  The clip value matters at the
    ~0.1-site level for wavepacket means (extreme modular eigenvalues):
    phase4 used 1e-13 and phase29 used 1e-12; both are reproduced via the
    clip argument (wavepacket_trajectory uses 1e-13, xx_kernel_velocity
    uses 1e-12), and thermal kernel velocities differ by <0.1% between them.
    """
    start = (N - L) // 2
    H1 = np.zeros((N, N))
    idx = np.arange(N - 1)
    H1[idx, idx + 1] = -1
    H1[idx + 1, idx] = -1
    ev, vec = np.linalg.eigh(H1)
    if np.isinf(beta):
        f = (ev < 0).astype(float)
    else:
        f = 1.0 / (np.exp(np.clip(beta * ev, -60, 60)) + 1.0)
    C = (vec * f) @ vec.T
    A = np.arange(start, start + L)
    CA = C[np.ix_(A, A)]
    nu, V = np.linalg.eigh(CA)
    nuc = np.clip(nu, clip, 1 - clip)
    return V @ np.diag(np.log((1 - nuc) / nuc)) @ V.T


def kernel_velocity(K, L):
    """Kernel velocity at the interval centre from K (phase29 formula).

    v = sum over odd d of -2*d*K[j0, j0+d]*sin(d*pi/2), j0 = L//2.
    At beta=inf in the scaling limit v -> pi*R with R = L/2.
    """
    j0 = L // 2
    v = 0.0
    for d in range(1, L, 2):
        if j0 + d < L:
            v += -2 * d * K[j0, j0 + d] * np.sin(d * np.pi / 2)
    return float(v)


def thermal_formula(beta, R, vF=2.0):
    """v(beta) = vF*beta*tanh(pi*R/(vF*beta)); pi*R at beta=inf."""
    if np.isinf(beta):
        return float(np.pi * R)
    return float(vF * beta * np.tanh(np.pi * R / (vF * beta)))


def xx_kernel_velocity(N=800, L=80, beta=np.inf):
    """(v_kernel, formula) for the centred XX interval at temperature 1/beta.

    Uses the phase29 eigenvalue clip (1e-12).
    """
    K = xx_modular_K(N, L, beta=beta, clip=1e-12)
    return kernel_velocity(K, L), thermal_formula(beta, L / 2)


def wavepacket_trajectory(N=800, L=80, sigma=7.0, kF=np.pi / 2,
                          taus=(0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14)):
    """|<x>(tau)| of a Fermi-point wavepacket under modular flow (phase4).

    Returns (taus, abs_mean_x, continuum_abs) where the continuum curve is
    |R*tanh(pi*tau + arctanh(x0/R))|, R = L/2.
    """
    K = xx_modular_K(N, L)
    evals, V = np.linalg.eigh(K)
    R = L / 2
    xs = np.arange(L) - (L - 1) / 2
    j0 = L // 2
    x0 = xs[j0]
    psi0 = np.exp(-(xs - x0) ** 2 / (2 * sigma * sigma)) * np.exp(1j * kF * np.arange(L))
    psi0 = psi0 / np.linalg.norm(psi0)
    coeff = V.T @ psi0
    taus = np.asarray(taus, float)
    means = []
    for tau in taus:
        psi = V @ (np.exp(1j * tau * evals) * coeff)
        p = np.abs(psi) ** 2
        p = p / p.sum()
        means.append(abs(float(np.sum(p * xs))))
    cont = np.abs(R * np.tanh(np.pi * taus + np.arctanh(x0 / R)))
    return taus, np.array(means), cont
