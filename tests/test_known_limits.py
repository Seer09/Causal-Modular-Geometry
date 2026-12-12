"""Known-limit tests (Phase 0): exact analytic/numerical limits from the notes.

- Ulam intercept: L/sqrt(N) = a + b*N^(-1/3) with a = 2 exactly (2D).
- Comparable-pair fraction -> 1/2 in 2D (and ~0.100 in 4D).
- XX correlator -> C_inf(r) = sin(pi r/2)/(pi r) with O(1/N) error.
- Kernel velocity / (pi R) -> 1 in the scaling limit (BW flow).
- Thickened-antichain nerve plateau (b0,b1) = (1,0) at interval slice.
- Stacked-slice spectral dimension means match Phase 2 (1.807 / 1.860).
"""
import numpy as np
import pytest

from cmg.causets import gen2, gen2_exact, gen4
from cmg.estimators import (
    comparable_fraction_2d,
    comparable_fraction_nd,
    longest_chain_2d,
    stacked_spectral_dimension,
    ulam_fit,
)
from cmg.homology import thickened_nerve_plateau
from cmg.modular import c_infinity, xx_correlator_centre, xx_kernel_velocity


def test_ulam_intercept_is_two():
    Ns, Lms = [], []
    for Nt in [250, 500, 1000, 2000, 4000, 8000]:
        Ls = []
        for sd in [31000, 31001]:
            u, v = gen2_exact(4.0, Nt, sd + Nt)
            Ls.append(longest_chain_2d(u, v))
        Ns.append(Nt)
        Lms.append(float(np.mean(Ls)))
    a, b, _pure = ulam_fit(Ns, Lms)
    # Phase 27 / fig_dim2: a = 1.997, b = -1.727 (exact intercept 2).
    assert a == pytest.approx(2.0, abs=0.05)
    assert b == pytest.approx(-1.727, abs=0.15)


def test_comparable_fraction_2d_is_half():
    u, v = gen2_exact(4.0, 2000, 12345)
    frac = comparable_fraction_2d(u, v)
    assert frac == pytest.approx(0.5, abs=0.02)


def test_comparable_fraction_4d():
    # 4D diamond, N ~ 2000: expected comparable fraction ~0.100.
    T = 6.0
    rho = 2000 / (np.pi * T**4 / 24)
    P, N = gen4(T, rho, 23000)
    frac = comparable_fraction_nd(P)
    assert frac == pytest.approx(0.100, abs=0.025)


def test_xx_correlator_converges_to_c_infinity():
    errs = {}
    for N in [200, 800, 1600]:
        r, C = xx_correlator_centre(N)
        errs[N] = float(np.max(np.abs(C - c_infinity(r))))
    # Phase 22 published errors: 2.58e-3 (N=200), 6.29e-4 (N=800), O(1/N).
    assert errs[200] == pytest.approx(2.58e-3, abs=2e-5)
    assert errs[800] == pytest.approx(6.29e-4, abs=2e-6)
    assert errs[1600] < errs[800] / 1.8
    assert errs[800] < errs[200] / 3.5


def test_kernel_velocity_tends_to_pi_R():
    v, pred = xx_kernel_velocity(N=800, L=80, beta=np.inf)
    R = 40.0
    assert pred == pytest.approx(np.pi * R)
    # Phase 17: v/(pi R) = 1.007 at L=80, N=1000; scaling limit is 1.
    assert v / (np.pi * R) == pytest.approx(1.0, abs=0.02)


def test_thermal_kernel_velocity_matches_formula():
    for beta in [3.0, 10.0, 40.0]:
        v, pred = xx_kernel_velocity(N=800, L=80, beta=beta)
        assert v == pytest.approx(pred, rel=0.002)


def test_thickened_nerve_plateau_interval_slice():
    u, v, N = gen2(3.5, 120.0, 902)
    plateau = thickened_nerve_plateau(u, v, 3.5)
    by_r = {r: (b0, b1) for r, b0, b1, E in plateau}
    # Phase 2, seed 902: (1,0) plateau from r=2 onward.
    assert by_r[2] == (1, 0)
    assert by_r[32] == (1, 0)


def test_stacked_spectral_dimension_means():
    means = {}
    for L, seeds in [(3.0, [310, 311, 312]), (4.0, [410, 411, 412])]:
        vals = [stacked_spectral_dimension(L, 120.0, sd) for sd in seeds]
        means[L] = float(np.mean(vals))
    # Phase 2 published: 1.807 +- 0.042 (L=3), 1.860 +- 0.047 (L=4).
    assert means[3.0] == pytest.approx(1.807, abs=0.01)
    assert means[4.0] == pytest.approx(1.860, abs=0.01)
