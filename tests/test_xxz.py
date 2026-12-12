"""Analytic checks for cmg.xxz (Bethe velocity, XX ground energy, locality)."""
import numpy as np
import pytest

from cmg.xxz import bethe_v, build_H, entropy_profile, interval_weight


def test_bethe_v_special_values():
    # v(Delta) = (pi/2) sin(mu)/mu, mu = arccos(Delta):
    # Delta=0 (XX) -> 1.0; Delta=1 (Heisenberg) -> pi/2.
    assert bethe_v(0.0) == pytest.approx(1.0)
    assert bethe_v(1.0) == pytest.approx(np.pi / 2)
    assert bethe_v(0.5) == pytest.approx(1.2991, abs=1e-3)   # known Bethe value


def test_hd_open_xx_ground_energy():
    # Open XX chain, N=4, hopping amplitude 1/2 in build_H normalisation:
    # occupied single-particle energies -cos(pi*m/5), m=1,2.
    H = build_H(4, 0.0).toarray()
    assert np.allclose(H, H.T)
    expected = -np.cos(np.pi / 5) - np.cos(2 * np.pi / 5)
    assert float(np.linalg.eigvalsh(H)[0]) == pytest.approx(expected, abs=1e-10)


def test_hd_heisenberg_ground_energy():
    # Open Heisenberg chain N=4 (Delta=1, H = sum S.S): exact small-system
    # ground energy in this normalisation (regression value).
    H = build_H(4, 1.0).toarray()
    e0 = float(np.linalg.eigvalsh(H)[0])
    assert e0 == pytest.approx(-1.616025403784438, abs=1e-9)


def test_entropy_profile_product_state():
    psi = np.zeros(1 << 4)
    psi[0] = 1.0
    S = entropy_profile(psi, 4)
    assert np.allclose(S, 0.0, atol=1e-12)


def test_interval_weight_identity():
    # K = identity: only the identity Pauli string is present, supported everywhere.
    K = np.eye(1 << 4)
    assert interval_weight(K, 4, 2, 0) == pytest.approx(1.0)


def test_interval_weight_localised():
    # K = Z on site 2 only (0-based from the left in the reshape convention):
    # full weight inside any interval containing that site, zero outside.
    Z = np.diag([1.0, -1.0])
    K = np.eye(1, dtype=float)
    for site in range(4):
        ops = [np.eye(2) for _ in range(4)]
        ops[site] = Z
        K = ops[0]
        for o in ops[1:]:
            K = np.kron(K, o)
        inside = interval_weight(K, 4, site, 0)
        assert inside == pytest.approx(1.0)
        if site != 0:
            assert interval_weight(K, 4, 0, 0) == pytest.approx(0.0)
