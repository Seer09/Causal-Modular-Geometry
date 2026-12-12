"""Smoke checks for cmg.persistence (slab graph distances, diagrams, bottleneck)."""
import numpy as np
import pytest

from cmg.persistence import bottleneck, diagram, slab_Dg


def test_slab_dg_symmetric_finite():
    D = slab_Dg(555)
    assert D.shape[0] == D.shape[1] and D.shape[0] > 50
    assert np.allclose(np.diag(D), 0.0)
    assert np.allclose(D, D.T, atol=1e-10)
    assert np.all(np.isfinite(D))


def test_diagram_and_bottleneck_self():
    D = slab_Dg(555)
    bars = diagram(D)
    assert bars.ndim == 2 and bars.shape[1] == 2
    assert np.all(bars[:, 1] > bars[:, 0])
    # bottleneck distance of a diagram to itself is (near) zero
    assert bottleneck(bars, bars) < 1e-3


def test_bottleneck_empty():
    empty = np.empty((0, 2))
    assert bottleneck(empty, empty) == 0.0
