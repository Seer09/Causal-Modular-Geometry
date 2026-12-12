"""Known-limit checks for cmg.causets."""
import numpy as np

from cmg.causets import gen2, gen_diamond, heights_longest, heights_nd, stacked_edges


def test_heights_longest_chain():
    # A total chain in light-cone order: heights are 1..N.
    u = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([0.0, 1.0, 2.0, 3.0])
    h, hmax = heights_longest(u, v)
    assert list(h) == [1, 2, 3, 4]
    assert hmax == 4


def test_heights_longest_antichain():
    # Pairwise spacelike (u increasing, v decreasing): all heights 1.
    u = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([3.0, 2.0, 1.0, 0.0])
    h, hmax = heights_longest(u, v)
    assert list(h) == [1, 1, 1, 1]
    assert hmax == 1


def test_heights_nd_chain():
    # Points on a timelike line: every earlier point is comparable.
    P = np.array([[float(i), 0.0, 0.0, 0.0] for i in range(6)])
    H = heights_nd(P)
    assert list(H) == [1, 2, 3, 4, 5, 6]


def test_gen_diamond_deterministic_and_sized():
    P1, N1 = gen_diamond(4.0, 150.0, 8501, 2)
    P2, N2 = gen_diamond(4.0, 150.0, 8501, 2)
    assert N1 == N2
    assert len(P1) == N1
    assert np.array_equal(P1, P2)
    # sorted by time, inside the diamond time range
    assert np.all(np.diff(P1[:, 0]) >= 0)
    assert P1[:, 0].min() >= 0.0 and P1[:, 0].max() <= 4.0


def test_gen2_and_stacked_edges():
    u, v, N = gen2(3.0, 120.0, 310)
    assert len(u) == N and N > 0
    edges, layer, nl, h = stacked_edges(u, v)
    assert len(edges) > 0
    assert nl >= 2
    # stacked edges only connect equal or neighbouring layers
    for a, b in edges:
        assert abs(int(layer[a]) - int(layer[b])) <= 1
