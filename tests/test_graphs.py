"""Known-value checks for cmg.graphs (max-flow, GF(2) rank, nerve homology)."""
from cmg.graphs import Dinic, gf2_rank, homology_from_U


def test_dinic_maxflow():
    # s=0 -> a=1 (3), s -> b=2 (2), a -> t=3 (2), b -> t (3), a -> b (1): max flow 5.
    d = Dinic(4)
    d.add_edge(0, 1, 3)
    d.add_edge(0, 2, 2)
    d.add_edge(1, 3, 2)
    d.add_edge(2, 3, 3)
    d.add_edge(1, 2, 1)
    assert d.maxflow(0, 3) == 5


def test_dinic_disconnected():
    d = Dinic(3)
    d.add_edge(0, 1, 4)
    assert d.maxflow(0, 2) == 0


def test_gf2_rank():
    assert gf2_rank([]) == 0
    assert gf2_rank([0b001, 0b010, 0b011]) == 2
    assert gf2_rank([0b001, 0b010, 0b100]) == 3


def test_homology_single_set():
    b0, b1, E = homology_from_U([0b111])
    assert (b0, b1) == (1, 0)


def test_homology_disjoint_sets():
    b0, b1, E = homology_from_U([0b001, 0b110])
    assert (b0, b1, E) == (2, 0, 0)


def test_homology_full_triangle():
    # Three pairwise-overlapping sets with a common element: contractible.
    b0, b1, E = homology_from_U([0b111, 0b110, 0b011])
    assert (b0, b1, E) == (1, 0, 3)


def test_homology_empty_triangle_is_cycle():
    # Pairwise overlaps but no triple overlap: a 1-cycle, b1 = 1.
    b0, b1, E = homology_from_U([0b011, 0b101, 0b110])
    assert (b0, b1, E) == (1, 1, 3)
