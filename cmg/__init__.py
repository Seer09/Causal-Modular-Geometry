"""Causal Modular Geometry (CMG) shared library.

Canonical implementations of the helper routines that the phase scripts in
``scripts/`` use.  Historically these were shared by ``exec(open(...))``
prefix-loading; they now live here once, verbatim in algorithm.

Modules
-------
causets      Poisson sprinklings (2D/3D/4D), longest-chain heights, stacked slices
graphs       Dinic max-flow, GF(2) rank, nerve-complex homology counts
xxz          XXZ/XX lattice Hamiltonians, entropy profiles, modular-Hamiltonian locality
persistence  Slab distance graphs, Ripser diagrams, bottleneck distance
"""

__all__ = ["causets", "graphs", "xxz", "persistence"]
__version__ = "0.1.0"
