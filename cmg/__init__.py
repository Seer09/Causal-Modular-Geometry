"""Causal Modular Geometry (CMG) shared library.

Canonical implementations of the helper routines that the phase scripts in
``scripts/`` use.  Historically these were shared by ``exec(open(...))``
prefix-loading; they now live here once, verbatim in algorithm.

Modules
-------
causets      Poisson sprinklings (2D/3D/4D), longest-chain heights, stacked slices
estimators   Dimension estimators (Ulam fit, comparable fractions), slice spectral dimension
graphs       Dinic max-flow, GF(2) rank, nerve-complex homology counts
homology     Thickened-antichain nerve homology plateaus (2D interval slices)
modular      XX-chain correlators, modular Hamiltonian, kernel velocity (BW flow)
xxz          XXZ/XX lattice Hamiltonians, entropy profiles, modular-Hamiltonian locality
persistence  Slab distance graphs, Ripser diagrams, bottleneck distance

Phase scripts in ``scripts/`` remain the historical record of each analysis
and some retain local copies of helpers; the functions above are the
canonical, tested implementations used by ``scripts/make_figures.py``,
``scripts/make_tables.py`` and ``tests/``.
"""

__all__ = ["causets", "estimators", "graphs", "homology", "modular", "xxz", "persistence"]
__version__ = "0.1.0"
