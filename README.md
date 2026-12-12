# Causal Modular Geometry (CMG)

CMG is a conditional emergence framework: **causal order + counting give
geometry, modular flow gives temperature/time, entropy equilibrium gives
gravity.** It is not yet a proven fundamental theory; it is a mathematically
anchored scaffold whose finite identities and scaling claims have been
tested numerically in 2D/3D/4D causal sets and free-field lattice models.

Full details: `CMG_status.md`.

**Which PDF to read/cite:** `papers/CMG_All.pdf` is the canonical complete
manuscript (Parts I–IX); `papers/CMG_Flagship.pdf` is the canonical merged
foundations/modular-flow paper (Papers I+II) and `papers/CMG_Paper3_*.pdf`
covers entropy density. The `Part*.pdf` files are supplementary excerpts
of `CMG_All`. See `DOCUMENTS.md` for the full manifest and build commands.

## Core relations

$$
\sigma_\lambda=\alpha_{-\beta\lambda}\ \Rightarrow\ T=1/\beta,
\qquad
\delta S=\delta\langle K\rangle,
\qquad
\text{order}+\text{count}\Rightarrow g_{ab},
$$

$$
\delta Q=T\,dS,\ S=\eta A\ \Rightarrow\
R_{ab}-\tfrac12Rg_{ab}+\Lambda g_{ab}=\tfrac{2\pi}{\eta}T_{ab}
\quad\text{(Jacobson, conditional)}.
$$

Hopf/spinor fibers $S^3\to S^2=\mathbb{CP}^1$ supply the celestial sphere
of null directions and the $SL(2,\mathbb C)$ action.

## Evidence snapshot

| Claim | Result |
|---|---|
| Dimension emergence | 2D $d=2.02$ (Ulam intercept $1.997$); 3D $d\approx3.14$ wide-range; 4D $L\approx N^{1/4}(\ln N)^{0.30}$ |
| Slice $D$ spectrum | $d_s\approx1.81$–$1.86$ in 2D |
| BW modular flow | kernel velocity ratio $\to1.008$; $\sigma/R$ scaling collapse; leakage $0.888\to0.158$ with Hermite windows |
| Lorentz isotropy | Dirac/scalar cones isotropic in IR ($<0.1\%$ at $k=0.1$) |
| Thermal BW crossover | $v(\beta)=v_F\beta\tanh(\pi R/(v_F\beta))$ to $<0.2\%$ (Phases 28–29) |
| Interacting XXZ (ED) | $K$ locality $\Delta$-independent (corrected measure); free control $c=0.986$ for $L\le40$ (Phases 30–32) |
| Homology | interval/\ $S^1$ plateaus; $T^2$ persistence bars separated (gap ratios $2.40/2.06$ dense); raw good-cover contractibility is false |
| Entropy cuts | area laws for surface cuts; global cover crossing/min-cut rejected; height-1 coeff. $\approx2.0$ (diamond) / $1.42$ (flat) per interface; Palm integrals fail by $\approx22\times$ without longest-chain height correlations |
| Height field | residual correlations over $\approx2$–$5\,\ell$; layer $t$-std $\approx0.48\,\ell$; $\Delta h$ governed by $\Delta\tau_{\rm vertex}$ (diamond) / $\Delta t$ (flat) |
| $\eta$ counting | spin-puncture saddle: $\eta=0.0685168/\gamma$ (nats/$\ell_P^2$); $\gamma_*=0.274067$ for $\eta=1/4$ in that ensemble |

## Reproduce

Dependencies: `numpy`, `scipy`; `ripser` only for persistence scripts
(`phase12_ripser.py`, `phase13_torus.py`, `phase15_persist.py`,
`phase16_persist_dense.py`); `matplotlib` only for `scripts/make_figures.py`.

Key entry points (run from the repository root; scripts live in `scripts/`):

```bash
python scripts/phase22_scaling.py   # XX scaling-limit correlators
python scripts/phase_eta.py         # spin-puncture eta saddle
python scripts/phase1_2d.py         # 2D estimators, slice D, homology, links
python scripts/phase26_holdout.py   # fresh-seed replication battery
python scripts/make_figures.py      # regenerate latex/figs/*.pdf + results/figdata/*.csv
python scripts/make_tables.py       # aggregate figdata -> results/tables/*.csv + results/manifest.json
python -m compileall -q scripts     # syntax check all scripts
python -m pytest -q                 # library + reproducibility test suite (tests/)
```

Build the papers (requires latexmk/pdflatex/bibtex; sources in `latex/`,
shared bibliography in `latex/refs.bib`, outputs copied to `papers/`):

```bash
python scripts/build_papers.py          # Flagship + Papers I-III + compendium
python scripts/build_papers.py --parts  # Parts I-IX
python scripts/build_papers.py --all    # everything
```

Longer explorations (all in `scripts/`): `phase2_all.py` (multi-seed upgrades), `phase3_all.py`
(4D + free-field), `phase4_all.py` / `phase4_wavepacket.py` (BW flow),
`phase5_all.py` (block BW + wide-N 4D), `phase8_all.py` (velocity
convergence, thinning, flat ball), `phase9_all.py` ($\sigma/R$ collapse,
4D min-cut), `phase10_all.py` / `phase10_fix3d.py` (larger 4D, 3D homology),
`phase11_all.py` / `phase12_ripser.py` / `phase13_torus.py` ($T^2$
persistence), `phase17_all.py`–`phase25_density.py` (coefficients, ticks,
density scaling), `phase27_dimfit.py` (wide-$N$ dimension fits),
`phase28_thermal.py` / `phase29_thermal_formula.py` (thermal BW),
`phase30_xxz.py` / `phase33_xxzflow.py` (interacting ED),
`phase31_check.py` / `phase32_cfit.py` (projector tests, $c$ fit),
`phase34_layers.py`–`phase58_palm_diamond2.py` (height fluctuations,
correlations, Palm attempts, cover counting).

## Open lemmas (decisive)

1. Relativistic scaling limit with BW modular action in general models
   (derived in the XX model; general proof open).
2. Intrinsic homology plateau from homogeneity — now formulated via
   persistence stability; continuum-limit input remains.
3. Microscopic $\eta$ with independently fixed degeneracy / $\ell_0$.

## Verdict

Coherent conditional framework anchored in proven theorems
(Tomita–Takesaki, Bisognano–Wichmann, Malament, Jacobson, Faulkner et al.)
and extensive numerical support. Not yet a proven fundamental theory.

## A.I. use

I used
DeepSeek V4.1 flash & Muse ember 1.1 for some basic python script writing
and some .tex file writing.
