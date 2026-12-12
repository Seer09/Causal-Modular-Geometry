# Causal Modular Geometry (CMG) — status note

CMG is a conditional emergence framework: causal order + counting give geometry,
modular flow gives temperature/time, and entropy equilibrium gives gravity.
It is anchored in proven operator-algebra and geometry theorems, with three
isolated open lemmas (relativistic scaling limit, intrinsic homology plateau,
microscopic entropy density).

Units: $\hbar=c=k_B=1$ unless restored.

## 1. Axioms (repaired v3)

1. **Order + counting.** Finite locally finite posets $\mathcal P$ with counting
   measure $\mu$. No background manifold.
2. **Algebra net.** Local von Neumann algebras $\mathcal A(I)$ for intervals,
   isotony, and microcausality for incomparable intervals.
3. **State.** A faithful state $\omega$ (vacuum/KMS-like in the limit).
4. **Material flow.** Energy-generated flow $\alpha_s$; local temperature from

   $$
   \sigma_\lambda=\alpha_{-\beta\lambda},\qquad \beta=1/T .
   $$

5. **Slice $D$.** Dirac/Laplacian operators built slice-wise (antichain bands),
   not from the raw Hasse/comparability graph (which is small-world numerically).
6. **Manifold-like scales.** Thickened-antichain homology plateau and
   estimator consistency ($d_{\rm chain}=d_{\rm rel}=d_{\rm hom}$).
7. **Relativistic fixed point.** Scaling limit with geometric modular action
   (Bisognano–Wichmann), spectrum condition, and spinor fibers carrying
   $SL(2,\mathbb C)$. Hopf map $S^3\to S^2$, $\xi\mapsto\xi^\dagger\sigma\xi$,
   identifies spin frames with celestial $S^2=\mathbb{CP}^1$.
8. **Generalized entropy.** $S_{\rm gen}=S_{\rm Wald}+S_{\rm out}$; $\eta$ from
   microscopic counting.

## 2. Proven ingredients used

- Tomita–Takesaki modular theory and KMS characterization.
- Bisognano–Wichmann: wedge modular flow = boosts; Unruh temperature.
- Malament: causal structure determines conformal metric.
- Lieb–Robinson bounds for local lattice Hamiltonians.
- Entanglement first law $\delta S=\delta\langle K\rangle$ from relative entropy.
- Jacobson: $\delta Q=T\,dS$ with $S=\eta A$ $\Rightarrow$ Einstein equation.
- Faulkner et al.: ball first laws $\Rightarrow$ linearized Einstein equations
  in holographic theories with $S=A/(4G_N)$.
- Jacobson entanglement-equilibrium equivalence (conformal fields, first order).

## 3. Numerical evidence collected

### Dimension estimators
- 2D: $d_{\rm chain}=2.019$; comparable fraction $0.5095$ (expect $0.5$).
- 3D larger runs: pure-power $d_{\rm chain}=3.141$; comparable fraction
  $0.2295\pm0.0030$.
- 4D wide-$N$: $L_{\max}\approx N^{1/4}(\ln N)^{0.302}$ with corrected ratio
  $0.976$–$1.010$ for $N=2000$–$30000$; comparable fraction $\approx0.100$.
- Wide-$N$ corrected fits (Phase 27): 2D $L/\sqrt N = 1.997 -1.727\,N^{-1/3}$
  (exact asymptotic constant $2$); 3D $L/N^{1/3}\approx2.0$–$2.1$ at large
  $N$ with small-$N$ transient ($\alpha\approx0.31$); narrow-range fits are
  biased and were superseded by holdout checks (Phase 26).

### Stacked-slice $D$
Height-layer spatial edges + nearest temporal edges, average degree $\approx4.9$:
spectral dimension $1.807\pm0.042$ ($L=3$), $1.860\pm0.047$ ($L=4$) in 2D.
Raw full comparability/Hasse graphs mix too fast and fail.

### Homology
- Interval slice: thickened-antichain nerve reaches $(b_0,b_1)=(1,0)$ at
  thickening $r=1$–$2$ (height units), multi-seed stable.
- Periodic $S^1$ slice: plateau $(b_0,b_1)=(1,1)$ at $R/d_1\approx3.4$–$5$
  all seeds (extending to $8$ in 2/3 seeds), collapsing at large radius.
- 3D interval slices: plateau $(1,0)$ from $r\approx8$ (height units),
  multi-seed; raw star intersections are *not* contractible (§4), so plateaus
  are persistence phenomena.
- Spatial $T^2$ (3D spacetime): Ripser persistence on stacked-graph distance
  gives two dominant $H_1$ bars (gap ratio $2.40$ at $\rho=120,k=10$)
  and one dominant $H_2$ bar (gap $2.06$); survives thinning to 25% keep.

### Modular flow / Lorentz
- XX-chain interval: $K$ quasi-local (odd-distance decay, even distances vanish
  by parity, diagonal $\approx0$).
- Smooth Fermi-point wavepackets track continuum modular trajectory
  $x(\tau)=R\tanh(\operatorname{artanh}(x_0/R)-\pi\tau)$ within $\approx8\%$
  for $\sigma=7$; kernel velocity $127.06$ vs $\pi R=125.66$.
- Smooth Hermite-window coarse-graining: leakage $0.888$ (top-hat)
  $\to0.637,0.291,0.199,0.158$ for $1,2,3,4$ modes/block; projected dynamics
  matches full mean position to $<0.1$ site.
- $\pi$-flux Dirac cone: velocity $\to2$ isotropically.
- Half-plane $K$: $x$-bond weight linear in depth for $d\le4$
  ($t(d)/d\approx2.87$), then lattice saturation.
- Scaling collapse (Phases 9, 17–18): velocity ratio is a universal function
  of $\sigma/R$ across $L=80,120,240$ ($0.50,0.83,0.97$–$1.01$ at
  $\sigma/R=0.05,0.10,0.175$); kernel velocity $v/(\pi R)\to1.008$ as
  $L/N\to0$ ($N=3000$). Holdout at fresh $N=1500,L=200$: ratio $1.020$.
- Finite-temperature crossover (Phase 28): kernel velocity interpolates from
  $\pi R$ at $T=0$ to $\beta v_F$ at high $T$, matching
  $\beta v_F/(\pi R)$ to three decimals for $\beta\le10$ (lattice units).
  Quantitatively $v(\beta)=v_F\beta\tanh(\pi R/(v_F\beta))$ matches the
  lattice kernel velocity to $<0.2\%$ for all finite $\beta$ tested
  (Phase 29), the finite-temperature CFT interval weight at centre.
- Interacting XXZ ED ($N=18$, Phase 30, corrected locality measure):
  trace-centred $K$ Pauli-support weights within radius $R=1,2,3$ are
  $\approx0.10,0.24,0.51$, essentially $\Delta$-independent for
  $\Delta=0,0.5,1$; central-charge fits remain parity-biased at this size.
  (Free-fermion bulk$\text{-}$interval control at $N=400$: $c=0.986$ for
  $L\le40$, $0.932$ including saturation at large $L$.)

### Entropy cuts
- Total cover links crossing a midline: volume law (slope $\approx2.05$ in 2D) — rejected.
- Global past$\to$future cover min-cut: slope $\approx0.40$ over $L=3$–$5$ — rejected.
- Surface-specific stacked-graph min-cut: length-linear,
  coefficient $\approx0.78\,\Delta h$ (spacetime units);
  microscopic $\Delta h=1$ gives $\approx0.70$ at $L=4$ in 2D.
- Microscopic height-1 links (Phases 19–25): converged per-interface
  coefficient $\approx2.0$ links per $A/\ell^2$ in diamond geometry and
  $\approx1.42$ in flat periodic geometry (4D); $\Delta\tau/\ell\approx0.78$
  in both; density scaling $N=7500$–$30000$ invariant within $\sim25\%$.
  Min-cut = crossing count in all stacked-graph checks.

## 4. Theorem track

**Lemma (cone).** If a finite poset has a least (greatest) element, its order
complex is a cone, hence contractible. In particular interval complexes are
contractible.

**Lemma (nerve stability, conditional).** If a thickened-antichain complex is
built by attaching stars $C$ with $C$ and $X\cap C$ contractible, then
$X\hookrightarrow X\cup C$ is a homotopy equivalence; induction gives a
homology plateau while attachments remain interval-like. This is the nerve
theorem plus elementary expansions for simplicial complexes.

**Counterexample (necessity).** Face poset of $S^2\vee S^3$ has order complex
with homology in degrees $2$ and $3$: no single dimension/plateau without
purity, link, and homogeneity conditions.

**Open lemma T2 — checked, naive form false.** Homogeneity/estimator
convergence does *not* imply raw star intersections are contractible:
order complexes of random rectangles in 2D sprinklings have
$(b_0,b_1)=(1,0)$ in only $47\%$ of trials at expected occupation
$\mu=40$ (mean $b_1\approx1.1$), even though $b_0=1$ in $93\%$.
So the good-cover hypothesis of the nerve lemma is not literally
satisfied at finite density. The observed plateau is instead a
persistent phenomenon (Major–Rideout–Surya thickened complexes;
persistence barcodes), and the correct intrinsic statement should be
formulated with scale-separated persistence, not contractible stars.
Faithful-embedding recovery is proven; intrinsic converse remains open
in persistence form.

**Open lemma T3.** Relativistic scaling limit: generic lattice models have
anisotropic velocities/Lifshitz scaling, so Lorentz invariance requires a
fixed-point/BW hypothesis. Half-sided modular inclusions (Borchers–Wiesbrock)
are the AQFT mechanism that can generate boosts/null translations.

## 5. Entropy density from spin-puncture counting

Punctures of spin $j$ with degeneracy $2j+1$ and area
$a_j=8\pi\gamma\ell_P^2\sqrt{j(j+1)}$. Maximizing
$S/k_B=\sum_j n_j\ln(2j+1)+\ln[(\sum n_j)!/\prod_j n_j!]$
at fixed $A=\sum_j n_j a_j$ gives
$p_j=(2j+1)e^{-\lambda a_j}/Z$, $\eta=\lambda+(\ln Z)/\langle a\rangle$
(maximized over $\lambda$). Numerically (all spins, independent-puncture ensemble):

$$
\eta(\gamma)=\frac{0.0685168}{\gamma}\ \ell_P^{-2},
\qquad
\eta=\frac14\ \Longleftrightarrow\ \gamma_*=0.274067,
$$

with dominant spins $j=\tfrac12,1,\tfrac32$ probabilities
$0.450,0.263,0.143$. The $j=\tfrac12$-only truncation gives
$\gamma=\ln2/(\pi\sqrt3)=0.127384$.

Interpretation: matching $\eta=1/(4\ell_P^2)$ fixes $\gamma$ in this ensemble;
predicting $G$ requires independently specifying $\gamma$ (or $\ell_0$)
and the microscopic degeneracy rule. Ensemble dependence is the known
LQG counting subtlety (values $0.2375$–$0.2741$ in the literature).

## 6. Verdict (updated after Phases 8–27)
(some suggestions by ember made it to v3)
CMG is a coherent conditional framework whose finite identities,
slice-$D$ spectra, homology plateaus, modular-flow trajectories, and
dimension estimators have now been tested numerically in 2D/3D/4D and in
free-field lattice models. It is not yet a proven fundamental theory.

New evidence since the first version of this note:

- **BW scaling collapse:** XX modular-flow velocity ratio collapses onto one
  curve in $\sigma/R$ for $L=80,120,240$ (values $0.50,0.83,0.97$–$1.01$
  at $\sigma/R=0.05,0.10,0.175$–$0.25$); kernel velocity $\to\pi R$.
  Smooth Hermite-window coarse-graining reduces modular leakage
  $0.888\to0.158$ (top-hat $\to$ 4 modes/block) and projected dynamics
  tracks full dynamics to $<0.1$ site.
- **Homology robustness:** plateau survives random thinning to 25% in 2D;
  3D interval slices plateau at $(1,0)$ from $r\approx8$; spatial
  $T^2$ persistence (Ripser) with denser stacked-graph distance gives
  two dominant $H_1$ bars (gap ratio $2.40$) and one dominant $H_2$ bar
  (gap ratio $2.06$) at $\rho=120$, $k=10$.
- **4D entropy cuts:** ball-boundary link count/min-cut scales with area
  (slope $\approx2.07$ at $T=6$); min-cut = crossing count in all checks.
  Coefficient $\approx4.6$–$5.0$ edges per $A/\ell^2$ for the
  3-layer stacked construction; $\approx0.78\,\Delta h$ scaling in 2D
  confirms the microscopic $\Delta h=1$ prescription must be fixed
  before $\eta$ is a predicted number.

- **Theorem-track check (Phase 14):** raw star/rectangle order complexes are
  *not* contractible good-cover sets ($b_1\approx1$ persists at occupation
  40); plateau stability is a persistence phenomenon, not literal nerve
  contractibility. Persistence thinning (Phases 15–16): $T^2$ $H_1$ bars
  survive to 25% keep at dense settings (gap ratios $2.40\to1.44$).
- **Kernel velocity vs $L$ (Phase 17):** $v_{\rm kernel}/(\pi R)=
  1.000,1.007,1.015,1.061$ for $L=40,80,120,240$.
- **4D ball coefficient vs slab width (Phase 17):** mean coefficient per
  $A/\ell^2$ is $1.254$ (1 layer), $4.303$ (3 layers), $7.448$
  (5 layers); per-layer $\approx1.25$–$1.49$, converging with thickness.
  Microscopic $\eta$ therefore requires fixing the elementary link rule;
  scaling (area law) is robust, coefficient is prescription-dependent.

- **Microscopic links (Phases 19–20):** height-1 causet links across a 4D
  ball boundary give $\approx1.7$–$2.2$ links per $A/\ell^2$ per
  interface, converged for spatial cutoff $\ge4\ell$ (no further links);
  radius dependence at accessible sizes remains. At larger radii
  ($r/\ell\approx4.9$, $T=9,12$) the per-interface coefficient converges
  to $1.93$–$2.03$ across seeds. In flat periodic geometry
  (Phase 23) the coefficient is $\approx1.42$ per interface out to
  $r/\ell\approx5.1$ with no truncation, so geometry/height-definition
  dependence at the $\sim40\%$ level remains. Tick proper times are
  similar across geometries ($\Delta\tau\approx0.75$–$0.81\,\ell$);
  per-$\Delta\tau$ coefficients agree within $\approx3\%$ at matched
  radii (2.39 diamond vs 2.33 flat) but drift at larger flat radii.
  Density scaling at fixed physical box (Phase 25) gives per-$\Delta\tau$
  coefficient $1.7$–$2.0$ for $N=7500$–$30000$, consistent with a
  scaling limit within $\sim25\%$ seed/geometry noise.
- **Height-field correlations (Phases 38–42):** residuals correlate over
  $\approx2$–$3\,\ell$ (flat) and $\approx3$–$5\,\ell$ (diamond);
  even joint-conditioned Palm integrals miss direct counts by
  $\approx22\times$ because height-1 pairs are selected by global
  longest-chain layer membership. Direct counting remains the reliable
  evaluation of $\eta$.

Remaining decisive lemmas:

1. relativistic scaling limit with BW modular action (now numerically
   supported in free-field models; general proof open);
2. intrinsic homology plateau from homogeneity (robust numerically;
   proof open);
3. microscopic $\eta$ with independently fixed degeneracy/$\ell_0$.

## 7. Reproducibility

Scripts in this directory: `mct_checks.py` (finite-model checks),
`phase1_2d.py`, `phase1_mincut.py`, `phase1_all.py`, `phase2_all.py`,
`phase3_all.py`, `phase3_4d_multi.py`, `phase3_xx2.py`, `phase4_all.py`,
`phase4_wavepacket.py`, `phase5_all.py`, `phase6_all.py`, `phase6_fix.py`,
`phase7_slice_mincut.py`, `phase7_dh.py`, `phase8_lorentz2d.py`, `phase_eta.py`,
`phase8_all.py`, `phase9_all.py`, `phase10_all.py`, `phase10_fix3d.py`,
`phase11_all.py`, `phase11_torus2.py`, `phase12_torus_graph.py`,
`phase12_torus2.py`, `phase12_ripser.py`, `phase13_torus.py`,
`phase14_stars.py`, `phase15_persist.py`, `phase16_persist_dense.py`,
`phase17_all.py`, `phase18_all.py`, `phase19_links.py`, `phase20_cutoff.py`,
`phase21_links_large.py`, `phase22_flatball.py`, `phase22_scaling.py`,
`phase23_flat4d.py`, `phase24_tick.py`, `phase25_density.py`,
`phase26_holdout.py`, `phase27_dimfit.py`, `phase28_thermal.py`,
`phase29_thermal_formula.py`, `phase30_xxz.py`, `phase31_check.py`,
`phase32_cfit.py`, `phase33_xxzflow.py`, `phase34_layers.py`,
`phase35_heightfluct.py`, `phase36_palm.py`, `phase37_palm_diamond.py`,
`phase38_heightcorr.py`, `phase39_palm_empirical.py`, `phase40_diamondcorr.py`,
`phase41_palm_vertex.py`, `phase42_palm_joint.py`, `phase43_bias.py`,
`phase44_palm_debug.py`, `phase45_cover.py`, `phase46_cover_interface.py`,
`phase47_skew.py`, `phase48_kpz.py`, `phase49_kpz_ensemble.py`,
`phase50_kpz_fast.py`, `phase51_kpz2p1.py`, `phase52_palm_dt.py`,
`phase53_palm_fine.py`, `phase54_plane.py`, `phase55_palm_allpairs.py`,
`phase56_palm_finer.py`, `phase57_palm_interp.py`, `phase58_palm_diamond2.py`.

## 8. Scaling-limit derivation (XX model) and fixing $\eta$

**Scaling limit in the solvable model.** For the half-filled XX chain,
$\phi_m(j)=\sqrt{2/(N+1)}\sin(\pi m j/(N+1))$, occupied $m\le N/2$.
The Fermi-sea correlator at the centre converges to the infinite-chain form

$$
C_\infty(r)=\frac{\sin(\pi r/2)}{\pi r}\ (r\ne0),\qquad C_\infty(0)=\tfrac12,
$$

with measured max error $2.58\times10^{-3},1.27\times10^{-3},6.29\times10^{-4},
3.13\times10^{-4},1.56\times10^{-4}$ for $N=200,400,800,1600,3200$
(clean $O(1/N)$). Near $k_F=\pi/2$, $\varepsilon(k)=-2\cos k$ linearizes
with $v_F=2$; rescaling time by $v_F$ gives a massless Dirac field with
Lorentz covariance. This is the relativistic fixed point whose BW modular
flow was verified numerically (kernel velocity $v/(\pi R)\to1.008$ at
$N=3000$; wavepacket scaling collapse in $\sigma/R$). General
interaction/matter scaling limits remain open.

**Fixing $\eta$.** With the microscopic height-1 link rule, the measured
boundary coefficient is $C_1\simeq2.0$ links per $A/\ell_0^2$ per interface
($r/\ell_0\approx4.9$). If each link carries entropy $s_1$ (nats $\times k_B$),
then $\eta=C_1 s_1/\ell_0^2$. Matching $\eta=k_Bc^3/(4G\hbar)$ gives

$$
G=\frac{c^3\ell_0^2}{4C_1\,(\!s_1/k_B)\,\hbar}.
$$

For $s_1=k_B\ln2$: $G\approx0.180\,c^3\ell_0^2/\hbar$, i.e.
$\ell_0\approx2.35\,\ell_P$ if $C_1=2$. Thus discreteness scale and
$G$ are related once $(C_1,s_1)$ are fixed by the microscopic rule;
predicting the measured $G$ still requires an independent value of
$\ell_0$ (or $s_1$) from the fundamental theory.

## 9. Proof sketches for the three lemmas

### 9.1 Scaling limit (XX derivation)

Let lattice spacing $a$, sites $j$, physical position $x=ja$, and
rescale time so the Fermi velocity is $1$ (hopping Hamiltonian divided
by $2a$). Modes $\phi_m(j)=\sqrt{2/(N+1)}\sin(\pi m j/(N+1))$, occupied
$m\le N/2$. For fixed lattice separation $r$,

$$
C_N(r)=\sum_{m\le N/2}\phi_m(j{+}r)\phi_m(j)
\ \xrightarrow[N\to\infty]{}\ 
\frac1\pi\int_0^{\pi/2}\cos(kr)\,dk
=\frac{\sin(\pi r/2)}{\pi r},
$$

a Riemann-sum limit (measured $O(1/N)$ convergence in §8). Splitting the
integral at the two Fermi points $k=\pm\pi/2$ and defining envelope fields
$\psi_{R,L}(x)=\lim_a a^{-1/2}e^{\mp ik_F j}c_j$ gives chiral correlators
$\langle\psi_R(x)\psi_R^\dagger(0)\rangle=(2\pi i x)^{-1}$ (with $i0$
prescription from the Fermi-sea contour), i.e. a massless Dirac field with linear dispersion
$\varepsilon=\pm|q|$: Lorentz covariance emerges in the scaling limit
for this model. The BW property for intervals then follows from the CFT
modular Hamiltonian formula, consistent with the numerical kernel-velocity
and wavepacket tests. General criterion (Buchholz–Verch scaling algebras):
if a lattice net's scaling limit satisfies locality, spectrum condition,
and geometric (BW) modular action, the limit is a Lorentz-covariant AQFT;
anisotropic-velocity and Lifshitz fixed points show the hypotheses are
necessary. $\pi$-flux half-plane near-cut slope is $L_y$-stable
($2.75$ for $L_y=16$–$32$, Phase 62). XXZ velocities from periodic twist stiffness plus $S^z=1$ gap,
$v=\sqrt{2N\Delta E_1\rho_s}$, agree with Bethe ansatz to $<0.5\%$
($1.005,1.304,1.564$ vs $1.000,1.299,1.571$ for $\Delta=0,0.5,1$,
unchanged at $N=20$, Phases 65–66; open-chain gap extrapolation is
log-correction dominated, Phase 63). General interacting
models: open.

### 9.2 Persistence-form plateau lemma

By the Cohen-Steiner–Edelsbrunner–Harer stability theorem, persistence
diagrams of tame functions satisfy
$d_{\rm bottle}(\mathrm{Dgm}(f),\mathrm{Dgm}(g))\le2\|f-g\|_\infty$.
Applied to distance-to-sample functions on a slice, a thinned sample at
Hausdorff distance $\varepsilon$ in the slice graph metric has the same
bars of length $>4\varepsilon$. Estimator homogeneity gives
$\varepsilon=O(\ell/\sqrt p)$ under thinning to fraction $p$, matching
the observed graceful degradation (Phases 15–16: $H_1$ bars
$0.68\to0.61\to0.59$ at $p=1,\tfrac12,\tfrac14$). The remaining input is
existence of the continuum slice limit (Lemma T3); given that limit, the
persistence-form plateau is a theorem, not a conjecture. Quantitative
check (Phase 61): thinning Hausdorff $\varepsilon\approx0.38$–$0.44$
($p=\tfrac12$) rising to $0.68$–$0.72$ ($p=\tfrac18$) in graph units —
worst-case $4\varepsilon$ exceeds bar lengths, yet top $H_1$ bars shift
by $\le0.13$, i.e. typical-case stability beyond worst-case guarantees.
Median Hausdorff distances are $0.043,0.171,0.265$ at
$p=\tfrac12,\tfrac14,\tfrac18$: $4\times$median crosses bar lengths
between $p=\tfrac14$ and $\tfrac18$, matching where separation is lost
(Phase 62). Actual bottleneck distances are $0.181,0.242,0.319$ at
$p=\tfrac12,\tfrac14,\tfrac18$ — well below the $2\varepsilon_H$
stability bound $0.76$–$1.44$ (Phase 64).

### 9.3 $\eta$ integral setup

For height-1 links in the flat scaling limit, Palm calculus gives the
boundary-link density as an integral over relative separations
$(\Delta t,\Delta\mathbf x)$ with $\Delta\tau$ concentrated near the
height-step proper time $\bar\Delta\simeq0.78\,\ell$, weighted by the
void probability $\exp[-\rho\, V(I(p,q))]$ with
$V=\pi\Delta\tau^4/24$ in 4D. Evaluating this integral analytically
requires the longest-chain height-step distribution (prefactor $\kappa$
in $h\approx\kappa\rho^{1/4}\tau$); measured values
$C_1\simeq2.0$ (diamond) and $\simeq1.42$ (flat) per interface are the
numerical counterparts. Closing this integral is the remaining analytic
step for $\eta$. Sharp $t$-layer approximations underestimate the
coefficient: longest-chain height fluctuations thicken layers well beyond
$\ell/\kappa$ (measured link $\Delta\tau\approx0.78\,\ell$ with spatial
separations up to $\approx4\ell$), so the integral must use the actual
height-fluctuation distribution, currently only accessible numerically.
Measured (Phase 34, flat box): mid-layer $t$-std $\approx0.48\,\ell$,
link $\Delta t$ mean $1.39\,\ell$, $\Delta\tau$ mean $0.77\,\ell$.
Height residuals $h-\kappa\rho^{1/4}t$ ($\kappa\approx1.35$) have std
$\approx0.60$ height units, growing slowly $0.45\to0.66$ over $t=0$–$12$
(Phase 35). In diamond geometry (Phase 40) residual correlations are stronger
($0.73,0.48,0.31,0.16$ at $<1,1$–$2,2$–$3,3$–$5\,\ell$) and
$\langle\Delta h\rangle\approx\kappa\,\Delta\tau_{\rm vertex}+0.25$
across $\Delta\tau_{pq}$ bins. Height-residual skewness is $\approx0.22$–$0.26$ in both geometries
(Phase 47), close to Tracy–Widom GUE ($0.224$); ensemble point-to-point fluctuations
(300 seeds, $T\le20$) give growth exponent $\beta=0.31$–$0.35$,
consistent with KPZ $1/3$ (Phases 49–50); the 2+1D ensemble is
inconclusive at accessible sizes (Phase 51). A Gaussian-height-noise Palm integral (Phase 36) estimates the
flat coefficient as $2.15$ vs measured $1.42$ (right order, crude model);
the diamond version diverges without finite-geometry height correlations,
so direct counting remains the reliable evaluation route
($\tau$-shell Palm captures only the $\approx24\%$ of direct pairs
crossing one $\tau$ plane; fluctuation pairs within shells are missed —
Phase 44 decomposition). Full cover-pair
counting (Phase 45) in a mid-diamond slab finds 70,683 cover pairs with
$\Delta h$ peaked at 3 and only $13.6\%$ at $\Delta h=1$: height-1
links, not all covers, are the per-interface entropy carriers. A finite-shell
Palm Monte Carlo (Phase 37) with independent Gaussian height noise
underestimates the diamond coefficient by $\approx29\times$ before
volume correction ($0.067$ vs $1.93$ per interface; volume-corrected
$0.83$–$1.08$, Phase 68): height is a global longest-chain
functional, so local comparable pairs lie on longest chains and
$\Delta h=1$ conditioned on locality is near-certain, unlike the
independent-noise estimate. The missing analytic input is the joint
height-field correlation structure of the longest-chain process.
Empirical-$P(\Delta h=1\mid\Delta\tau)$ Palm variants also fail
(Phase 39: $120$ flat by near-null extrapolation; Phase 58 diamond
joint all-pairs $0.158$ vs measured $1.42/1.93$ per interface;
with the correct hyperboloid shell volume (top-cap integral, Phase 67
rerun) the diamond Palm estimate is $1.39$ per interface, within
$\approx28\%$ of direct counting; two-shell variants corrected likewise
give $0.83$–$1.08$, Phase 68); a synthetic correlated-Gaussian
height field ($\sigma=0.60$, $L_c=2.5\,\ell$, $\kappa=1.265$) Palm
integral gives $2.26$ per interface, within $\approx15\%$ of direct
counting (Phase 70) — but a correlated-Gaussian field with measured
$\sigma_h,L_c$ underestimates ($0.55$ per layer, Phase 72), because
local $\Delta h$ concentrates at $1$ (chain sharing) beyond Gaussian
field differences,
because $\Delta h$
depends on $\Delta t$ and longest-chain correlations, not
$\Delta\tau_{pq}$ alone. Measured (Phase 59): $\Delta h=1$ implies
$m=|I(p,q)|=0$ exactly, but only $13.9\%$ of $m=0$ comparable pairs
have $\Delta h=1$ — side chains dominate the height difference. Conditioning jointly on $(\Delta t,|\Delta\mathbf x|)$
(Phase 52) reduces the flat error to a factor $\approx1.6$
($2.26$ vs $1.42$), consistent with interpolation systematics; step-binned Palm gives
$1.50$ per layer vs direct $1.42$ (Phase 57), with linear/log-linear
interpolation bracketing it ($1.77/0.99$); conditioning on absolute
$t_{\rm mid}$ does not close the gap ($1.96$–$1.99$, Phase 62); the
$m=0$-factorized Palm (void $\times$ empirical
$P(\Delta h=1\mid m=0,\Delta t,|\Delta\mathbf x|)$) gives $1.53$ per
layer vs direct $1.42$ (Phase 73). Decomposition (Phase 44): the $\approx11\times$
shell-Palm gap factors as layer-density $2.2\times$ $\times$
$\Delta h=1$ conditioning $2.9\times$ $\times$ partners/crossing
$\approx1.5\times$; $\tau$-shells are simply the wrong Palm objects
compared with fluctuation-thickened height layers.
Measured (Phase 38, flat box): height-residual correlations
$0.41,0.28,0.16,0.05$ at separations $<1,1$–$2,2$–$3,3$–$5\,\ell$
(correlation length $\approx2$–$3\,\ell$); empirical
$P(\Delta h=1\mid\text{comparable},\Delta\tau/\ell\in[0.5,1)) = 0.308$
vs independent-Gaussian estimate $0.444$. Full-slab joint Palm with
correct volumes gives $1.39$ per interface vs direct $1.93$
(Phases 67, 74); denser $T^3$ persistence shows separated top-3
$H_1$ bars (gap $1.35$, Phase 74).
