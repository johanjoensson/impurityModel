# Green's functions in impurityModel: theory and practical guide

This document explains the physics and the algorithms behind the way this code computes an
interacting Green's function, written for computational physicists rather than specialists
in numerical linear algebra. It covers the objects (the impurity model, the finite-temperature
Green's function, the variational many-body basis), the block-Lanczos continued fraction that
gives every Green's function (section 3), the per-frequency solvers that resonant x-ray
scattering needs besides (section 4), one idea that was tried and cannot work (section 5), and
the two production use cases — the self-energy for self-consistent DFT+DMFT and core-level
spectroscopy. Every performance or accuracy claim quoted here was *measured* on this code; the
raw tables live in the engineering logs under `doc/plans/` and are cited where relevant.
Numbered references `[N]` are collected in section 9.

Notation: $c^\dagger_i$ creates an electron in spin-orbital $i$; $z = \omega + i\delta$ is a
complex frequency ($\delta > 0$ retarded); $\beta = 1/\tau$ with $\tau = k_B T$ in the energy
units of the Hamiltonian (RSPt supplies Rydberg); $|m\rangle, E_m$ are many-body eigenstates.

---

## 1. The physical problem and its objects

### 1.1 The Anderson impurity model from DFT+DMFT

The solver diagonalizes a finite Anderson impurity model (AIM) [1]

$$
H \;=\; \underbrace{\sum_{ij} h^{\mathrm{corr}}_{ij}\, c^\dagger_i c_j}_{H_{\mathrm{imp}}}
\;+\; \underbrace{\tfrac12 \sum_{ijkl} U_{ijkl}\, c^\dagger_i c^\dagger_j c_l c_k}_{H_U}
\;+\; \underbrace{\sum_{\mu\nu} (h_{\mathrm{bath}})_{\mu\nu}\, c^\dagger_\mu c_\nu}_{H_{\mathrm{bath}}}
\;+\; \underbrace{\sum_{i\mu} \big( V_{\mu i}\, c^\dagger_\mu c_i + \mathrm{h.c.} \big)}_{H_{\mathrm{hyb}}},
$$

where $i,j$ run over the correlated impurity spin-orbitals (e.g. the ten $3d$ spin-orbitals)
and $\mu,\nu$ over a finite set of bath spin-orbitals. In the DFT+DMFT workflow [2,3] this
model is *derived*: RSPt hands over the one-body impurity block $h^{\mathrm{corr}}$ (in a
crystal-field basis, Rydberg units, with the double counting already subtracted), the Coulomb
tensor $U_{ijkl}$ in physicists' convention
($U4[i,j,k,l] = \langle ij|V|kl\rangle$, see `atomic_physics.getUop_from_rspt_u4` and
`selfenergy.get_Sigma_static`), and the continuous hybridization function on a mesh. The bath
parameters $(h_{\mathrm{bath}}, V)$ are then a **discrete fit** to that hybridization,

$$
\Delta(\omega) \;\approx\; V^\dagger \big[(\omega + i\delta)\,\mathbb{1} - h_{\mathrm{bath}}\big]^{-1} V ,
$$

(`selfenergy.hyb`; the fitted $h_{\mathrm{bath}}, V$ and the fit residual are archived in the
`Bath fit` group of `impurityModel_data.h5`). Everything downstream — eigenstates, Green's
functions, $\Sigma$, spectra — is exact diagonalization *of the fitted model*, in the spirit
of the ED impurity solver of Caffarel and Krauth [4]. Two consequences worth internalizing:

* the *quality* of $\Sigma$ against the lattice problem is bounded by the bath fit, not by the
  solver's convergence knobs, and
* the solver's non-interacting reference $G_0$ used in the Dyson equation
  (section 6) must be built from the **fitted**
  $\Delta$, not the input mesh data, so that solver and reference describe the same model.

The self-energy solver does not rotate the impurity: it solves in the basis it is given and
returns every result in that basis. A basis that block-diagonalizes $\Delta$ and $h^{\mathrm{corr}}$
without densifying $U$ (e.g. ten $1{\times}1$ blocks for cubic $e_g/t_{2g}$) is chosen by the
caller (rspt2spectra's fit basis, handed over by the interface). Spin-orbit-coupled $j,m_j$
bases densify $U$, which is why that choice is budgeted on the caller's side.

### 1.2 The finite-temperature Green's function

The central object is the finite-temperature, fixed-particle-number impurity Green's function
in Lehmann form. With a thermal ensemble of low-lying eigenstates
$\{|m\rangle, E_m\}$, Boltzmann weights $w_m = e^{-\beta(E_m - E_0)}$ and
$Z = \sum_m w_m$,

$$
G_{ij}(z) \;=\; \frac{1}{Z} \sum_m w_m \Big[
\underbrace{\langle m|\, c_i \,\big(z + E_m - H\big)^{-1} c^\dagger_j\, |m\rangle}_{\text{addition (IPS)}}
\;+\;
\underbrace{\langle m|\, c^\dagger_j \,\big(z - E_m + H\big)^{-1} c_i\, |m\rangle}_{\text{removal (PS)}}
\Big].
$$

Both terms are matrix elements of a **resolvent** $(z' - H)^{-1}$ between *seed states*
$c^\dagger_j|m\rangle$ (an electron added) or $c_i|m\rangle$ (an electron removed) — this is
the single mathematical task every method in this document performs, and the reason they can
share all of their surrounding machinery. In the code the two spectral sides are computed as
separate work units and combined as
$G = (G^{\mathrm{IPS}} - (G^{\mathrm{PS}})^{T})/Z$ with the removal side evaluated on the
negated mesh (`calc_thermally_averaged_G` and the assembly in `get_Greens_function`); the
per-eigenstate frequency frame is always $\omega_P = \omega + i\delta + E_m$
(`calc_G`, `_gf_signed_axes` — the one place this sign convention lives).

Two caveats that follow from the ensemble:

* **Fixed $N$, not grand canonical.** The ensemble is over eigenstates of fixed total particle
  number, so grand-canonical identities (the KMS detailed-balance relation between addition
  and removal spectral weight) hold only approximately; a diagnostic based on them is
  deliberately deferred (`gf_diagnostics`, module docstring).
* **Truncated ensemble.** Only states whose Boltzmann factor relative to the lowest one exceeds
  $10^{-4}$ enter the average. The ground-state stage certifies that it found all of them
  (section 2.4).

### 1.3 Block structure and symmetries

$G_{ij}$ is block-diagonal in any quantum number the Hamiltonian conserves. The blocks are
derived from the *hybridization-dressed* impurity matrix
$h^{\mathrm{corr}} + V^\dagger V$ (`impurity_block_structure`) — dressing matters, since two
impurity orbitals decoupled in $h^{\mathrm{corr}}$ may still couple through a shared bath.
Beyond block-diagonality, blocks may be related by symmetry: identical, transposed,
particle-hole conjugate, or particle-hole transposed
(`block_structure.BlockStructure`, applied in `build_full_greens_function`), and only one
representative per equivalence class is computed. For NiO without spin-orbit coupling the ten
$d$ spin-orbitals give ten $1{\times}1$ blocks in four equivalence classes; antiferromagnetic
NiO couples orbitals into blocks of width up to 4, making $G$ genuinely matrix-valued — the
reason every solver here is a *block* method.

### 1.4 The variational space: occupation restrictions

Exact diagonalization in the full Fock space of $\sim$60–150 spin-orbitals is impossible; the
many-body basis is a *selected* set of Slater determinants. The physical prior that makes
selection effective is that charge fluctuations away from the atomic-limit configuration are
progressively expensive. It is encoded as **occupation restrictions**: per-subset windows
$(N_{\min}, N_{\max})$ on the impurity shell, the valence baths (holes allowed) and the
conduction baths (electrons allowed), optionally per-$S_z$ *weighted* restrictions, and a
chain restriction for long discretized baths. One hard-won rule (the "NiO triplet lesson",
`basis_restrictions.build_excited_restrictions`): the impurity window must bound the
**whole impurity as one subset**, not each orbital-symmetry group separately — per-group
windows pin the $e_g/t_{2g}$ ratio and $S_z$ and can silently exclude the correct multiplet.

The restrictions define the space; the next section describes how the important determinants
*within* it are found.

---

## 2. Finding the thermal states

The Green's-function methods act on eigenstates $|m\rangle$ that must first be computed. This
section is self-contained theory for that stage; readers interested only in the resolvent
engines can skip to section 3.

### 2.1 CIPSI: building the basis

The ground-state basis is grown by **Configuration Interaction using a Perturbative Selection
made Iteratively** (CIPSI) [5,6]. Starting from a small reference (seeded by a cheap
memory-bounded unrestricted Hartree–Fock calculation that also fixes the initial occupation
sector, `sector_search.hartree_fock_seed_occupation`), the loop alternates:

1. **Diagonalize** $H$ in the current variational space $\mathcal{V}$, giving
   $|\Psi\rangle = \sum_{D \in \mathcal{V}} a_D |D\rangle$ and energy $E$.
2. **Select**: for every determinant $|\mu\rangle \notin \mathcal{V}$ connected to $\Psi$ by
   $H$, estimate its second-order Epstein–Nesbet [7] energy contribution

   $$
   \delta E^{(2)}_\mu \;=\; \frac{\big|\langle \mu | H | \Psi \rangle\big|^2}
                                  {\big|E - \langle \mu|H|\mu\rangle\big|} ,
   $$

   (the denominator is used in magnitude — a signed near-zero denominator would otherwise
   promote irrelevant determinants), and admit the most important ones until what is left out
   sums to less than `e_pt2_tol`.
3. Repeat until everything that is left out sums to less than `e_pt2_tol`.

The states of a degenerate level are scored together, and determinants that a symmetry of $H$
maps onto each other are admitted together, so the basis keeps the symmetries of $H$.

Under a determinant budget (`truncation_threshold`), selection switches to a **fixed-budget
refinement**: the best candidates fill the budget, the converged state is cut back to its
largest amplitudes, and the round is repeated. What the budget leaves out is reported as the
residual second-order energy. The MPI layout is one hash-owner per determinant
(`routing_hash() % n_ranks`), and *all* selection decisions derive from
globally reduced quantities. Scores that agree to 1e-4 are kept or left out together, so rounding
does not separate equivalent determinants, and the basis is in general the same on any number of
ranks. Where a budget has room for only a part of such a group, the order of the determinants decides.

### 2.2 The block-Lanczos eigensolver

Within the selected basis (dimension up to $\sim 10^6$), the lowest eigenpairs are found by
block-Krylov iteration. The Lanczos idea in one sentence: applying $H$ repeatedly to a block
of $p$ start vectors builds the Krylov space
$\mathcal{K}_k = \mathrm{span}\{Q_1, HQ_1, \dots, H^{k-1}Q_1\}$, in which $H$ is represented
by a small block-tridiagonal matrix

$$
T_k \;=\; \begin{pmatrix}
\alpha_1 & \beta_1^\dagger & & \\
\beta_1 & \alpha_2 & \beta_2^\dagger & \\
 & \beta_2 & \ddots & \ddots \\
 & & \ddots & \alpha_k
\end{pmatrix},
\qquad H Q_j = Q_{j-1}\beta_{j-1}^\dagger + Q_j \alpha_j + Q_{j+1} \beta_j ,
$$

whose eigenpairs (Ritz pairs) converge to extremal eigenpairs of $H$ exponentially fast in
$k$ [8,9]. Blocks ($p > 1$) resolve degenerate multiplets — essential here, where crystal-field
and spin degeneracies are the norm.

Unbounded $k$ is not affordable (each $Q_j$ is a distributed many-body state), so the
iteration is **restarted**: after $k$ steps the best Ritz vectors are kept, moved to the front
of the basis, and the recurrence continues behind them (thick-restart Lanczos [10], `trlm.py`).

What the ground-state stage needs is every state inside the thermal window (section 2.4), and
that raises a question no residual answers: is a level complete? A block of $p$ start vectors
can find at most $p$ copies of an exactly degenerate level, however well those copies are
converged. The window solver therefore starts from generic vectors, one more than the copies it
expects, and accepts a level only when fewer copies came out than the block could have held;
otherwise it goes on searching outside the states it has found (`eigensolvers.solve_window`).

One principle recurs throughout this document: **rank and breakdown are different questions at
different scales**. Whether a block's columns are linearly dependent (deflate the direction)
is judged *relative* to the block's own largest singular value; whether the block is
numerically zero (the Krylov space closed — an invariant subspace) is an *absolute* question
that needs an external scale, here $\sim\|H\|$ (`TSQR.tsqr`). What the kernels guarantee is
collected in `doc/lanczos_invariants.md`.

### 2.3 Orthogonality loss and reorthogonalization

In exact arithmetic the Lanczos vectors are orthonormal; in floating point they lose
orthogonality *precisely when a Ritz pair converges* (Paige's theorem [13]): the rounding
errors align with converged directions, which then re-enter the recurrence as duplicated
"ghost" copies. The code knows two settings:

* **Full**: every new block is orthogonalized against every stored one, every step. Exact, and
  requires *retaining all Krylov vectors* — the memory term to remember for
  section 3. The eigensolver always works this way, and so does a Green's-function unit whose final
  support is small (`gf_convergence.GF_FULL_REORT_MAX`, 1000 determinants).
* **Local**: every new block is orthogonalized against the previous two, and no store is kept. Global
  orthogonality is lost; for *eigenvalues* this would be dangerous (ghosts), for *broadened
  resolvents* it is remarkably safe, as quantified below. The pass itself is needed: a scalar
  Lanczos recurrence keeps consecutive vectors orthogonal by itself [13], the *block* recurrence
  does not. Once global orthogonality is lost, the overlap of its consecutive blocks grows
  geometrically and the continued fraction acquires a real-axis floor (~1e-6 of max|G| on LMO, flat
  over 12,000 blocks) that the pass removes at no memory cost.

Schemes in between (partial [14] and selective [15] reorthogonalization) and implicit restarts with
locking [11,12] were implemented, measured and removed; the records are in `doc/plans/`.

### 2.4 The thermal ensemble

Every state within $\Delta E_{\mathrm{cut}} = -\tau \ln(10^{-4})$ of the lowest enters the
Boltzmann ensemble. The eigensolver is asked for that window, not for a number of states, and
the run says so when it could not certify that the window is complete (section 2.2).
Degeneracies are common (spin multiplets), so interpreting per-state
observables requires the whole multiplet — one reason the observable reports aggregate
Casimirs ($S^2, L^2, J^2$) over whole shells.

---

## 3. The block-Lanczos continued fraction

### 3.1 The Haydock recursion

The oldest route to a resolvent matrix element, and the one taken here [16,17,18]: run the Lanczos
recurrence of section 2.2 **seeded by the physical state itself**,
$Q_1 = \mathrm{qr}(\,[c^\dagger_j|m\rangle]_j\,)$ (the thin-QR factor $r$ of the seed block is
kept, `gf_primitives._distributed_seed_qr`). Because $T_k$ is the representation of $H$ in the Krylov space of the seed,
the resolvent matrix element over the seed block is, exactly,

$$
G(z) \;=\; r^\dagger \big(\omega_P\,\mathbb{1} - T_k\big)^{-1}\, r \Big|_{\text{top-left block}},
\qquad \omega_P = \omega + i\delta + E_m ,
$$

evaluated in the code by the numerically stable block continued fraction
(`calc_G`, `_block_cf_inverse`):

$$
G(z) = r^\dagger \cfrac{1}{\omega_P - \alpha_1 -
        \beta_1^\dagger \cfrac{1}{\omega_P - \alpha_2 -
        \beta_2^\dagger \cfrac{1}{\omega_P - \alpha_3 - \cdots}\,\beta_2}\,\beta_1}\; r .
$$

The essential property: $T_k$ is **frequency-independent**. One recurrence of $m$ blocks
yields $G$ on *every* frequency of *both* axes — this is the shift invariance of Krylov
spaces, $\mathcal{K}(z - H, v) = \mathcal{K}(H, v)$, and it is the deep reason the continued
fraction is the method used here (see also section 4.3). Physically, $k$ blocks resolve the
spectral function through its first $2k$ moments; broadening $\delta$ smears what the
truncated fraction has not resolved.

### 3.2 What orthogonality loss does to a resolvent

Ghost Ritz values *duplicate* spectral weight, they do not misplace it (Cullum–Willoughby
[19]); under a Lorentzian broadening the duplication largely cancels in the continued
fraction. This is why the production recurrence retains **no Krylov store at all**, and why
that is measured to be not merely acceptable but
excellent: on the NiO 1-bath real-axis workload it agrees with full reorthogonalization to
$1.6\times10^{-10}$, at a quarter of the wall time
(`doc/plans/bicgstab_per_frequency_gf.md`, Phase 3a-quinquies). The cost of a store is
concrete: retaining $m$ blocks of width $p$ over $C$ determinants costs
$16\,m\,p\,C$ bytes (complex128).

That cancellation needs the recurrence's *local* orthogonality, which is what the local pass of
section 2.3 keeps: about +15 % per block on LMO, and it removes a real-axis floor
(~1e-6 of max|G|) that no amount of extra blocks reached.

### 3.3 Stopping: the mesh-aware convergence monitor

The recurrence stops when $G$ — evaluated **on the frequencies the caller will actually use**
— stops changing: the monitor (`ConvergenceMonitor`, fed by `_gf_eval_meshes`)
compares the resolvent of successive blocks on a subsample of the caller's meshes, per
axis, and requires the relative change to stay below `gf_tol` (`gf_real_tol` on the real axis;
the default of both is $\max(\texttt{slaterWeightMin}^2, 10^{-6})$)
for two consecutive blocks. Converging "where you evaluate" matters enormously on the
Matsubara axis, whose points $i\omega_n$ sit at least $\sqrt{E_k^2 + \omega_n^2}$ from every
pole: a Matsubara-only self-energy needs $\sim$10x fewer blocks than the real-axis resolvent
the historical band-wide monitor insisted on resolving (measured: 360 vs 3496 blocks on NiO,
$\sigma$ agreement $5\times10^{-13}$).

### 3.4 Basis truncation: exactness on the retained subspace

The recurrence's matvec *discovers* new determinants every step (the live support), and on
open systems that support grows without bound — the measured FCC Ni memory wall
(11.7 GiB and climbing, uncapped). Two things keep it small. A growth rule estimates to second
order what each discovered determinant would change in $G$ and keeps those that matter
(`gf_pt2_tol`), and the cap (`truncation_threshold`) freezes growth at $C$ determinants
(`gf_primitives.SupportPolicy`; the mechanism is described in `doc/gf_support_pipeline.md`).
The theoretical statement that makes this safe: on the final set the recurrence
is an **exact block Lanczos of the projected operator $PHP$** ($P$ = projector on the retained
set), so the continued fraction is the causal, exact resolvent of a Hermitian (projected)
operator. The determinants that the seeds reach in one application of $H$ are kept whole by
default, so the moments of $G$ through $H^2$ are those of the full $H$.

The projection is *not* harmless for derived quantities: a causal $G_P$ does **not** make
$\Sigma = G_0^{-1} - G_P^{-1}$ causal, because the missing spectral weight enters through the
inverse. Measured on FCC Ni at $C = 4\times10^5$: $\Sigma(i\omega_n)$ violates
$\mathrm{Im}\,\Sigma_{ii} \le 0$, even with solves converged to $10^{-8}$. When the cap binds
this hard, the resolution is more retained weight (larger cap, more ranks), a better
subspace, or another way to get $\Sigma$ from the same subspace (the improved estimator of
section 6.1), not a different solver.

### 3.5 Work distribution

All Green's-function drivers share one distribution engine: the flat work units are
(block $\times$ spectral side $\times$ thermal state). The ranks are split **once** into groups,
and each group takes the next unit, the most expensive ones first, from a shared counter
(`enumerate_gf_units`, `run_units_distributed`, `work_queue`). How many groups there are
is limited by memory: a smaller group has fewer ranks to spread a unit's determinants over.

A unit is always a whole block of operators. Splitting it into scalar recurrences and
recombining them by the polarization identity multiplies the Krylov work and cannot serve
estimators that need whole-block recurrences (`doc/reviews/gf_review.md`, S3).

---

## 4. Per-frequency solves (the intermediate state of RIXS)

### 4.1 The resolvent as a linear system

Instead of one recurrence for all frequencies, solve at each mesh point $z$

$$
\big(z + E_m - H\big)\, X_j \;=\; |v_j\rangle .
$$

The solver state is a fixed handful of block vectors, there is no
Krylov store and *no orthogonality to lose* — accuracy is set by the residual tolerance alone.
This is the way to go when the right-hand side changes with the frequency, or when the
solution $X$ itself is needed and not only its overlap with the seeds. Both happen in the
intermediate state of RIXS (section 7.2; `gf_solvers.solve_shifted_block`).

A driver that computed ordinary Green's functions this way was built, measured and removed: on
the workloads measured it needed no less memory, because one frequency point already reaches the
same determinants as the whole mesh, and about five times the wall time
(`doc/plans/bicgstab_per_frequency_gf.md`).

### 4.2 BiCGSTAB, warm starts, and near-pole stagnation

BiCGSTAB [20] is a transpose-free Krylov solver: two matvecs per iteration, no stored basis.
Its convergence rests on maintaining bi-orthogonality against a fixed *shadow residual*
$\tilde r_0$; when the true residual loses overlap with $\tilde r_0$ — which happens for
nearly singular, indefinite systems, i.e. real-axis points within $\sim\delta$ of a pole —
the iteration stagnates without failing. What is done about it:

* **Warm starts.** The solution at the previous mesh point is the start of the next one. The
  tolerance is relative to the norm of the right-hand side, not of the start residual, so a good
  start saves *iterations* and does not silently tighten the target.
* **Restarts.** An unconverged solve re-enters the solver with its current iterate: the
  residual block is re-deflated and a *fresh* shadow residual chosen — the standard cure,
  progress-gated so a truly stuck point stops early.
* **Rank-deficient seeds** (a filled orbital annihilated by $c^\dagger$, symmetry-degenerate
  columns) are handled by deflating the seed block to its independent directions and
  reconstructing dependent columns by linearity — never by solving a singular block system.

### 4.3 The GMRES fallback

For the points that stagnate through all restarts the solver falls back to restarted
block **GMRES** [21] (`GMRES.block_gmres`, block Arnoldi): the residual is *minimized* over
the Krylov space at every step — monotone by construction, no shadow residual, no breakdown
modes — at the price of storing one Krylov block per iteration (bounded by the restart length,
`GF_GMRES_RESTART`). It starts from BiCGSTAB's last iterate. Measured on NiO at
$\delta = 0.01$: 25 of 1440 real-axis solves stagnated at a residual of about $2\times10^{-2}$;
with the fallback the error of the real-axis self-energy fell from $2\times10^{-4}$ to
$5.4\times10^{-7}$ for about 2% more iterations.

A theoretical remark that explains why this is not the method for ordinary Green's functions: for the shifted
**Hermitian** system $(z-H)X = v$, the optimal-residual method can be built on the Hermitian
Lanczos three-term recurrence (shifted MINRES / shifted Krylov methods [22]), and if only the
matrix elements $\langle v'|X\rangle$ are wanted — never $X$ itself — that construction *is*
the continued fraction of section 3, evaluated at every shift simultaneously. Per-frequency
solvers can therefore never beat the recurrence at its own game (all frequencies, one basis);
their niche is a right-hand side that *changes with
frequency*, or a wanted $X$.

---

## 5. Spectrum slicing with Chebyshev filters: why it does not help

Section 3 pays the full **live determinant support** of the seed's Krylov space, the
term that actually exhausts memory. An idea that seems to attack it directly is
energy localization: choose a Chebyshev-polynomial partition of unity on
the spectral interval of $H$, window functions with $\sum_s p_s \equiv 1$ (Jackson-damped
kernel-polynomial construction [23]), and split the resolvent exactly into

$$
G_{ij}(z) \;=\; \sum_s \big\langle v_i \big| (z-H)^{-1} \, p_s(H)\, v_j \big\rangle ,
$$

where each filtered seed $p_s(H) v$ carries spectral weight only inside slice $s$ and each term
is an independent unit with its own, discarded basis. This was built, tested and removed: it
buys no memory and costs accuracy.

Slicing localizes the seed in **energy**. The memory is the **live determinant support**, and
the support a solve actually builds is the closure of the seed's determinants under
repeated application of $H$ — the set reachable by the hopping and Coulomb
terms. That closure does not care how the seed's amplitudes are weighted: $p_s(H)$ reweights
$v$, it does not disconnect Fock space, and whatever the filter suppresses, $(z-H)^{-1}$ grows
back. On NiO the per-point basis was identical (718 of 734 determinants) at every slice
tolerance. And each solve became harder, because the filtered seed concentrates its weight
exactly in the window that contains $z$.

**The lesson.** For a *sparse-basis* many-body solver, spectral filtering is the
wrong tool for memory: it acts on the spectrum, while the cost is set by Fock-space
connectivity. The levers that *do* reduce the live support act on the support directly — the
occupation restrictions of §1.4 (which genuinely disconnect sectors), the growth rule and the
determinant cap of §3.4. The full record is `doc/plans/spectrum_slicing.md`.

---

## 6. Use case A — the DMFT self-energy (`calc_selfenergy`)

### 6.1 Dyson equation on the fitted model

With the interacting $G$ of section 3, the impurity self-energy per Green's-function
block is (`sigma.get_sigma`)

$$
\Sigma(z) \;=\; G_0^{-1}(z) - G^{-1}(z), \qquad
G_0^{-1}(z) \;=\; z\,\mathbb{1} - h^{\mathrm{corr}} - \Delta(z),
$$

with the hybridization $\Delta(z) = V^\dagger (z - h_{\mathrm{bath}})^{-1} V$ built from the
**fitted** bath (section 1.1) so that $G_0$ and $G$ describe the same finite model — using the
input-mesh hybridization here would fold the bath-fit residual into $\Sigma$. The static
(Hartree–Fock) part, used for the high-frequency limit and by RSPt's double-counting
bookkeeping, is evaluated directly from the thermal impurity density matrix
(`get_Sigma_static`):

$$
\Sigma^{\mathrm{static}} \;=\; \sum_{ij} \big( U4[j, :, i, :] - U4[j, :, :, i] \big)\, \rho_{ij} .
$$

Both $\Sigma(i\omega_n)$ (for the DMFT cycle) and $\Sigma(\omega + i\delta)$ (for analysis)
come from the same machinery, differing only in the mesh handed to the Green's-function
driver. Three facts about the errors to keep in mind:

* **The inversion amplifies where $|G|$ is small.** $\delta\Sigma \sim G^{-1}\,\delta G\,G^{-1}$,
  so between spectral features (small $|G|$) a Green's-function error is magnified.
* **A bath pole amplifies.** For a scalar block $\operatorname{Im}\Sigma = \delta - \operatorname{Im}\Delta(\omega + i\delta) + \operatorname{Im}G/|G|^2$. Near a bath level $\varepsilon_k$ the hybridization is $-\operatorname{Im}\Delta \approx |W_k|^2/\delta$ and $G \approx -1/\Delta$, so $\operatorname{Im}\Sigma$ is the difference of two numbers of order $|W_k|^2/\delta$, and $|G|^{-2} \approx |W_k|^4/\delta^2$ turns an absolute error of $10^{-5}$ in $G$ into $10^{-3}$ in $\Sigma$ when $|W_k|^2/\delta$ dominates $|\omega - \varepsilon_d - \operatorname{Re}\Delta - \operatorname{Re}\Sigma|$ (check it against the saved $G$, not the asymptotic form).
* **Truncation is not causal in $\Sigma$** (section 3.4). The run looks at the eigenvalues of
  $(\Sigma - \Sigma^\dagger)/2i$ (`causality.find_violation`). A block with a positive one is
  computed again as follows.

#### The symmetric improved estimator

Instead of subtracting two large inverses one can compute what is left of them [28, 29]. With
$H = H_0 + H_{\mathrm{int}}$ and $q_a = [c_a, H_{\mathrm{int}}]$ the equations of motion give

$$
\Sigma(z) \;=\; \Sigma_{HF} + G_{qq}(z) - G_{qc}(z)\, G^{-1}(z)\, G_{cq}(z), \qquad
(\Sigma_{HF})_{ab} = \langle \{ q_a, c^\dagger_b \} \rangle .
$$

All four functions come from one calculation with the $2n$ operators $(c, q)$ instead of the $n$
operators $c$ (`sigma_estimators.ImprovedEstimator`; `sigma_method = "improved"`).

* **It is causal by construction.** The last two terms are the inverse of the lower right block of
  $\left(\begin{smallmatrix} G & G_{cq} \\ G_{qc} & G_{qq} \end{smallmatrix}\right)^{-1}$. The
  recurrence gives a causal matrix function whatever determinants it leaves out, and inverting it,
  taking a diagonal block and inverting again keeps that.
* **Errors are not amplified by $G^{-1}$.** With $\Sigma' = \Sigma - \Sigma_{HF}$ and the operators $q'$
  of the next point, errors of the four functions change $\Sigma$ by
  $\delta G_{qq} - \Sigma'\,\delta G_{cq} - \delta G_{qc}\,\Sigma' + \Sigma'\,\delta G\,\Sigma'$. In the Dyson
  equation $\delta G$ is multiplied by $G^{-1}$ on both sides.
* **The static part is taken out first.** The operators that are used are
  $q' = q - \Sigma_{HF}\, c$. Taking a multiple of $c$ out of $q$ does not change the formula, but
  $\Sigma_{HF}$ is up to a hundred times larger than what fluctuates, and left in $q$ it would have to
  cancel between the last two terms. This is a Gram–Schmidt step on the operators:
  $\langle\{q', c^\dagger\}\rangle = 0$, and $\langle\{q', q'^\dagger\}\rangle$ is the first moment of
  $\Sigma$. What a thermal state makes of $(c, q')$ is then orthonormalized by a QR
  factorization that begins with $c$.
* **The square root of the overlap matrix is not needed**, and would lose digits: $S^{-1/2}$
  (Löwdin) treats $c$ and $q$ alike, so what is special about $q$ becomes a small difference of
  large numbers. The relative error of $\Sigma'$ in a small model, by block Lanczos in double precision:

  | fluctuating / static part | $S^{-1/2}$ | QR beginning with $c$ | $q'$, then QR |
  |---|---|---|---|
  | $3\cdot10^{-3}$ | $5\cdot10^{-10}$ | $1\cdot10^{-13}$ | $3\cdot10^{-14}$ |
  | $3\cdot10^{-5}$ | $1\cdot10^{-5}$ | $2\cdot10^{-11}$ | $7\cdot10^{-15}$ |
  | $3\cdot10^{-7}$ | $6\cdot10^{-2}$ | $2\cdot10^{-9}$ | $5\cdot10^{-15}$ |

* **What it costs.** Twice as many operators, 2.5 to 5.5 times the time on real shells. An
  inaccurate ground state still gives an inaccurate self-energy, only a causal one. And
  $q'$ acts on up to three orbitals at once, so narrow occupation windows can cut off part of its
  weight; the run compares it with the exact first moment and says so.

When RSPt requests it, the solver also *determines* the double counting: shift the impurity
levels until a chosen spectral peak sits at a target energy (`fixed_peak_dc`), the *midpoint* of
the removal and addition excitations does (`fixed_gap_dc`), or the thermal impurity occupation
matches a target (`fixed_occupation_dc`). Which of the three is appropriate depends on the
regime: the occupation condition is Karolak et al.'s Eq. (2) and is the right one for a metal,
but they show it "essentially breaks down" for a charge-transfer insulator -- inside a gap the
occupation is flat in the shift, so a whole interval satisfies it -- and prescribe the gap centre
there instead (arXiv:1004.4569; for NiO, 25.3 eV against 20.4 eV from (SC)AMF).

Whichever criterion runs -- including the closed forms (`fll`, `amf`, `sigma_inf`, `nominal`),
which need no solve at all -- the call ends by printing one delimited `key = value` record on
rank 0 (`dc_record.py`): the criterion, its status, the shift `mu`, the resulting double counting
(as a trace and as a per-orbital level), the charge sector it was measured on beside the nominal
one, the gap centre and width where they exist, and `chi = d(observable)/d\mu` with the
uncertainty it implies for the answer, `\delta\mu = \mathrm{tol}/\chi`. That last conversion is
the one number the older output lacked: a criterion can converge its observable perfectly and
still leave the double counting undetermined by several eV, which is precisely what happens on
the occupation plateau above. `DC_DIAGNOSTICS=1` adds the per-`mu` cost table and the full `dc`
matrices underneath it.

### 6.2 Practical recipe

The production defaults are `truncation_threshold=None` (sized from the
memory that is free on each node) and `dN=None`. The diagnostics report printed at the end of every
run is the honest summary — read it: `gs_memory` (the ground-state basis was cut by the cap or by
memory), `basis_cap` (a Green's-function unit was; its result is exact on the determinants it
kept), `lanczos` (the recurrence stopped before it converged), `lanczos_band` (weight outside the
frequencies you asked for is not resolved; informational), `mesh_density` (the real mesh is too
coarse for $\delta$), `sum_rule`, and `causality` (of $G$, where a violation is a numerical failure
and ends the run).

A unit has no determinant cap unless you set one. It asks for memory before every step of its growth, at the price per
determinant that its earlier steps have measured, and stops where the memory its ranks may take
(`node_memory.settle_memory_limit`) is used up. What a determinant takes on each rank is, for seeds $w$ wide,

- the matrix: 6 B for each of its stored elements (10 to 80, the number of determinants $H$ reaches from one), or 8 B
  if they have more than 65,536 different values,
- the determinants reached outside the basis (1.5 to 4 for each inside), and
- the scores of the second-order growth rule: $16\,w$ B for each of these and each frequency of the scoring mesh (31, or
  16 where the memory is short).

With one seed column that is about 1 kB for NiO and 4 kB for SrMnO$_3$. `gf_recurrence.unit_need_bytes` puts a price on a unit beforehand only to choose how many units run
side by side. See `doc/basis_and_restrictions.md`, "How the determinant cap is decided".

## 7. Use case B — core-level spectroscopy (`spectroscopy.py` / `spectra_techniques.py`)

### 7.1 One resolvent, many spectroscopies

Fermi's golden rule for any transition operator $T$ is the same resolvent matrix element yet
again:

$$
I(\omega) \;=\; -\frac{1}{\pi}\, \mathrm{Im} \sum_m \frac{w_m}{Z}\,
\big\langle m \big| T^\dagger \big(\omega + i\Gamma + E_m - H\big)^{-1} T \big| m \big\rangle ,
$$

with the broadening $\Gamma$ now playing a physical role: the inverse core-hole lifetime.
(Background: [26] for core-level spectroscopy in general, [27] for a ligand-field model built
from Wannier orbitals.) The spectroscopies differ only in $T$:

* **PES / IPS** (photoemission / inverse photoemission): $T = c_i$ / $c^\dagger_i$ over the
  valence orbitals (`photoemission_operators`, `inverse_photoemission_operators`) — these
  are literally the removal/addition Green's functions of section 1.2, traced.
* **XAS** (x-ray absorption): the dipole operator between the core and valence shells,
  $T_\varepsilon = \sum_\alpha \varepsilon_\alpha T_\alpha$ with Gaunt-coefficient matrix
  elements (`dipole_operator`; conventions after Eder's multiplet notes). The final states
  contain a core hole, so the excited-sector restrictions differ from the ground state's —
  the `imp_change`/`val_change`/`con_change` windows passed to the spectra drivers encode
  exactly which charge rearrangements the intermediate space may explore.
* **XPS**: the sudden removal of a core electron (a scalar seed in the core-hole sector).
* **NIXS** (non-resonant inelastic x-ray scattering): $T = e^{i q\cdot r}$ expanded in
  spherical harmonics with radial integrals $\langle R_i | j_k(qr) | R_j \rangle$
  (`nixs_operator`) — access to multipole transitions beyond dipole at large $|q|$.

Since transition operators are *linear* in the polarization vector, an $n$-polarization
measurement is a contraction of one Cartesian component tensor: `calc_spectra_tensor` runs a
single block recurrence over the component seeds and reads off every polarization (and
circular/arbitrary combinations) afterwards — with symmetry-equivalent seed redundancy removed
automatically by the rank deflation of the block QR, which is the *correct* dedup (an
XAS-style group rule does not generalize to tensors).

### 7.2 RIXS: the Kramers–Heisenberg amplitude

Resonant inelastic x-ray scattering is a two-photon process through a core-hole intermediate
state [24,25]; the Kramers–Heisenberg amplitude requires **two nested resolvents**
(`calc_tensor_map`, `_rixs_map_flat`):

$$
C_{\alpha\alpha'\beta\beta'}(\omega_{\mathrm{in}}, \omega_{\mathrm{loss}}) =
\big\langle \psi^{(2)}_{\alpha\beta} \big|\, R_2(\omega_{\mathrm{loss}})\, \big| \psi^{(2)}_{\alpha'\beta'} \big\rangle,
\qquad
\psi^{(2)}_{\alpha\beta} = T^{\mathrm{out}}_\beta\, R_1(\omega_{\mathrm{in}})\, T^{\mathrm{in}}_\alpha |g\rangle ,
$$

with $R_{1,2} = (\omega + i\Gamma_{1,2} + E_g - H)^{-1}$; $\Gamma_1$ is the core-hole
(intermediate) inverse lifetime, $\Gamma_2$ the final-state broadening. The structure dictates
the solvers: $R_1$'s right-hand side is fixed but must be evaluated at **every incoming
frequency**. Three solvers are tried in turn (`rixs._R1SolverChain`): the full spectrum of the
sector when it is small enough to diagonalize, one block-Lanczos recurrence shared by a chunk of
incoming frequencies, and warm-started `block_bicgstab` point by point (section 4) when neither
applies or suffices. $R_2$ over the loss axis has a fixed seed
block and is one block-Lanczos continued fraction per $\omega_{\mathrm{in}}$. The intermediate
space is confined by conserved-charge sector restrictions (the core hole shifts the sector,
`transition_sector_restrictions`), and the full rank-4 polarization tensor comes from one
solve per $\omega_{\mathrm{in}}$ regardless of how many polarization pairs are requested.

## 8. Decision guide and knob reference

**Method.** There is one: the block-Lanczos continued fraction (section 3), for the self-energy and
for the spectra. One recurrence serves the whole mesh and keeps no Krylov store. Methods that were
measured against it and removed: per-frequency solves (§4.1), spectrum slicing (§5) and a
perturbative selection per frequency (`doc/plans/gf_cipsi_frequency_truncation.md`).

The hope behind them, that a per-point or per-slice basis
is smaller than the mesh-union basis, is **false on both production workloads**, for the same
reason: the live basis is the H-connectivity closure of the seed support, and
neither restricting to one frequency nor filtering in energy shrinks that closure. What *does*
shrink it: the occupation restrictions (§1.4), the growth rule and the determinant cap (§3.4).

**The knobs that matter, and what they mean physically:**

| knob | meaning | guidance |
|---|---|---|
| `gf_tol`, `gf_real_tol` | convergence of the recurrence (§3.3) | relative change of $G$ on the meshes you ask for |
| `gf_pt2_tol` | which determinants a unit keeps (§3.4) | smaller = more determinants, a more accurate $G$ |
| `truncation_threshold` | determinant cap (§3.4) | `None` → the ground state's is sized to the free memory, the Green's functions have none; watch the `basis_cap` diagnostic and the messages about causality |
| `dN` (+ `imp/val/con_change`) | charge-fluctuation window of the excited sector (§1.4) | physical prior; measured **ineffective on metals** (FCC Ni: no reduction, 12% slower) |
| `slater_weight_min` | amplitude cutoff on states/seeds | sets the accuracy floor $\sim$`slater_weight_min`$^2$ of the convergence test |
| `delta` | broadening: resolution on the real axis, core-hole lifetime in spectra | smaller δ = more blocks (§3.3); the mesh must resolve it (`mesh_density`) |
| `e_pt2_tol` | accuracy of the ground state (§2.1) | the energy the left-out determinants would contribute, in the units of $H$ |
| `tau` | temperature, and with it the thermal window (§2.4) | |
| `GF_GMRES_RESTART` | depth of the GMRES fallback in RIXS (§4.3) | bounds its memory |

## 9. References

1. P. W. Anderson, *Localized Magnetic States in Metals*, Phys. Rev. **124**, 41 (1961).
2. A. Georges, G. Kotliar, W. Krauth, M. J. Rozenberg, *Dynamical mean-field theory of
   strongly correlated fermion systems*, Rev. Mod. Phys. **68**, 13 (1996).
3. G. Kotliar et al., *Electronic structure calculations with dynamical mean-field theory*,
   Rev. Mod. Phys. **78**, 865 (2006).
4. M. Caffarel and W. Krauth, *Exact diagonalization approach to correlated fermions in
   infinite dimensions*, Phys. Rev. Lett. **72**, 1545 (1994).
5. B. Huron, J. P. Malrieu, P. Rancurel, *Iterative perturbation calculations of ground and
   excited state energies from multiconfigurational zeroth-order wavefunctions*,
   J. Chem. Phys. **58**, 5745 (1973).
6. Y. Garniron et al., *Selected configuration interaction dressed by perturbation*,
   J. Chem. Phys. **149**, 064103 (2018).
7. P. S. Epstein, Phys. Rev. **28**, 695 (1926); R. K. Nesbet, Proc. R. Soc. A **230**, 312 (1955).
8. C. Lanczos, *An iteration method for the solution of the eigenvalue problem of linear
   differential and integral operators*, J. Res. Natl. Bur. Stand. **45**, 255 (1950).
9. G. H. Golub and R. Underwood, *The block Lanczos method for computing eigenvalues*, in
   *Mathematical Software III* (1977).
10. K. Wu and H. Simon, *Thick-restart Lanczos method for large symmetric eigenvalue
    problems*, SIAM J. Matrix Anal. Appl. **22**, 602 (2000).
11. D. C. Sorensen, *Implicit application of polynomial filters in a k-step Arnoldi method*,
    SIAM J. Matrix Anal. Appl. **13**, 357 (1992).
12. J. Baglama, D. Calvetti, L. Reichel, *IRBL: an implicitly restarted block-Lanczos method*
    (EA16), SIAM J. Sci. Comput. **24**, 1650 (2003).
13. C. C. Paige, *The computation of eigenvalues and eigenvectors of very large sparse
    matrices*, PhD thesis, University of London (1971).
14. H. D. Simon, *The Lanczos algorithm with partial reorthogonalization*,
    Math. Comp. **42**, 115 (1984).
15. B. N. Parlett and D. S. Scott, *The Lanczos algorithm with selective orthogonalization*,
    Math. Comp. **33**, 217 (1979).
16. R. Haydock, V. Heine, M. J. Kelly, *Electronic structure based on the local atomic
    environment for tight-binding bands*, J. Phys. C **5**, 2845 (1972); **8**, 2591 (1975).
17. E. Dagotto, *Correlated electrons in high-temperature superconductors*,
    Rev. Mod. Phys. **66**, 763 (1994).
18. E. Koch, *The Lanczos Method*, in *The LDA+DMFT approach to strongly correlated
    materials*, Jülich Autumn School lecture notes (2011).
19. J. K. Cullum and R. A. Willoughby, *Lanczos Algorithms for Large Symmetric Eigenvalue
    Computations* (Birkhäuser, 1985).
20. H. A. van der Vorst, *Bi-CGSTAB: a fast and smoothly converging variant of Bi-CG*,
    SIAM J. Sci. Stat. Comput. **13**, 631 (1992).
21. Y. Saad and M. H. Schultz, *GMRES: a generalized minimal residual algorithm*,
    SIAM J. Sci. Stat. Comput. **7**, 856 (1986).
22. A. Frommer, *BiCGStab(l) for families of shifted linear systems*,
    Computing **70**, 87 (2003).
23. A. Weiße, G. Wellein, A. Alvermann, H. Fehske, *The kernel polynomial method*,
    Rev. Mod. Phys. **78**, 275 (2006).
24. H. A. Kramers and W. Heisenberg, *Über die Streuung von Strahlung durch Atome*,
    Z. Phys. **31**, 681 (1925).
25. L. J. P. Ament et al., *Resonant inelastic x-ray scattering studies of elementary
    excitations*, Rev. Mod. Phys. **83**, 705 (2011).
26. F. de Groot and A. Kotani, *Core Level Spectroscopy of Solids* (CRC Press, 2008).
27. M. W. Haverkort, M. Zwierzycki, O. K. Andersen, *Multiplet ligand-field theory using
    Wannier orbitals*, Phys. Rev. B **85**, 165113 (2012).
28. F. B. Kugler, *Improved estimator for numerical renormalization group calculations of the
    self-energy*, Phys. Rev. B **105**, 245132 (2022).
29. A. Zacinskis et al., *Symmetric estimator for discrete self-energy of discrete many-body
    systems*, arXiv:2605.04974 (2026).
