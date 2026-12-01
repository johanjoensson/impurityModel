# Core-level spectroscopy straight from RSPt: core-valence Coulomb terms

Status: analysis and plan only, written 2026-11-25. Nothing measured, no library code written. Not scheduled.

## Context

When RSPt hands over a core+valence cluster (`run_impmod_cls`, `doc/rspt_spectroscopy_interface.md`),
its `u4` is the full tensor over both shells, not the Slater–Condon `F_cc/F_cv/G_cv` subset the
labelled spectra path builds. The worry: terms that move electrons between core and valence put
core-hole determinants into the ground state and into the first Krylov shell of every Green's
function, stretch the spectral range to 100 Ry or more, and bury the solver in amplitudes that sit
right at the convergence thresholds.

### What I found

**Which terms exist.** RSPt's `harmonic_u4_intra` (`green_harmonics.f90:464-529`) fills only
`l1+l2+l3+l4` even. For a dipole edge the core and valence `l` differ by one, so the number of core
indices is even: every single-electron term (`c†_c c†_v c_v c_v`, `c†_c c†_c c_c c_v`) vanishes by
parity. What survives beyond `F_cc, F_cv, G_cv` is **pair transfer only**, `c†_v c†_v c_c c_c` + h.c.
(ΔN_core = ±2), with radial integrals equal to `G^k(c,v)` (a few eV). A one-body core–valence element
in `h_dft` (ΔN_core = ±1) can appear only on a site without inversion.

**What the code does with them today.** Nothing stops them:
- `frozen_occupations` pins the core in the *seed* only (`groundstate.py:1318` docstring says so).
- Restrictions bound the *whole impurity* as one subset (`basis_restrictions.py:601-613`), so
  `core_imp=(1,0)` in `_shell_windows` is merged into a total window; `2p⁴dⁿ⁺²` is inside it.
- `_warn_frozen_leak` (`groundstate.py:1337`) prints a warning and carries on.

So the concern is real as the code stands: CIPSI would admit `2p⁴dⁿ⁺²` (amplitude ~G/2ε_c ≈ 3e-3,
weight ~1e-5, PT2 gain far above `e_pt2_tol = 1e-8`), every GF seed couples to sectors
~2ε_c ≈ 1700 eV (125 Ry) up for Ni 2p, and with the PT2 growth rule those rows compete at
`gf_pt2_tol`. Parity at least means the junk is all *above* the edge (N_core parity is conserved),
never below it.

**Verdict: feasible, by not solving that problem.** The pair-transfer terms shift levels by
~|G|²/(2ε_c), order 10 meV, well under the core-hole lifetime broadening; every multiplet code drops
them. Project `H` onto its N_core-conserving part before anything else sees it. Then N_core is an
exact conserved charge, the freeze is exact, the spectral range is the usual tens of eV, and no
threshold tuning is needed. A restriction window on the core shell would be the weaker alternative:
it keeps the terms in `H` (cost in every apply) and, without inversion, would still couple XAS final
states to the ground manifold 850 eV below.

## Plan

Commit series (each green on targeted tests; full `-n 1/2/3` gate once at the end).

### 0. Measure before building (scratch script, not committed)
Small labelled Ni 2p+3d model (few bath orbitals), `H_full = H_SC + pair-transfer`, the latter from
the existing `atomic_physics.getUop(lc, lc, lv, lv, G)` + h.c. Run XAS with `H_SC` and `H_full`
(core unfrozen windows as today) and record: GS energy shift, edge shift and max |ΔXAS| against the
broadening, GS/GF determinant counts, Lanczos blocks, wall time. This puts numbers on both halves of
the claim (error is small; cost is large). If the error is *not* small against the broadening, stop
and discuss a second-order (Schrieffer–Wolff) fold-in instead of step 1's plain drop.

### 1. `split_shell_conserving` — pure operator filter
`groundstate.py`, beside `frozen_shell_leak`, sharing one term classifier (ΔN on a set of orbitals =
creators − annihilators; order-independent, so it is safe on the normal-ordered `ManyBodyOperator`).
Returns `(kept, dropped)`; `frozen_shell_leak` becomes a summary of `dropped`. Unit tests:
`kept + dropped == H`; `kept` has zero leak; one-body core–valence terms land in `dropped`; an
operator without a core is returned unchanged.

### 2. Apply it in `calc_spectroscopy`
`spectroscopy.py:472`: after `_model_hamiltonian(model)`, resolve the core shell (lift the three-way
role resolution at `spectroscopy.py:341-346` into a helper so it can run before `spectra_layout`),
split, and continue with `kept` — so the block structure, symmetry discovery, the GS and every
technique (XAS/XPS/PES/RIXS all go through this one `hOp`) see the conserving operator.
- New `BasisOptions.conserve_core: bool = True` (`options.py`, with its `OptionSpec`); `False` keeps
  today's behaviour and the existing leak warning.
- One rank-0 line at `V_RESULT`: number of dropped terms, largest |coeff|, split into ΔN_core = ±1
  and ±2, and whether any is one-body. Replicated input, nothing collective.

### 3. Tests (`test/spectra/test_block_model_spectra.py`)
- Block model whose `u4` carries the pair-transfer terms, `conserve_core=True`: spectra equal the
  Slater–Condon model's.
- `conserve_core=False` on the same model: differs and warns (the equality above can fail).
- Inject-a-bug check: make the filter keep ΔN = ±2 and confirm the first test goes red.

### 4. Docs
`doc/rspt_spectroscopy_interface.md` (new section: which terms RSPt's `u4` carries, what is dropped,
the error estimate and step 0's numbers), `doc/basis_and_restrictions.md` (frozen-shell paragraph:
exact when `conserve_core` is on), `doc/configuration.md`/`input_format.md` for the option.

## Not in this plan
- Second-order fold-in of the dropped terms — only if step 0 says the plain drop is too coarse.
- Core-level position / core–valence double counting from RSPt, and the RSPt-side prerequisites
  (multi-set guard, set partition) — separate questions.

## Verification
- Step 0 numbers reported before step 1 is committed.
- Targeted: `mpiexec -n 2 python -m pytest --with-mpi src/impurityModel/test/spectra -k "block_model or shell_conserving"`.
- End of series: `mpiexec -n {1,2,3} python -m pytest --with-mpi`, `make check`.
