# ImpurityModel Architecture Overview

This document describes the architecture of the `impurityModel` codebase: the C++/Cython
kernels, the Python module layering, and the execution flow of a calculation.

## Cython Extensions (`src/cython/`)

The performance-critical operations are implemented in C++ and exposed to Python via
Cython. This allows high-performance manipulation of quantum many-body states and
operators.

### Key Classes
1. **`SlaterDeterminant`**
   - **Role:** Represents a many-body Slater determinant using 64-bit integer chunks to track spin-orbital occupations.
   - **Details:** Wraps `std::vector<uint64_t>`. Bit manipulation compactly represents fermion occupation numbers, allowing very fast application of creation/annihilation operators and comparison of basis states.

2. **`ManyBodyState`**
   - **Role:** Represents a quantum many-body state — or a shared-support block of `p` states sharing the same set of nonzero Slater determinants (e.g. the `p` columns of a Block Lanczos iteration) — as a superposition of Slater determinants.
   - **Details:** Wraps a custom C++ block container (`ManyBodyBlockState`, sorted-unique determinant keys with `p` amplitudes per row): `psi[det]` / `.get()` / `.items()` / `.values()` return length-`p` `Row` views. A single ordinary state is `p == 1`, not a distinct class or code path — the block storage is the only representation, and every boundary kernel (`apply`, inner products, MPI redistribution) is written block-native. This replaced an earlier two-class design (a `std::flat_map`-backed single-vector class alongside the block class); the flat class was fully retired in the `ManyBodyState`/`ManyBodyBlockState` unification campaign (see `doc/plans/manybodystate_block_unification.md`).

3. **`ManyBodyOperator`**
   - **Role:** Represents a many-body operator as creation/annihilation sequences with amplitudes.
   - **Details:** Maps tuples of integer-indexed creation/annihilation operators (e.g. $c^\dagger_i c_j$) to complex amplitudes. Its `__call__` (equivalently `apply()`) applies the operator to a `ManyBodyState`, returning a new `ManyBodyState` of the same width: the term loop, fermion sign and restriction check run once per (determinant, term), emitting all `p` columns with `p` fused multiply-adds — bit-for-bit identical to `p` independent single-column applies at cutoff 0, and with no measurable overhead at `p == 1` (see the unification campaign doc's Phase 7 step-4 perf check). The sparse operator-state product is heavily optimized in C++.
   - **Term keys:** a term is keyed by its process tuple in *product* (left-to-right) order, so `((i, 'c'), (j, 'a'))` is $c^\dagger_i c_j$. The empty tuple `()` keys the **constant** (identity) term — a constant is just the zero-length operator string, and needs no orbitals of its own. `ManyBodyOperator()` is the **zero** operator; the identity is `ManyBodyOperator.identity()`.
   - **Canonical form:** stored terms are always in canonical normal order — creations before annihilations, each group ascending in orbital, Pauli-vanishing terms dropped, terms equal up to ordering merged. Constructors and all algebra maintain this, so `to_dict()` reports the canonical strings rather than the terms as written (`{((0,'a'),(0,'c')): 1}` reads back as $1 - n_0$). Only `__setitem__` can break the invariant; `canonicalize()` restores it and `is_canonical()` reports it. This is what makes the algebra simplify: without it `A*B - B*A` would never cancel.

   - **Algebra:** `+`, `-`, unary `-`, scalar `*` and `/`, and a scalar on either side of `+`/`-` (so `z - hOp` is the resolvent shift). `A * B` — equivalently `A @ B` — is composition, `(A*B)(psi) == A(B(psi))`; `A ** n` is the n-fold product. `commutator(A, B)` and `anticommutator(A, B)` are available as module-level functions and as methods; both skip term pairs on disjoint orbitals exactly, which is what makes `[H, c_i]` cost a pass over the terms touching orbital `i` rather than `len(H)` products. Also `adjoint()`/`dagger()`, `is_hermitian()`, `hermitian_part()`, `prune(tol)`, `approx_equal(other, tol)`, `orbitals()` and `body_rank()`.

     Products cost `len(A) * len(B)` term pairs before cancellation, so compose small operators — squaring a full Hamiltonian is not tractable. The two-body observables are built this way: `observables.casimir_operator` ($J^2 = J_-J_+ + J_z^2 + J_z$), and `observables.spin_correlation_operator` ($\mathbf S_A\cdot\mathbf S_B$). Build them once and reuse across states.

   - **Occupation limits are an argument:** an operator holds none. `OccupationWindow(restrictions, weighted_restrictions)` says which determinants a calculation admits, never changes once made, and is passed with every `apply_block`, `diagonal`, `SplitPlan` and `DistributedSparseMatrix`. A `Basis` has its window as `basis.window`, and whatever works in the basis applies operators inside it; replace the window as a whole to change it. The moments of the Green's functions and the observables take none.

4. **MPI Utilities**
   - **Role:** Efficient parallelization across ranks.
   - **Details:** Functions like `pack_determinants_cy` and `pack_block_fused_cy`/`unpack_block_fused_cy` serialize `ManyBodyState` blocks into contiguous byte buffers for a single-round `Neighbor_alltoallv` via `mpi4py`. Determinants are hash-distributed: each Slater determinant is owned by rank `hash(sd) % size`, and no rank ever holds a full state vector.

### Block Lanczos: one step, two front ends

There is ONE block-Lanczos recurrence. `lanczos_step` and `_lanczos_loop`
(`_lanczos_step.pxi`, compiled into `BlockLanczosCore.pyx`) touch their blocks only through
the representation-dispatching primitives of `_block_ops.pxi` (`block_apply`, `block_inner`,
`block_add_scaled`, `block_tsqr`, ...), so the same code runs on `ManyBodyState` blocks and on
`ndarray` blocks. The two public front ends differ only in how they build the starting blocks,
the matvec and the Krylov store:

`block_lanczos()` (`BlockLanczosCore.pyx`) is the one
entry point: it picks the setup from the start block and runs the same `lanczos_step` loop.

- **`ManyBodyState` blocks** — sparse / hash-distributed.
  Operates on `ManyBodyState`/`ManyBodyOperator`; the Hamiltonian matrix is **never formed**;
  determinants are distributed by `hash(sd) % size`. Krylov store: `SparseKrylovDense`.
  Use for a large Hilbert space.
- **`ndarray` blocks** — array. Operates on
  ndarrays and a `DistributedSparseMatrix` (or a dense matrix, coerced at the entry);
  parallelism is by row block. Krylov store: `DenseKrylovStore`. BLAS-3 throughout, so it is
  fastest for small/dense sectors and for block size `p > 1`.

Reorthogonalization is the boolean `reort`: `False` (Green's functions) or `True` (ground state, TRLM,
`KrylovShiftedResolvent`). With `False` a step still projects against the previous two blocks
(`BlockLanczosCore.LOCAL_REORT`, on by default): the block recurrence does not keep consecutive blocks orthogonal by
itself. What the kernels guarantee is collected in `doc/lanczos_invariants.md`.

**`DistributedSparseMatrix`** (`ed/DistributedSparseMatrix.py`, scatter kernels in `SparseScatter.pyx`) is the one
sparse-matrix type of the codebase: this rank's columns of an operator `H` over a hash-distributed determinant set.
`K` is every determinant any admitted column's image has reached (hash-owned, append-only slots), `P ⊆ K` the admitted
set whose columns are stored; rows are packed `owner << bits | slot`, so the row partition need not equal the column
partition and nothing is renumbered when `K` grows. An element is its row and the number of its value in a table of the
different ones (`SparseScatter.ValueTable`; 2 bytes, or 4 beyond 65,536 values); the diagonal is an array of its own.
The Lanczos/eigensolver contract is `shape`, `nnz`,
`apply`/`exchange_plan` (the `P` rows), `diagonal`, `to_scipy`, `toarray`, `from_scipy`/`from_dense`/`coerce`
(keyless: `K = P`, rank-contiguous rows); `build_sparse_matrix(basis, op)` is the `keep_frontier=False` constructor
(`P H P`, P slots in the basis's key order). CIPSI keeps one `keep_frontier` matrix per `(H, restrictions)` across its
cycles and `set_p_keys` grows, truncates and renumbers it; the GF recurrence (`gf_recurrence.py`) grows it
incrementally. The exchange is `mpi_comm.MatvecExchangePlan` (`Neighbor_alltoallv`); one rank takes a plan-less path
through the same scatter kernel. With `MATVEC_DIRECT_READS` (on by default) the `P` rows are computed without sending
partial sums: the stored `P H P` is Hermitian, so row `j` is read off the stored column `j` (`SparseGather.h`), from
one copy per node of the input block (`node_shared.NodeSharedVector`). The `K` rows a growing basis needs have no
column to read. With `MATVEC_APPLY_PLAN` (on by default) they are computed from the operator, else scattered: a
`SplitPlan` of the admitted determinants, made once per epoch, and an exchange of finished rows
(`split_product.SplitProduct`). A growing unit then stores no columns until its basis is final (`plan_width`). The
same setting builds the stored columns from plans, a batch of determinants at a time, instead of applying the operator
to one after the other, and has a CIPSI selection round find its candidates with one (`split_product.rows_reached`),
without a matrix.

The restart logic (thick restart, locking, energy-window mode, result assembly) lives in `ed/trlm.py`
(`trlm`), on distributed dense blocks only.

### Block orthonormalization: `TSQR.pyx`

Every block-Krylov routine — both Lanczos kernels, the starting/restart block
normalizations, the TRLM restart block, `block_bicgstab` and `block_gmres` — factors its
tall-skinny block through one leaf module, `TSQR.pyx` (`impurityModel.ed.TSQR`). It computes
the triangular factor from the block itself (LAPACK `zgeqrf` over local row panels, a Givens
sweep over flat packed triangles to merge them, one `Allgather` to combine the ranks) and
then forms `Q = A R^{-1}` by back substitution, instead of going through the Gram matrix
`A^H A`, which squares the condition number. Consequences worth knowing:

- The global `R` is **bitwise identical on every rank** by construction (the same merges are
  replayed in rank order everywhere), which is what lets each rank decide the same deflated
  block width without a broadcast.
- Deflation is decided from true singular values; the contract callers see is `k > 0`
  (retained rank), `k == 0` (numerically zero block relative to a caller-supplied `scale` —
  invariant subspace), `k == -1` (non-finite factor — a *corrupted* recurrence, not a closed
  one).
- `TSQR.pyx` owns `EPS`, `DEFLATE_TOL` and `BREAKDOWN_TOL`;
  `BlockLanczosCore` imports them directly.
- `block_tsqr` (in `BlockLanczosCore.pyx`'s `_block_ops.pxi`) is the
  representation-dispatching entry point, so array, single-`ManyBodyState` and
  `list[ManyBodyState]` callers all run the same factorization.


### File organization (`.pxi` includes)

The large kernels are split into `.pxi` textual includes for readability (same compiled
modules; `setup.py` lists them in each Extension's `depends=` so edits trigger a recompile):

- `BlockLanczosCore.pyx` = tolerances, `Reort`, the block-tridiagonal eigensolvers +
  `_block_ops.pxi` (representation-dispatching block primitives, `DenseKrylovStore`) +
  `_lanczos_step.pxi` (`lanczos_step`, `_lanczos_loop`, the two front ends). `TSQR` is its only
  upstream dependency.
- `ManyBodyUtils.pyx` = `_slater_state.pxi` + `_operator.pxi` + `_split_apply.pxi` + `_key_index.pxi`
  (`KeyIndex`: determinants numbered in the order in which they come, `KeyIndex.h`) + `_mpi_pack.pxi` +
  `_krylov_store.pxi` (`SparseKrylovDense`) + `_block_state.pxi` (`ManyBodyState`).

### Two ways to apply an operator

`ManyBodyOperator.apply_block` takes one block, finds every determinant it leads to, and forgets everything it worked
out. `SplitPlan` (`SplitApply.cpp`) is for many determinants, the more so if they are multiplied more than once: which
rows the operator connects, with which sign and coefficient, and which rank owns each row of the output are worked out
once, and a product then only adds up amplitudes. The plan is small because a determinant is split into its leading
orbitals (the impurity) and the rest (the bath): the interaction is worked out once per distinct impurity
configuration, and a hop takes 8 bytes per pair of rows it connects. `SplitPlan.columns` writes the same contributions
out as matrix elements, and `split_diagonal` gets `<D|H|D>` from the same split. Both ways apply the operator's
restrictions to every row of the output.

## Python Codebase (`src/impurityModel/ed/`)

The Python modules are layered; a module only imports from layers below it, and the
CLIs sit strictly on top. **Physics/operator-algebra modules never import solvers.**

```
Layer 0: average, utils, config, polarization, product_state_representation, op_parser,
         h0_format, mpi_comm, node_shared, node_memory, paged_array, split_product, solver_trace, stage_timer,
         dc_record, ManyBodyUtils (Cython)
Layer 1: operator_algebra, dc_search
Layer 2: atomic_physics, lie_algebra, symmetries, block_structure,
         transition_operators
Layer 3: observables, observable_reports, spin_pairs, label_symmetries, dc_reference
Layer 4: manybody_basis (+ basis_generation, basis_restrictions,
         basis_transcription, basis_split), solver_basis
Layer 5: gf_primitives, gf_convergence, gf_shift_recycling, gf_units, gf_solvers,
         greens_function, spectra, spectra_techniques, rixs,
         cg, trlm, eigensolvers, cipsi_budget, cipsi_solver, seed_sectors, thermal_union, sector_certify, sector_solver, gs_report,
         groundstate, sector_search, gs_ensemble, gs_stage, gs_problem,
         hartree_fock, hamiltonian_io, gf_diagnostics,
         gs_statistics, dc_static, dc_sector_context, dc_peak, dc_gap, dc_occupation, sigma, model
Layer 6: drivers: spectroscopy, selfenergy, susceptibility
Layer 7: CLIs: scripts/cli (umbrella), scripts/{run_cmd,selfenergy,susceptibility},
         scripts/{plot_spectra,plot_RIXS}; entry points impurityModel / python -m impurityModel
```

`model.py` is the single construction point for the *physics* of a problem (the `ImpurityModel`
dataclass plus the `Meshes`/`BasisOptions`/`SolverOptions` option groups and the per-spectrum `PESOptions`/`XPSOptions`/`XASOptions`/`RIXSOptions`/`NIXSOptions`). It
imports only `atomic_physics`/`operator_algebra`/`hamiltonian_io`, so it sits below the drivers
and is what both the CLIs and embedded callers (the RSPt interface) build to pass into a driver.
`impurityModel.api` re-exports it together with `calc_selfenergy`, the two-stage entries (`solve_valence_ground_state`, `selfenergy_from_ground_state`, `solve_spectroscopy_ground_state`, `spectroscopy_from_ground_state`) and the save helpers.

### Foundations (Layer 0–2)
- **`average.py`** — thermal averaging (`thermal_average_scale_indep`, `ThermalEnsemble`, `energy_cut`, `k_B`).
- **`utils.py`** — small numerics/printing helpers (`rotate_matrix`, `matrix_print`, …).
- **`config.py`** — the central registry of the `GF_*` environment-variable tuning knobs: one `Knob` declaration per knob (name, type, default, clamp, rationale), a lazy `.get()` accessor, and `dump()` (which generates `doc/configuration.md`). Every solver/spectra module reads its knobs through this, so a default lives in exactly one place. Depends on nothing.
- **`product_state_representation.py`** — conversions between bit/bytes/tuple/string encodings of product states.
- **`op_parser.py`** — parsing of operator files for the CLIs.
- **`mpi_comm.py`** — the MPI communication primitives: sparse graph-alltoall of determinants and states; `MatvecExchangePlan`, the sparse reduce-scatter the array-path matvec kernels run under `GS_MATVEC_EXCHANGE=graph` (neighbourhood read from the CSR row pointers, one `Neighbor_alltoallv` per column round, fixed-order accumulation).
- **`node_shared.py`** — one copy per node of a block vector whose rows are spread over the ranks (`NodeSharedVector`): every rank of the node maps the same memory (`/dev/shm`, freed with the last reference, no collective free), writes its own rows and reads the others'; rows from other nodes arrive once per node (`mpi_comm.NodeGroup`).
- **`node_memory.py`** — how much memory a stage may use and what the ranks hold of it: `settle_memory_limit` reads what is free on each node when the stage starts and gives every rank the same part of it as a `MemoryLimit`, whose `room` and `fits` answer for all ranks alike (collective). A node's ranks are judged by their mean, shared memory is counted once for the node, and the node with the least left decides. It also prints the messages about memory, each once per calculation (`emit_memory_warning`), and measures what a step took (`measured_phase`). Knows nothing of determinants.
- **`memory_estimate.py`** — what a basis of some size is *expected* to need: the prices per determinant of the ground state's steps (`estimate_gs_peak_bytes`), of the Green's functions' seeds (`estimate_seeds_bytes`) and of a unit's matrix (`matrix_need_bytes`), and the workload numbers they take (`GsConnectivity`). Pure arithmetic.
- **`cap_policy.py`** — the determinant caps: what a user may write (`parse_truncation_threshold`), the automatic ground-state cap (`suggest_gs_truncation_threshold`, from the free memory and the prices), and who decided (`CapPolicy`, settled once per calculation by `resolve_cap_policy`). `python -m impurityModel.ed.cap_policy` shows the memory and the cap on a machine. `gs_connectivity.py` measures the workload numbers on the calculation's own operator.
- **`paged_array.py`** — large arrays with a memory mapping of their own, which hand part of it back while they are in use (`paged_zeros`, `give_back`); `ndarray.resize` gives nothing back when the array lies in a hole of the heap.
- **`solver_trace.py`** — opt-in accounting of where a solve spends its wall clock: `tracing()` opens a collection block, `timed(kind)` / `note(kind)` record events, `labelled(**fields)` tags everything recorded underneath (which is how a sector solve three frames deep knows which trial `mu` it belongs to). Imports nothing from the package, so any layer may write into it — `groundstate.solve_sector` records the build/expand/eigensolve split of one sector solve, the DC criteria record one `dc_evaluation` per trial shift. Every hook is a single `is None` test when no block is open, so the production path pays nothing. Kinds **nest**, so summing across them double-counts. Traces are rank-local and issue no collective; a caller wanting a cross-rank comparison reduces the count itself, having first broadcast the decision to trace.
- **`polarization.py`** — numpy-only polarization vectors and tensor contractions (`contract_spectra_tensor`, `contract_rixs_tensor`, dichroism/isotropic helpers) that turn the tensor quantities `spectra.py` computes into polarization-resolved intensities; used both by `spectra.py`'s projector code paths and by the `plot_spectra`/`plot_RIXS` CLIs as a post-processing step, so no MPI or solver imports.
- **`operator_algebra.py`** — algebra on second-quantized operator dicts (`addOps`, `daggerOp`, `combineOp`, …) and the `(l, s, m)` label ↔ flat-index conversions (`c2i`, `i2c`). These serve the *pre-conversion* path only: operators keyed by `(l, s, m)` labels cannot be `ManyBodyOperator`s, which need integer orbital indices. Once an operator is integer-indexed, use the `ManyBodyOperator` algebra instead. Note `combineOp` is a single-particle *matrix* product, not `ManyBodyOperator.__mul__`.
- **`atomic_physics.py`** — single-shell atomic physics: Slater–Condon Coulomb integrals (`getU*`), spin-orbit coupling (`getSOCop`), Zeeman field (`gethHfieldop`), spherical↔cubic transforms, the MLFT double-counting correction (`dc_MLFT`), and the average Coulomb repulsion/exchange extractor (`uj_from_u4`) the `dc_static` FLL/AMF schemes derive `U`/`J` from.
- **`eigensolvers.py`** — the low-energy spectrum, requested as one of two manifolds: `Lowest` (one converged pair, no claim about degeneracy: `solve_lowest`; the occupation walk and every double-counting sector energy) or `Within(max_energy)` (`Within.thermal(tau)`; the production thermal ground state). `solve_window` (every eigenstate within an energy window, certified complete, from window-mode TRLM; the degeneracy need not be known beforehand) above `dense_cutoff`, and the dense `eigensystem` driver below it.
- **`lie_algebra.py`** — the *algebraic half* of the symmetry machinery: an operator as tensors and back (`extract_tensors`, `tensors_to_operator`, `rotate_two_body`), the one-body symmetries of a Hamiltonian (the null space of the commutator), joint diagonalization, and `component_symmetry_reduction`, which finds the independent components of a set of transition operators. Depends only on `ManyBodyUtils`.
- **`symmetries.py`** — the consumer half built on `lie_algebra`: conserved-charge classification, occupation-window restrictions (`S_z`-weighted and frozen-shell flavors), impurity/bath occupation classification, and the impurity/Green's-function block structures used to deduplicate and sectorize GF/RIXS solves (`group_orbitals_by_blocks` places a bath site with no direct impurity coupling by its strongest hopping path, `_nearest_impurity_orbital`, and merges impurity groups that share a bath component).
- **`block_structure.py`** — the `BlockStructure` type: detection of identical/transposed/particle-hole-related orbital blocks and matrix↔block conversions.
- **`transition_operators.py`** — pure second-quantized transition-operator builders for the spectroscopy drivers: dipole (`dipole_operator(s)`, `daggered_dipole_operators`), the plane-wave NIXS operator (`nixs_operator(s)`), the bare photo-emission/inverse-photo-emission ladder operators (`get{,Inverse}PhotoEmissionOperators`), and the `sph_harm` helper. Depends only on `atomic_physics` and `operator_algebra`; `spectra.py` builds its transition operators through these.
- **`dc_search.py`** — `_solve_dc_shift`, the root find all three ED double-counting criteria share, over the uniform shift `dc(mu) = dc_guess + mu * I`. It knows nothing about what the observable is, so it carries no ED machinery and imports no solver -- only `config` and `solver_trace` (Layer 0). **What is monotone is the charge sector, not the residual**: on a fixed space `E_N(mu) = E_N(0) - mu*n_N` is affine, so the winning sector is the argmin of a family of lines and hence a non-decreasing step function of `mu`. Stage A steps one-sidedly on that integer to find a point in the nominal sector; Stage B solves the criterion inside it, where the charge state is fixed and the residual is smooth with a known sign of slope (safeguarded secant + `_refine_bracket`, Newton-seeded when the caller vouches for a slope). The bidirectional geometric scan the search used to do came from the opposite premise and spent half its evaluations on the side no root could lie on; it survives only as a fallback after the informed direction fails. The residual -- the value of a *collective* observable, replicated only to roundoff -- is **broadcast once, in one place**, together with the sector, because every branch it gates decides whether the next collective call happens. An unreachable sector propagates as `None` ("the criterion is undefined here"), never as a finite penalty that could flip a sign and manufacture a bracket. Also the search's cost accounting (`_report_dc_trace`, the `DC_DIAGNOSTICS` knob): the per-`mu` build/expand/eigensolve split, and `_dc_chi`, the slope that converts a residual into an error on the answer (`delta_mu = tol / chi`), measured only over an evaluated pair that *straddles the returned mu*, is wider than the search's own bracket resolution, and stays inside one charge sector.
- **`dc_record.py`** — the single delimited `key = value` block every criterion emits on rank 0, searches and closed forms alike (`recording()` is a context manager that times the call and emits from a `finally`, so a search that raises `DoubleCountingUnreachable` still records how far it got). Unconditional -- not gated on `verbosity`, because the double counting *is* the answer of the call -- and a **closed vocabulary**: `_solve_dc_shift`'s internal report is projected through an explicit key list (`project_search_report`), so working state cannot leak into, and then silently change, a published format. `dc_levels()` reports `Tr(dc)` and `Tr(dc)/n_imp` separately (the literature's single eV number is the per-orbital level, and that distinction is a factor of `n_imp` in any comparison against a published value) and `dc_spread()` reports the diagonal's peak-to-peak, present only when the `dc` is *not* uniform -- `sigma_inf` is the scheme whose whole content is the orbital dependence an average destroys. The emit runs inside a `try`, because a diagnostic printed from a `finally` must never replace the exception it exists to document. Imports `numpy` and `mpi4py` only -- nothing from the package, so it is a Layer 0 leaf like `solver_trace` -- and issues no collective (the rank-0 gate is on printing alone).

### Observables (Layer 3)
- **`observables.py`** — occupations and angular-momentum expectation values from single-particle density matrices in the spherical basis, many-body spin/orbital/Casimir operator builders, and (thermally averaged) expectation-value reporting for degenerate manifolds.
- **`observable_reports.py`** — the `compute_*` summaries and `print_*` tables built on `observables` (correlation/screening diagnostics, magnetic and energy decompositions, state summary, thermal tables). Split out of `observables.py`; it imports downward from it.
- **`spin_pairs.py`** — `spin_layout`: the `(down, up)` spin-orbital pairing of impurity and bath, resolved once per run (`SolverBasis.spin_layout`) and graded `su2` / `collinear` / `sz_only` / `none` on the full Hamiltonian. Used by the sector certification (`sector_solver`, `label_symmetries`), the ground-state report, the susceptibility driver and the CIPSI closure generators.
- **`dc_reference.py`** — the DFT reference filling every double-counting scheme measures against: the Fermi occupation (`_noninteracting_impurity_occupation`) and density matrix (`_noninteracting_impurity_rho`) of the **raw** `h0`. `model.h0` is the KS/DFT Hamiltonian of the `h0 - dc + U` contract, so its raw filling *is* the DFT occupation; filling `h0 - dc` instead sinks the impurity levels below E_F and saturates the reference at the full shell (NiO: `n0` pinned at 10 instead of ~8.6 for a ~4 Ry dc). Because the reference is a property of the *discretized* bath it saturates whenever the fit places no impurity weight across E_F, which for FLL is an O(1)-electron, several-eV error made silently -- so the saturation check lives here, with the reference, and every scheme that defaults to it routes through `_warn_if_reference_saturated`. Deterministic NumPy on the replicated `h0`, depending only on `lie_algebra` and `ManyBodyUtils`: no MPI collective, identical on every rank.

### The many-body basis (Layer 4)
- **`manybody_basis.py`** — the `Basis` class: the distributed set of Slater determinants and its MPI bookkeeping. Storage/lookup (rank-local sorted determinant list, state → global-index dict, hash-routed distributed lookups), `redistribute_psis`, operator-driven `expand`, and lifecycle (`clone`, `copy`, `clear`, `free_comm`).
- **`basis_generation.py`** — `SpinOrbitals` (which orbitals are impurity, valence and conduction bath) and the enumeration of the seed determinants of an impurity occupation. No MPI.
- **`basis_restrictions.py`** — occupation-restriction construction: effective (observed) restrictions of the current basis, chain-window ground-state restrictions and the effective excitation bounds observed on a converged ground state, and widened restrictions for excited/spectral sectors (the chain windows, reported as `ChainZone` records through `format_chain_zones`). Contains collectives; call from all ranks.
- **`basis_transcription.py`** — transcription between the distributed basis and dense/sparse linear algebra: wavefunction vectors (`build_vector`, `build_state`, …), operator matrices (`build_sparse_matrix`, `build_dense_matrix`). Also the determinant-key Bloom filters an apply can take as `keep=` when its output is read only on a known set (`comm_support_filter`/`support_filter` over states' supports, `basis_filter` over a whole basis; collective on a distributed basis, no false negatives).
- **`density_matrices.py`** — single-particle density matrices of many-body states. `build_density_matrices` routes `(d-k, k, amplitude)` entries to the owner of the (N-1)-determinant in hash-bucket rounds and forms `rho = A^T conj(A)` from a sparse matrix per state (nothing dense over a union support); `occupations` is the communication-free diagonal `<n_i>`, used by the DC search and the restriction updates.
- **`basis_split.py`** — adaptive splitting of a `Basis` over MPI colors (`split_basis_and_redistribute_psi`) with the pure packing math in `_pack_units`; the distribution backbone of `gf_units.run_units_distributed`.
- **`solver_basis.py`** — `prepare_solver_basis`: assembles the interacting Hamiltonian `h0 - dc + U(u4)`, does not rotate it (the self-energy path solves in the basis the caller supplies; choosing that basis is the caller's job), and derives the bath valence/conduction split, GF block structure, and per-group impurity orbital grouping/occupation from it (`SolverBasis`). It imports no solver, so it sits below every one of its callers (`groundstate`, `cipsi_solver`, `dc_sector_context` in Layer 5; `selfenergy`, `susceptibility` in Layer 6) rather than being reached through any of them. Split out of `selfenergy.py` (which keeps a re-export shim for its old private names).

### Solvers and spectra (Layer 5)
- **`groundstate.py`** — one charge sector: `SectorModel` holds what all sector solves of a calculation share (the Hamiltonian, the orbitals, the communicator, the accuracy, the cap), `solve_sector(model, N0, manifold)` is the one sector body, for a `Lowest` or `Within` manifold, and `calc_energy` reduces it to an energy.
- **`sector_search.py`** — which charge sector is lowest: `find_ground_state_sector(model, N0)` starts at a Hartree-Fock occupation and descends one electron at a time. Every trial is a `Lowest` solve through `calc_energy`; only numbers are kept (`SectorSearch`, one `SectorRecord` per sector). Observables and the printed report live in **`gs_report.py`**: the ground-state stage (`gs_stage`) measures each member while its states are alive (`measure_member`: only small replicated per-state results are kept, as a record-and-replay tape), keeps the member's redistributed width-1 `states` (the only copy of them), and `finalize_members` replays the tapes into one report. Output order: a `[N_imp=x] ground state solved` line per member while running, then the ground-state report (`gs_report_model.py` builds the `GroundStateReport` model, `gs_report_render.py` renders the `-v` summary; `ReportFiles` writes `ground_state-<label>.txt/.json`); whatever runs on the ground state prints after it. If a member fails, a `PARTIAL GROUND-STATE REPORT` over the members measured so far is printed (no collectives, no report files) before the exception propagates.
- **`gs_stage.py`** — the ground-state stage, the first of a calculation's two stages: `solve_ground_state_stage(GroundStateProblem)` runs the ensemble to completion, prints the report, writes the report files and returns a `GroundStateResult` holding every member (`GroundStateMember`: its thermal states on its own basis, `es`/`es_ref`, the sharpening manifolds, visit and realised index, realised `e0`/`z`/`c_s`), the union energies, the density matrices and the report data. Nothing of the search (handoff certificates, measurement tapes) outlives it. `GroundStateResult.release(member)` drops a member's states and basis once the consumer is done with it (rank-local, no collective; a later read raises `ReleasedMemberError` naming who released it). `GroundStateProblem` is the Hamiltonian, an `OrbitalLayout`, the `GroundStateSpec`, the amplitude floor and the communicator, plus a driver `context` the stage does not read. Imports `groundstate`, `gs_ensemble`, `gs_report`.
- **`gs_problem.py`** — the valence ground state every valence driver solves: `build_valence_problem(sb, basis, solver, ...)` (spec, layout and seed window from a `SolverBasis`) and `solve_valence_ground_state(model, basis, solver, *, comm, ...)` (solver basis via `solver_basis.solver_basis_for`, cap via `resolve_cap_policy`, then the stage; the result's `problem.context` is a `ValenceContext` carrying the solver basis, the options and the cap's memory log to the second stage). Sits on `gs_stage`, `solver_basis`, `memory_estimate`.
- **`restart.py`** — continues a stopped calculation: `RestartFolder` keeps the double counting, the ground state (each rank writes its own determinants and amplitudes) and every finished Green's-function unit (`FinishedUnits`, written by the root of the group that solved it). A part is stored with its *facts*, everything its result depends on, and used only while they are all unchanged; units are also tied to the stored ground state they were computed from. The number of ranks may change in between: determinants and amplitudes are sent to their new owners when they are read. A part that cannot be read or written costs a warning. Only the command line makes one (`restart-<calculation>-<cluster>` beside the results, deleted at the end); the solvers take it as an argument.
- **`gs_ensemble.py`** — the charge-sector ensemble: `solve_charge_sector_ensemble` runs the sector walk, then `solve_member` once per member, which solves the sector afresh from its seed basis for `Within.thermal(tau)`; each member's thermal eigenpairs go to `visitor.visit(member, state)` after its solver is dropped, so the peak memory is one member. Also `MemberState`, `member_refusal` and the truncation roll-up. The ground-state stage and the double-counting criteria both go through it. (The tests' one-call entries on top of it, `calc_gs` and `solve_ground_state`, are in `test/support/ground_state.py`.)
- **`cipsi_solver.py`** — selected-CI (CIPSI) iterative basis expansion; **`cipsi_budget.py`** holds its memory checks and fixed-budget refinement (`MemoryGuard`, `StepPrices`, `CapRefiner`).
- **`sector_solver.py`** — certified fixed-N sector solves. A CIPSI expansion never leaves the symmetry class of its reference, and the seed's lowest state is in the wrong class whenever hybridization reorders the multiplets (every NiO 10-bath sector d5-d9). `certification_plan` detects the labels that are exact on determinants (`S_z` when conserved, the occupation parities of `symmetries.conserved_parities`; only the smallest `|S_z|` under SU(2)) and partitions each label's seed into soft classes (`seed_sectors.seed_class_plan`); `certify_sector` expands every class, held by `seed_sectors.ClassPenalty`, and the lowest unpenalized energy wins. `SectorPlanStore` lets a search over the double-counting shift certify each sector once and, at other shifts, expand only the classes its Hellmann-Feynman tangents say can still win. No symmetry is assumed. Called from `groundstate.solve_sector`; never imports `groundstate`.
- **`sector_certify.py`** / **`thermal_union.py`** — split out of `sector_solver.py`: the certification plan and `certify_sector` with its bound/error helpers; and `add_classes`, which grows the seed by the whole symmetry orbits of the classes inside the thermal window (`KeptClass`), every class cut to the same share where they do not fit the cap. `sector_solver` (`solve_certified`) imports downward from both.
- **`seed_sectors.py`** — the symmetry classes of a seed basis, found without knowing the group: a generic combination of `P H P` and `P H Q H P` on the seed, joined where they couple; plus the class penalty `lambda Pi_other` and the class-weight check.
- **`orbits.py`** — symmetry orbits of determinants (the Hamiltonian's symmetry group acting on occupation patterns, closed under spin arrangements when a spin layout is given). `Within` expansions select and truncate by whole orbits so the ground state keeps every Hamiltonian symmetry; `Lowest` solves do not use it. `Orbits.notes` records every degradation (group over `GROUP_CAP`, unpaired orbitals, an orbit cut at `ORBIT_CAP`); `groundstate._orbits_for` prints each once.
- **`sector_ensemble.py`** — the `mixed_valence` switch (a bool; `off` is an ensemble of the walk's winner alone via `winner_plan`) and the charge-sector ensemble plan: `plan_ensemble` decides which sectors are members of the grand-canonical thermal ensemble (weights `Z_s exp(-(e0_s - e0)/tau)`), `weight_interval` gives the interval of `<N>` (exact vertex scan) that the cap-bound and uncertified members widen; admission is by energy alone. Consumed by `gs_ensemble.solve_charge_sector_ensemble`, whose visitors are the ground-state stage's measuring visitor and the `dc_occupation` criterion's.
- **`degeneracy.py`** — degenerate-manifold bookkeeping for the ground-state window (multiplet detection and the completeness probe behind `manifold_check`).
- **`hartree_fock.py`** — mean-field occupation seeding for the basis generation.
- **`gf_primitives.py`** — the GF building blocks the kernels share (it imports no GF sibling): QR/state-vector plumbing (`build_qr`, `_distributed_seed_qr`), the block-tridiagonal continued fraction (`calc_G`, `_block_cf_inverse`, `calc_thermally_averaged_G`), the `SupportPolicy` (the one place that decides which determinants may carry amplitude, via `admit_seed`/`transport`/`decide`, see `doc/gf_support_pipeline.md`; it caps at `truncation_threshold`, optionally prunes by importance, for the ManyBodyState kernels (`gf_recurrence` runs the same decisions, extracted as `SupportDecisions`, over dense frontier rows)), and the frozen-support pieces: `FrozenColumnMatvec` (the `P H P` column operator's matvec, its exchange plan held only inside `session()`), `block_to_local_dense`/`local_dense_to_block` (a block's rows on a frozen basis and back) and `boundary_residual` (what a frozen solve left outside `P` above the cutoff, broadcast so every rank compares the same bits). Imports nothing from the other two below or from `greens_function`.
- **`gf_convergence.py`** — the runtime block-Lanczos convergence monitor (`_make_gf_convergence_monitor`) and its post-hoc counterpart (`_lanczos_convergence_summary`), plus the shared frequency-mesh helpers. Depends only on `gf_primitives`.
- **`gf_shift_recycling.py`** — `SectorResolventCache` (dense spectral cache over a closed H-sector) and `KrylovShiftedResolvent` (one distributed block-Lanczos recurrence serving every shift of a fixed right-hand side): the two tiers ahead of the per-point BiCGSTAB/GMRES fallback in the RIXS R1 solver chain. Depends only on `gf_primitives`.
- **`gf_units.py`** — the GF *distribution engine*: enumerate the independent GF work units a spectrum needs (`enumerate_gf_units`, `GFUnit`), weight their relative cost (`unit_cost_weights`), and drive them across a color-split communicator with per-unit basis rebuild + seed redistribution (`run_units_distributed`). Depends on `basis_split` and `node_memory`, and on `gf_recurrence` for the price of a unit, which decides how many run side by side; the resolvent kernels are handed to it.
- **`gf_recurrence.py`** — the Lanczos GF's growth and frozen recurrence on a discovered-key matrix (`DistributedSparseMatrix`, K ⊇ P): `block_Green`, one loop whose products come from an operator plan over K while the basis grows and from the stored `P H P` once it is final, the support decisions of `gf_primitives.SupportDecisions`, a pruned growth restarted from the seeds on its final `P`. Measurements: `doc/plans/gf_relevant_support.md`.
- **`gf_refinement.py`** — swap refinement of a capped Lanczos unit (`refine_frozen_unit`): scores the retained and the discovered determinants on the discovered matrix (`importance_scores`), swaps the least important retained for the most important discovered at the fixed cap, then reruns the recurrence on the final support. On by default (`gf_refine_rounds`). Depends on `gf_recurrence`/`gf_primitives`/`gf_convergence`.
- **`gf_solvers.py`** — the per-frequency solves of RIXS's intermediate states: `solve_shifted_block` (BiCGSTAB with GMRES fallback) and the same on a frozen support with its stored matrix (`_FrozenShiftedSystem`). Depends on `gf_primitives` and the BiCGSTAB/GMRES kernels; does not import `gf_units` or `greens_function`.
- **`greens_function.py`** — interacting Green's functions via block Lanczos continued fractions: the top-level drivers (`get_Greens_function` = plan -> solve -> assemble: `_gf_lanczos_plan` builds a `GFPlan`, `_gf_solve_units` solves all or a subset of its units, `_gf_assemble` builds G and the report; `calc_Greens_function_with_offdiag`) and assembly (`build_full_greens_function`, `save_Greens_function`), built on the `gf_units` distribution engine and `gf_recurrence.block_Green`. Still re-exports the `gf_primitives`/`gf_convergence`/`gf_shift_recycling` symbols that other modules/tests reach via `greens_function.X` / `gf.X`.
- **`spectra_techniques.py`** — one function per spectrum (`pes_spectrum`, `xps_spectrum`, `nixs_spectrum`, `xas_spectrum`, `rixs_spectrum`), each taking a `SpectraTarget` (one ground-state member: operator, states, basis, cutoffs, `ShellLayout`) and its option class and returning its datasets; `ordered_requests`/`run_techniques` run a request list in the fixed order PES, XPS, NIXS, XAS, RIXS; `merge_spectra_datasets` weights ensemble members. The transition operators come from a provider with one interface: `LabelledOperators` (an `(l, s, m)` model, through `c2i`) or `IndexedOperators` (a block model: flat indices, `T_input = R_valence D R_core^†`, or a caller-supplied `(3, n, n)` dipole).
- **`spectra.py`** — the XAS/XPS/PS/NIXS kernels on top of `greens_function` (`calc_spectra`, `calc_spectra_tensor`). PS/XPS/NIXS and the projector-driven XAS path return per-operator spectra directly; the default (unprojected) XAS path returns the polarization *tensor* (`calc_spectra_tensor`) rather than a polarization-contracted spectrum -- the XAS technique function stores the tensor as-is (`spectra.h5`: `XAS/tensor`), and `polarization.py` contracts it with concrete polarizations as a cheap post-processing step. Re-exports `rixs.calc_map`/`calc_tensor_map` so the technique functions and existing `spectra.getRIXSmap_*` callers reach them unchanged.
- **`rixs.py`** — the RIXS (resonant inelastic x-ray scattering) map half, split out of `spectra.py`: incoming-energy work-unit sizing, the greedy adaptive incoming-energy sampler, the per-tier R1 solver chain (`_R1SolverChain`), the flat-unit distribution driver `_rixs_map_flat`, and the two public drivers `calc_map` (per-polarization) / `calc_tensor_map` (Kramers-Heisenberg tensor stored under `spectra.h5:RIXS/tensor`). Sits on `greens_function` like `spectra.py`.
- **`gf_diagnostics.py`** — convergence/consistency diagnostics for computed Green's functions, and the per-unit `UnitRecord` (block, side, states, weights, support, cap/guard flags) the diagnostics rows, the max-basis table and the self-energy attribution all read.
- **`gs_statistics.py`** — ground-state statistics computation and printing; **`gs_report_model.py`** / **`gs_report_render.py`** — the report data model (`OrbitalNaming`, manifolds, JSON schema 4) and its compact renderer.
- **`hamiltonian_io.py`** — construction and file I/O of the **labelled** `(l,s,m)`/`(l,b)` impurity Hamiltonian: readers for the pickled operator dict, the `.dat` operator-*term list* (via `op_parser`; it is not a dense matrix) and the `.json` crystal-field parameters, plus the builders combining h0 with SOC, magnetic field, Coulomb, and double counting. The flat single-index `.h0` interchange format is read by `h0_format.py` and relabelled into `(l,s,m)`/`(l,b)` here (`flat_h0_to_labelled`) -- valid only when the header guarantees `basis: "spherical"` and `spin_ordering: "down_first"` (each checked, each raises otherwise), because `i2c` on a single-shell `nBaths` dict is the exact inverse of the flat layout precisely under those two guarantees.
- **`h0_format.py`** — reader/writer for the `.h0` format written by `rspt2spectra`'s `build_h0` (spec: `doc/h0_file_format.md`): a JSON header plus flat `i j re im` terms, with the impurity block first. Flat single-particle indices, *not* the `(l,s,m)` labels `hamiltonian_io` reads and `c2i` remaps — the two orderings differ, so reading one as the other is silently wrong rather than an error; `hamiltonian_io.flat_h0_to_labelled` is the one sanctioned crossing, gated on the header. numpy + stdlib only, no MPI, so the reader is rank-invariant by construction. `model.load_model` is the single dispatch point over both families, for all three drivers (`spectra` included, via `ImpurityModel.from_shells`).
- **`dc_static.py`** — the closed-form schemes, each evaluated at `dc_reference`'s filling unless the caller supplies one: `fll_dc` (Fully Localized Limit), `amf_dc` (Around Mean Field), `sigma_inf_dc` (K. Held's `Sigma(infinity)`, the full static Hartree-Fock self-energy matrix at the actual density matrix, `sigma.get_Sigma_static`) and `nominal_dc` (FLL at the nominal integer occupation, which cannot inherit the reference filling's bath-discretization sensitivity). No ED solve and no MPI collective. Each emits a `dc_record` block of its own, `status = closed_form`; `nominal_dc` reuses FLL's formula through a private helper precisely so it emits *one* record, naming itself. `atomic_physics.uj_from_u4` derives the average Coulomb repulsion/exchange FLL and AMF need from `model.u4`.
- **`dc_sector_context.py`** / **`dc_peak.py`** / **`dc_gap.py`** / **`dc_occupation.py`** — the ED-based criteria built on that search (`dc_sector_context` holds the shared setup and the module-level rationale, the other three one criterion each): `fixed_peak_dc` pins a spectral peak (the sector-energy difference `E[N+1] - E[N]`, or `E[N] - E[N-1]` for a removal peak), `fixed_gap_dc` pins the midpoint of the two, `(E[N+1] - E[N-1])/2`, after Karolak et al. (arXiv:1004.4569), where the occupation criterion is flat and so determines nothing — note those are *total-cluster* charge sectors with no impurity projection, so the edges can be bath levels; the record's `delta_sum` reports how much of the transferred charge actually reached the impurity and warns when it is small; `fixed_occupation_dc` pins the impurity occupation, and with no explicit target pins it to `dc_reference`'s DFT occupation -- the criterion for CSC DFT+DMFT of wide-window p-d models, where only the d electrons enter the ED solve but the p electrons sit inside the DFT window. The peak and gap criteria share `_SectorContext` (in `dc_sector_context`), so the setup, the centre-sector walk and the fixed-sector solves have one definition between them. At every trial shift all three determine the ground-state sector the *identical* way the ground-state stage does (`find_ground_state_sector`'s HF-seed-then-walk search, not a search pinned at the input occupation): a dc measured on a different sector than the one `calc_selfenergy` later finds locks the downstream calculation onto the wrong charge state, which is worse than not fixing anything. Memory-limited like `calc_selfenergy` -- a `None` `truncation_threshold` derives the determinant cap from available per-rank memory through the same resolver every driver uses (`cap_policy.resolve_cap_policy`, ground-state-only sizing at the safety fraction of a whole ground state, because the three sector solves run one after another) -- and both honor `BasisOptions.chain_restrict` via `basis_restrictions.build_weighted_restrictions`, so the double counting is found on the same variational space the production solve uses.
- **`sigma.py`** — self-energy extraction downstream of `G`: the static (Hartree-Fock) and dynamic self-energies (`get_sigma`, `get_Sigma_static`), the hybridization function (`hyb`) and the correlated/bath splitting (`get_hcorr_v_hbath`). Split out of `selfenergy.py`.
- **`sigma_estimators.py`** — how a self-energy is computed: which operators' Green's function is needed and how `Σ` is read off it. `DysonEstimator` (`G0^-1 - G^-1`, the default) and `ImprovedEstimator` (causal whatever determinants are left out). `solve_blocks` turns the functions into one `SolvedBlock` per block, with its violations of causality.
- **`causality.py`** — `find_violation`: the largest positive eigenvalue of the anti-Hermitian part of a matrix function, scaled by the orbitals' imaginary parts and with an allowance for rounding errors. `UnphysicalGreensFunctionError` is what a run ends with when nothing causal could be computed.

### Drivers (Layer 6)
These are library modules — importable functions, no `__main__` — that the CLIs (and embedded
callers) invoke with an `ImpurityModel` + option groups.
- **`spectroscopy.py`** — the spectra driver, shaped like `calc_selfenergy`: `calc_spectroscopy(model, requests, basis, solver, *, comm, ...)` is `solve_spectroscopy_ground_state` (the ground state the requests fix the block structure and core shell of, as a `SpectroscopyGroundState`) followed by `spectroscopy_from_ground_state(sgs, release=)`, which runs the requested spectra (a list of `PESOptions`/`XPSOptions`/`XASOptions`/`RIXSOptions`/`NIXSOptions`, at most one each), returning `{"E", "datasets", "meshes", "ensemble", "gs_info"}` on rank 0 and `None` elsewhere; `calc_pes`/`calc_xps`/`calc_xas`/`calc_rixs`/`calc_nixs` are the one-spectrum calls; `save_spectra(result, filename)` writes `spectra.h5`; `run_spectra` is both. `spectra_layout` turns the model into a `ShellLayout`: a `from_shells` model is labelled, a block model (`from_blocks`/`from_solver_matrix` with `shell_ls`, `valence_shell`, `core_shell`) is addressed by flat indices. `build_spectra_model` wraps `model.load_model`'s multi-shell path. The contract for an RSPt core-level entry is in [`rspt_spectroscopy_interface.md`](rspt_spectroscopy_interface.md).
- **`selfenergy.py`** — impurity self-energy for DMFT-style workflows: `calc_selfenergy(model, meshes, basis, solver, ...)` is `gs_problem.solve_valence_ground_state` followed by `selfenergy_from_ground_state(gs, meshes, solver, release=)`, on top of `dc_*`/`dc_static` and `sigma` (all re-exported). Its steps are the methods of `_Calculation`: the moments, `solve` (every member's Green's functions in the walk's order, averaged, then the self-energy of each block) and `repair` (the blocks that are not causal, once more with the improved estimator). Note that **a re-exported name is a new binding**: patching `selfenergy.fixed_occupation_dc` does not affect the call site inside the `dc_*` module, which reads its own. Tests stubbing a dependency must patch the module that looks the name up at call time, and prove the stub ran -- a dead patch leaves an assertion like `assert not calls` passing vacuously.
- **`susceptibility.py`** — dynamical local susceptibilities of the impurity (`chi_spin_zz`, `chi_orb_zz`, `chi_charge`, transverse `chi_+-`) on a real mesh and the bosonic Matsubara mesh, via `spectra.calc_spectra` resolvent branches with the elastic (Curie) weight projected out per degenerate manifold; writes `chi.h5` and prints a Van Vleck/Curie/screening-scale summary (the Hund's-metal diagnostic).

### CLIs (Layer 7, `scripts/`)
- **`scripts/cli.py`** (console script `impurityModel`, and `python -m impurityModel`) — the umbrella argparse dispatcher over the sub-commands below.
- **`scripts/run_cmd.py`** (`impurityModel run`) — reads `impurityModel.toml`, builds the model and runs the selected calculation in its two stages, calling them itself: the ground state (`solve_spectroscopy_ground_state` or `solve_valence_ground_state`), then the calculation on it (`spectroscopy_from_ground_state`, or the self-energy and susceptibility CLIs' `solve_and_save`) with `release=True`; the spectra settings are the `[spectroscopy.*]` tables (`inputformat.build._build_spectra_requests`).
- **`scripts/selfenergy.py`** (`impurityModel selfenergy`) — builds/loads the model and runs `solve_and_save`: `solve_valence_ground_state`, then `selfenergy_from_ground_state` on it; saves Σ/G (RSPt `.dat`), the static Σ, and a per-cluster HDF5 archive whose group carries the ground state's summary as its `"ground state"` attribute (JSON); `--from-archive` reproduces a recorded run.
- **`scripts/susceptibility.py`** (`impurityModel susceptibility`) — builds/loads the model and runs `solve_and_save`: `solve_valence_ground_state`, then `susceptibility_from_ground_state` on it; writes `chi.h5` and prints the summary; also accepts `--from-archive`. The library's `calc_selfenergy`, `calc_susceptibility_workflow`, `calc_spectroscopy`/`run_spectra` remain the one-call compositions of the same two stages for API callers.
- **`scripts/_plot_common.py`** — shared CLI plumbing for the plot scripts (input/output/figure-style arguments, `spectra.h5` loading, orbital-selection parsing, `.dat` export), ported from `pyRSPthon.cli._common`.
- **`scripts/plot_spectra.py`** (console script `plot_spectra`, or `impurityModel plot-spectra`) — plots PS/XPS/NIXS from `spectra.h5`, and XAS by contracting the stored spectral tensor with the requested polarizations (`--pol`, default x/y/z + isotropic; `--xmcd`/`--xld` dichroism; `--tensor-components`) via `polarization.py`; also overlays the RIXS-tensor fluorescence yield when both are present.
- **`scripts/plot_RIXS.py`** (console script `plot_RIXS`, or `impurityModel plot-rixs`) — plots the RIXS map from `spectra.h5`'s `RIXS/tensor`, contracting with `--pol-in`/`--pol-out` polarization pairs, `--mcd` circular dichroism, `--fy` fluorescence yield, and `--cuts`/`--emission` energy-loss line cuts, all as post-processing (no solver re-run).

## Test Suite (`src/impurityModel/test/`)

- **Framework:** `pytest` + `pytest-mpi`. Serial run: `pytest`. MPI run: `mpiexec -n 2 python -m pytest --with-mpi` (CI runs 1, 2 and 3 ranks — a rank can only own zero local determinants at 3+ ranks for small hash-distributed test fixtures, so `-n 2` alone cannot catch an empty-rank MPI deadlock).
- **MPI tests** are marked `@pytest.mark.mpi`; `conftest.py` redirects non-root-rank output to `.pytest_mpi_rank*.out`, adds a per-test watchdog, and synchronizes teardown. Never name a test subdirectory `mpi` (or any other registered marker name) — pytest folds every path component into `item.keywords`, and pytest-mpi's skip check (`MPIMarkerEnum.mpi in item.keywords`) then matches unmarked tests too; the MPI-comm-plumbing group lives in `mpi_infra/` for this reason.
- **Benchmarks** are marked `benchmark` and skipped by default; run with `pytest -m benchmark`. Their input is stored in the repository: `workloads/` holds the solver problem of real RSPt calculations, one iteration each, cut out of the run's archive with `python -m impurityModel.test.support.real_workload` (about 80 kB per file).
- **Layout:** grouped by topic under subpackages, each with `__init__.py`: `lanczos/`
  (block-Lanczos recurrence, TRLM restart+locking, TSQR, reorthogonalization,
  Krylov storage, deflation), `linear_solvers/` (CG/BiCGSTAB/GMRES), `gf/` (Green's
  functions, self-energy, susceptibility), `spectra/` (XAS/RIXS/polarization),
  `basis/` (ManyBodyState/basis representation), `operators/` (operator algebra,
  apply kernels), `symmetry/` (symmetry observables, ground-state statistics),
  `restrictions/` (CIPSI, truncation, occupation restrictions), `block_structure/`,
  `mpi_infra/` (MPI communication plumbing, rank independence), `misc/` (model/
  config/CLI/Hartree-Fock/utils). Perf/benchmark files stay with their topic group
  (the `benchmark` marker is the cross-cutting view, via `pytest -m benchmark`).
  Shared fixtures/oracles live in `support/` (not itself a test module): `testtol.py`
  (derived numerical tolerances), `lanczos_fixtures.py`, `gf_oracles.py`,
  `real_workload.py` (loads and replays `workloads/`), `_nio_workload.py` (NiO from `h0/`),
  `restriction_diagnostics.py` (a `python -m` measurement script; `support/` is never
  collected by pytest).
  `conftest.py` stays at the `test/` root; it applies suite-wide.

## Execution Flow
1. **Define model:** the non-interacting Hamiltonian is read/built (`hamiltonian_io`), Coulomb/SOC/field terms added (`atomic_physics`, `operator_algebra`).
2. **Construct basis:** `Basis.from_occupation` enumerates the determinants of an impurity occupation (`basis_generation`), optionally seeded by Hartree–Fock occupations and grown by CIPSI.
3. **Diagonalize:** iterative solvers repeatedly apply the Hamiltonian (`ManyBodyOperator` on `ManyBodyState`) through the Lanczos kernels to find the low-energy states.
4. **Observables:** density matrices, occupations, and angular-momentum/Casimir expectation values are computed (`observables`) and reported.
5. **Ground-state stage ends:** `gs_stage.solve_ground_state_stage` prints the report and writes `ground_state-<label>.{txt,json}`, then returns a `GroundStateResult` holding every charge-sector member's thermal states on its own basis.
6. **Second stage — spectra / self-energy / susceptibility:** a consumer (`selfenergy_from_ground_state`, `spectroscopy_from_ground_state`, `susceptibility_from_ground_state`) applies excitation operators to each member's states and builds Green's functions from block-Lanczos continued fractions, distributed over MPI colors via `run_units_distributed`. A consumer leaves the member's basis as it was, so a held ground state can feed several of them; with `release=True` each member is dropped once done. The `calc_*` entry points are the two stages composed.

## MPI ground rules

These invariants have bitten before; hold them when changing code:
- Never gate an MPI collective on rank-local state (e.g. a `verbose` flag that differs per rank).
- No full state-vector gathers: determinants are hash-distributed, one owner per determinant. Observables use apply-local → redistribute → local-inner → `Allreduce`.
- `MPI_Comm_free` is collective: free communicators at synchronized points (the split communicator from `basis_split.py` is freed in `gf_units.run_units_distributed`), never from the garbage collector.
