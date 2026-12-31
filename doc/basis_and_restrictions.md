# The many-body basis and occupation restrictions

The variational basis — which Slater determinants are in play — is the other axis (besides the
solvers) where the code is subtle. Determinants are enumerated from occupation windows, grown
by selected-CI, and constrained by *restrictions* that keep the basis physical and finite. This
document explains the pieces and the failure modes they guard against.

## The `Basis` object

`manybody_basis.Basis` is the distributed set of Slater determinants plus its MPI bookkeeping:

- **Storage/lookup** — a rank-local sorted determinant list, a state→global-index dict, and
  hash-routed distributed lookups (`index`, `contains`, `__getitem__`).
- **Growth** — `expand(op, ...)` applies an operator and adds the newly reached determinants
  (the connectivity closure), the primitive under CIPSI and the GF excited-basis build.
- **Redistribution** — `redistribute_psis` (see [`mpi_model.md`](mpi_model.md)).
- **Lifecycle** — `clone`, `copy`, `clear`, and the collective `free_comm`.

Determinant storage lives directly in `Basis` (the old container indirection was dissolved).
A `Basis` holds three separate things: the determinants, the orbital layout (`basis.orbitals`, a
`SpinOrbitals`) and the window an operator may reach from it (`basis.window`, an
`OccupationWindow`). `Basis.from_occupation(...)` seeds one from an impurity occupation.

## Enumeration and seeding

- `basis_generation.generate_initial_basis(...)` — every arrangement of the nominal number of
  electrons on the impurity, with full valence and empty conduction baths. No MPI.
- **Hartree–Fock seeding** — `groundstate.find_ground_state_sector(use_hf_seed=True)` picks the
  nominal occupation `N0` via a cheap memory-bounded UHF (`hartree_fock.py`) before enumeration.
  It chooses `N0`; it does **not** search — and it must never accept an occupation it could not
  converge (an unconverged `d10` seed leaks electrons and collapses the basis; see below).
- **CIPSI** — `cipsi_solver.CIPSISolver` grows the basis iteratively: score candidate
  determinants by their Epstein–Nesbet second-order energy contribution, add the top ones,
  repeat. `gs_stage.solve_ground_state_stage` drives HF-seed → CIPSI → solve → observables.

## Restrictions

A *restriction* bounds the occupation of a subset of orbitals: `{frozenset(orbitals):
(n_min, n_max)}`. Restrictions are what keep the excited/spectral basis finite and physical.
`basis_restrictions.py` builds them (it contains collectives — call from all ranks):

- `get_effective_restrictions(basis)` — the observed restrictions of the current basis.
- `build_excited_restrictions(...)` — the widened windows for a spectral sector (electron
  addition/removal shifts the occupation by one), including the chain windows on bath sites
  that couple only weakly to the impurity. Which sites those are is decided by the
  coupling-distance metric (`_impurity_coupling_distance`) and the one freeze-eligibility test
  on it (`_far_orbitals`).

Two orthogonal flavors layer on top, from `symmetries.py`:

- **Weighted restrictions** (`weighted_restriction`, `widen_weighted_restrictions`,
  `sz_weighted_restriction`) — bound a weighted sum of occupations, used to pin `Sz` or an
  eg/t2g ratio without pinning the total.
- **Effective excitation bounds** (`get_effective_excitation_bounds`, `excitation_bound_restrictions`) —
  the ground state is found with no excitation budget. Once CIPSI has converged, the maximum number of
  holes in the valence baths, of electrons in the conduction baths, and of both together, taken over the
  ground-state basis, are appended to `basis.weighted_restrictions` as three weighted restrictions. The
  Green's-function, spectra, RIXS and susceptibility bases inherit them widened by one. Each ensemble member
  carries its own bounds. `max_total` is an order statistic (set by the last determinant CIPSI admitted),
  so it depends on `e_pt2_tol` and, when the determinant cap binds, on the allocation; the ground-state
  report prints the bounds, flags `[cap-bound]` (the final basis is still truncated or missing candidate PT2 mass;
  a cap that was reached and fully re-admitted does not count), and gives the thermal weight per excitation order.

- **Frozen-shell generation pins** — the core shell (e.g. the 2p in an L-edge model) is
  pinned at generation time so it cannot drain into the valence. Which shell that is comes
  from the model's `core_l`, not from "the shell with no bath states": those coincide for
  every RSPt-produced workload, but a core shell that does carry bath states would otherwise
  be left unpinned.

### The rule that keeps covalency

Restrict the **whole impurity as one subset**, not per orbital-symmetry group. A per-group
occupation window pins the Sz / eg-t2g ratio and kills covalency (it forced a spurious triplet
in NiO). The exception is a genuinely frozen shell, which *does* stay pinned.

## Failure modes worth knowing (the "d10 collapse" family)

Several distinct bugs all present the same way — the basis collapses to a closed shell and the
spectrum goes to zero (`max|XAS| == 0`). They are worth recognizing:

1. **Unconverged HF seed** — `use_hf_seed=True` accepting a non-converged `3d10` occupation
   leaks two electrons and lands ~8.7 eV above the true `d8`, giving a one-determinant basis and
   `XAS == 0`. Workaround: `use_hf_seed=False`, or reject unconverged seeds.
2. **Total-only window draining the core** — without a frozen-shell generation pin, a
   total-only occupation window lets `2p → 3d` drain (a `2p4d10` configuration wins by 22.7 eV
   but is H-disconnected). Fix: pin the core with `generate_initial_basis(frozen_occupations)`.
3. **Per-group window blowing open** — summing per-group `total_slack` opened the window until
   `d2` won, while per-group nominal pinning removed covalency. Fix: a single max
   `total_slack` over the whole impurity plus multi-group generation widening.

The common diagnostic: **check `max|XAS| > 0` (or the occupation) before trusting any spectral
result.** A collapsed basis is silent otherwise.

## Truncation (fixed-budget)

`truncation_threshold` caps the *global* determinant count. The ground-state truncation is
fixed-budget (refine to a budget, then top-K amplitude truncate); the GF excited basis caps via
`gf_primitives.SupportPolicy`, after which the recurrence is exact Lanczos of the projected `PHP`. See
`doc/plans/truncation_reliability.md`.

### How the determinant cap is decided

`truncation_threshold` takes the same three spellings on the command line, in the TOML input
(`[many_body_basis]`) and on the RSPt solver line:

| you write | what the ground state gets | what each Green's-function unit gets | memory limit |
|---|---|---|---|
| a positive integer, e.g. `2000` or `2e6` | exactly that cap | exactly that cap | **warns only** -- your cap is never lowered |
| `auto` (the default) | sized from the free memory for the ground state and the seeds of the Green's functions | no cap: a unit grows until it has converged or the memory is used up | may hold a ground-state expansion or a Green's-function unit lower |
| `unlimited` (or `inf`) | no cap | no cap | may hold a ground-state expansion or a Green's-function unit lower |

The memory limit (`node_memory.MemoryLimit`) is settled when a stage starts, from what is free on each node at that
moment: each rank may take the part `MEMORY_FRACTION` of its equal share (default 0.95; `0` switches the limit off).
What the ranks of a node hold is measured, with shared memory counted once for the node, and judged by their mean. All
units of a Green's-function stage keep to the limit it started with, whichever ranks run them and whenever.

Units run side by side on groups of ranks, and the more groups there are, the less memory each has for its unit. There
are as many as have room for a unit of the size to expect: your cap if you set one, else four times the largest set of
seeds (`gf_recurrence.unit_need_bytes`). A unit that grows further than expected goes on until its group has used up
the memory; the report then says so. More memory per rank, or more ranks, lets it grow further.

A cap you set is **final**. If the ranks hold more than the limit you get one line,
`WARNING determinant cap: ...`, on stdout *and* stderr at any verbosity, and the job carries on
-- it may then be killed by the kernel. Lower the cap, use `auto`, or run fewer ranks per node.

An `auto` cap is sized the same way by every driver (`calc_selfenergy`, the
double-counting search, spectra, susceptibility): the largest with which the ground state, and after it the seeds of
the largest Green's-function unit on all ranks together, are expected to fit
(`cap_policy.suggest_gs_truncation_threshold`). So the double counting is found at the same determinant budget the
self-energy then solves with. Nothing is held back for a unit to grow: at a cap that binds, the error of the
self-energy is that of the ground state, however far the units grow. The Green's-function units never inherit a
cap the ground-state guard lowered (`gf_units.gf_cap`). Likewise the ground-state refinement starts from the
resolved cap, not from one the guard lowered during the occupation walk (which keeps several sectors alive at once).

**One consequence of the two limits.** A gap- or peak-based double counting
differences CIPSI sector energies, `E(N±1) - E(N)`, solved at the ground-state cap; the
self-energy's spectral gap comes from Green's-function units, which grow without one and are typically
larger. When the `N±1` sector solves are truncation-limited, the double counting is placed against a
gap measured at a coarser truncation than the one the self-energy then shows. The `gs_memory`
diagnostic row and the DC record's truncation fields say when that is the case.

The model behind `auto` only gives the cap to start from. What a matrix, an eigensolve and a selection round take is
measured as the basis grows (`cipsi_budget.MemoryGuard`), and the measurements decide how far it does.

## Bath orbitals follow their chain

`symmetries.group_orbitals_by_blocks` places a bath orbital with the impurity orbital it couples to most strongly. In a
chain geometry only the chain heads couple to the impurity; every other site is placed with the impurity orbital nearest
to it through the hopping graph (weights `-log(|h|/h_max)`), so a chain stays whole with the orbital it hangs from. Before
this, such sites fell to the first impurity orbital: on the NiO 10-bath linked-chain model the groups came out 84 / 12
instead of 48 / 48 and the t2g chains' interiors were windowed as if they were eg (`doc/plans/gf_support_freeze_redesign.md`).
The excited-sector chain windows are reported at `-v` (`Chain windows:`: sites per zone, the deep boundary, the thermal
excitation weight each zone's cap acts on; `basis_restrictions.ChainZone`).
