# Known issues

Defects that are understood but deliberately not fixed here, each with what it breaks, why it
has not bitten yet, and what fixing it would involve. A defect with a known shape belongs in
writing rather than in someone's memory.

## `ImpurityModel.impurity_indices` counts blocks, not orbitals

`impurity_indices` (`ed/model.py`) flattens `impurity_orbitals` exactly one level:

```python
return sorted(orb for orbs in self.impurity_orbitals.values() for orb in orbs)
```

That is right for the models whose `impurity_orbitals` is `{group: [index, ...]}` —
`from_solver_matrix`, `from_hdf5`, `from_blocks`, which all store `{0: [0, 1, ..., n-1]}`.

It is wrong for `from_shells`, which stores a *nested* per-shell block list,
`{1: [[0..5]], 2: [[6..15]]}`. One level of flattening then yields the **blocks**, not the
orbitals, so a 2p + 3d model with sixteen impurity spin-orbitals reports:

```python
>>> len(model.impurity_indices)
2
```

**What it would break.** Every consumer treats the result as a list of orbital indices:

| consumer | use |
| --- | --- |
| `dc_reference._noninteracting_impurity_rho` | `np.ix_(impurity_indices, impurity_indices)` — slices the one-body matrix |
| `dc_reference` saturation warning | `len(model.impurity_indices)` as the number of spin-orbitals |
| `dc_static._model_u4_dense` | `n_imp = len(model.impurity_indices)` for the Coulomb tensor |
| `dc_criteria` | inherits the same `n_imp` |

So a fully-localized-limit double counting evaluated on a multi-shell model would build a
2x2 matrix for a 16-orbital impurity and slice the wrong rows — silently, with no exception.

**Why it has not bitten.** Those consumers are all in the double-counting layer, and the only
constructor producing the nested shape is `from_shells`, which serves the spectroscopy path —
where `run_spectra` never reads `model.dc` at all. The TOML reader's applicability matrix now
makes the combination unreachable by construction: `[double_counting]` on a `[spectroscopy]`
run accepts only `mlft` (folded into `h0`, never a matrix) and `none`. The bug is latent,
not active.

**Why it is not fixed here.** The one-line fix — flatten recursively — changes the value
`impurity_indices` returns for every `from_shells` model, and therefore the behaviour of four
double-counting entry points, on a path none of them is currently exercised from. That is a
change to the DC layer wearing the clothes of a typo fix, and it wants its own branch, its own
before/after on a real workload, and a decision about whether `impurity_orbitals` should be
uniformly shaped at the source instead (the better fix, and a larger one: `from_shells`'
nested blocks carry the per-shell grouping the solver basis relies on).

**If you fix it**, the test to write first is the property that a model's
`impurity_indices` and its `n_spin_orbitals` agree with what the constructor was asked for,
across *all* the constructors — not a golden list for one of them. That is the shape of test
that would have caught the sibling bug in the bath layout, where the conduction block was
indexed over the valence one and stayed invisible for years because every shipped workload but
one had an empty conduction list (fixed; see `test/spectra/test_bath_layout.py`).

## Σ causality violations at sharp hybridization resonances are a discretization artifact

> 2026-11: `excitation_budget` is no longer a parameter; the excited bases run under bounds derived from the
> converged ground state. The measurements below were taken with the budget and are kept as the record.

A production self-energy run can hit `sigma.check_greens_function`'s causality check
(`Im Sigma_ii(omega) > 0`) at a real-frequency point sitting on a sharp hybridization
resonance. `SolverOptions.sigma_causality_tol` (`sigma_causality_tol` on the solver line, `--sigma-causality-tol`, `[solver].sigma_causality_tol`; default `1e-3`, relative, per diagonal orbital) warns
and continues below that threshold instead of raising — sized against a real production run
(see below) that violated at `7.6e-3` — but the mechanism itself is a genuine finite-resolution
artifact of the excited-state basis and real-axis broadening, not a solver defect.

> **2026-11:** `excitation_budget` is no longer a parameter. The ground state is unbudgeted and the excited
> bases run under bounds read off the converged ground state (holes, electrons, total; +1 for the excited
> bases), printed in the ground-state report. The points below were measured with the old budget; read
> "budget" as "the excitation bounds" and note there is no longer a way to widen the excited window without
> changing the ground state (`slater_weight_min`, the determinant cap).

**Evidence.** Reproduced serially (no MPI) from a real archived Mn production run
(`impurityModel_data.h5`, loaded via `test/support/real_workload.load_workload` +
`calc_selfenergy(..., comm=None)` on a narrow `omega` slice around the violation) — the
serial rerun reproduces the original 128-rank run's violation to four significant figures
(`Im Sigma = 5.146e-3` at `omega ~ -0.266`, vs. the archived `5.144e-3`), exactly where
`Im Delta` (the hybridization function) peaks. Four bounded experiments on that reproduction,
each isolating one variable:

| experiment | change | worst `Im Sigma` (orbital 0) | verdict |
| --- | --- | --- | --- |
| baseline | production settings | `+5.146e-3` | reference |
| tighten GF Lanczos tolerance | `_GF_REL_TOL_FLOOR` 1e-9 -> 1e-12 (1000x) | `+5.146e-3` (7th digit) | **rules out** Lanczos non-convergence |
| `u4 = None` (non-interacting) | switches off the interaction entirely | `+1.2e-12` (roundoff) | **rules out** a Sigma-construction bug (index alignment, `delta` convention, DC handling) — those do not depend on `U` and would still show up |
| `excitation_budget` 4 -> 3 (tighter) | shrinks the excited-sector many-body space | `+3.094e-1` (60x worse; the whole window turns unphysical) | **implicates** excited-sector basis resolution |
| `delta` (broadening) 0.010 -> 0.020 (2x) | smooths the real-axis resolvent | `-2.04e-3` (causal) | **implicates** finite broadening of a coarse pole structure |

Loosening `excitation_budget` past the production default of 4 (to 6, 8, or disabled
entirely, via `BasisOptions.excitation_budget`) was also attempted, to see the violation shrink
from the other direction; each attempt was killed as measured-infeasible on a single core
(disabled: >1h with the ground state still not converged; budget 6: >25 min past a converged
ground state with the Green's function still unconverged) rather than run to a result — the
`excitation_budget=3` and `delta=0.020` points above already establish the direction and
magnitude without it.

**Conclusion.** The excited-state many-body basis (bounded by the ground-state-derived excitation bounds and
`slaterWeightMin`) is a discrete approximation to the continuous bath spectral function; near
a sharp `Im Delta` resonance, evaluated at a broadening `delta` too small to smooth over that
discreteness, the resulting `G` can be locally narrower than the `G0` built from the full
one-body `h0` — producing `Im Sigma > 0` in a thin window around the resonance. Both directions
move it exactly as that picture predicts: shrinking the excited-sector basis makes it sharply
worse, widening `delta` removes it. This is the standard finite-discretization artifact of an
ED-based impurity solver, cured by more excited-sector budget or more broadening — both cost
knobs the user already owns, not a code path to patch.

**Why it is not fixed here.** There is no code defect to fix: `Sigma = G0^-1 - G^-1` is exact
only in the limit of an unrestricted excited-sector basis and infinitesimal broadening, and
production runs use neither for tractability. `sigma_causality_tol` accepts that trade
explicitly instead of aborting a multi-hour/multi-rank job over an artifact whose only cure is
"spend more compute" or "smooth more."

**What the run now tells you.** On a causality failure `calc_selfenergy` prints, per failing block, the worst point, `Im(G0^-1)` against `Im(G^-1)`, the nearest bath level (a violation within two broadenings of a bath pole is this artefact) the cap or memory-guard state of the block's units and the knob to turn (`doc/gf_support_pipeline.md`). Both self-energies and the Green's function are saved to `selfenergy-<cluster>-acausal.h5`, so the run is not lost. To accept the result, raise `sigma_causality_tol` and start the run again: its finished parts are reused.

**If you need it gone for a specific run**, raise `delta` (broadens every other spectral
feature too), or lower `slater_weight_min` (grows the ground state and, through the derived bounds, the
excited bases; cost grows combinatorially -- a budget-6 run did not converge within 25 minutes serially
on this workload, so plan for the full production MPI allocation). The determinant cap is the only
accuracy-safe cost control on metals (restrictions_redux #1: never loosen `slaterWeightMin`).

## Thermal window solved per symmetry block: what it does and does not guarantee

When the in-window union of a sector's symmetry classes exceeds `truncation_threshold`, the thermal window is
solved block by block (a block is the set of hard-label nodes one symmetry orbit touches), each under the full cap,
and the states are merged (`sector_solver._solve_window_per_label`; a WARNING of kind `union-split` says so). A
level whose members live in different blocks is then degenerate to each solve's convergence, not split by one
common cut. Limits:

- The merged basis holds the window's **states only** and may exceed the cap; nothing expands it.
- **Inside one block** the cut is still a common-share cut (importance from the winner's amplitudes where they
  describe the class, else hash). It is symmetric only as far as the detected orbit group maps the block onto
  itself; a level split inside one block by an undetected symmetry (a Kramers pair in one label, e.g. alpha-Ce)
  can still lose a member. d6 real-cubic: 15 of 15 down to cap 400, spread 4e-7 at caps 500/400 (1e-11 at 600+).
- Which blocks form, and whether the cut triggers at all, can differ between rank counts at the threshold (the
  union size is exact, the cut tie-breaks are not rank-invariant at 1e-16).
- Per-block caps are not yet reduced under a memory guard to keep symmetric blocks equal.

## The ground state can take more memory than its guard allows

The guard (`GS_MEMORY_BUDGET_SAFETY`) leaves a quarter of the free memory unused, for two reasons:

- One eigensolve can take twice as much as another on the same determinants, depending on how long it iterates. In 44
  test runs with budgets of 140 to 600 MiB, the largest solve took 0.8 to 1.3 times what the guard allows on top of
  what is held at the start, and in five of them up to 1.6 times.
- It does not limit the thermal window. That starts with one solve for all its states on all its symmetry classes
  together. An `auto` cap is sized for it, but not safely if little memory is free: LaMnO3 with 14 states took 0.7 to 0.9
  of the free memory with 600 to 1200 MiB for each rank, all of it with 200 or 300, and 1.2 times that with 150. With
  `truncation_threshold unlimited` it can take several times what is free.

## Sector certification ranks at a ranking cap

Pass 1 of the certification stops a class once its basis reaches the ranking cap (`GS_RANKING_CAP=auto|off|N`;
auto = max(cap/8, 20,000), never above the cap), nothing truncated; pass 2 re-solves the contenders at the full
cap (`sector_solver.effective_ranking_cap`, `_cap_tail`, `_ranking_contenders`). Limits:

- A ranked class's energy is an upper bound with a calibrated tail (`RANK_KAPPA` x residual PT2, not a rigorous
  bound). A class whose growth was still falling steeply at the ranking cap is a contender automatically.
- The contender set is frozen on pass-1 energies and closed under ties within both error bars, so degenerate
  partners are always re-solved together (SYM). It is the same set at every rank count.
- A class that the measured-memory guard stops before the ranking cap is ranked at the size it has, by the same rule,
  and carries `memory_bound`. Pass 2 improves it at that size. Rounds that memory cut short do not count towards
  "settled": their energy drops are small because their steps are.
- `GS_RANKING_CAP=off` restores ranking at the full cap. Seed-spin-trap models (NiO d6) are covered by the tail.

## Real-axis Σ moves at the 1e-6 level on the first run after the local-reorthogonalization upgrade

Not a defect, but a visible change. Since 2026-12 every block-Lanczos recurrence without full
reorthogonalization projects each new block against the previous two (`BlockLanczosCore.LOCAL_REORT`,
`doc/lanczos_invariants.md`). Before that the *block* recurrence lost local orthogonality once global
orthogonality was gone, and the real-axis continued fraction kept a floor of about 1e-6 of `max|G|`
(LMO Mn7: flat from block ~300 to 12,469; ~1e-4 relative to the local `|G|` in gap regions).

What to expect on the first DMFT iteration after upgrading:

* **Real-axis Σ** may change at that level, mostly in gap regions where `|G|` is small. The new values are
  the accurate ones (checked against GMRES-exact G to <= 3e-13).
* **Matsubara Σ** does not change: it was already exact to 1e-16 before the floor mattered.
* Recurrences that used to stop as `plateau` or `exhausted` may now stop `converged`, or close as an
  exact invariant subspace on small supports, often after fewer blocks. Each block costs more
  (+13-16 % per block measured in production on LMO, 4.4 ms of ~28 ms), so the time per recurrence may go
  either way.
* A `gf_real_tol` loosened to work around the floor (e.g. `1e-4`) is no longer needed for that reason.
