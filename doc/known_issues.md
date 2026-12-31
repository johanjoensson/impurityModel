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
| `dc_peak`, `dc_gap`, `dc_occupation` | inherit the same `n_imp` |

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

## `Σ = G0⁻¹ − G⁻¹` can be acausal, although `G` never is

The calculated `G` is causal whatever determinants are left out. The self-energy of the Dyson equation is not: `G0` is
exact, `G` is not, and near a bath level both inverses are large and nearly cancel. The error of `G` is multiplied by
`|G⁻¹|²` there and can have either sign, so the imaginary part of `Σ` can come out positive.

**What the run does.** It looks at the eigenvalues of the anti-Hermitian part of `Σ`, so that a violation between two
orbitals counts too (`causality.find_violation`). One below `sigma_causality_tol` (default 1e-3 of the largest imaginary
part of the orbitals it occurs in) is reported and kept. With a larger one, those orbitals are computed again with the
improved estimator, whose self-energy is causal by construction ([theory](greens_function_theory.md), section 6.1). The
run says how much that changed the result, and the archive names the orbitals (attribute `improved estimator`).

**What it means.** A positive imaginary part is a symptom. The error is as large where the sign happens to be right, and
a causal self-energy is not yet an accurate one. An example, one orbital with seven bath levels at `delta = 0.005`: the
largest error of the real-axis self-energy, whose imaginary part reaches 0.015.

| `e_pt2_tol` | `G0⁻¹ − G⁻¹` | its violation | improved estimator |
| --- | --- | --- | --- |
| 1e-4 | 1.2e-1 | 1.0 | 2.3e-4 |
| 1e-5 (default) | 1.1e-2 | 0.54 | 1.1e-4 |
| 1e-6 | 8.8e-4 | 0.056 | 9.2e-5 |
| 1e-7 | 1.5e-4 | 0.0029 | 2.1e-5 |

These are for `gf_pt2_tol = 1e-4`. Between 1e-3 and 1e-5 the errors of `G0⁻¹ − G⁻¹` change by 40% at most.

**What to change.**

- `sigma_method = "improved"` uses the improved estimator for all orbitals from the start. It takes a few times longer,
  because twice as many operators are resolved.
- A smaller `e_pt2_tol` makes the ground state more accurate. That is what limits the result in the table, not the
  determinants of the Green's function, and the same holds for `examples/semicircular_siam/selfenergy.toml`.
- More memory or more nodes, if the report says that units stopped at the cap or at the memory limit. Then the
  determinants of the Green's function limit the result (SrMnO3 with a small cap, for example).
- A larger `delta` makes every feature broader and the cancellation milder.

An older study of a production run (Mn, 128 processes, violation `Im Σ = +5.1e-3` beside a bath level) agrees: it
was not a matter of Lanczos convergence (a tolerance 1000 times smaller changed the seventh digit), it vanished without
the interaction, grew 60 times when the excited states were restricted further, and was gone at twice the `delta`.

## Thermal window solved per symmetry block: what it does and does not guarantee

When the in-window union of a sector's symmetry classes exceeds `truncation_threshold`, the thermal window is
solved block by block (a block is the set of hard-label nodes one symmetry orbit touches), each under the full cap,
and the states are merged (`sector_solver._solve_window_per_label`; a WARNING of kind `union-split` says so). A
level whose members live in different blocks is then degenerate to each solve's convergence, not split by one
common cut. Limits:

- The merged basis holds the window's **states only** and may exceed the cap; nothing expands it.
- **Inside one block** every class is cut to the same share of its symmetry orbits, by their weight in the class's
  lowest state (`thermal_union.add_classes`). That is symmetric only as far as the detected orbit group maps the block
  onto itself; a level split inside one block by an undetected symmetry (a Kramers pair in one label, e.g. alpha-Ce)
  can still lose a member. d6 real-cubic: 15 of 15 down to cap 400, spread 4e-7 at caps 500/400 (1e-11 at 600+).
- The blocks after the one of the lowest class are solved only as far as the window reaches above their own lowest
  state, by the energies and error bars of their classes (and again in full where a state lies lower than those said).
- An orbit more or less can go in on another number of ranks: the weights are sums, rounded differently.
- Per-block caps are not yet reduced under a memory limit to keep symmetric blocks equal.

## The ground state can take more memory than its guard allows

The guard leaves a part of the free memory unused (`MEMORY_FRACTION`), for two reasons:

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
- A class that the memory limit stops before the ranking cap is ranked at the size it has, by the same rule,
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
