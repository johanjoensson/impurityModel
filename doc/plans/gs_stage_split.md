# The ground-state stage split (2026-12)

**Status: implemented on `feature/gs-stage` (impurityModel and impmod_interface).** A record of what was
done and why; the current layout is in `doc/architecture_overview.md` (`gs_stage`, `gs_problem`).

## What changed

Before the split, `calc_gs` took a driver *visitor*: each charge-sector member's Green's function (or
spectra, or susceptibility) ran inside the ensemble loop, on the live ground-state basis, with its stdout
held back until the report printed. A Green's function that was OOM-killed took the ground-state report
with it, and nothing of a finished ground state could be reused.

Now a calculation is two stages:

1. **The ground-state stage** — `gs_stage.solve_ground_state_stage(GroundStateProblem)` — runs the ensemble
   to completion, prints the report, writes `ground_state-<label>.{txt,json}` and returns a
   `GroundStateResult`: every member's thermal states on its own basis, `es`/`es_ref`, the sharpening
   manifolds, visit and realised index, realised `e0`/`z`/`c_s`, the union energies, the density matrices
   and the report data. Valence problems are built by `gs_problem.solve_valence_ground_state`, spectroscopy
   problems by `spectroscopy.solve_spectroscopy_ground_state`.
2. **A consumer** — `selfenergy_from_ground_state`, `susceptibility_from_ground_state`,
   `spectroscopy_from_ground_state` — runs on the result. Several may run on one result; `release=True`
   drops each member as soon as the consumer is done with it (`calc_*` pass it).

Decisions (user, 2026-12-10): the result holds all members and the consumer releases them; separation only
(no new physics); the auto-cap drift is accepted but measured (D2); chi and the DC criteria adopt the
self-energy's spin-ladder operators (D3, the last commit); names `solve_*_ground_state` /
`*_from_ground_state` (D4).

### Identity

Under a set cap, the static scheduler and `GS_MEMORY_BUDGET_SAFETY=0`, every step is bitwise the old code:
FCC Ni 4-bath (`Ni 1`, four members N_imp = 7, 6, 5, 8), cap 5000, at 1 and 2 ranks, after C4 and C8b
(`debug/gs_stage_probe/`). Two things keep it so:

- a consumer runs the members in the **walk's** order (the first member pins the auto GF cap the others
  inherit, and the drop rule normalises against the members so far) and stores the results at the
  **realised** index, the order the merges sum in;
- each consumer opens a `gf_units.gf_run_scope` on a member's basis: the pinned auto caps and the measured
  matvec fan-out (formerly `_auto_gf_caps` / `gf_row_fanout` on the basis) live in a `GfRunState` for that
  scope only, so a held ground state carries nothing of one consumer into the next (tested:
  Sigma -> chi -> Sigma on one ground state gives the same Sigma bit for bit). `measure_gf_row_fanout` sets
  the basis's own occupation windows on `H` (masks are sticky and cannot be read back), and every consumer
  clears the masks on entry.

With an automatic GF cap the colour layout reads the resident set. On the K-edge spectroscopy fixture at 2
ranks a process's first and later calculations then differ at roundoff (1.9e-14 in PES); RSS and live
`Basis` counts across repeated calls match the base code, so it is layout noise, not a leak.

### Deviations from the approved plan

- **C5/C6:** the plan threaded a run-state context argument through `greens_function`, `spectra`, `rixs`,
  `spectra_techniques` and `susceptibility`. Every reader of the pins and the fan-out is in `gf_units`, on
  the parent ground-state basis (none on a split clone), so a scope installed on that basis gives the same
  isolation with no signature changes. C6 (removing the basis attributes) became part of C5.
- **C4:** no `resolve_solver_problem`; `solver_basis.solver_basis_for` is the shared piece, and each driver
  keeps its own `resolve_cap_policy` arguments (they differ on purpose).
- **C8a** (a fake-ground-state test harness) was folded into C8b.
- The stage line with held bytes was not added: the per-member `[N_imp=x] ground state solved` line and the
  report carry the information.

## Follow-ups (not done here)

- **The realised-ensemble drop rule.** The consumer still runs members in the walk's order, so the first
  member's energy is the drop rule's reference and pins the auto GF cap. Running them in the realised order
  (dominant first) is a behaviour change to make on its own.
- **Deterministic GF budgeting** (`min(deterministic, RSS)` sizing), only if the D2 measurement shows the
  auto-cap drift matters.
- **An excited-space contract that frees the GS bases**: a consumer that needs only the seeds `c^dagger psi`
  could release the ground-state basis before its Green's function grows.

## Natural-orbital seam (nothing built)

A natural-orbital excited-state basis plugs in **inside the stage entry**: ground state -> density ->
rotated model -> `build_valence_problem` -> a full re-run of the stage, returning a new `GroundStateResult`.
The consumers, the `calc_*` compositions and the RSPt interface do not change. Constraints the plan for it
inherits:

- **Symmetry (non-negotiable).** One unitary per `block_structure` block, computed on the inequivalent
  representative and copied to equivalent blocks and partners; baths of different blocks never mix;
  degenerate occupation clusters stay whole, in a canonical gauge; `spin_layout` and the block structure are
  re-derived and asserted equal in grade and structure.
- **Valence/conduction.** Per block, the `n_valence` most-occupied natural orbitals are valence, so the count
  and every sector label are preserved; a degenerate cluster straddling the cut is refused.
- **Chain restrictions** are off or re-derived.
- **Variational consistency.** Per member, `e0_s(NO) <= e0_s(orig) + ENSEMBLE_RESIDUAL_FACTOR * r_s(orig)`;
  the same member totals and dominant member; `<N_imp>(NO)` inside `n_imp_interval(orig)` when the original
  converged. Otherwise refuse and fall back, with a warning.
- **Density.** The ensemble `thermal_rho` (symmetric when each manifold is averaged whole); a per-member rho
  only manifold-averaged. Open: the N +- 1 seed-state density.
- **Open questions:** per-member rotations; keeping the DC "same variational space" invariant; a GF-cost
  probe (`probe_basis_cost` measures the ground state only); back-rotating `thermal_rho`, `rhos`, the
  report's bath observables and the excitation bounds.

## Measurements

`impurityModel.test.support.gs_stage_probe` runs a self-energy from an archive and records per member the
layout lines, matrix modes, GF peak and Sigma. Bitwise legs: see Identity.

**Auto-cap legs (D2), FCC Ni 4-bath `Ni 1`, 2 ranks, no cap, default scheduler (queue), base (93c2da39) vs
after C8d (62441eb8), each under `MemoryMax=8G`.** Both runs shared the machine with test runs, so the RSS
figures carry that noise.

| | base | after C8d |
|---|---|---|
| GS cap (auto) | 643,216 | 641,866 |
| GF cap per unit (auto) | 3,366,750 | 3,388,744 (+0.65 %) |
| colours per member (units) | 2, 1, 1, 1 (88, 120, 16, 8) | the same |
| scheduler | queue | queue |
| matrix mode | `discovered` for every unit | the same |
| `cap_hit`, memory-frozen units, refusals | 0 | 0 |
| GF peak per member (own phase, MiB) | 348, 439, 538, 1218 | 362, 441, 543, 1194 |
| wall (s) | 1389 | 1446 |
| max abs(dSigma) (Matsubara, real axis, static) | | 0.0 |

The decision rule (a GF-cap move above 5 %, a colour or scheduler change on the dominant member, a refusal,
or a Sigma change above tolerance) did not trip, so deterministic GF budgeting stays a contingent follow-up.
Holding the other three members through each GF did not shrink the GF cap; it rose slightly, because the
cap is now sized after the stage, once the GS solver's workspace is gone. The 0.2 % GS-cap difference is the
resident-set noise of the shared machine (the GS cap is sized before anything is held). The probe's run-wide `peak_rss_bytes` is the peak since the last `measured_phase` reset
and is not comparable between the two trees (the base run resets it again in the report work after the last
Green's function); the per-call peaks above are.
