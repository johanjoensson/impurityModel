# Local reorthogonalization in every block-Lanczos recurrence without full reort

Status: implemented 2026-12-01 (0808c9e5, fef18f4a, 9a995390, 9754f0a0; default on). Open: the step-4
diagnostic and the replay / NiO verification below. Plan rev. 2, 2026-12-01 (rev. 1 reviewed in four lenses: code/MPI, numerics, architecture/tests,
physics/UX). User decisions: **on by default** wherever full reorthogonalization is not already on;
bitwise reproducibility against earlier runs is not a concern; the per-step cost is accepted.

## Measurements that motivate it

LMO Mn7 solver-it-15, GF unit 1 (|P| 62,336, width 5, delta 0.01), the frozen restart run offline
(`gf_recurrence.lanczos_step` + scipy matvec on the captured P H P), scored against GMRES-exact G
(rtol 1e-13) at 8 real-axis points:

| variant | worst error / max\|G\| |
|---|---|
| production (no reort) | ~1e-6 flat from block ~300 to 12,469 (the "noise floor") |
| scalar Lanczos per seed (width 1, no reort) | 1e-13 by step 1,350, 1e-16 at 12,904 |
| relaxed TSQR deflation 1e-4 ... 3e-1 | unchanged (3e-1 is width 1 from block 354 and still floors) |
| Cullum-Willoughby ghost filter | unchanged |
| **local reort (previous 2 blocks)** | 8e-10 at block 569, <= 3e-13 from ~1,200; Matsubara unchanged |

Mechanism, measured directly (overlap of the new block with the last two and with all older blocks):

* scalar: `|x_j^H x_{j+1}|` stays at 1e-13 for 800 steps while global orthogonality is lost (0.1-0.2) --
  Paige: the scalar three-term recurrence keeps *local* orthogonality in floating point.
* block (width 5): once global orthogonality is gone (older-block overlap 0.59 at step 50), the local
  overlap grows ~1000x per 50 steps: 1.7e-12 @50, 2.3e-10 @100, 7.6e-8 @150, 4.6e-5 @200, 0.24 @250,
  ~1 @300. No Paige-type result is known for the block recurrence.
* `cond(beta_j)` is 1-2 while that happens and only grows afterwards (12 @400, 790 late): a consequence.

Synthetic reproducer (diagonal operator, n = 20,000, 5 isolated levels [-8,-7.5,-7,-6.6,-6.3] above
linspace(-1, 1), 5 random seeds, 800 steps, ~2 s): off 7.8e-4 ... 3.9e-3 (seed-dependent), on 2.4-2.9e-7
(ratio >= 1e3 for every seed tried); local overlap off > 1e-8 from step 159-250, on <= 3.6e-15.
Numerics review, other spectra at converged length: width 2 / 8, near-degenerate clusters, exact
degeneracies, two-sided spectra, exact-eigenvector seeds (deflating): never worse, mostly 1e2-1e5 better.
At *unconverged* lengths G can differ by ~10 % either way (a different trajectory) -- pinned tests move.

## What changes

After the three-term subtraction `W -= X_i alpha_i + X_{i-1} beta_{i-1}^H` and **before** the locked-set
projection and the TSQR, when the step does **not** fully reorthogonalize, two classical Gram-Schmidt
passes against the previous two blocks:

    for pass in 1, 2:
        C_prev = X_{i-1}^H W   (rank-local, rows of X_{i-1})        # no stacking: no
        C_curr = X_i^H W       (rank-local)                          # (rows, n_prev + p) copy
        one Allreduce of the packed (n_prev + p, p) buffer           # unconditional on every rank
        W -= X_{i-1} C_prev ; W -= X_i C_curr                         # per block, in place where possible

* **Coefficients are discarded**, as full reort discards its own. On the array / discovered paths they are
  O(eps) (applied every step, before the loss can grow). On a *truncating* `ManyBodyState` step
  (`slaterWeightMin`/`truncation_threshold` > 0) they are O(truncated mass) -- truncation after the TSQR
  re-introduces overlap -- and discarding measured as good as folding them into alpha (numerics review).
* **Skip of `X_{i-1}`** is decided by the step's absolute index (`it` = `it_abs` in the Cython step;
  `x_prev is None` in the Python step): replicated, and correct on tail / `Q` / handoff resumes. Never the
  loop-local counter (that would skip the genuine `q_prev` on every resume) and never a rank-local row
  count or width. On an array warm start with `Q` at `start_it == 0`, `q_prev` is a copy of `q_curr`, so
  projecting against it would subtract twice -- the `it_abs` gate is what makes it right.
* Full reort already projects against these blocks: with `reort` on, the local pass is skipped. Two
  explicit bools (`reort`, `local_reort`); `reort=True` makes `local_reort` a no-op, documented.
* Two passes (one matched two in every measured case; the second guards near-breakdown cancellation).
  A conditional second pass is a later optimisation, only if the measured cost asks for it.

### Sites

1. `gf_recurrence.lanczos_step` (Python): trailing keyword `local_reort`. `x_prev` may have fewer rows
   than `w` (rows admitted during the apply are appended at the end; no path removes or reorders rows
   mid-run): project on `w[:rows]`, as the `store` loop does. Plumbed through `block_lanczos_discovered`
   **and `_continue_on_array_kernel`** (the frozen handoff to the Cython kernel; commit 2, once the kernel takes
   it). Callers above (`block_Green_discovered`, `gf_engine`) do not take the keyword: the constant is the switch.
2. `_lanczos_step.pxi::lanczos_step` (Cython): trailing keyword `local_reort` (positional callers exist
   through `comm`). Taken as a required trailing argument by `_lanczos_loop`, `_block_lanczos_array`,
   `_block_lanczos_mbs` (no duplicated defaults); defaulted only at the public `block_lanczos`. Array blocks:
   `adjoint_product` + `_gemm_accumulate`-style per-block updates; `ManyBodyState` blocks: `block_inner(...,
   mpi=False)` twice + one Allreduce + `block_add_scaled` twice (not in place: 4 union-support rebuilds per
   step on that path -- cost, not peak memory).
3. **Default** lives in one module constant `BlockLanczosCore.LOCAL_REORT` (read at call time; the keyword
   overrides it). `gf_recurrence` imports it (downward). This is also the A/B switch for replays.

Scope note: in production the `ManyBodyState` kernel only runs with `reort=True` (TRLM, RIXS shift
recycling), so its local pass is implemented for completeness and tested, but changes no production run
today. Spectra / susceptibility / GF go through the Python step and the array kernel.

Memory: unchanged (both blocks are already live; nothing is stacked). Cost: two extra `(n_prev + p) x p`
Allreduces and four tall-skinny products per step. +40 % per block offline (scipy matvec); the SMO restart
profile says production's restart is *not* matvec-bound (memory `restart-cost-is-not-the-matvec`), so the
fraction may be similar or larger at high rank counts -- measured below, paid for by earlier stops.

## Commit series (each green on targeted tests; full gate once at the end)

1. **Python step, default off.** `local_reort` keyword + `LOCAL_REORT = False` constant; plumbing through
   `block_lanczos_discovered`. Tests in `src/impurityModel/test/lanczos/test_local_reort.py`:
   * single-step discriminating test: call the step at `it=1` with a deliberately wrong `beta_prev` (zero),
     so the three-term subtraction leaves an O(1) `X_{i-1}` component; assert `|X_{i-1}^H X_{i+1}|` and
     `|X_i^H X_{i+1}|` **separately** <= `testtol.inner_atol` with the pass on, O(1) with it off (an injected
     "X_i only" bug fails the first norm);
   * the synthetic reproducer, fixed seed, serial: assert off/on G-error ratio >= 1e2 and local overlap
     off > 1e-3 by step 400 / on <= `inner_atol`; failing premise reported as such, not skipped;
   * MPI (`@pytest.mark.mpi`, `skipif(size == 1)`): rows split by `_contiguous_counts_with_empty_last`,
     H as `sps.diags`; asserts the G error bound at every rank count and alphas equal to the serial run over a
     short prefix (10 steps: measured at -n 3 the alphas agree to 6e-15 through step 11, then grow ~1e3 per
     step once the isolated levels have converged and a nearly exhausted direction is rebuilt from rounding).
   Injected "X_i only" bug: the single-step test goes red; the G test does NOT (on this operator projecting
   against X_i alone also removes the floor), so the single-step test is the guard of the two-block pass.
   Tolerances from `support/testtol.py` (extend it if a new one is needed), no new literals.
2. **Cython step, default off.** Both kernels + `block_lanczos`; the single-step test parametrized over
   array and `ManyBodyState` (MBS fixture with `slaterWeightMin = truncation_threshold = 0`; MBS at `-n 2`
   via a rank-local diagonal matvec with all rows on rank 0, i.e. an empty rank); the reproducer for the
   array kernel; a resume test: tail resume == uninterrupted to `inner_atol` with the pass on
   (`test_block_lanczos_array_tail_resume.py` already covers the bitwise-equality off case);
   `test_lanczos_step_unified.py:59` parametrized over `local_reort`. Rebuild; the new tests also under
   `IMPURITYMODEL_BUILD=debug`.
3. **Flip the default to on** (`LOCAL_REORT = True`), alone, so every number shift is isolated. Expected to
   move (each checked: tolerance-level or better, listed in the message): `test_gf_frozen_continuation.py:60,95`,
   `test_gf_recurrence.py:101, 240-286, 297-314`, `test_gf_recurrence_termination.py:73-100,115,168`,
   `test_gf_axis_tolerance.py:218-257`, `test_gf_shifted_galerkin.py`, `test_rank_independence.py` (CI-only,
   `_GF_RTOL 1e-10`), deflation tests. The spectator-admission test is already red on master (not this).
   Code comments that equate "unreorthogonalized" with "on its rounding floor" are reworded here:
   `gf_recurrence.py` (~741, 797, 830-844, 1009-1016), `gf_convergence.py` (EXHAUSTED / PLATEAU comments),
   `gf_diagnostics.py` (~403-435), `gf_shift_recycling.py:397`, `memory_estimate.py:512-533`, the
   `_lanczos_step.pxi` header and docstrings ("NONE/FULL", "no reorthogonalization of any kind").
   The plateau and exhausted stops stay as backstops (global orthogonality is still lost, so ghosts past |P|
   vectors still exist).
4. **Diagnostic.** The pass-1 coefficients are already all-reduced: record the max `||C|| / ||W||` per
   recurrence in the solver trace / `info`, print it at `-vv`, and once per run a WARN if it exceeds a named
   threshold (the truncating-MBS regime, or a recurrence where the pass is doing real work).
5. **Docs.** `doc/lanczos_invariants.md` (status line; the invariant and its measurement; `reort=NONE`
   divergence sentence), `doc/architecture_overview.md:58`, `doc/gf_support_pipeline.md` (214-239, the floor
   rationale of plateau/exhausted), `doc/greens_function_theory.md` §2.3 + table, `doc/known_issues.md`
   (floor fixed; real-axis Sigma may move at the floor level in gap regions on the first iteration after
   upgrading, Matsubara unchanged), the `gf_real_tol` docstring in `options.py` (its "e.g. 1e-6" equals the
   default), and the `gf_real_tol` advice from the replay below. This plan's status line.

## Verification

* Inject bugs: "X_i only" (single-step test red); loop-local skip counter (resume test red).
* Full gate once at the end: `mpiexec -n 1/2/3 python -m pytest --with-mpi`, every rank file read; `-n 3`
  is mandatory (collective added in the kernels).
* Replay, LMO Mn7 it-15 unit 1 (local, 3 and 4 ranks), grid {off, on} x {gf_real_tol 1e-4, default 1e-6}
  via `LOCAL_REORT`: stop status (converged / plateau / exhausted), blocks, wall per block split by stage
  (apply / step_dense / local reort / tsqr / accumulator), and the real-axis error on the **whole** mesh
  against the reference (the 8 GMRES points + the offline local-reort run, itself <= 1e-12 there).
  Recommend dropping the user's `gf_real_tol 1e-4` workaround only if "on at 1e-6" costs no more wall than
  "off at 1e-4" and is more accurate; otherwise say so.
* NiO workload GF (array path) A/B: real-axis Sigma on the whole mesh, Matsubara Sigma, wall, stop reasons.

## Replay result (2026-12-01, LMO Mn7 it-15 unit 1, production code, `IMPMOD_MATVEC_PROF=1`)

Restart only. Error = worst |G - G_ref| / max|G| on the monitor's 64-point real mesh, against a 2,000-block
local-reort recurrence on the same P H P (itself 2.9e-13 from the GMRES-exact points); Matsubara <= 3e-14 in
every cell.

| ranks | local reort | gf_real_tol | blocks | restart wall | stop | real-axis error |
|---|---|---|---|---|---|---|
| 3 | off | 1e-6 (default) | 8,028 | 227 s | plateau | 1.7e-6 (floor) |
| 3 | on  | 1e-6 (default) | 283 | 9.0 s | converged | 7.0e-7 |
| 4 | off | 1e-6 (default) | 502 | 14.6 s | converged | 1.2e-6 |
| 4 | on  | 1e-6 (default) | 280 | 9.0 s | converged | 9.8e-7 |
| 3 | off | 1e-4 | 112 | 3.1 s | converged | 1.1e-4 |
| 3 | on  | 1e-4 | 111 | 3.6 s | converged | 1.1e-4 |
| 4 | off | 1e-4 | 106 | 3.1 s | converged | 1.2e-4 |
| 4 | on  | 1e-4 | 109 | 3.5 s | converged | 6.8e-5 |

* The pass costs 4.1-4.5 ms per block against ~28 ms (+13-16 %; the offline +40 % was a serial scipy matvec).
* On, the default tolerance stops where it should (~280 blocks, error just under 1e-6) at both rank counts;
  off it stops by chance (502 blocks at 4 ranks) or runs into the floor (8,028 blocks, plateau, at 3).
* `gf_real_tol 1e-4` is ~3x cheaper in restart wall than "on at 1e-6" (3.1 s vs 9.0 s) and ~100x less
  accurate on the real axis. It is no longer needed to avoid the runaway; keeping it is a plain accuracy/time
  trade. The criterion "on at 1e-6 costs no more than off at 1e-4" is therefore *not* met in restart wall.
* |P| differs between 3 and 4 ranks (62,336 vs 62,201): the growth's rank-layout dependence, not this change.

NiO paramagnetic, 5 bath states (`impmod_tests/NiO/impmod/5_BathStates_...`), 3 ranks, `LOCAL_REORT` off vs on,
graded with `freeze_replay grade` (restarts run through the Cython array kernel: 12-16 `block_lanczos` calls):

| matrix mode | wall off / on | restart blocks | max\|dΣ_mats\| | max\|dΣ_real\| | dΣ / causality headroom |
|---|---|---|---|---|---|
| auto (PT2 growth) | 5.20 / 5.29 s | 272-283 either way | 6e-13 | 5.7e-5 | 2.3e-3 |
| retained (amplitude) | 6.90 / 7.21 s | 271-290 either way | 2e-14 | 9.1e-7 | 1.9e-5 |

Units here are sub-second, so this checks the array path's correctness, not its per-block cost at scale.
