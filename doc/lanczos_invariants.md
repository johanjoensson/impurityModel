# Block Lanczos: the rules the code relies on

Covers `_lanczos_step.pxi`, `_block_ops.pxi`, `_krylov_store.pxi`, `TSQR.pyx`, `BlockLanczosCore.pyx` and the restart
layer `ed/trlm.py`. The source points here for the reasons behind a rule. `reort` is a boolean: `True` projects each
new block against the whole stored basis, `False` against the previous two blocks only (see
[Local orthogonality](#local-orthogonality-of-the-block-recurrence)).

## Two block representations

Every block primitive (`block_apply`, `block_inner`, `block_add_scaled`, `block_combine`, `block_orthogonalize`,
`block_normalize`, `block_tsqr`, all in `_block_ops.pxi`) takes a dense `(n_local, p)` array or a `ManyBodyState`
block: `p` vectors stored once over the union of their determinants, so a product runs once per determinant instead
of once per determinant and vector.

- **`len()` of a `ManyBodyState` is its number of local rows, not its width.** Ask `block_cols` for the width,
  everywhere: a bare `len()` gives a plausible wrong number, not an error.
- A `list` of one-column states is turned into a block where it enters. `block_add_scaled`, `block_combine` and
  `block_orthogonalize` raise a `TypeError` on one.

## MPI collective gating

**Rule: whether a rank joins a collective is never decided from what that rank holds**, only from values that are the
same everywhere (a column count, a value already broadcast).

The trap is truthiness. `if locked:` on a `ManyBodyState` reads `len()`, the *local* row count. A rank that owns no
determinants then skips the two `Allreduce`s of the locking projection that all others enter, and the run hangs. It
takes three ranks to see it with small test systems, because at two every rank owns something. The gate is
`block_cols(locked) > 0`.

**Values that come out of an `Allreduce` are not promised to be identical on all ranks to the last bit.** A verdict
computed from them (convergence, divergence, stagnation, the eigenvectors of `T`) is therefore taken by rank 0 and
broadcast: `_lanczos_loop`, `check_divergence`, `trlm._root_bcast`. The block width comes from the TSQR's factor,
which every rank builds from the same gathered triangles; `_lanczos_loop` still compares it across the ranks once per
step, because ranks that disagree would post the same collective with different sizes.

## Breakdown and rank deficiency are two questions

- **Breakdown: is the block numerically zero?** Zero compared to *what* has to be said: `tsqr` returns `k = 0` when
  the largest singular value is at most `BREAKDOWN_TOL * scale`. Blocks whose columns are of order one (a start block,
  a restart block) leave `scale = 1`. A Lanczos step passes its running estimate of `‖H‖`, since a residual block is
  negligible when it is small against `H`.
- **Rank deficiency: are some directions linearly dependent?** That is relative to the block itself: a direction is
  dropped when `σ_k <= DEFLATE_TOL * σ_max`, with `DEFLATE_TOL = EPS^(2/3) ~ 3.7e-11`, five orders above what the TSQR
  resolves. Seed blocks made from symmetry-related transition operators use `DEFLATE_TOL_SEEDS = EPS^(1/3) ~ 6e-6`,
  because their dependent columns are zero only up to the rounding of building them.

One absolute test used to answer both. A small but perfectly conditioned block then counted as empty, so every
warm-started solve handed back its start unrefined and reported success.

`k = -1` is a third answer: the factor is not finite, so the recurrence that produced the block is corrupted. That is
not a closed Krylov space, and callers must not treat the result as exact.

## Deflation is not closure

**Rule: a rank-deficient residual narrows the block; it does not close the space.** A block-Krylov space is closed only
when the sweep returned fewer blocks than asked for, or stored no trailing residual block. A sweep that deflates at
step 1 and then runs all its blocks at the smaller width has closed nothing.

Taking a narrowed sweep for a closed one skips the restarts, which are what converges the pairs. Measured on a NiO
7-bath solve: 20 states came back, of which only the lowest 2 were converged; the others had residuals up to 4e-2
against a requested 1e-8.

For the code this means that block sizes vary. The coupling between two blocks is `(width coupled to) x (width coupled
from)`, and either can be below `p`: slice the rows *and* the columns of the padded arrays.

## A result says whether it is converged

`trlm` returns a `status` with the pairs; only those in `STATUS_CONVERGED` promise the requested residual (and, in
window mode, that the window is complete). Callers read the pairs as *the lowest ones*, so a list may be cut short at
the first pair that failed, but never have a gap: the thermal window is measured from the lowest value and trimmed from
the top.

Check the residual that was reached, `max_i ‖H v_i - e_i v_i‖`, not the tolerance that was asked for. Two solver errors
survived the whole test suite because every tolerance above the solver was derived from the requested one.

## A block cannot hold more copies of a level than it is wide

For a block Krylov space `K` started from `V`, `dim(K ∩ E_λ) <= rank(P_λ V) <= p`: every power of `H` maps the start
block into `range(P_λ V)`. Depth and restarts do not change it, only width does. `eigensolvers.solve_window` turns this
into its completeness certificate: it starts from generic vectors, and a level of which it found fewer copies than there
are of those is complete; one that saturates the block is searched again in the complement.

In floating point a narrow block often finds the missing copies anyway, through rounding: on a cubic d shell a start
block of one column and one of seven returned the same three-fold ground level. That is luck, not a guarantee.

## Warm-start / resume protocol

With `ManyBodyState` blocks, `block_lanczos` continues from block `len(alphas_init)` when `alphas_init`, `betas_init` and `Q_init` are all given.

- `block_widths_init` carries the true widths. The coefficients are padded to `p`, so without it a deflated run is
  continued with the wrong slices.
- The divergence guard replays the coefficients it is handed. Otherwise the first step of every continued call is
  unguarded and sets the scale anew.
- The returned `alphas` and `betas` are views into buffers allocated once, not copies.

## Krylov store

`SparseKrylovDense` (for `ManyBodyState` blocks, `_krylov_store.pxi`) and `DenseKrylovStore` (for arrays) hold the basis
as dense columns over the determinants met so far. New columns go into new chunks of the first and into the one buffer
of the second, which changes its size without ever holding the basis twice. A restarted solve keeps using its buffer, and
its result takes it over.
`reort()` is **collective**: one `Allreduce` of the `(columns, p)` overlaps per pass, on every rank, also on one without
rows (`test_krylov_store.py::test_store_reort_mpi_matches_serial_and_handles_empty_rank`).

## Local orthogonality of the block recurrence

The scalar three-term recurrence keeps *consecutive* vectors orthogonal in floating point even after global
orthogonality is gone (Paige); that is why an unreorthogonalized scalar Lanczos still gives an accurate continued
fraction, with ghost copies of converged Ritz values but no floor. **The block recurrence has no such property.**
Measured on LMO Mn7 solver-it-15 GF unit 1 (|P| 62,336, width 5, eta 0.01) against GMRES-exact `G`:

| step | `‖X_jᴴ X_{j+1}‖` block, no pass | older blocks | `cond(β_j)` | scalar, `‖x_jᴴ x_{j+1}‖` |
|---|---|---|---|---|
| 50 | 1.7e-12 | 0.59 | 2 | 1.7e-14 |
| 150 | 7.6e-8 | 0.15 | 1 | 5.1e-14 |
| 250 | 0.24 | 0.49 | 2 | 8.0e-14 |
| 300 | 0.78 | 0.96 | 4 | 7.5e-14 |

Once global orthogonality is lost the local overlap grows ~1000x per 50 steps; `cond(β)` only grows afterwards (a
consequence, not the cause). The continued fraction then carries a real-axis floor (~1e-6 of max|G| there, flat from
block 300 to 12,469) that no number of blocks removes -- the "noise floor" the GF monitor used to stall on. Scalar
runs per seed on the same matrix reach 1e-13; relaxed TSQR deflation (to 3e-1) and a Cullum-Willoughby ghost filter
do not move it.

**The invariant.** Every `lanczos_step` that does not fully reorthogonalize (`gf_recurrence.lanczos_step` and
`_lanczos_step.pxi::lanczos_step`) projects its residual against `X_{i-1}` and `X_i` -- two classical Gram-Schmidt
passes, before the locked projection and the TSQR, coefficients discarded (as full reort discards its own). Unit 1
then reaches 8e-10 at block 569 and 3e-13 by ~1,200. Mechanics that matter:

- One `Allreduce` per pass of the packed `(n_prev + p) x p` rank-local overlaps, unconditional on every rank; the
  blocks are never stacked (no `(rows, n_prev + p)` copy; `x_prev` may have fewer rows than `w` on the discovered
  path, rows admitted during the apply coming last).
- `X_{i-1}` takes part when the step's **absolute** index is `> 0` (`x_prev is None` in the Python step): a fresh
  start's `q_prev` is a zero placeholder, and a resumed run's first step needs its genuine `q_prev`.
- On a truncating `ManyBodyState` step the discarded coefficients are O(truncated mass), not O(eps) (the truncation
  after the TSQR re-introduces overlap); discarding measured as good as folding them into `alpha`.
- Rank-count invariance of the coefficients holds only until a block direction is nearly exhausted (a converged
  isolated level): its successor is built from rounding the reduction order decides. `G` does not see it.
- Cleaner breakdowns: a small frozen support now ends on its exact invariant subspace where it used to run to
  `exhausted`, and a PT2 growth can break down on `P` off the scoring cadence -- that step is redone with the
  decision scored (`GrowthScorer.force_due`), since the space closed on `P`, not under `H`.

Plan and measurements: `doc/plans/local_reorthogonalization.md`.

## Thick-restart coefficients

TRLM (`ed/trlm.py`, array blocks only) fully reorthogonalizes every new vector against the stored basis
(two CGS passes), so `Q^H Q = I` holds to working precision on the retained Ritz block and the textbook
thick-restart coefficients are exact up to roundoff and cost nothing: the retained block's projected
operator is `diag(theta_keep)`, the spike is `β_res @ Y_last`, and the carried-over residual block `q_m` is
already the whole residual (rank `≤ p`) by the recurrence identity `H Q = Q T + q_m β_res E_last^H`. There is
no Rayleigh-Ritz rebuild arm, and the retained block is not normalized again. `T_full` is still sized off `p_resid`
(the actual residual width), never off the constant `p`, so a deflating residual cannot overrun it.

The `locked` projection (restricting a solve to the complement of converged vectors) runs *after* the
full reorthogonalization in `lanczos_step` and last before normalization in the restart loop: the stored
basis carries an O(eps) locked component, and any projection done before the CGS passes is undone by them.

**Window mode** (`trlm.Window`) retains as many Ritz vectors as an energy window needs and converges the
in-window pairs plus one bracket pair above the edge; see `doc/plans/gs_redesign.md`.

## A very small residual column is projected twice

The projections leave the residual orthogonal to the stored basis to rounding of the *operator's* scale. Normalizing
divides by the singular values, so a column of size 1e-9 ends up orthogonal to 1e-7 only. Such columns are ordinary:
most solves of the stored NiO and SrMnO3 ground-state stages have one in their first sweep, down to 1e-10. With full
reorthogonalization, `project_small_columns` therefore projects the normalized block once more, and factors it again,
when a singular value is below `REPROJECT_BELOW` of the scale. The decision starts collectives: both numbers it compares
must be the same to the last bit on every rank, so no norm that a rank computed itself may go in.

## Compiler directives

All extension modules share one set of directives, defined in `setup.py` (`_DIRECTIVES`); a `# cython:` header in a
`.pyx` would override it and defeat `IMPURITYMODEL_BUILD=debug`. `wraparound=False` everywhere, so `_lanczos_step.pxi`
indexes its typed lists as `lst[len(lst) - 1]`, never `lst[-1]`: a negative index into a typed buffer reads out of
bounds instead of raising.
