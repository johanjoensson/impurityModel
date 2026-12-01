"""Green's-function convergence monitoring: the runtime block-Lanczos convergence gate and its
post-hoc diagnostic counterpart, plus the shared frequency-mesh helpers both use.

Split out of :mod:`greens_function` (which re-exports everything here for backwards
compatibility). Depends only on :mod:`gf_primitives` (the continued-fraction evaluation
``_trim_blocks``/``_block_cf_inverse``) -- nothing here imports from :mod:`greens_function` or
:mod:`gf_shift_recycling`.
"""

import numpy as np

from impurityModel.ed.gf_primitives import _block_cf_inverse, _IncrementalBlockCF, _trim_blocks
from impurityModel.ed.work_queue import queue_progress

# Relative-change convergence floor for the block-Lanczos Green's function, shared by the
# runtime monitor (_make_gf_convergence_monitor) and the post-hoc band-wide diagnostic summary
# (_lanczos_convergence_summary) so both apply the same threshold -- but note they measure
# different things: the runtime monitor tests G on the caller's own eval_meshes when given one,
# while _lanczos_convergence_summary always tests the whole resolved Ritz band (see its
# docstring). The two verdicts are complementary, not required to agree -- greens_function.py
# reports the runtime one under "lanczos" and the band-wide one under "lanczos_band".
#
# 1e-9, not the historical 1e-6. While the monitor sampled the whole Ritz band on the real axis it
# converged a resolvent the caller often never evaluated, and so *over*-delivered: a declared 1e-6
# returned sigma accurate to 1e-13..1e-15. Now that it tests G on the caller's own mesh the
# tolerance means what it says, and leaving the floor at 1e-6 would have quietly turned that into
# ~5e-8. Measured end to end on the 20-bath NiO self-energy, sigma against a deeply-converged
# reference, with the number of Lanczos blocks the run actually produced:
#
#     monitor        floor    Matsubara            real axis            blocks
#     band-wide      1e-6     3.2e-15              2.3e-13                 336
#     caller's mesh  1e-6     2.0e-08              5.2e-08                 158
#     caller's mesh  1e-9     3.5e-11              2.4e-12                 180 / 214
#     caller's mesh  1e-10    3.8e-14              2.4e-12                 214
#
# So 1e-9 is a deliberate trade, not a restoration: against the old *accidental* accuracy it gives
# up ~4 orders on the Matsubara axis and ~10x on the real axis, both still comfortably inside the
# tolerance it now honestly declares, and it needs 1.9x fewer blocks (and 1.9x less retained Q).
# Callers who want the old numbers back should set 1e-10, which costs 1.57x instead.
#
# CAVEAT: that table was measured on `_nio_workload`, which defaults to
# `chargeTransferCorrection=None`. Without a double counting the addition-GF poles sit ~14688 eV
# above E0 while the meshes span |z| <= 4.7, so `G` is *constant* on the frequencies it is evaluated
# at (relative variation 5.0e-08 across the whole Matsubara mesh). Its block counts mean nothing.
#
# Re-measured on the real workloads (the RSPt Hamiltonians in `impmod_tests/*/impurityModel_data.h5`,
# which have `max|Im G| = 19.9` in the window). NiO, 1 bath/orbital, 200 mesh points, reort=partial,
# blocks summed over all (block, side, eigenstate) units:
#
#     axis             band-wide      caller's mesh     sigma agreement
#     Matsubara only   3496 blocks    360 blocks        5.4e-13
#     real axis only   3496 blocks    3479 blocks       3.5e-11
#
# So ~10x on a Matsubara-only self-energy and ~nothing on the real axis -- the shape Phase 3a-bis
# predicted. On antiferromagnetic NiO (matrix-valued G, block widths to 4) the caller's-mesh monitor
# finishes all 240 units in 5.2 s; the band-wide one manages 45 of them in 300 s and is still going
# after two hours, all of it inside `_block_cf_inverse`, this monitor's own O(k^2) rebuild.
#
# See doc/plans/bicgstab_per_frequency_gf.md, Phases 3a-quater and 3a-quinquies.
#
#: The default relative-change tolerance of the GF monitor (``gf_tol`` unset). `_gf_rel_tol` takes
#: max(slaterWeightMin**2, this), so this value -- not the cutoff -- governs every production
#: slaterWeightMin (1e-3 gives 1e-6). Measured on SMO cubic 2-bath (GS e_pt2_tol 1e-5, gf_pt2_tol 1e-3,
#: against 1e-9): 1e-6 cuts the restart by 42% of its blocks and puts 2.6e-5 on the real-axis Sigma,
#: 1/30 of the 7e-4 the PT2-grown support already leaves there; the Matsubara Sigma does not move (<1e-16).
#: 1e-5 adds half the support's error and 1e-4 eight times it. Tighter than the support's accuracy buys nothing.
#: (It was 1e-9 from the per-frequency plan, a conservative pick calibrated on a G with no weight in its window;
#: this is the re-measurement on a physical workload that plan asked for, debug/missing_weight/FINDINGS.md.)
DEFAULT_GF_TOL = 1e-6
#: A trailing coupling block below this, relative to the largest alpha block, is an invariant subspace (the
#: continued fraction is exact). Not a convergence tolerance.
_GF_REL_TOL_FLOOR = 1e-9
# Minimum blocks before the convergence mesh may be frozen (let the extremal Ritz values start
# to settle before we commit to a sampling window).
_GF_MESH_FREEZE_BLOCKS = 3
# Mesh padding fraction AND the per-step edge-growth threshold below which the spectral edges
# (the alpha-diagonal range) count as "settled": we only freeze the mesh once a new block grows
# the range by less than the margin we pad with, and we re-extend the mesh if a later block's
# range escapes the padded window. One constant ties the two so they stay consistent.
_GF_MESH_MARGIN_REL = 0.05
# Consecutive sub-tolerance steps required before declaring convergence -- guards against a
# single accidental small relative change tripping convergence prematurely.
_GF_CONSEC_CONVERGED = 2
#: Blocks between convergence tests during the long approach (the test rebuilds the block continued fraction).
_GF_CHECK_EVERY = 8
#: The test runs on every block once the relative change is within this factor of the tolerance.
_GF_NEAR_FACTOR = 2.0
# Adaptive convergence-test sampling (see _make_gf_convergence_monitor) is governed by
# _GF_CHECK_EVERY and _GF_NEAR_FACTOR; the measure and tolerance are unchanged by
# either, so the converged Green's function is unchanged.
#
# Sample points per requested axis, per eigenstate, when the caller's evaluation mesh is known
# (see _gf_eval_meshes). The production real-axis mesh is ~2000 points and the Matsubara one ~375;
# feeding either to the monitor verbatim would multiply the continued-fraction cost above -- which
# is already the largest single cost of the recurrence -- by more than an order of magnitude. The
# monitor only has to decide *whether* G has stopped moving, so it subsamples. Matches the 64
# points _gf_sample_mesh uses for its spectral-edge fallback, so the cost is unchanged.
_GF_MONITOR_POINTS = 64


#: A frozen, unreorthogonalized recurrence has nothing left to find once it has produced this many
#: Krylov vectors per determinant of ``P``: in exact arithmetic ``|P|`` vectors span the space, and
#: beyond that the loss of global orthogonality only re-finds ghost copies of Ritz values it already has. A
#: recurrence that could not reach the monitor's tolerance used to run until the divergence guard fired, at 2.5-5x
#: ``|P|`` vectors (LMO 1-bath Mn8, ``|P|`` ~ 30k; measured before local reorthogonalization,
#: ``BlockLanczosCore.LOCAL_REORT``, which removes the floor that kept those runs from converging).
EXHAUSTED_VECTORS_OVER_P = 1.0


#: Plateau stop of a frozen, unreorthogonalized recurrence (see :func:`_make_gf_convergence_monitor`). Without
#: local reorthogonalization (``BlockLanczosCore.LOCAL_REORT``; measured to remove it on LMO Mn7 unit 1) the relative
#: change between consecutive blocks stalled on a floor set by the lost local orthogonality of the block recurrence
#: (5e-8 to 1e-6 on LMO Mn8's heaviest removal unit, 50-1000x above the 1e-9 tolerance, flat from block ~900 to the
#: exhaustion at 17,523 blocks) and never tripped the tolerance; the rule stays as the backstop for a recurrence that
#: still stalls. The recurrence is then stopped once ``G`` on the caller's meshes has moved by less than
#: :data:`_GF_PLATEAU_FACTOR` x tolerance over each of the last two doublings of the block count (checkpoints every
#: :data:`_GF_PLATEAU_RATIO`), the first checkpoint being at :data:`_GF_PLATEAU_MIN_BLOCKS` blocks (or at the block
#: count where the recurrence froze, when later). ``_GF_PLATEAU_FACTOR = 0`` switches the rule off.
_GF_PLATEAU_MIN_BLOCKS = 500
#: Spacing of the checkpoints (the next one is at ``ratio`` x the block count of this one). The change that counts is
#: still the one over a *doubling* (each checkpoint is compared with the latest one at or below half its block count,
#: and that one with the latest at or below its half), so a ratio below 2 does not loosen the rule: it only tests it
#: at more block counts. At ratio 2 a G that settled just after a checkpoint waited a whole doubling for the next
#: one (LMO unit 5: settled between ~8k and ~33k blocks, stopped at 65,529).
_GF_PLATEAU_RATIO = 2.0**0.5
_GF_PLATEAU_FACTOR = 1000.0
#: Absolute ceiling on the relative change of ``G`` per doubling that still counts as a plateau, whatever the
#: user's tolerance (a loose ``gf_real_tol`` must not let a still-moving ``G`` pass).
_GF_PLATEAU_MAX_CHANGE = 1e-6


#: Supports of at most this many determinants run their frozen recurrence with full reorthogonalization, so it ends
#: on a genuine invariant subspace after at most ``|P|`` vectors and its continued fraction is the exact resolvent of
#: ``P H P``. Without it a small space with a stiff spectrum sits on a rounding floor above the monitor's tolerance
#: (NiO 2p+3d, 0 bath: |P| = 68, real-axis change 1e-8..1e-7 per check against 1e-9, two clusters 120 Ry apart).
#: The Krylov store is ``|P|^2`` complex numbers (16 MB here) and the cost grows as ``|P|^3``: measured at block
#: width 4, 0.02 / 0.10 / 0.76 / 6.7 / 54 s at |P| = 250 / 500 / 1000 / 2000 / 4000, against 0.006 / 0.02 / 0.08 /
#: 0.29 / 1.0 s unreorthogonalized. ``0`` switches it off.
GF_FULL_REORT_MAX = 1000


def full_reort_fits(n_dim):
    """Whether a frozen support of ``n_dim`` determinants (replicated) runs with full reorthogonalization
    (:data:`GF_FULL_REORT_MAX`, read at call time). Replicated verdict."""
    return 0 < int(n_dim) <= GF_FULL_REORT_MAX


def krylov_exhausted(n_vectors, n_dim):
    """Whether ``n_vectors`` Lanczos vectors exhaust a space of ``n_dim`` (replicated inputs, replicated verdict).

    The one predicate behind the ``"exhausted"`` status at every site that runs a frozen recurrence without
    reorthogonalization (the matrix-free loop, the array-kernel continuation, the dense/CSR fallback)."""
    return n_dim > 0 and n_vectors >= EXHAUSTED_VECTORS_OVER_P * n_dim


def _gf_signed_axes(matsubara_mesh, omega_mesh, side_i, delta):
    r"""The requested frequency axes in the resolvent frame, *before* the thermal-energy shift.

    One complex array per requested axis (Matsubara first): ``sign*mesh + i*sign*axis_delta``,
    where ``sign`` selects addition (+, ``side_i = 0``) vs removal (-, ``side_i = 1``) and the
    broadening applies to the real axis only (a Matsubara mesh already carries its imaginary
    part). The sign multiplies the mesh *and* the broadening so ``Im(z)`` keeps the sign of the
    unit's signed delta. Adding an eigenstate energy ``e`` to any returned axis gives exactly the
    ``omegaP`` frame :func:`calc_G` evaluates in -- the single source of that frame, shared by
    the convergence monitor (:func:`_gf_eval_meshes`, subsampled) and the refinement scoring (full axes). Empty list when no mesh was requested.
    """
    sign = 1.0 if side_i == 0 else -1.0
    axes = []
    if matsubara_mesh is not None:
        axes.append((sign * np.asarray(matsubara_mesh)).astype(complex))
    if omega_mesh is not None:
        axes.append((sign * np.asarray(omega_mesh) + 1j * sign * delta).astype(complex))
    return axes


def _gf_eval_meshes(matsubara_mesh, omega_mesh, side_i, delta, es, n_points=_GF_MONITOR_POINTS, axis_tols=None):
    r"""The frequencies the caller will actually evaluate ``G`` at, in the ``alphas`` frame.

    ``calc_G`` forms :math:`\omega_P = \omega + i\delta + e`, and ``get_Greens_function`` calls it
    with ``(+mesh, +delta)`` for the addition side and ``(-mesh, -delta)`` for removal, with
    ``delta = 0`` on the Matsubara axis. Reproduce exactly that, for every thermal eigenstate the
    unit stacks.

    Returned as one array **per axis**, not one concatenated array, because the convergence measure
    is relative: :math:`\max|\Delta G| / \max|G|` over a mesh spanning both axes would divide the
    real-axis change by the Matsubara peak. At :math:`T = 0.002` and :math:`\delta = 0.2` those
    scales are :math:`1/\pi T \approx 159` and :math:`1/\delta = 5`, so the real axis would be
    declared converged more than an order of magnitude early. The monitor takes the max of the
    per-axis relative changes instead.

    Returns ``None`` when the caller asked for no mesh at all, which sends the monitor back to its
    spectral-edge fallback.

    ``axis_tols`` (``(matsubara_tol, real_tol)``, from :func:`_gf_axis_tols`) gives each requested
    axis its own convergence tolerance; the result then carries them as ``.tols`` (one per returned
    array, see :class:`EvalMeshes`). ``None`` leaves every axis on the monitor's single tolerance.
    """
    axes = _gf_signed_axes(matsubara_mesh, omega_mesh, side_i, delta)
    if not axes:
        return None

    per_axis = max(2, n_points // max(1, len(es)))

    meshes = []
    for axis_mesh in axes:
        # Subsampling by index commutes with the (already applied) affine sign/broadening map,
        # so this is exactly the old subsample-then-shift construction.
        sub = (
            axis_mesh
            if len(axis_mesh) <= per_axis
            else axis_mesh[np.linspace(0, len(axis_mesh) - 1, per_axis).astype(int)]
        )
        meshes.append(np.concatenate([sub + e for e in es]))
    tols = None
    if axis_tols is not None:
        # Same order as _gf_signed_axes: Matsubara first, then the real axis.
        tols = [t for t, mesh in zip(axis_tols, (matsubara_mesh, omega_mesh)) if mesh is not None]
    return EvalMeshes(meshes, tols)


class EvalMeshes(list):
    """The per-axis evaluation meshes of :func:`_gf_eval_meshes` -- a plain ``list`` of arrays --
    plus ``tols``: each axis's own convergence tolerance, or ``None`` for one shared tolerance.

    Carrying the tolerances on the meshes they apply to keeps them in step through every kernel
    that forwards ``eval_meshes`` to :func:`_make_gf_convergence_monitor`, without a parallel
    argument threaded through each signature.
    """

    def __init__(self, meshes, tols=None):
        super().__init__(meshes)
        if tols is not None and len(tols) != len(meshes):
            raise ValueError(f"{len(tols)} axis tolerances for {len(meshes)} evaluation meshes")
        self.tols = None if tols is None else [float(t) for t in tols]


def _gf_axis_tols(slaterWeightMin, gf_tol=None, gf_real_tol=None):
    """``(matsubara_tol, real_tol)``: the per-axis relative-change tolerances of the GF monitor.

    ``gf_tol`` sets every axis (``None``: :func:`_gf_rel_tol`, the historical single tolerance);
    ``gf_real_tol`` overrides the real axis only (``None``: the same as the Matsubara axis). With
    both ``None`` the two are equal to :func:`_gf_rel_tol`, so the monitor's per-axis scaling is
    exactly 1 and a default run is bit-identical to one without per-axis tolerances.
    """
    for name, value in (("gf_tol", gf_tol), ("gf_real_tol", gf_real_tol)):
        if value is not None and not (0.0 < value < 1.0):
            raise ValueError(f"{name} must lie in (0, 1) (got {value!r})")
    matsubara_tol = _gf_rel_tol(slaterWeightMin) if gf_tol is None else float(gf_tol)
    real_tol = matsubara_tol if gf_real_tol is None else float(gf_real_tol)
    return matsubara_tol, real_tol


def _gf_monitor_tol(slaterWeightMin, eval_meshes=None):
    """The reference tolerance the monitor reports and gates on: the strictest axis tolerance
    carried by ``eval_meshes`` (:class:`EvalMeshes`), else :func:`_gf_rel_tol`."""
    tols = getattr(eval_meshes, "tols", None)
    return min(tols) if tols else _gf_rel_tol(slaterWeightMin)


def _gf_rel_tol(slaterWeightMin):
    """Relative-change convergence tolerance: the basis-truncation floor ``slaterWeightMin**2``
    but never below :data:`DEFAULT_GF_TOL`. Used by both the runtime monitor and the
    diagnostic summary so they apply identical thresholds."""
    return max(slaterWeightMin**2, DEFAULT_GF_TOL)


def _make_gf_convergence_monitor(delta, slaterWeightMin, eval_meshes=None):
    r"""Relative-change convergence monitor for the block-Lanczos Green's function.

    Shared by both GF kernels (``block_green_impl``, ``block_Green_sparse``). Returns
    ``(converged_fn, converged_flag, delta_min, last_dg)`` where ``delta_min`` is the
    convergence tolerance actually used (the single source of truth for the warning
    messages, so they never drift from this declaration): ``converged_fn(alphas, betas,
    verbose, block_widths)`` estimates ``G`` and reports convergence only after
    :data:`_GF_CONSEC_CONVERGED` *consecutive* steps whose relative change
    (:func:`_greens_function_change`, with the cross-step ``gs_cache``) stays below
    ``max(slaterWeightMin**2, 1e-6)``.  Requiring the tolerance to hold for several
    steps in a row guards against a single fluke step.  ``converged_flag[0]`` records
    whether convergence was actually declared, for the non-convergence warning.
    ``last_dg[0]`` is the most recently measured relative change (``None`` if the monitor
    never got to compute one), for callers that report it (e.g. the RIXS R2 summary).

    ``eval_meshes`` (from :func:`_gf_eval_meshes`) is the list of frequency arrays the caller will
    actually evaluate ``G`` on -- one per requested axis, already shifted into the ``alphas`` frame.
    Given it, the monitor tests convergence *there*, and takes the **max** of the per-axis relative
    changes so neither axis can mask the other. When ``eval_meshes`` carries per-axis tolerances
    (:class:`EvalMeshes` ``.tols``), each axis's change is first rescaled by
    ``delta_min / axis_tol``, ``delta_min`` being the strictest of them, so each axis converges
    to its own tolerance and the reported ``delta_min`` / logged change are in that reference unit.

    Without it the monitor falls back to an *adaptively* frozen mesh spanning the resolved Ritz
    band on the line :math:`\omega + i\delta` (:func:`_gf_converged_mesh`) -- frozen once the
    spectral edges settle and re-extended if a later block escapes the window. That fallback
    converges the **real-axis** resolvent at broadening ``delta`` whether or not a real-axis mesh
    was requested, and a Matsubara point :math:`i\omega_n` sits a distance
    :math:`\sqrt{E_k^2 + \omega_n^2}` from every pole while a real-axis point can come within
    ``delta`` of one. So a Matsubara-only self-energy was being charged for a resolvent it never
    evaluates: measured 3.6-4.1x more blocks than it needs, against 1.2-1.4x when the real axis is
    also requested. It remains the right behaviour for a caller that supplies no mesh.
    """
    delta_min = _gf_monitor_tol(slaterWeightMin, eval_meshes)
    # Per-axis tolerances (EvalMeshes.tols): each axis's relative change is rescaled to the
    # reference tolerance `delta_min` (the strictest axis), so one number still drives the gate,
    # the sparse/dense sampling switch and the log line. Every factor is exactly 1.0 when the axes
    # share a tolerance, which leaves a default run bit-identical.
    axis_tols = getattr(eval_meshes, "tols", None)
    axis_scales = [delta_min / t for t in axis_tols] if axis_tols else [1.0] * len(eval_meshes or ())
    converged_flag = [False]
    mesh_cache = [None, -1]  # [mesh, frozen_block_count]; frozen_block_count detects (re)freezes
    gs_cache = [None, 0]
    consec = [0]  # consecutive sub-tolerance steps on the current (stable) mesh
    step = [0]  # block count since the mesh froze, for the adaptive sampling gate
    last_dg = [None]  # most recent relative change, to decide sparse vs dense sampling
    # One continued-fraction cache per axis: the caller's meshes never move, so the cross-step
    # reuse in _greens_function_change is always valid and never needs the freeze bookkeeping.
    axis_caches = [[None, 0] for _ in (eval_meshes or ())]
    # Plateau stop: armed by the caller only for a frozen, unreorthogonalized recurrence (the one that can sit on a
    # rounding floor). ``plateau_snaps`` holds (block count, per-axis G on the monitor meshes) at geometric checkpoints.
    plateau_armed = [False]
    plateau_hit = [False]
    plateau_snaps = []
    plateau_next = [_GF_PLATEAU_MIN_BLOCKS]

    def converged_on_eval_meshes(alphas, betas, verbose, block_widths):
        d_g = 0.0
        wrong_sign = False
        for mesh, cache, scale in zip(eval_meshes, axis_caches, axis_scales):
            # Every axis is advanced even when an earlier one has the wrong sign, so each
            # incremental state stays current with the block history.
            d = _greens_function_change(alphas, betas, block_widths, delta, omegaP=mesh, cache=cache)
            if d is None:  # spurious (wrong-sign) imaginary part on this axis -> not converged
                wrong_sign = True
            else:
                d_g = max(d_g, d * scale)
        return None if wrong_sign else d_g

    def converged(alphas, betas, verbose=False, block_widths=None, **kwargs):
        # Called once per block by both Lanczos kernels: the rank hosting the GF unit queue's
        # counter lets pending fetches through here, or a 1-rank color would hold every other
        # color's next unit for the length of its own (work_queue).
        queue_progress()
        if len(alphas) <= 1:
            return False
        # B6 adaptive sampling. The resolvent-change test rebuilds an O(k)-level block continued
        # fraction every call, so running it on every block is O(k^2) per GF invocation and is the
        # single largest cost for reort=NONE (~53% measured). But the test also *terminates* the
        # recurrence, so simply running it less often delays convergence and adds (more expensive)
        # Lanczos steps that cancel the saving. Instead: during the long approach, where the change
        # is still far above tolerance and convergence is impossible, sample only every
        # _GF_CHECK_EVERY blocks; once a check lands within _GF_NEAR_FACTOR x tol, switch to every
        # block so the precise convergence point and the _GF_CONSEC_CONVERGED gate are detected with
        # no delay. Same convergence measure/tolerance -> same converged Green's function.
        step[0] += 1
        near = last_dg[0] is not None and last_dg[0] < _GF_NEAR_FACTOR * delta_min
        if not near and (step[0] % _GF_CHECK_EVERY) != 0:
            return False
        if eval_meshes is not None:
            # The caller's mesh is fixed from the start, so there is nothing to freeze or
            # re-extend: no spectral-edge warm-up, no cache resets.
            d_g = converged_on_eval_meshes(alphas, betas, verbose, block_widths)
        else:
            A_trim, _ = (
                _trim_blocks(alphas, betas, block_widths)
                if (block_widths is not None and len(block_widths) == len(alphas))
                else ([np.asarray(a) for a in alphas], None)
            )
            res = _gf_converged_mesh(A_trim, delta)
            if res is None:  # spectral edges have not settled yet -> keep building
                return False
            mesh, frozen = res
            if frozen != mesh_cache[1]:
                # First freeze or a re-extension changed the mesh: the cross-step resolvent cache
                # and the consecutive-step count are measured against the old window, so reset both
                # and re-confirm convergence on the new one.
                mesh_cache[0], mesh_cache[1] = mesh, frozen
                gs_cache[0], gs_cache[1] = None, 0
                consec[0] = 0
                last_dg[0] = None
            d_g = _greens_function_change(alphas, betas, block_widths, delta, omegaP=mesh_cache[0], cache=gs_cache)
        if d_g is None:  # spurious (wrong-sign) imaginary part -> not converged
            consec[0] = 0
            last_dg[0] = None
            return False
        last_dg[0] = d_g
        # Rank-local by construction: this closure has no comm (it is a pure function of the
        # alphas/betas the Lanczos kernel hands it), so it cannot gate on rank 0 itself -- the
        # caller (block_lanczos) is responsible for only setting verbose=True at
        # V_DEBUG (-vvv) on the rank(s) it already prints from.
        if verbose:
            print(rf"GF convergence: $\delta$ = {d_g:.3e} (block {step[0]})", flush=True)
        consec[0] = consec[0] + 1 if d_g < delta_min else 0
        is_conv = consec[0] >= _GF_CONSEC_CONVERGED
        if not is_conv and plateau_armed[0] and eval_meshes is not None and _plateau_reached(len(alphas)):
            plateau_hit[0] = is_conv = True
        converged_flag[0] = converged_flag[0] or is_conv
        return is_conv

    def _plateau_reached(n_blocks):
        """Whether ``G`` has stopped moving across the last two doublings of the block count (see
        :data:`_GF_PLATEAU_FACTOR`). A pure function of the replicated coefficients, like the rest of the monitor."""
        if _GF_PLATEAU_FACTOR <= 0 or n_blocks < plateau_next[0]:
            return False
        plateau_snaps.append((n_blocks, [np.array(c[0].G) for c in axis_caches]))
        plateau_next[0] = max(n_blocks + 1, int(np.ceil(_GF_PLATEAU_RATIO * n_blocks)))
        # The checkpoint, its latest predecessor at or below half its block count, and that one's own. The 2% slack
        # is the alignment of the checks to the monitor's cadence (505 then 1017 is a doubling).
        chain = [plateau_snaps[-1]]
        for snap in reversed(plateau_snaps[:-1]):
            if snap[0] <= 0.51 * chain[-1][0]:
                chain.append(snap)
                if len(chain) == 3:
                    break
        if len(chain) < 3:
            return False
        limit = min(_GF_PLATEAU_FACTOR * delta_min, _GF_PLATEAU_MAX_CHANGE)
        for (_, g_new), (_, g_old) in zip(chain[:-1], chain[1:]):
            for g0, g1, scale in zip(g_old, g_new, axis_scales):
                change = np.max(np.abs(g1 - g0)) / max(np.max(np.abs(g1)), np.finfo(float).tiny)
                if not change * scale < limit:
                    return False
        return True

    converged.arm_plateau = lambda: plateau_armed.__setitem__(0, True)
    converged.plateau_hit = plateau_hit
    return converged, converged_flag, delta_min, last_dg


def _greens_function_change(alphas, betas, block_widths, delta, omegaP=None, cache=None):
    r"""Relative change in the block resolvent when the last Lanczos block is added.

    Block-Lanczos convergence monitor for the Green's function.  It compares the
    seed-block resolvent :math:`G = (G^{-1}_0)^{-1}` built from all ``k`` blocks against
    the one from the first ``k-1`` blocks, on sample frequencies drawn from the (trimmed)
    diagonal blocks (the broadened Ritz values — where the spectral weight sits).  The
    measure is the *relative* change

    .. math::

        d_g = \frac{\max_\omega \lVert G_k(\omega) - G_{k-1}(\omega)\rVert}
                   {\max_\omega \lVert G_k(\omega)\rVert},

    so it is scale-invariant and reflects the spectral function the self-energy actually
    needs — unlike the absolute change in :math:`G^{-1}_0`, whose leading
    :math:`\omega I - \alpha_0` term (:math:`\sim\lvert\omega\rvert`) is identical between
    the two and which therefore never decays to a tight absolute tolerance even when the
    spectrum is fully resolved.  Shrinking-block deflation is handled by trimming to
    ``block_widths`` first, so no fixed block dimension is assumed.

    The optional ``cache`` (a ``[state, n_blocks]`` list, with a fixed ``omegaP``) makes the
    evaluation incremental: the list holds an :class:`~impurityModel.ed.gf_primitives._IncrementalBlockCF`
    that has already folded in the first ``n_blocks`` blocks, so a call costs the new blocks only
    instead of two full rebuilds of the continued fraction. Same value to rounding; pass the same list
    each step. Without ``cache`` (or without ``omegaP``) both continued fractions are rebuilt.

    Returns:
        float or None: the relative change, or ``None`` if the freshly added block yields
        a wrong-sign spectral weight (not yet stabilized).
    """
    if cache is not None and omegaP is not None:
        # Incremental path: the state lives in cache[0] and consumes only the blocks it has not
        # seen, so a monitor calling every few blocks costs O(1) per block, not O(k) per call.
        state = cache[0]
        if (
            not isinstance(state, _IncrementalBlockCF)
            or state.z.shape != np.shape(omegaP)
            or not np.array_equal(state.z, omegaP)
        ):
            state = cache[0] = _IncrementalBlockCF(omegaP)
        G_new = state.advance(alphas, betas, block_widths)
        cache[1] = state.consumed
        if len(alphas) < 2:
            dG = G_new
        else:
            dG = state.dG
        # Wrong-sign spectral weight is read off the inverse of the running G, which is G^{-1}_0.
        gs_new = np.linalg.inv(G_new)
        if np.any(np.diagonal(gs_new.imag, axis1=1, axis2=2) * np.sign(delta) < 0):
            return None
        scale = np.max(np.abs(G_new))
        return np.max(np.abs(dG)) / max(scale, np.finfo(float).tiny)
    if block_widths is not None and len(block_widths) == len(alphas):
        A, B = _trim_blocks(alphas, betas, block_widths)
    else:
        A = [np.asarray(alphas[i]) for i in range(len(alphas))]
        B = [np.asarray(betas[i]) for i in range(len(betas))]
    if omegaP is None:
        # Default (back-compat / standalone use): sample at the current Ritz values. The
        # convergence loop should instead pass a *frozen* mesh (see _gf_sample_mesh): the
        # Ritz set grows every step, so each new block adds a pole at a fresh sample point
        # and the change never decays — measuring on a fixed mesh is what converges.
        n0 = A[0].shape[0]
        ws = np.concatenate([np.diagonal(a) for a in A])[: 15 * n0]
        omegaP = ws.real + delta * 1j
    gs_new = _block_cf_inverse(A, B, omegaP)
    gs_prev = _block_cf_inverse(A[:-1], B[:-1], omegaP)
    if np.any(np.diagonal(gs_new.imag, axis1=1, axis2=2) * np.sign(delta) < 0):
        return None
    # Compare the resolvents G = (G^{-1})^{-1}, not their inverses: the broadening
    # (Im omega = delta) keeps G^{-1} non-singular, so the inverse is well defined.
    G_new = np.linalg.inv(gs_new)
    G_prev = np.linalg.inv(gs_prev)
    scale = np.max(np.abs(G_new))
    return np.max(np.abs(G_new - G_prev)) / max(scale, np.finfo(float).tiny)


def _lanczos_convergence_summary(alphas_list, betas_list, delta, tol=DEFAULT_GF_TOL):
    r"""Post-hoc, band-wide block-Lanczos convergence summary over the per-thermal-state
    coefficients.

    **Does not mirror the runtime monitor** (:func:`_make_gf_convergence_monitor`) and is not
    meant to: when the caller supplies ``eval_meshes``, the runtime monitor tests convergence
    only on the frequencies that will actually be evaluated, while this function always tests
    the *whole* resolved Ritz band via the adaptively-frozen mesh (:func:`_gf_converged_mesh`,
    a pure function of the alpha blocks -- it freezes once the spectral edges settle and
    re-extends if a later block escapes the window). The two verdicts can legitimately disagree
    whenever spectral weight sits outside the caller's evaluation mesh; that disagreement is the
    point -- it is exactly the signal :func:`gf_diagnostics.check_lanczos_band_resolution` (fed
    by this function) reports, complementary to :func:`gf_diagnostics.check_lanczos_convergence`
    (fed by the runtime monitor's own ``info`` output). Without an ``eval_meshes``-based runtime
    monitor (the fallback path) the two do agree, since both then use this same adaptive mesh.

    For each thermal state's trimmed ``(alphas, betas)`` this re-evaluates the final relative
    resolvent change via :func:`_greens_function_change` on that adaptive mesh. An invariant
    subspace (the trailing coupling block vanished, ``betas[-1] ~ 0``) makes the continued
    fraction exact regardless of the relative-change value, so that state counts as converged --
    matching the kernel's ``"invariant_subspace"`` status, which the runtime monitor also treats
    as converged.

    Args:
        alphas_list, betas_list: Per-thermal-state lists of trimmed Lanczos blocks.
        delta: Signed broadening used to place the frozen sample mesh off the real axis --
            pass the same signed value the coefficients were produced with (``+delta`` for the
            addition side, ``-delta`` for removal; see ``SIDES`` in ``greens_function.py``).
        tol: Relative-change threshold below which a state counts as converged. Defaults to
            :data:`DEFAULT_GF_TOL`; pass :func:`_gf_rel_tol` (slaterWeightMin) to match the
            monitor's basis-truncation floor.

    Returns:
        tuple[bool, float, int]: ``(all_converged, worst_final_change, max_blocks)``.
    """
    worst = 0.0
    max_blocks = 0
    all_converged = True
    for A_raw, B_raw in zip(alphas_list, betas_list):
        A = list(A_raw)
        B = list(B_raw)
        max_blocks = max(max_blocks, len(A))
        if len(A) < _GF_MESH_FREEZE_BLOCKS:  # invariant subspace reached almost immediately -> exact
            continue
        # Invariant subspace: trailing coupling vanished -> exact (matches the kernel's
        # "invariant_subspace" status, which the run-time monitor treats as converged).
        tail = np.asarray(B[-1]) if B else np.zeros(0)
        scale = max((float(np.linalg.norm(np.asarray(a), 2)) for a in A), default=1.0)
        if tail.size == 0 or float(np.linalg.norm(tail, 2)) <= _GF_REL_TOL_FLOOR * max(scale, 1.0):
            continue
        # Use the *same* adaptively-frozen mesh the run-time monitor settled on (pure function of
        # the coefficients, so the two agree). If the edges never settled the run is genuinely
        # under-resolved.
        res = _gf_converged_mesh(A, delta if delta else 1.0)
        if res is None:
            all_converged = False
            continue
        mesh, _ = res
        d_g = _greens_function_change(A, B, None, delta if delta else 1.0, omegaP=mesh)
        if d_g is None:
            all_converged = False
            continue
        worst = max(worst, float(d_g))
        if d_g >= tol:
            all_converged = False
    return all_converged, worst, max_blocks


def _gf_sample_mesh(alphas, delta, n_points=64):
    r"""Frozen real-frequency mesh for the block-Lanczos Green's-function convergence test.

    Spans the current Ritz range (the diagonal entries of the ``alphas`` blocks — Lanczos
    resolves the spectral *edges* within a few blocks) padded by a margin, on the line
    :math:`\omega + i\,\mathrm{sign}(\delta)\,\lvert\delta\rvert`.  The caller builds this
    once and reuses it, so the convergence measure is evaluated at *fixed* frequencies and
    actually decays as the spectrum fills in.
    """
    ws = np.concatenate([np.real(np.diagonal(np.asarray(a))) for a in alphas])
    mesh, _, _ = _gf_mesh_from_range(float(np.min(ws)), float(np.max(ws)), delta, n_points)
    return mesh


def _gf_mesh_from_range(lo, hi, delta, n_points=64):
    r"""Build the convergence sample mesh covering ``[lo, hi]`` padded by the margin, on the line
    :math:`\omega + i\,\delta`.  Returns ``(mesh, ext_lo, ext_hi)`` where ``[ext_lo, ext_hi]`` is
    the padded extent actually sampled (used by :func:`_gf_converged_mesh` to detect a later
    block whose spectral edge escapes the window)."""
    span = hi - lo
    margin = _GF_MESH_MARGIN_REL * span + 10.0 * abs(delta)
    ext_lo, ext_hi = lo - margin, hi + margin
    return np.linspace(ext_lo, ext_hi, n_points) + 1j * delta, ext_lo, ext_hi


def _gf_diag_range(alpha):
    """Min/max of the real alpha-block diagonal (the per-direction Rayleigh quotients ~ the
    spectral edges resolved so far)."""
    d = np.real(np.diagonal(np.asarray(alpha)))
    return float(np.min(d)), float(np.max(d))


def _gf_converged_mesh(alphas, delta):
    r"""Adaptively-frozen convergence mesh, as a *pure* function of the (trimmed) alpha blocks so
    the runtime monitor and the post-hoc summary settle on exactly the same window.

    Block-Lanczos resolves the spectral edges from the inside out, so a mesh frozen after a fixed
    handful of blocks can be too narrow.  Instead we scan the blocks, tracking the cumulative
    alpha-diagonal range ``[lo, hi]`` (the resolved edges), and:

    * **Freeze** once at least :data:`_GF_MESH_FREEZE_BLOCKS` blocks are in *and* the range grew
      by less than :data:`_GF_MESH_MARGIN_REL` in the last block (edges settled within the margin
      we pad with).
    * **Re-extend** afterwards if a later block's range escapes the padded window, rebuilding the
      mesh around the new, wider range.

    Returns ``(mesh, frozen_blocks)`` -- ``frozen_blocks`` is the block count at the last (re)freeze,
    so a caller can detect when the mesh changed -- or ``None`` if the edges have not settled yet.
    """
    if len(alphas) < _GF_MESH_FREEZE_BLOCKS:
        return None
    lo = hi = None
    prev_span = None
    mesh = None
    ext_lo = ext_hi = None
    frozen = 0
    for k, alpha in enumerate(alphas):
        cur_lo, cur_hi = _gf_diag_range(alpha)
        lo = cur_lo if lo is None else min(lo, cur_lo)
        hi = cur_hi if hi is None else max(hi, cur_hi)
        span = hi - lo
        if mesh is None:
            if k + 1 >= _GF_MESH_FREEZE_BLOCKS and prev_span is not None:
                growth = (span - prev_span) / max(span, np.finfo(float).tiny)
                if growth < _GF_MESH_MARGIN_REL:
                    mesh, ext_lo, ext_hi = _gf_mesh_from_range(lo, hi, delta)
                    frozen = k + 1
            prev_span = span
        elif lo < ext_lo or hi > ext_hi:  # a later edge escaped the sampled window -> re-extend
            mesh, ext_lo, ext_hi = _gf_mesh_from_range(lo, hi, delta)
            frozen = k + 1
    if mesh is None:
        return None
    return mesh, frozen
