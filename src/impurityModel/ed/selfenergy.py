import time
from dataclasses import replace

import numpy as np

from impurityModel.ed import config
from impurityModel.ed.archive import selfenergy_filename, write_selfenergy_result
from impurityModel.ed.cipsi_solver import _degeneracy_tol

# The double-counting criteria live in their own modules; re-export their public entry points so
# calc_selfenergy's calls and existing selfenergy.<name> callers (and their test patches) resolve
# here unchanged.
from impurityModel.ed.dc_gap import fixed_gap_dc  # noqa: F401
from impurityModel.ed.dc_occupation import fixed_occupation_dc, occupation_and_energy_at_mu  # noqa: F401
from impurityModel.ed.dc_peak import fixed_peak_dc  # noqa: F401
from impurityModel.ed.dc_reference import (  # noqa: F401
    discretized_impurity_occupation,
    report_continuum_reference,
)
from impurityModel.ed.dc_search import DoubleCountingUnreachable  # noqa: F401
from impurityModel.ed.dc_static import amf_dc, fll_dc, nominal_dc, sigma_inf_dc  # noqa: F401
from impurityModel.ed.degeneracy import degenerate_groups
from impurityModel.ed.gf_diagnostics import check_ground_state_truncation
from impurityModel.ed.gf_refinement import (
    GROW_TOL,
    REFINE_SWAP,
    REFINE_TOL,
    RefineSpec,
    g0_check_shifts,
    g0_zero_shifts,
)
from impurityModel.ed.gf_units import GfRunState, gf_run_scope, gf_run_state
from impurityModel.ed.greens_function import (
    build_full_greens_function,
    get_Greens_function,
    get_greens_function_moments,
)
from impurityModel.ed.gs_problem import solve_valence_ground_state
from impurityModel.ed.gs_stage import clear_masks
from impurityModel.ed.memory_estimate import (
    log_peak_vs_predicted,
)
from impurityModel.ed.mpi_root import on_every_rank
from impurityModel.ed.sigma import (  # noqa: F401
    UnphysicalGreensFunctionError,
    _format_causality_report,
    causality_report,
    check_greens_function,
    get_hcorr_v_hbath,
    get_sigma,
    get_Sigma_moments,
    get_Sigma_static,
    hyb,
)
from impurityModel.ed.sigma_estimators import make_estimator
from impurityModel.ed.solver_basis import (  # noqa: F401
    _per_group_occupation,
    prepare_solver_basis,
    solver_basis_for,
)
from impurityModel.ed.utils import V_DETAIL, V_RESULT, V_SUMMARY, Reporter

#: Relative tolerance of the self-energy causality check when ``SolverOptions.sigma_causality_tol`` is unset: above
#: roundoff, below the lobe a real run hit at a sharp hybridization resonance (a genuine artifact stays an error).
DEFAULT_CAUSALITY_TOL = 1e-3


def _unphysical_green(gss, label):
    """The message of the check on the impurity Green's function ``gss`` (one matrix per block), or ``None``.

    Its diagonal may have no positive imaginary part anywhere. Rank-local: ``gss`` lives on rank 0, and the ``None``
    of the other ranks passes, as does a mesh that was not asked for."""
    try:
        for g in gss or ():
            if g is not None:
                check_greens_function(g)
    except UnphysicalGreensFunctionError as error:
        return f"{label} interacting Greens function:\n{error}"
    return None


def _save_and_raise(comm, failures, save):
    """Raise on every rank when a check failed, after rank 0 saved what was computed.

    ``failures`` are the messages of the checks that failed (rank 0's count; the results live there) and
    ``save(message)`` writes the results and returns the file's name. **Collective on** ``comm``: call it
    unconditionally on every rank, so that all of them raise at the same point or none does.
    """
    message = saved_to = None
    if failures:
        message = "\n".join(failures)
        try:
            saved_to = save(message)
        except Exception as error:  # a full disk, say: the user must still learn what is wrong with the result
            message += f"\nThe results could not be saved: {error}"
        else:
            message += f"\nWhat was computed is in {saved_to}, for inspection. The usual result files were not written."
    if comm is not None:
        message, saved_to = comm.bcast((message, saved_to), root=0)
    if message is not None:
        raise UnphysicalGreensFunctionError(message, saved_to)


def _sigma_collect(mesh, gss, *, delta, estimator, solver_basis, cluster_label, blocks):
    """The self-energy on one mesh with its per-block causality records, without judging it.

    Rank 0 (where ``gss`` lives): ``(sigma, components, reports)`` with ``reports = {block_i: record}`` for every
    block whose diagonal has a positive imaginary part somewhere (:func:`sigma.causality_report`). Elsewhere
    ``(None, None, {})``. Rank-local: no collective."""
    if gss is None:
        return None, None, {}
    sigma, components = estimator.sigma(
        mesh,
        gss,
        delta=delta,
        solver_basis=solver_basis,
        blocks=blocks,
        cluster_label=cluster_label,
        return_components=True,
    )
    reports = {}
    for block_i, (sig, (g0_inv, ginv)) in enumerate(zip(sigma, components)):
        record = causality_report(sig, mesh, g0_inv, ginv)
        if record is not None:
            reports[block_i] = record
    return sigma, components, reports


def _judge_sigma(reports, *, label, tol):
    """Rank 0: print the within-tolerance warnings, and return the failure message (or ``None``).

    A violation within ``tol`` (``SolverOptions.sigma_causality_tol``; relative, per diagonal orbital) is printed
    and tolerated; the message names the first block above it."""
    failure = None
    for block_i in sorted(reports):
        record = reports[block_i]
        text = _format_causality_report(record, f"{label} self-energy")
        if record["worst_ratio"] <= tol:
            print(
                f"warning: {label} self-energy causality violated within tolerance (tol={tol:.1e}):\n{text}", flush=True
            )
        elif failure is None:
            failure = f"{label} self-energy:\nDiagonal term has positive imaginary part.\n{text}"
    return failure


def _self_energy_on_mesh(mesh, gss, *, delta, estimator, solver_basis, cluster_label, blocks, label, tol):
    """``(sigma, failure)`` on one frequency mesh: the self-energy per inequivalent block, and the message of its
    causality check (``None`` when it passed).

    ``gss`` are the Green's functions of ``estimator``'s operator families, and ``estimator`` reads the self-energy
    off them. They live on rank 0; elsewhere, and for a mesh that was not asked for, both are ``None``. Rank-local.
    """
    sigma, _components, reports = _sigma_collect(
        mesh,
        gss,
        delta=delta,
        estimator=estimator,
        solver_basis=solver_basis,
        cluster_label=cluster_label,
        blocks=blocks,
    )
    return sigma, _judge_sigma(reports, label=label, tol=tol)


#: A violation within this many broadenings of a bath level coupled to the block is reported as sitting on that pole.
_BATH_POLE_WIDTHS = 2.0
#: A bath eigenmode counts as coupled to an impurity orbital when its weight there is above this fraction of the
#: largest one.
_BATH_WEIGHT_FLOOR = 1e-6


def _bath_poles(sb):
    """``(levels, modes, v_full)``: the eigenvalues and eigenvectors of the bath block and the impurity-bath hopping
    (columns per impurity orbital), so a block's own pole weights are ``|U^dag V[:, orbital]|^2``. Rank-local."""
    _hcorr, v_full, _vd, h_bath = get_hcorr_v_hbath(sb.h0_solve, sb.total_impurity_orbitals, sb.sum_bath_states)
    levels, modes = np.linalg.eigh(h_bath)
    return levels, modes, np.asarray(v_full)


def _refine_tables(sb, blocks, w, iw, delta, comm):
    """``(tables, check_tables)``: the scoring shifts (:func:`gf_refinement.g0_zero_shifts`) and the acceptance
    test's check shifts (:func:`gf_refinement.g0_check_shifts`) of every Green's-function block, on its
    ``G0^-1 = z - h_corr - Delta(z)``, computed on rank 0 and broadcast: the tables' lengths decide the size of
    collective buffers downstream, so they must not depend on a rank-local ``eigh``."""
    tables = None
    if comm is None or comm.rank == 0:
        checks = []
        hcorr, v_full, _vd, h_bath = get_hcorr_v_hbath(sb.h0_solve, sb.total_impurity_orbitals, sb.sum_bath_states)
        bath_eig = np.linalg.eigh(h_bath)
        tables = []
        for block in blocks:
            ix = np.ix_(block, block)

            def g0_inv(zs, block=block, ix=ix):
                zs = np.asarray(zs, dtype=complex)
                eye = zs[:, np.newaxis, np.newaxis] * np.eye(len(block))[np.newaxis]
                return eye - hcorr[ix] - hyb(zs, v_full[:, block], h_bath, 0.0, bath_eig=bath_eig)

            zs, weights = g0_zero_shifts(g0_inv, w, iw, delta)
            tables.append(tuple(zip(zs, weights)))
            checks.append(g0_check_shifts(g0_inv, w, iw, delta))
        tables = (tuple(tables), tuple(checks))
    if comm is not None and comm.size > 1:
        tables = comm.bcast(tables, root=0)
    return tables


def _pole_note(omega, record, orbital, poles, delta):
    """One line: the nearest bath level that couples to ``orbital``, how far the worst point is from it, and whether
    that pole dominates ``G0^-1`` there (its own term ``|W|^2 delta / ((w-eps)^2 + delta^2)`` above ``|Re G^-1|``).
    Information only (``|G|^-2`` amplifies a truncation error most there)."""
    levels, modes, v_full = poles
    if v_full.size == 0 or len(levels) == 0:
        return None  # no bath
    weights = np.abs(modes.conj().T @ v_full[:, orbital]) ** 2
    coupled = np.flatnonzero(weights > _BATH_WEIGHT_FLOOR * max(float(weights.max()), np.finfo(float).tiny))
    if not len(coupled):
        return None
    k = coupled[int(np.argmin(np.abs(levels[coupled] - omega)))]
    widths = abs(omega - levels[k]) / delta
    own = weights[k] * delta / ((omega - levels[k]) ** 2 + delta**2)
    gi = record.get("ginv_at_worst")
    dominated = gi is not None and own > abs(gi.real)
    text = f"  nearest coupled bath level {levels[k]:.4g} (|W|^2 = {weights[k]:.1e}), {widths:.1f} broadenings away"
    if widths <= _BATH_POLE_WIDTHS and dominated:
        text += (
            "; G0^-1 is dominated by that pole: this can be the bath-discretisation "
            "artefact of doc/known_issues.md (raise delta or the number of bath states, or accept it with "
            "sigma_causality_tol)"
        )
    return text


def _attribute_block(block_i, block, failures, units, poles, delta, tol):
    """The lines for one failing block: what the violation looks like and what bounds the accuracy of its
    units. ``failures`` are the block's ``(mesh label, mesh, record)`` above tolerance. Rank 0 only; the lines
    are what a user reads when the run stops."""
    lines = []
    pole_named = False
    for label, mesh, record in failures:
        omega = complex(mesh[record["worst_freq_index"]])
        where = f"{omega.real:.4g}" if omega.imag == 0 else f"i*{omega.imag:.4g}"
        lines.append(
            f"{label} self-energy, block {block}: worst Im Sigma = {record['worst_val']:+.3e} at w = {where} "
            f"(orbital {record['worst_orbital']}), relative {record['worst_ratio']:.2e} > sigma_causality_tol {tol:.0e}"
        )
        g0i, gi = record.get("g0_inv_at_worst"), record.get("ginv_at_worst")
        if g0i is not None:
            lines.append(f"  there Im(G0^-1) = {g0i.imag:.3e}, Im(G^-1) = {gi.imag:.3e}")
        if omega.imag == 0 and poles is not None and delta > 0:
            note = _pole_note(omega.real, record, block[record["worst_orbital"]], poles, delta)
            if note:
                lines.append(note)
                pole_named = True
    mine = [u for u in units if u.block == block_i and u.retained is not None]
    capped = [u for u in mine if u.cap_hit or u.memory_frozen]
    if capped:
        lines.append(
            f"  Likely cause: {len(capped)} of {len(mine)} units of this block froze at the determinant cap or the "
            "memory limit, so their Green's functions are truncated (slater_min is not what limits them). "
            "What to change: raise the determinant cap (or give the run more memory), or raise gf_refine_rounds "
            "(it swaps determinants for more important ones; default 3), or raise delta (doc/known_issues.md)."
        )
    else:
        lines.append(
            "  Likely cause: the determinant sets were cut too coarsely"
            + (" near a weakly coupled bath level" if pole_named else "")
            + ". What to change: lower gf_prune_tol (gf_pt2_tol, when the second-order rule is on) or slater_min "
            "(it can widen the excitation bounds the excited bases inherit from the ground state), or raise delta "
            "(doc/known_issues.md)."
        )
    return lines


#: How much tighter the one-shot re-solve of a failing block makes the grow-mode budget, and its rounds' multiple.
RESOLVE_GROW_TOL_FACTOR = 0.1
RESOLVE_ROUNDS_FACTOR = 2


def _resolve_failing_blocks(solve_gf, gf_refine, gf_prune_tol, solved, *, judge, comm, report):
    """Solve the blocks whose self-energy is acausal once more with a tighter selection, and splice them in.

    ``solved = (matsubara, realaxis, gf_report)`` is the member's first solve (families on rank 0, ``None`` elsewhere).
    Rank 0 judges the self-energy block by block (:func:`_failing_blocks`) and keeps those with a unit that is neither
    cap- nor memory-bound (:func:`_blocks_to_tighten`); the flags are broadcast so every rank makes the same collective
    ``solve_gf(blocks, refine)`` call, once (never a loop). Only when the member can tighten at all: pruned growth on
    (``gf_prune_tol`` not 0) and refinement rounds above 0. **Collective.** Returns the (possibly spliced) triple."""
    matsubara, realaxis, gf_report = solved
    if gf_refine is None or gf_refine.rounds <= 0 or not gf_prune_tol:
        return solved  # replicated: nothing a tighter selection could change
    blocks = judge["blocks"]
    flags = np.zeros(len(blocks), dtype=np.int8)
    if comm is None or comm.rank == 0:
        try:
            failing = _failing_blocks(family_matsubara=matsubara, family_realaxis=realaxis, **judge)
            units = list(gf_report.units) if gf_report is not None else []
            flags[_blocks_to_tighten(failing, units)] = 1
        except Exception as err:
            flags[:] = 0
            report(f"The self-energy check could not be run before the re-solve ({err}); no block is re-solved.")
    if comm is not None and comm.size > 1:
        comm.Bcast(flags, root=0)
    chosen = [int(i) for i in np.flatnonzero(flags)]
    if not chosen:
        return solved
    tight = replace(
        gf_refine,
        grow_tol=(GROW_TOL if gf_refine.grow_tol is None else gf_refine.grow_tol) * RESOLVE_GROW_TOL_FACTOR,
        rounds=gf_refine.rounds * RESOLVE_ROUNDS_FACTOR,
    )
    new_matsubara, new_realaxis, new_report = solve_gf([blocks[i] for i in chosen], tight)
    if comm is None or comm.rank == 0:
        for family, new in ((matsubara, new_matsubara), (realaxis, new_realaxis)):
            if family is not None and new is not None:
                for k, block_i in enumerate(chosen):
                    family[block_i] = new[k]
        if gf_report is not None and new_report is not None:
            kept = [u for u in gf_report.units if u.block not in chosen]
            offset = 1 + max((u.unit for u in kept), default=-1)  # unit numbers stay unique across the two solves
            gf_report.units = kept + [replace(u, block=chosen[u.block], unit=offset + u.unit) for u in new_report.units]
        n_units = 0 if new_report is None else sum(u.retained is not None for u in new_report.units)
        report(
            f"The self-energy of {len(chosen)} block(s) of orbitals {[list(blocks[i]) for i in chosen]} has negative "
            f"spectral weight although not all of their determinant sets were limited by the determinant cap or the "
            f"memory limit: re-solved {n_units} calculation(s) with a finer selection of determinants where the "
            "solver could refine (others come out unchanged). The check is repeated below.",
            level=V_RESULT,  # it changes the result, so it is never hidden
            flush=True,
        )
    return matsubara, realaxis, gf_report


def _failing_blocks(*, family_matsubara, family_realaxis, iw, w, delta, estimator, sb, blocks, cluster_label, tol):
    """``{block_i: [(mesh label, mesh, record), ...]}`` for the blocks whose self-energy is acausal beyond ``tol`` on
    a mesh. Rank 0 (where the Green's functions live); not collective."""
    failing = {}
    for label, mesh, fam, d in (("Real frequency", w, family_realaxis, delta), ("Matsubara", iw, family_matsubara, 0)):
        _sigma, _comp, reports = _sigma_collect(
            mesh, fam, delta=d, estimator=estimator, solver_basis=sb, cluster_label=cluster_label, blocks=blocks
        )
        for block_i, record in reports.items():
            if record["worst_ratio"] > tol:
                failing.setdefault(block_i, []).append((label, mesh, record))
    return failing


def _blocks_to_tighten(failing, units):
    """The failing blocks a tighter selection can still help: those with a unit that neither froze at the
    determinant cap nor at the memory limit (a capped unit's support is final, whatever the budget) nor is closed
    under ``H`` (it already holds every determinant ``H`` reaches: there is nothing left to select)."""
    return sorted(
        block_i
        for block_i in failing
        if any(
            u.block == block_i and u.retained is not None and not (u.cap_hit or u.memory_frozen or u.closed)
            for u in units
        )
    )


def _attribute_failures(
    *,
    gf_report,
    family_matsubara,
    family_realaxis,
    iw,
    w,
    delta,
    estimator,
    sb,
    blocks,
    comm,
    report,
    cluster_label,
    tol,
):
    """Attribute a self-energy causality failure: print, on rank 0, which blocks fail, where, and what bounds the
    accuracy of their units. Returns the same text (rank 0; ``""`` when nothing fails) for the final failure message.
    Nothing is raised or re-solved here: the caller's checks judge ``G`` as they always did. Not collective:
    non-root ranks return ``""`` at once and nothing waits on the text."""
    if comm is not None and comm.rank != 0:
        return ""
    failing = _failing_blocks(
        family_matsubara=family_matsubara,
        family_realaxis=family_realaxis,
        iw=iw,
        w=w,
        delta=delta,
        estimator=estimator,
        sb=sb,
        blocks=blocks,
        cluster_label=cluster_label,
        tol=tol,
    )
    if not failing:
        return ""
    poles = _bath_poles(sb) if w is not None else None
    units = list(gf_report.units) if gf_report is not None else []
    lines = []
    for block_i in sorted(failing):
        lines += _attribute_block(block_i, blocks[block_i], failing[block_i], units, poles, delta, tol)
    report("\n".join(lines), level=V_RESULT, flush=True)
    return "\n".join(lines)


def _report_phase_time(report, phase, t_start):
    """One ``Wall time:`` line per solver phase at ``-v``, measured on the reporting rank.

    Every phase ends in collectives, so the root rank's elapsed time is the phase's wall time to
    within the last collective's skew. No collective here: a timing line must not add one.
    """
    report(f"Wall time: {phase} {time.perf_counter() - t_start:.1f} s", level=V_SUMMARY, flush=True)


def _member_coefficients(weights, kept_shares):
    """Merge coefficients of the charge-sector members' Green's functions.

    A member's G is normalised over its kept states, so its weight in the merge is its ensemble weight times the
    share of its Boltzmann weight those kept states carry, renormalised over the members that remain.  One
    convention for a member that lost some states and for one that lost all of them (``kept_share`` 0: no weight).
    """
    share = [w * k for w, k in zip(weights, kept_shares)]
    total = sum(share)
    return [x / total for x in share]


def _drop_low_weight_manifolds(
    psis, es, tau, min_weight, slaterWeightMin, comm=None, *, e_ref=None, z_before=0.0, exempt_ground=True
):
    """Drop whole degenerate manifolds whose Boltzmann weight per state is below ``min_weight``.

    The eigensolver keeps every state inside the energy window ``-tau*ln(1e-4)``
    (:func:`average.energy_cut`), which the ground state and the double-counting search also use.
    For the Green's function each retained state costs a full set of work units, whatever its
    weight; ``gf_min_weight`` lets a run spend them only on the states that matter. A manifold is
    kept or dropped whole -- splitting one would make the result depend on which members the
    eigensolver happened to return -- and the ground manifold is always kept. The thermal
    average over what remains is renormalised by the Green's-function accumulators themselves.

    The decision is taken on the root rank and broadcast, so every rank keeps the same states
    (``comm`` collective; ``None`` for a serial call).

    For a charge-sector ensemble the weights are normalised across the members solved so far: ``e_ref`` is the
    first member's realised ground energy and ``z_before`` the sum of ``exp(-(E - e_ref)/tau)`` over the earlier
    members' states, so a manifold's weight is ``exp(-(E - e_ref)/tau) / (z_before + this member's sum)``.  Later
    members only lower it, so the rule stays conservative.  Only the global ground manifold is exempt
    (``exempt_ground=False`` for every later member, whose states may all be dropped).  With the defaults the
    rule is the single-member one, unchanged.

    Returns
    -------
    (psis, es, dropped)
        The kept states and energies, in their original order (``es`` keeps its type), and one
        ``(E - E0, normalised weight)`` pair per dropped state.
    """
    e = np.real(np.asarray(es, dtype=complex))
    order = np.argsort(e, kind="stable")
    e0 = e[order[0]] if e_ref is None else e_ref
    weights = np.exp(-(e - e0) / tau)
    weights /= z_before + weights.sum()
    e_sorted = e[order]
    groups = degenerate_groups(e_sorted, tol=_degeneracy_tol(e_sorted, slaterWeightMin))
    keep = sorted(
        int(order[j])
        for g_i, group in enumerate(groups)
        if (g_i == 0 and exempt_ground) or max(weights[order[j]] for j in group) >= min_weight
        for j in group
    )
    if comm is not None:
        keep = comm.bcast(keep, root=0)
    kept = set(keep)
    dropped = [(float(e[i] - e0), float(weights[i])) for i in range(len(e)) if i not in kept]
    kept_es = es[keep] if isinstance(es, np.ndarray) else [es[i] for i in keep]
    return [psis[i] for i in keep], kept_es, dropped


def _holds_the_global_ground(first, es, e_ref):
    """Whether this member's lowest manifold is the global ground manifold, which the drop rule never removes.

    The first member sets ``e_ref``; a later member holds it only when its walk was mis-ranked and it realised a
    lower energy than ``e_ref``.
    """
    return bool(first or float(np.min(np.real(np.asarray(es)))) < e_ref)


def _inherit_gf_caps(basis_size, shared):
    """The auto GF caps a member inherits from the first member's (``shared``), except those below its own support.

    A calculation has one cap, so a later member normally runs at the pinned number. A pinned cap smaller than the
    member's own ground-state basis (``basis_size`` determinants) would freeze its units at their seeds (the floor
    in ``gf_units._colors_affording``), so such a pin is left out and that kernel is sized afresh for the member.
    ``shared`` ``None`` (no member has pinned yet) inherits nothing.
    """
    if shared is None:
        return {}
    return {key: pin for key, pin in shared.items() if pin[0] >= int(basis_size)}


def calc_selfenergy(
    model, meshes, basis, solver, *, comm, verbosity=0, cluster_label="cluster", cap_ledger=None, report_dir=None
):
    """Calculate the self energy of the impurity.

    Parameters
    ----------
    model : impurityModel.ed.model.ImpurityModel
        The impurity problem: the non-interacting Hamiltonian ``h0`` (single-index operator
        form), the Coulomb tensor ``u4``, the impurity orbital layout ``impurity_orbitals``
        (flat per-group spin-orbital index lists; the bath orbitals and their valence/
        conduction split are derived from ``h0`` internally), and ``rot_to_spherical``.
    meshes : impurityModel.ed.model.Meshes
        Matsubara (``iw``) and real (``w``) frequency meshes and the real-axis smearing
        (``delta``); either mesh may be ``None`` to skip that output.
    basis : impurityModel.ed.model.BasisOptions
        Many-body basis construction: nominal occupation, mixed valence, the occupation
        window ``dN``, the determinant budget ``truncation_threshold`` (``None`` derives the
        cap from available per-rank memory; ``np.inf`` disables capping), chain restrictions,
        spin-flip determinants, occupation cutoff, minimum Slater weight and temperature.
    solver : impurityModel.ed.model.SolverOptions
        Green's-function convergence and truncation options,
        reorthogonalization mode, dense cutoff and the sparse-Green flag. See
        :func:`impurityModel.ed.greens_function.get_Greens_function`.
    comm : MPI.Comm or None
        MPI communicator.
    verbosity : int, optional
        Verbosity level.
    cluster_label : str, optional
        Label for the cluster.
    cap_ledger : impurityModel.ed.memory_estimate.CapLedger, optional
        Carries an auto ground-state cap between calls (P10): its ``ceiling`` lowers this call's auto cap and
        ``resolved`` receives the cap used. A cap the user set is never touched.

    Returns
    -------
    dict
        Dictionary containing self-energy, Green's function, thermal density matrix, and ground state info.
    """
    config.assert_uniform(comm)  # collective: a rank-divergent env knob is an error, not a deadlock
    gs = solve_valence_ground_state(
        model,
        basis,
        solver,
        comm=comm,
        verbosity=verbosity,
        cluster_label=cluster_label,
        cap_ledger=cap_ledger,
        report_dir=report_dir,
    )
    return selfenergy_from_ground_state(gs, meshes, solver, verbosity=verbosity, release=True)


def selfenergy_from_ground_state(gs, meshes, solver, *, verbosity=0, release=False, restart=None):
    """The self-energy of a finished valence ground state: the second stage of :func:`calc_selfenergy`.

    Collective on ``gs.problem.comm``. ``gs`` is :func:`~impurityModel.ed.gs_problem.solve_valence_ground_state`'s
    result; everything bound to the ground state (``tau``, the amplitude floor, the solver basis, the Hamiltonian)
    is read from it, and ``meshes``/``solver`` supply the Green's-function side. Each member's Green's function and
    moments run in the walk's order (the first member sizes the auto GF cap the others inherit).

    ``release=True`` drops each member's states and basis (:meth:`GroundStateResult.release`) as soon as its
    Green's function, retry and moments are done, so at most one member's GF runs beside the others' held states.
    With ``release=False`` (the default) every member stays held for another consumer, at that memory cost.

    With a ``restart`` (:class:`~impurityModel.ed.restart.RestartFolder`, the one ``gs`` came from) each finished
    Green's-function calculation is stored there, and those already in it are not repeated.

    Returns the dict :func:`calc_selfenergy` returns. A self-energy that is not causal raises
    :class:`~impurityModel.ed.sigma.UnphysicalGreensFunctionError` on every rank, after rank 0 saved everything that
    was computed to ``selfenergy-<label>-acausal.h5``, beside the ground-state report.
    """
    problem = gs.problem
    ctx = problem.context
    comm = problem.comm
    config.assert_uniform(comm)  # collective: a rank-divergent env knob is an error, not a deadlock
    sb = ctx.sb
    basis = ctx.basis_options
    cluster_label = ctx.cluster_label
    iw = meshes.iw
    w = meshes.w
    delta = meshes.delta
    tau = problem.spec.tau
    occ_cutoff = basis.occ_cutoff
    slaterWeightMin = problem.slater_weight_min
    dN = basis.dN
    sparse_green = solver.sparse_green
    gf_prune_tol = solver.resolved_gf_prune_tol
    gf_first_shell_tol = solver.gf_first_shell_tol
    gf_pt2_tol = solver.resolved_gf_pt2_tol
    gf_refine_rounds = solver.resolved_gf_refine_rounds
    gf_refine = RefineSpec(
        rounds=gf_refine_rounds,
        tol=REFINE_TOL if solver.gf_refine_tol is None else solver.gf_refine_tol,
        swap=REFINE_SWAP if solver.gf_refine_swap is None else solver.gf_refine_swap,
    )  # rounds=0 still carries the shift tables: the per-unit peak-shift report needs them
    gf_tol = solver.gf_tol
    gf_real_tol = solver.gf_real_tol
    gf_min_weight = solver.gf_min_weight
    causality_tol = DEFAULT_CAUSALITY_TOL if solver.sigma_causality_tol is None else solver.sigma_causality_tol
    estimator = make_estimator(solver.sigma_method)

    # MPI variables
    rank = comm.rank if comm is not None else 0
    report = Reporter(verbosity, rank)

    h = problem.h
    h0_solve = sb.h0_solve
    block_structure = sb.block_structure
    total_impurity_orbitals = sb.total_impurity_orbitals
    sum_bath_states = sb.sum_bath_states
    if gf_refine is not None:
        tables, check_tables = _refine_tables(
            sb,
            [block_structure.blocks[block_i] for block_i in block_structure.inequivalent_blocks],
            w,
            iw,
            delta,
            comm,
        )
        gf_refine = replace(gf_refine, tables=tables, check_tables=check_tables)
    inequivalent_blocks = [block_structure.blocks[block_i] for block_i in block_structure.inequivalent_blocks]
    # Sort the flattened indices: the groups enumerate the impurity orbitals in
    # block order (e.g. eg [0,1,5,6] before t2g [2,3,4,7,8,9]), but h/thermal_rho below
    # are in the input-basis orbital order. get_greens_function_moments indexes h
    # with this list, so an unsorted list would permute the extracted moments against it.
    impurity_indices = sorted(orb for blocks_ in sb.impurity_orbitals.values() for block in blocks_ for orb in block)
    running = {
        "e_ref": None,
        "z": 0.0,
        "gf_caps": None,
    }  # the drop rule's normalisation across the charge-sector members so far

    def _impurity_gf(families):
        if families is None:
            return None
        return [estimator.impurity_gf(g, block) for g, block in zip(families, inequivalent_blocks)]

    # The solver basis is the caller's basis: results need no rotation, only reassembly from the blocks.
    def _reassemble(block_list):
        """Reassemble per-inequivalent-block matrices into the full impurity matrix."""
        if block_list is None:
            return None
        return build_full_greens_function(block_list, block_structure)

    def save_failed(result, message):
        path = selfenergy_filename(f"{cluster_label}-acausal", ctx.report_dir)
        write_selfenergy_result(path, cluster_label, result, meshes, ground_state=gs.summary(), failed_check=message)
        return path

    def check_green(families_matsubara, families_realaxis):
        """Raise on every rank when the impurity Green's function is unphysical, after saving it (collective)."""
        green = _impurity_gf(families_matsubara), _impurity_gf(families_realaxis)
        failures = [_unphysical_green(g, label) for g, label in zip(green, ("Matsubara", "Real frequency"))]
        _save_and_raise(
            comm,
            [failure for failure in failures if failure is not None],
            lambda message: save_failed(dict(zip(("gs_matsubara", "gs_realaxis"), map(_reassemble, green))), message),
        )

    def member_moments(psis, es, ground_state_basis):
        """The spectral moments M1..M3 of one set of thermal states (collective; replicated result).

        Built from the exact interacting Green's-function spectral moments -- collective (applies h + Allreduce),
        so run unconditionally on every rank. Only the inequivalent blocks' moments are consumed (the entries
        between blocks vanish by symmetry), so only those blocks' seeds are applied.
        """
        report("Calculating self-energy moments ...")
        t_phase = time.perf_counter()
        M = get_greens_function_moments(
            psis, es, tau, ground_state_basis, h, impurity_indices, blocks=inequivalent_blocks
        )
        _report_phase_time(report, "self-energy moments", t_phase)
        return M

    def member_gf(psis, es, ground_state_basis, truncation, convergence, label="", member_weight=None, finished=None):
        """The interacting Green's function and moments of one set of thermal states (a charge-sector member).

        Collective. Returns ``None`` when the drop rule removes every state of the member (a minority member
        whose whole manifold is below ``gf_min_weight``), else a dict of the member's own thermally averaged
        families, spectral moments ``M`` and the settle-retry note. The averages are normalised over the member's
        kept states, exactly as for a single sector; the caller weights the members.
        """
        if running["e_ref"] is None:
            running["e_ref"] = float(np.min(np.real(np.asarray(es))))
        negligible = member_weight is not None and member_weight < config.ENSEMBLE_GF_MIN_MEMBER_WEIGHT
        if negligible:
            # The plan's weight is the walk's. A member the walk mis-ranked can realise the global ground state
            # (review H-MV6) and is then dominant, with a realised weight near 1: it is never skipped. The energies
            # are rank-local and the skip decides a collective, so rank 0's verdict holds.
            holds = _holds_the_global_ground(running["z"] == 0.0, es, running["e_ref"])
            negligible = not (comm.bcast(holds, root=0) if comm is not None else holds)
        if negligible:
            # A negligible member (PERF-MV-a): no Green's function. Its Boltzmann weight still counts towards the
            # running sum the drop rule of later members measures against, as for a member gf_min_weight empties.
            running["z"] += float(np.exp(-(np.real(np.asarray(es)) - running["e_ref"]) / tau).sum())
            report(
                f"{label}ensemble member of weight {member_weight:.2e} is below "
                f"{config.ENSEMBLE_GF_MIN_MEMBER_WEIGHT:g}: no Green's function; the self-energy merges the "
                "other members, renormalised.",
                level=V_RESULT,  # it changes the result, so it is never hidden
            )
            return None
        first = running["z"] == 0.0
        restrictions = ground_state_basis.restrictions
        if restrictions is not None:
            report("Restrictions on ground-state occupation:", level=V_DETAIL)
            for indices, limits in restrictions.items():
                report(f"  {sorted(indices)} : {limits}", level=V_DETAIL)

        ensemble_es = es
        if gf_min_weight is not None:
            psis, es, dropped = _drop_low_weight_manifolds(
                psis,
                es,
                tau,
                gf_min_weight,
                slaterWeightMin,
                comm,
                e_ref=running["e_ref"],
                z_before=running["z"],
                exempt_ground=_holds_the_global_ground(first, es, running["e_ref"]),
            )
            if dropped:
                report(
                    f"gf_min_weight {gf_min_weight:g}: dropped {len(dropped)} of {len(ensemble_es)} thermal "
                    f"state(s) (E-E0 = {', '.join(f'{de:.4g}' for de, _w in dropped)}; total Boltzmann weight "
                    f"{sum(w for _de, w in dropped):.3e}) from the Green's function and self-energy.",
                    level=V_RESULT,  # it changes the result, so it is never hidden
                )
        boltz = np.exp(-(np.real(np.asarray(ensemble_es)) - running["e_ref"]) / tau)
        running["z"] += float(boltz.sum())
        # the share of the member's Boltzmann weight its kept states carry (1.0 unless gf_min_weight dropped some)
        kept_share = float(np.exp(-(np.real(np.asarray(es)) - running["e_ref"]) / tau).sum() / boltz.sum())
        if len(es) == 0:
            report(
                f"{label}every thermal state of this member is below gf_min_weight; the member is skipped.",
                level=V_RESULT,  # it changes the result, so it is never hidden
            )
            return None

        report.banner("Interacting Green's function")
        report(f"{label}Considering {len(es)} eigenstate(s) for the spectra.")
        report("Calculating interacting Green's function ...", flush=True)
        t_phase = time.perf_counter()

        def solve_gf(solve_blocks, refine):
            return get_Greens_function(
                matsubara_mesh=iw,
                omega_mesh=w,
                psis=psis,
                es=es,
                tau=tau,
                basis=ground_state_basis,
                hOp=h,
                delta=delta,
                blocks=solve_blocks,
                verbose=verbosity >= 1,
                verbose_extra=verbosity >= 2,
                reort=None,  # off, except on a small frozen support (gf_convergence.GF_FULL_REORT_MAX), solved exactly
                dN=dN,
                occ_cutoff=occ_cutoff,
                slaterWeightMin=slaterWeightMin,
                sparse=sparse_green,
                gf_prune_tol=gf_prune_tol,
                gf_first_shell_tol=gf_first_shell_tol,
                gf_pt2_tol=gf_pt2_tol,
                gf_refine=refine,
                gf_tol=gf_tol,
                gf_real_tol=gf_real_tol,
                ensemble_es=ensemble_es,
                operator_families=lambda block: estimator.operator_families(block, sb),
                finished_units=finished,
            )

        gs_matsubara, gs_realaxis, gf_report = solve_gf(inequivalent_blocks, gf_refine)

        if running["gf_caps"] is None:
            running["gf_caps"] = gf_run_state(ground_state_basis).pins or None
        _report_phase_time(report, "Green's function", t_phase)
        # get_Greens_function resolved the estimator's operator families; the impurity Green's
        # function is the leading block of each (the whole of it for the Dyson estimator).
        family_matsubara, family_realaxis = gs_matsubara, gs_realaxis

        check_green(family_matsubara, family_realaxis)

        # A block whose self-energy is acausal although none of its units hit the cap or the memory limit is solved
        # once more with a tighter selection (replicated decision: rank 0 judges, the flags are broadcast, and every
        # rank then makes the same collective call). The unit table below describes the result that is kept.
        family_matsubara, family_realaxis, gf_report = _resolve_failing_blocks(
            solve_gf,
            gf_refine,
            gf_prune_tol,  # 0 under gf_pt2_tol: the second-order rule has no finer setting to re-solve with
            (family_matsubara, family_realaxis, gf_report),
            judge=dict(
                iw=iw,
                w=w,
                delta=delta,
                estimator=estimator,
                sb=sb,
                blocks=inequivalent_blocks,
                cluster_label=cluster_label,
                tol=causality_tol,
            ),
            comm=comm,
            report=report,
        )
        check_green(family_matsubara, family_realaxis)
        if rank == 0 and gf_report is not None:
            gf_report.add("ground state", check_ground_state_truncation(truncation, convergence))
            # Always shown (this is the diagnostics report itself, not detail): only
            # problem rows at the terse default, the full table from -v.
            report(gf_report.render(only_problems=not report.enabled(V_SUMMARY)), level=V_RESULT)
        # A self-energy that fails the causality check is attributed (which units bound its accuracy); the checks
        # below judge G as they always did.
        retry_note = _attribute_failures(
            gf_report=gf_report,
            family_matsubara=family_matsubara,
            family_realaxis=family_realaxis,
            iw=iw,
            w=w,
            delta=delta,
            estimator=estimator,
            sb=sb,
            blocks=inequivalent_blocks,
            comm=comm,
            report=report,
            cluster_label=cluster_label,
            tol=causality_tol,
        )

        M = member_moments(psis, es, ground_state_basis)
        return {
            "matsubara": family_matsubara,
            "realaxis": family_realaxis,
            "M": M,
            "note": retry_note,
            "es": es,
            "kept_share": kept_share,
        }

    # The interacting Green's function of every member, in the order the walk visited them: the first member sizes
    # the auto GF cap every later one inherits, and the drop rule normalises against the members so far. The
    # results are kept in the realised order, the order the merge sums them in.
    gs_info = gs.gs_info
    thermal_rho = gs.thermal_rho
    member_results = [None] * len(gs.members)
    # What the units depend on besides the ground state. Every solver option is among it, so that a new one cannot be
    # forgotten, except the tolerance of the check made on the finished self-energy.
    unit_settings = {
        "solver": replace(solver, sigma_causality_tol=None),
        "meshes": meshes,
        "occ_cutoff": occ_cutoff,
        "dN": dN,
        "slater_weight_min": slaterWeightMin,
    }
    for gs_member in sorted(gs.members, key=lambda m: m.visit_index):
        # The auto GF cap is sized once, by the first member's first stage, and every later member runs at the
        # same cap: a calculation has one cap, not one per member. The member's GF state lives in its own run
        # scope, so the ground-state basis keeps none of it.
        pins = _inherit_gf_caps(gs_member.basis.size, running["gf_caps"])
        clear_masks(h)
        with gf_run_scope(gs_member.basis, GfRunState(pins=pins)):
            member_results[gs_member.realised_index] = member_gf(
                gs_member.states,
                gs_member.es,
                gs_member.basis,
                gs_member.truncation,
                gs_member.convergence,
                label=f"[N_total = {gs_member.total}] ",
                member_weight=gs_member.member.walk_weight,
                finished=None if restart is None else restart.units(gs_member.total, unit_settings),
            )
        if release:
            gs.release(gs_member, by="selfenergy_from_ground_state")
    ensemble = gs_info["ensemble"]
    weights = [m["weight"] for m in ensemble["members"]]
    live = [(wt, r) for wt, r in zip(weights, member_results) if r is not None]
    if len(live) == 1:
        merged = live[0][1]
    else:
        # A member's G is normalised over its kept states; its weight in the merge is the share of the ensemble its
        # kept states carry (c_s x kept share), renormalised over the members that remain -- the same convention
        # for a member that lost some states and one that lost all of them.
        def _merge():
            coeff = _member_coefficients([wt for wt, _ in live], [r["kept_share"] for _, r in live])

            def _combine(key):
                parts = [r[key] for _, r in live]
                if parts[0] is None:  # non-root ranks hold None
                    return None
                return [sum(c * part[i] for c, part in zip(coeff, parts)) for i in range(len(parts[0]))]

            merged = {
                "matsubara": _combine("matsubara"),
                "realaxis": _combine("realaxis"),
                "M": sum(c * r["M"] for c, (_, r) in zip(coeff, live)),
                "note": "\n".join(r["note"] for _, r in live if r["note"]),
                "es": live[0][1]["es"],
            }
            return merged

        # Rank 0 holds the families, the others None: a failure of the merge on one rank is raised on all.
        merged = on_every_rank(comm, _merge)
    family_matsubara, family_realaxis = merged["matsubara"], merged["realaxis"]
    retry_note, M = merged["note"], merged["M"]
    gs_matsubara = _impurity_gf(family_matsubara)
    gs_realaxis = _impurity_gf(family_realaxis)
    if len(live) > 1:
        # The merged Green's function is judged as one; a failure is reported, not retried.
        check_green(family_matsubara, family_realaxis)

    report.banner("Self-energy")
    report("Calculating self-energy ...")

    def _self_energies():
        return [
            _self_energy_on_mesh(
                mesh,
                families,
                delta=broadening,
                estimator=estimator,
                solver_basis=sb,
                cluster_label=cluster_label,
                blocks=inequivalent_blocks,
                label=label,
                tol=causality_tol,
            )
            for label, mesh, families, broadening in (
                ("Real frequency", w, family_realaxis, delta),
                ("Matsubara", iw, family_matsubara, 0),
            )
        ]

    # Rank 0 holds the Green's functions, the others None: an error there is raised on every rank.
    (sigma_real, real_failure), (sigma, matsubara_failure) = on_every_rank(comm, _self_energies)

    sigma_full = _reassemble(sigma)
    sigma_real_full = _reassemble(sigma_real)
    gs_matsubara_full = _reassemble(gs_matsubara)
    gs_realaxis_full = _reassemble(gs_realaxis)

    # High-frequency self-energy moments Sigma_1, Sigma_2 from the spectral moments M, replicated after the
    # reduction (so the conversion and block-symmetrisation below are identical on all ranks: pure numpy).
    hcorr, v_full, _, h_bath = get_hcorr_v_hbath(h0_solve, total_impurity_orbitals, sum_bath_states)
    sigma_inf_s, sigma_1_s, sigma_2_s = get_Sigma_moments(M, hcorr, v_full, h_bath)

    def _reassemble_moment(full_s):
        """Match a full moment matrix against the GF blocks."""
        return _reassemble([full_s[np.ix_(block, block)] for block in inequivalent_blocks])

    sigma_static = _reassemble_moment(sigma_inf_s)
    sigma_moment_1 = _reassemble_moment(sigma_1_s)
    sigma_moment_2 = _reassemble_moment(sigma_2_s)

    # Predicted-vs-measured peak feedback for re-calibrating the byte model on
    # production-size runs (doc/plans/truncation_reliability.md). Collective on comm,
    # so it runs unconditionally; only the printing is verbosity-gated.
    log_peak_vs_predicted(ctx.memory_budget, comm=comm, verbose=verbosity > 0, label=cluster_label)

    result = {
        "sigma": sigma_full,
        "sigma_real": sigma_real_full,
        "sigma_static": sigma_static,
        "sigma_moment_1": sigma_moment_1,
        "sigma_moment_2": sigma_moment_2,
        "gs_matsubara": gs_matsubara_full,
        "gs_realaxis": gs_realaxis_full,
        "thermal_rho": thermal_rho,
        "rhos": gs_info["rhos"],
        # The energies `rhos` belongs to: the union of the members' thermal states, ascending, labelled by
        # gs_ensemble["state_sector"] (review H-MV4); one sector: that sector's.
        "gs_energies": np.asarray(ensemble["es"]),
        "block_structure": block_structure,
        # None unless the truncation_threshold bound the ground-state basis; a dict with
        # the fixed-budget CIPSI refinement summary otherwise (see CIPSISolver.expand).
        "gs_truncation": gs_info.get("truncation"),
        "gs_excitation_bounds": gs_info.get("excitation_bounds"),
        # The ground state's residual PT2 energy against its tolerance (CIPSISolver.expand's
        # `convergence_report`): the error bar on the ground-state energy.
        "gs_convergence": gs_info.get("convergence"),
        # The charge-sector ensemble record: members, weights c_s, global e0 (one member when mixed_valence is off).
        "gs_ensemble": ensemble,
    }
    failures = [failure for failure in (real_failure, matsubara_failure) if failure is not None]
    if failures and retry_note:
        failures.append(retry_note)
    if failures and restart is not None and restart.writable:
        failures.append(
            f"To accept this self-energy, raise sigma_causality_tol and start the run again: the finished parts are in "
            f"{restart.path}, so nothing is computed again."
        )
    _save_and_raise(comm, failures, lambda message: save_failed(result, message))
    return result
