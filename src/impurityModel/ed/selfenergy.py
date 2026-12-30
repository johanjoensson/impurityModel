import time
from dataclasses import replace

import numpy as np

from impurityModel.ed import config
from impurityModel.ed.archive import selfenergy_filename, write_selfenergy_result
from impurityModel.ed.causality import UnphysicalGreensFunctionError, find_violation, orbitals_text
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
from impurityModel.ed.memory_estimate import log_peak_vs_predicted
from impurityModel.ed.mpi_root import on_every_rank
from impurityModel.ed.sigma import (  # noqa: F401
    get_hcorr_v_hbath,
    get_sigma,
    get_Sigma_moments,
    get_Sigma_static,
    hyb,
)
from impurityModel.ed.sigma_estimators import AXES, axes, make_estimator, solve_blocks
from impurityModel.ed.solver_basis import (  # noqa: F401
    _per_group_occupation,
    prepare_solver_basis,
    solver_basis_for,
)
from impurityModel.ed.utils import V_DETAIL, V_RESULT, V_SUMMARY, Reporter

#: Relative tolerance of the self-energy causality check when ``SolverOptions.sigma_causality_tol`` is unset: above
#: roundoff, below the lobe a real run hit at a sharp hybridization resonance (a genuine artifact stays an error).
DEFAULT_CAUSALITY_TOL = 1e-3

#: Where the result dict has the self-energy and the Green's function of each axis (:data:`sigma_estimators.AXES`).
_SIGMA_KEYS = dict(zip(AXES, ("sigma", "sigma_real")))
_GREEN_KEYS = dict(zip(AXES, ("gs_matsubara", "gs_realaxis")))


def _save_and_raise(comm, message, save):
    """Raise on every rank when a check failed, after rank 0 saved what was computed.

    ``message`` is rank 0's (the results live there): what is wrong with them, or ``None``. ``save(message)`` writes
    the results and returns the file's name. **Collective on** ``comm``: call it unconditionally on every rank, so that
    all of them raise at the same point or none does.
    """
    saved_to = None
    if message is not None:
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

    # The solver basis is the caller's basis: results need no rotation, only reassembly from the blocks.
    def _reassemble(block_list):
        """Reassemble per-inequivalent-block matrices into the full impurity matrix."""
        return build_full_greens_function(block_list, block_structure)

    def save_failed(result, message):
        path = selfenergy_filename(f"{cluster_label}-acausal", ctx.report_dir)
        write_selfenergy_result(path, cluster_label, result, meshes, ground_state=gs.summary(), failed_check=message)
        return path

    def check_green(families):
        """Raise on every rank when the impurity Green's function is not causal, after saving it (collective).

        The solver's continued fraction is causal by construction, whatever determinants were left out: a violation is
        a numerical failure, which no setting makes acceptable.
        """
        texts, green = [], {}
        if rank == 0:
            by_axis = dict(zip(AXES, families))
            for axis, (mesh, _delta) in axes(meshes).items():
                green[axis] = [estimator.impurity_gf(g, block) for g, block in zip(by_axis[axis], inequivalent_blocks)]
                for block, g in zip(inequivalent_blocks, green[axis]):
                    violation = find_violation(g)
                    if violation is not None:
                        texts.append(
                            f"The {axis} Green's function of {orbitals_text(block)} is not causal, which can only be a "
                            f"numerical failure: {violation.describe(mesh, block)}"
                        )

        def save(message):
            return save_failed({_GREEN_KEYS[axis]: _reassemble(g) for axis, g in green.items()}, message)

        _save_and_raise(comm, "\n".join(texts) or None, save)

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
        families, spectral moments ``M`` and the records of its ``units``. The averages are normalised over the
        member's kept states, exactly as for a single sector; the caller weights the members.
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

        # get_Greens_function resolves the estimator's operator families; the impurity Green's function is the leading
        # block of each (the whole of it for the Dyson estimator).
        *families, gf_report = get_Greens_function(
            matsubara_mesh=iw,
            omega_mesh=w,
            psis=psis,
            es=es,
            tau=tau,
            basis=ground_state_basis,
            hOp=h,
            delta=delta,
            blocks=inequivalent_blocks,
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
            gf_refine=gf_refine,
            gf_tol=gf_tol,
            gf_real_tol=gf_real_tol,
            ensemble_es=ensemble_es,
            operator_families=lambda block: estimator.operator_families(block, sb),
            finished_units=finished,
        )
        if running["gf_caps"] is None:
            running["gf_caps"] = gf_run_state(ground_state_basis).pins or None
        _report_phase_time(report, "Green's function", t_phase)
        check_green(families)
        if rank == 0 and gf_report is not None:
            gf_report.add("ground state", check_ground_state_truncation(truncation, convergence))
            # Always shown (this is the diagnostics report itself, not detail): only
            # problem rows at the terse default, the full table from -v.
            report(gf_report.render(only_problems=not report.enabled(V_SUMMARY)), level=V_RESULT)

        M = member_moments(psis, es, ground_state_basis)
        return {"families": families, "M": M, "kept_share": kept_share}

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

            def _combine(parts):
                if parts[0] is None:  # a mesh nobody asked for, and every rank but the root
                    return None
                return [sum(c * part[i] for c, part in zip(coeff, parts)) for i in range(len(parts[0]))]

            return {
                "families": [_combine(parts) for parts in zip(*(r["families"] for _, r in live))],
                "M": sum(c * r["M"] for c, (_, r) in zip(coeff, live)),
            }

        # Rank 0 holds the families, the others None: a failure of the merge on one rank is raised on all.
        merged = on_every_rank(comm, _merge)
    families, M = merged["families"], merged["M"]
    if len(live) > 1:
        # The merged Green's function is judged as one; a failure is reported, not retried.
        check_green(families)

    report.banner("Self-energy")
    report("Calculating self-energy ...")

    def solve():
        # Rank 0 holds the Green's functions, the others None: an error there is raised on every rank.
        return solve_blocks(estimator, families, inequivalent_blocks, meshes, sb) if rank == 0 else []

    solved = on_every_rank(comm, solve)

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
        # On rank 0, for the axes asked for; None otherwise.
        **dict.fromkeys([*_SIGMA_KEYS.values(), *_GREEN_KEYS.values()]),
        "sigma_static": sigma_static,
        "sigma_moment_1": sigma_moment_1,
        "sigma_moment_2": sigma_moment_2,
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
    for axis in axes(meshes) if solved else ():
        result[_SIGMA_KEYS[axis]] = _reassemble([block.sigma[axis] for block in solved])
        result[_GREEN_KEYS[axis]] = _reassemble([block.green[axis] for block in solved])

    texts = []
    for block in solved:
        failing = block.failing(causality_tol)
        texts += block.describe(failing, meshes)
        for text in block.describe({k: v for k, v in block.violations.items() if k not in failing}, meshes):
            report(f"warning (within sigma_causality_tol = {causality_tol:g}): {text}", level=V_RESULT, flush=True)
    message = None
    if texts:
        texts.insert(0, f"The self-energy is not causal, by more than sigma_causality_tol = {causality_tol:g} allows.")
        if restart is not None and restart.writable:
            texts.append(
                "To accept this self-energy, raise sigma_causality_tol and start the run again: the finished parts are "
                f"in {restart.path}, so nothing is computed again."
            )
        message = "\n".join(texts)
    _save_and_raise(comm, message, lambda message: save_failed(result, message))
    return result
