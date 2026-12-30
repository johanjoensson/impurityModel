import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from impurityModel.ed import config
from impurityModel.ed.archive import selfenergy_filename, write_selfenergy_result
from impurityModel.ed.causality import UnphysicalGreensFunctionError, find_violation, orbitals_text
from impurityModel.ed.cipsi_solver import _degeneracy_tol

# The double-counting criteria live in their own modules; re-export their public entry points so
# calc_selfenergy's calls and existing selfenergy.<name> callers (and their test patches) resolve
# here unchanged.
from impurityModel.ed.dc_gap import fixed_gap_dc  # noqa: F401
from impurityModel.ed.dc_occupation import fixed_occupation_dc  # noqa: F401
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
from impurityModel.ed.gf_units import GfRunState, gf_run_scope
from impurityModel.ed.greens_function import (
    build_full_greens_function,
    get_Greens_function,
    get_greens_function_moments,
)
from impurityModel.ed.gs_problem import solve_valence_ground_state
from impurityModel.ed.gs_stage import GroundStateMember, clear_masks
from impurityModel.ed.memory_estimate import log_peak_vs_predicted
from impurityModel.ed.mpi_root import from_root, on_every_rank
from impurityModel.ed.sigma import (  # noqa: F401
    get_hcorr_v_hbath,
    get_sigma,
    get_Sigma_moments,
    get_Sigma_static,
    hyb,
)
from impurityModel.ed.sigma_estimators import (
    AXES,
    DysonEstimator,
    ImprovedEstimator,
    axes,
    make_estimator,
    solve_blocks,
)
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
    return {kernel: cap for kernel, cap in shared.items() if cap >= int(basis_size)}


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
        Green's-function convergence and truncation options, dense cutoff, the sparse-Green flag and how the
        self-energy is computed and checked.
    comm : MPI.Comm or None
        MPI communicator.
    verbosity : int, optional
        Verbosity level.
    cluster_label : str, optional
        Label for the cluster.
    cap_ledger : impurityModel.ed.memory_estimate.CapLedger, optional
        Carries an auto ground-state cap between calls (P10): its ``ceiling`` lowers this call's auto cap and
        ``resolved`` receives the cap used. A cap the user set is never touched.
    report_dir : str or Path, optional
        Where the ground-state report files go; ``None``: the current directory.

    Returns
    -------
    dict
        ``sigma``, ``sigma_real``, ``gs_matsubara``, ``gs_realaxis``: the self-energy and the impurity Green's
        function on the two meshes, on rank 0 (``None`` elsewhere, and for a mesh that is ``None``).
        ``sigma_static``, ``sigma_moment_1``, ``sigma_moment_2``: the static part and the first two moments of the
        self-energy. ``thermal_rho``, ``rhos``, ``gs_energies``: the thermal density matrix, each thermal state's
        and their energies. ``gs_ensemble``, ``gs_truncation``, ``gs_convergence``, ``gs_excitation_bounds``: what
        the ground-state solve reports about itself. ``block_structure``, and ``improved_blocks`` (rank 0): the
        blocks whose self-energy is the improved estimator's.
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
    result. Everything bound to the ground state (``tau``, the amplitude floor, the solver basis, the Hamiltonian)
    is read from it; ``meshes`` and ``solver`` supply the Green's-function side.

    A block whose self-energy is not causal within ``solver.sigma_causality_tol`` is computed a second time with the
    improved estimator (:class:`~impurityModel.ed.sigma_estimators.ImprovedEstimator`). ``solver.sigma_method =
    "improved"`` uses that one for all blocks from the start.

    ``release=True`` drops the ground state's states and bases at the end (:meth:`GroundStateResult.release_all`).
    All are needed until then: which block has to be computed again is known only when every charge sector is done.

    With a ``restart`` (:class:`~impurityModel.ed.restart.RestartFolder`, the one ``gs`` came from) each finished
    Green's-function calculation is stored there, and those already in it are not repeated.

    Returns the dict :func:`calc_selfenergy` returns. A self-energy that is still not causal raises
    :class:`~impurityModel.ed.causality.UnphysicalGreensFunctionError` on every rank, after rank 0 saved everything
    that was computed to ``selfenergy-<label>-acausal.h5``, beside the ground-state report.
    """
    comm = gs.problem.comm
    config.assert_uniform(comm)  # collective: a rank-divergent env knob is an error, not a deadlock
    ctx = gs.problem.context
    tol = DEFAULT_CAUSALITY_TOL if solver.sigma_causality_tol is None else solver.sigma_causality_tol
    calculation = _Calculation(gs, meshes, solver, verbosity, restart)
    sigma_static, sigma_1, sigma_2 = calculation.moments
    solved = calculation.solve(make_estimator(solver.sigma_method, sigma_static), range(len(calculation.blocks)))
    if solver.sigma_method != ImprovedEstimator.name:
        calculation.repair(solved, tol)
    if release:
        gs.release_all(by="selfenergy_from_ground_state")

    # Predicted-vs-measured peak feedback for re-calibrating the byte model on
    # production-size runs (doc/plans/truncation_reliability.md). Collective on comm,
    # so it runs unconditionally; only the printing is verbosity-gated.
    log_peak_vs_predicted(ctx.memory_budget, comm=comm, verbose=verbosity > 0, label=ctx.cluster_label)

    gs_info = gs.gs_info
    ensemble = gs_info["ensemble"]
    result = {
        # On rank 0, for the axes asked for; None otherwise.
        **dict.fromkeys([*_SIGMA_KEYS.values(), *_GREEN_KEYS.values()]),
        "sigma_static": calculation.on_all_orbitals(sigma_static),
        "sigma_moment_1": calculation.on_all_orbitals(sigma_1),
        "sigma_moment_2": calculation.on_all_orbitals(sigma_2),
        "thermal_rho": gs.thermal_rho,
        "rhos": gs_info["rhos"],
        # The energies `rhos` belongs to: the union of the members' thermal states, ascending, labelled by
        # gs_ensemble["state_sector"] (review H-MV4); one sector: that sector's.
        "gs_energies": np.asarray(ensemble["es"]),
        "block_structure": ctx.sb.block_structure,
        # None unless the truncation_threshold bound the ground-state basis; a dict with
        # the fixed-budget CIPSI refinement summary otherwise (see CIPSISolver.expand).
        "gs_truncation": gs_info.get("truncation"),
        "gs_excitation_bounds": gs_info.get("excitation_bounds"),
        # The ground state's residual PT2 energy against its tolerance (CIPSISolver.expand's
        # `convergence_report`): the error bar on the ground-state energy.
        "gs_convergence": gs_info.get("convergence"),
        # The charge-sector ensemble record: members, weights c_s, global e0 (one member when mixed_valence is off).
        "gs_ensemble": ensemble,
        # Rank 0: the inequivalent blocks of orbitals whose self-energy is the improved estimator's.
        "improved_blocks": [block.orbitals for block in solved if block.estimator == ImprovedEstimator.name],
    }
    for axis in axes(meshes) if solved else ():
        result[_SIGMA_KEYS[axis]] = calculation.on_all_orbitals([block.sigma[axis] for block in solved])
        result[_GREEN_KEYS[axis]] = calculation.on_all_orbitals([block.green[axis] for block in solved])

    texts = []
    for block in solved:
        failing = block.failing(tol)
        texts += block.describe(failing, meshes)
        for text in block.describe({k: v for k, v in block.violations.items() if k not in failing}, meshes):
            calculation.report(f"warning (within sigma_causality_tol = {tol:g}): {text}", level=V_RESULT, flush=True)
    message = None
    if texts:
        texts.insert(
            0,
            f"The self-energy is not causal, by more than sigma_causality_tol = {tol:g} allows. The improved "
            "estimator's is causal by construction, whatever determinants are left out: this is a numerical failure.",
        )
        message = "\n".join(texts)
    _save_and_raise(comm, message, lambda message: calculation.save_failed(result, message))
    return result


@dataclass(frozen=True, eq=False)
class _KeptMember:
    """A charge sector of the ensemble, with the thermal states that enter the Green's function."""

    member: GroundStateMember
    states: list
    es: Any
    #: The weight of its average over ``states`` in the average over all sectors.
    coefficient: float


def _kept_members(gs, gf_min_weight, report):
    """The charge sectors and the thermal states of each that enter the Green's function, in the order the walk visited
    them. Collective.

    A sector of negligible weight gets no Green's function, and ``gf_min_weight`` drops states of the others. Every
    average is taken over the sector's kept states, so its weight is the share of the ensemble they carry.
    """
    tau, comm = gs.problem.spec.tau, gs.problem.comm
    e_ref, z = None, 0.0  # the lowest energy, and the sum of the Boltzmann factors of the sectors so far
    kept, shares = [], []
    for member in sorted(gs.members, key=lambda m: m.visit_index):
        label = f"[N_total = {member.total}] "
        states, es = member.states, member.es
        energies = np.real(np.asarray(es))
        if e_ref is None:
            e_ref = float(np.min(energies))
        holds_ground = _holds_the_global_ground(z == 0.0, es, e_ref)
        boltzmann = float(np.exp(-(energies - e_ref) / tau).sum())
        weight = member.member.walk_weight
        negligible = weight is not None and weight < config.ENSEMBLE_GF_MIN_MEMBER_WEIGHT
        if negligible:
            # The plan's weight is the walk's. A member the walk mis-ranked can realise the global ground state
            # (review H-MV6) and is then dominant, with a realised weight near 1: it is never skipped. The energies
            # are rank-local and the skip decides a collective, so rank 0's verdict holds.
            negligible = not from_root(comm, lambda holds=holds_ground: holds)
        if negligible:
            report(
                f"{label}ensemble member of weight {weight:.2e} is below "
                f"{config.ENSEMBLE_GF_MIN_MEMBER_WEIGHT:g}: no Green's function; the self-energy merges the "
                "other members, renormalised.",
                level=V_RESULT,  # it changes the result, so it is never hidden
            )
        else:
            if gf_min_weight is not None:
                states, es, dropped = _drop_low_weight_manifolds(
                    states,
                    es,
                    tau,
                    gf_min_weight,
                    gs.problem.slater_weight_min,
                    comm,
                    e_ref=e_ref,
                    z_before=z,
                    exempt_ground=holds_ground,
                )
                if dropped:
                    report(
                        f"gf_min_weight {gf_min_weight:g}: dropped {len(dropped)} of {len(member.es)} thermal "
                        f"state(s) (E-E0 = {', '.join(f'{de:.4g}' for de, _w in dropped)}; total Boltzmann weight "
                        f"{sum(w for _de, w in dropped):.3e}) from the Green's function and self-energy.",
                        level=V_RESULT,  # it changes the result, so it is never hidden
                    )
            if len(es) == 0:
                report(
                    f"{label}every thermal state of this member is below gf_min_weight; the member is skipped.",
                    level=V_RESULT,  # it changes the result, so it is never hidden
                )
            else:
                kept.append((member, states, es))
                shares.append(float(np.exp(-(np.real(np.asarray(es)) - e_ref) / tau).sum() / boltzmann))
        z += boltzmann  # a skipped sector counts too: the later ones are measured against the whole ensemble
    weights = [gs.gs_info["ensemble"]["members"][member.realised_index]["weight"] for member, _, _ in kept]
    coefficients = from_root(comm, lambda: _member_coefficients(weights, shares))
    return [_KeptMember(*member, c) for member, c in zip(kept, coefficients)]


def _average(parts, coefficients):
    """``sum_i coefficients[i] parts[i]`` of equally nested lists of arrays; ``None`` where they hold ``None``."""
    if parts[0] is None:
        return None
    if isinstance(parts[0], list):
        return [_average(part, coefficients) for part in zip(*parts)]
    return sum(c * part for c, part in zip(coefficients, parts))


class _Calculation:
    """The steps of :func:`selfenergy_from_ground_state` and what they share.

    Every method is collective on the problem's communicator, unless it says otherwise.
    """

    def __init__(self, gs, meshes, solver, verbosity, restart):
        problem = gs.problem
        self.gs, self.problem, self.meshes, self.solver, self.restart = gs, problem, meshes, solver, restart
        self.comm, self.sb, self.tau = problem.comm, problem.context.sb, problem.spec.tau
        self.rank = 0 if self.comm is None else self.comm.rank
        self.report = Reporter(verbosity, self.rank)
        structure = self.sb.block_structure
        #: The inequivalent blocks of impurity orbitals. The others are copies of them.
        self.blocks = [structure.blocks[b] for b in structure.inequivalent_blocks]
        tables, check_tables = _refine_tables(self.sb, self.blocks, meshes.w, meshes.iw, meshes.delta, self.comm)
        self.refine = RefineSpec(  # rounds=0 still carries the shift tables: the per-unit peak-shift report needs them
            rounds=solver.resolved_gf_refine_rounds,
            tol=REFINE_TOL if solver.gf_refine_tol is None else solver.gf_refine_tol,
            swap=REFINE_SWAP if solver.gf_refine_swap is None else solver.gf_refine_swap,
            tables=tables,
            check_tables=check_tables,
        )
        self.members = _kept_members(gs, solver.gf_min_weight, self.report)
        self.moments = self._moments()

    def _moments(self):
        """The static part of the self-energy and its next two moments, ``Sigma = static + S_1 / z + S_2 / z^2 + ...``.

        From the exact spectral moments of the Green's function, on all impurity orbitals; what lies between blocks is
        zero by symmetry and not computed. The same bits on every rank.
        """
        self.report("Calculating self-energy moments ...")
        t_start = time.perf_counter()
        sb = self.sb
        # Sort the flattened indices: the groups enumerate the impurity orbitals in
        # block order (e.g. eg [0,1,5,6] before t2g [2,3,4,7,8,9]), but h/thermal_rho below
        # are in the input-basis orbital order. get_greens_function_moments indexes h
        # with this list, so an unsorted list would permute the extracted moments against it.
        orbitals = sorted(orb for blocks in sb.impurity_orbitals.values() for block in blocks for orb in block)
        M = _average(
            [
                get_greens_function_moments(
                    m.states, m.es, self.tau, m.member.basis, self.problem.h, orbitals, blocks=self.blocks
                )
                for m in self.members
            ],
            [m.coefficient for m in self.members],
        )
        _report_phase_time(self.report, "self-energy moments", t_start)

        def compute():
            hcorr, v, _, h_bath = get_hcorr_v_hbath(sb.h0_solve, sb.total_impurity_orbitals, sb.sum_bath_states)
            return get_Sigma_moments(M, hcorr, v, h_bath)

        return from_root(self.comm, compute)

    def solve(self, estimator, numbers):
        """The blocks at the positions ``numbers`` of :attr:`blocks`, computed with ``estimator``: a list of
        :class:`~impurityModel.ed.sigma_estimators.SolvedBlock` on rank 0, an empty one elsewhere."""
        blocks = [self.blocks[k] for k in numbers]
        refine = replace(
            self.refine,
            tables=tuple(self.refine.tables[k] for k in numbers),
            check_tables=tuple(self.refine.check_tables[k] for k in numbers),
        )
        caps = None  # sized by the first member that needs one: a calculation has one cap, not one per member
        parts = []
        for m in self.members:
            clear_masks(self.problem.h)
            # The Green's function's state lives in its own scope, so the ground-state basis keeps none of it.
            pins = _inherit_gf_caps(m.member.basis.size, caps)
            with gf_run_scope(m.member.basis, GfRunState(pins=pins)) as run_state:
                parts.append(self._member_green(estimator, m, blocks, refine))
            caps = caps or run_state.pins or None
            self._check_green(estimator, parts[-1], numbers)

        # Rank 0 holds the functions, the others None: a failure there is raised on every rank.
        families = on_every_rank(self.comm, lambda: _average(parts, [m.coefficient for m in self.members]))
        if len(parts) > 1:
            self._check_green(estimator, families, numbers)
        self.report.banner("Self-energy")
        self.report("Calculating self-energy ...")

        def solve():
            return solve_blocks(estimator, families, blocks, self.meshes, self.sb) if self.rank == 0 else []

        solved = on_every_rank(self.comm, solve)
        for block in solved:
            text = block.lost_weight(self.moments[1])
            if text is not None:
                self.report(f"warning: {text}", level=V_RESULT, flush=True)
        return solved

    def _member_green(self, estimator, m, blocks, refine):
        """The Green's functions of ``estimator``'s operators for ``blocks``, averaged over the states of one member:
        ``[Matsubara, real axis, total weights]``, each a list by block on rank 0 and ``None`` elsewhere."""
        report, problem, solver = self.report, self.problem, self.solver
        basis, options = m.member.basis, problem.context.basis_options
        label = f"[N_total = {m.member.total}] "
        if basis.restrictions is not None:
            report("Restrictions on ground-state occupation:", level=V_DETAIL)
            for indices, limits in basis.restrictions.items():
                report(f"  {sorted(indices)} : {limits}", level=V_DETAIL)
        report.banner("Interacting Green's function")
        report(f"{label}Considering {len(m.es)} eigenstate(s) for the spectra.")
        report("Calculating interacting Green's function ...", flush=True)
        t_start = time.perf_counter()
        finished = None
        if self.restart is not None:
            # What the units depend on besides the ground state and their operators. Every solver option is among it,
            # so that a new one cannot be forgotten, except the tolerance of the check made on the finished
            # self-energy and the estimator, which is a choice of operators.
            settings = {
                "solver": replace(solver, sigma_causality_tol=None, sigma_method=DysonEstimator.name),
                "meshes": self.meshes,
                "occ_cutoff": options.occ_cutoff,
                "dN": options.dN,
                "slater_weight_min": problem.slater_weight_min,
            }
            finished = self.restart.units(m.member.total, settings)
        gs_matsubara, gs_realaxis, gf_report = get_Greens_function(
            matsubara_mesh=self.meshes.iw,
            omega_mesh=self.meshes.w,
            psis=m.states,
            es=m.es,
            tau=self.tau,
            basis=basis,
            hOp=problem.h,
            delta=self.meshes.delta,
            blocks=blocks,
            verbose=report.verbosity >= 1,
            verbose_extra=report.verbosity >= 2,
            reort=None,  # off, except on a small frozen support (gf_convergence.GF_FULL_REORT_MAX), solved exactly
            dN=options.dN,
            occ_cutoff=options.occ_cutoff,
            slaterWeightMin=problem.slater_weight_min,
            sparse=solver.sparse_green,
            gf_prune_tol=solver.resolved_gf_prune_tol,
            gf_first_shell_tol=solver.gf_first_shell_tol,
            gf_pt2_tol=solver.resolved_gf_pt2_tol,
            gf_refine=refine,
            gf_tol=solver.gf_tol,
            gf_real_tol=solver.gf_real_tol,
            operator_families=lambda block: estimator.operator_families(block, self.sb),
            finished_units=finished,
        )
        _report_phase_time(report, "Green's function", t_start)
        if gf_report is None:
            return [gs_matsubara, gs_realaxis, None]
        gf_report.add("ground state", check_ground_state_truncation(m.member.truncation, m.member.convergence))
        # Always shown (this is the diagnostics report itself, not detail): only
        # problem rows at the terse default, the full table from -v.
        report(gf_report.render(only_problems=not report.enabled(V_SUMMARY)), level=V_RESULT)
        return [gs_matsubara, gs_realaxis, gf_report.weights]

    def _check_green(self, estimator, families, numbers):
        """Raise on every rank when the impurity Green's function is not causal, after saving it.

        The solver's continued fraction is causal by construction, whatever determinants were left out: a violation is
        a numerical failure, which no setting makes acceptable.
        """
        texts, green = [], {}
        if self.rank == 0:
            by_axis = dict(zip(AXES, families))
            for axis, (mesh, _delta) in axes(self.meshes).items():
                # A block that is not among `numbers` is saved as "not a number".
                green[axis] = [np.full((len(mesh), len(b), len(b)), complex(np.nan, np.nan)) for b in self.blocks]
                for k, family in zip(numbers, by_axis[axis]):
                    green[axis][k] = g = estimator.impurity_gf(family, self.blocks[k])
                    violation = find_violation(g)
                    if violation is not None:
                        texts.append(
                            f"The {axis} Green's function of {orbitals_text(self.blocks[k])} is not causal, which can "
                            f"only be a numerical failure: {violation.describe(mesh, self.blocks[k])}"
                        )

        def save(message):
            return self.save_failed(
                {_GREEN_KEYS[axis]: self.on_all_orbitals(functions) for axis, functions in green.items()}, message
            )

        _save_and_raise(self.comm, "\n".join(texts) or None, save)

    def repair(self, solved, tol):
        """Compute the blocks of ``solved`` whose self-energy is not causal within ``tol`` again with the improved
        estimator, and put them in their places."""
        failing = from_root(self.comm, lambda: [k for k, block in enumerate(solved) if block.failing(tol)])
        if not failing:
            return
        texts = [text for k in failing if solved for text in solved[k].describe(solved[k].failing(tol), self.meshes)]
        self.report(
            "\n".join(
                [
                    f"The self-energy G0^-1 - G^-1 is not causal, by more than sigma_causality_tol = {tol:g} allows.",
                    *texts,
                    "These orbitals are computed again with the improved estimator, whose self-energy is causal "
                    "whatever determinants are left out. That takes a few times longer than the first calculation.",
                ]
            ),
            level=V_RESULT,
            flush=True,
        )
        improved = self.solve(ImprovedEstimator(self.moments[0]), failing)
        for k, block in zip(failing, improved):  # rank 0
            self.report(
                f"The improved self-energy of {orbitals_text(block.orbitals)} replaces G0^-1 - G^-1. They differ by up "
                f"to {block.change_from(solved[k], self.meshes)}.",
                level=V_RESULT,
            )
            solved[k] = block
        self.report(
            "A causal self-energy is not yet an accurate one. If these differences matter, make the ground state more "
            "accurate first (a smaller e_pt2_tol), then the Green's function (a smaller gf_pt2_tol).",
            level=V_RESULT,
            flush=True,
        )

    def on_all_orbitals(self, matrix):
        """The full impurity matrix, with the equivalent blocks filled in. Rank-local.

        ``matrix`` is one array per inequivalent block, or a matrix on all orbitals of which only those blocks count.
        """
        if not isinstance(matrix, list):
            matrix = [matrix[np.ix_(block, block)] for block in self.blocks]
        return build_full_greens_function(matrix, self.sb.block_structure)

    def save_failed(self, result, message):
        """Write the results that failed the check ``message`` to a file of their own; its path. Rank 0 only."""
        ctx = self.problem.context
        path = selfenergy_filename(f"{ctx.cluster_label}-acausal", ctx.report_dir)
        summary = self.gs.summary()
        write_selfenergy_result(
            path, ctx.cluster_label, result, self.meshes, ground_state=summary, failed_check=message
        )
        return path
