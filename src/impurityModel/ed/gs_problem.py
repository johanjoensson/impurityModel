"""The valence ground-state problem every valence driver solves: one builder, so they cannot drift apart.

:func:`build_valence_problem` turns a derived solver basis (:func:`~impurityModel.ed.solver_basis.solver_basis_for`)
and the run's basis options into the :class:`~impurityModel.ed.gs_stage.GroundStateProblem` the self-energy and the
susceptibility solve: the same spec (P3: what decides which state is found), the same orbital layout and seed
window. The double-counting criteria build their own per-trial problems.
"""

import time
from dataclasses import dataclass, replace

from impurityModel.ed import config
from impurityModel.ed.groundstate import GS_DE2_MIN, GS_E_PT2_TOL
from impurityModel.ed.gs_connectivity import solver_basis_connectivity
from impurityModel.ed.gs_report import ReportFiles
from impurityModel.ed.gs_stage import (
    GroundStateProblem,
    GroundStateResult,
    GroundStateSpec,
    OrbitalLayout,
    solve_ground_state_stage,
)
from impurityModel.ed.memory_estimate import resolve_cap_policy
from impurityModel.ed.sector_ensemble import resolve_mixed_valence
from impurityModel.ed.solver_basis import solver_basis_for
from impurityModel.ed.utils import V_RESULT, V_SUMMARY, Reporter


def valence_spec(basis, solver, cap_policy, mixed_valence):
    """The :class:`GroundStateSpec` of a valence problem from its ``BasisOptions``/``SolverOptions``.

    ``cap_policy`` is :func:`~impurityModel.ed.memory_estimate.resolve_cap_policy`'s policy (not a bare number,
    so the solves know whether memory may hold the basis below it); ``mixed_valence`` the resolved switch.
    """
    return GroundStateSpec(
        tau=basis.tau,
        chain_restrict=basis.chain_restrict,
        dense_cutoff=solver.dense_cutoff,
        truncation_threshold=cap_policy,
        # The ground state is not budgeted: solve_member appends the excitation bounds it observes, and the GF
        # excited bases inherit them (widened) via greens_function._build_excited_restrictions.
        cost_budget=basis.cost_budget,
        restriction_slater_weight_min=basis.slater_weight_min,
        # The residual PT2 energy the ground-state refinement converges to, and its optional
        # per-determinant floor.
        e_pt2_tol=GS_E_PT2_TOL if basis.e_pt2_tol is None else basis.e_pt2_tol,
        de2_min=GS_DE2_MIN if basis.de2_min is None else basis.de2_min,
        mixed_valence=mixed_valence,
    )


def valence_layout(sb):
    """The :class:`OrbitalLayout` of a derived solver basis ``sb``.

    A bath-less shell beside a correlated one seeds from a window, not the whole shell (review J1): that window is
    the layout's ``frozen_occupations``.
    """
    return OrbitalLayout(
        impurity_orbitals=sb.impurity_orbitals,
        bath_states=sb.bath_states,
        N0=sb.nominal_occ,
        block_structure=sb.block_structure,
        rot_to_spherical=sb.rot_to_spherical,
        shell_ls=sb.shell_ls,
        spin_layout=sb.spin_layout,
        frozen_occupations=sb.seed_window,
    )


def build_valence_problem(sb, basis, solver, *, cap_policy, mixed_valence, comm):
    """The valence :class:`GroundStateProblem` of ``sb`` under the run's options (see the module docstring)."""
    return GroundStateProblem(
        h=sb.h,
        layout=valence_layout(sb),
        spec=valence_spec(basis, solver, cap_policy, mixed_valence),
        slater_weight_min=basis.slater_weight_min,
        comm=comm,
    )


@dataclass(frozen=True)
class ValenceContext:
    """What a valence ground state's second stage needs beyond the problem: :attr:`GroundStateProblem.context`.

    ``sb`` is the derived :class:`~impurityModel.ed.solver_basis.SolverBasis` (one-body ``h0_solve``, block
    structure, groups); ``basis_options`` the run's ``BasisOptions`` (the second stage reads only its GF-side
    values: ``occ_cutoff``, ``dN``, ``slater_weight_min``, ``tau``); ``memory_budget`` what
    :func:`~impurityModel.ed.memory_estimate.resolve_cap_policy` logged, for the predicted-vs-measured peak line;
    ``cluster_label`` the run's label and ``report_dir`` the folder of its files (``None``: the current one).
    """

    sb: object
    basis_options: object
    memory_budget: object
    cluster_label: str
    report_dir: object = None


def solve_valence_ground_state(
    model,
    basis,
    solver,
    *,
    comm,
    verbosity=0,
    cluster_label="cluster",
    cap_ledger=None,
    report_dir=None,
    log="always",
    cap_label=None,
    restart=None,
) -> GroundStateResult:
    """The first stage of a valence calculation: derive the solver basis, size the cap, solve the ground state.

    Collective on ``comm``. Prints the ground-state report and writes ``ground_state-<label>.{txt,json}`` (into
    ``report_dir``) before it returns. The model's ``operators`` (its spin ladder) reach the spin layout through
    :func:`~impurityModel.ed.solver_basis.solver_basis_for`. ``log``, ``cap_label`` and ``cap_ledger`` go to
    :func:`~impurityModel.ed.memory_estimate.resolve_cap_policy` (``cap_label`` defaults to ``cluster_label``).
    With a ``restart`` (:class:`~impurityModel.ed.restart.RestartFolder`) the ground state is taken from there when
    it holds the one of this calculation, else solved and stored there. The result's ``problem.context`` is a
    :class:`ValenceContext`.
    """
    config.assert_uniform(comm)  # collective: a rank-divergent env knob is an error, not a deadlock
    rank = comm.rank if comm is not None else 0
    report = Reporter(verbosity, rank)
    mixed_valence, mv_note = resolve_mixed_valence(basis.mixed_valence, driver_default="on")
    if mv_note is not None:
        report(mv_note, level=V_RESULT)
    sb = solver_basis_for(model, basis, comm=comm, verbosity=verbosity)
    # Resolve the basis cap: None means "as many determinants as fit in RAM". Collective on comm
    # (provenance broadcast + memory probe), so unconditional on every rank; only the printing is
    # verbosity-gated. An auto cap is sized on the ground-state path alone, exactly as the
    # double-counting search sizes it, so the dc a search found and the ground state solved here
    # at that dc use the same determinant budget; the GF units size themselves at GF entry. The
    # policy, not a bare number, travels down so the solves know whether memory may hold the
    # basis below this cap.
    cap_policy, memory_budget = resolve_cap_policy(
        basis.truncation_threshold,
        sb.n_spin_orbitals,
        comm=comm,
        verbose=verbosity > 0,
        label=cluster_label if cap_label is None else cap_label,
        log=log,
        connectivity=solver_basis_connectivity(sb, comm),
        ledger=cap_ledger,
    )
    # What decides which state is found, explicit (A1): the run's values, built as every valence driver builds them.
    problem = replace(
        build_valence_problem(sb, basis, solver, cap_policy=cap_policy, mixed_valence=mixed_valence, comm=comm),
        context=ValenceContext(
            sb=sb,
            basis_options=basis,
            memory_budget=memory_budget,
            cluster_label=cluster_label,
            report_dir=report_dir,
        ),
    )

    def solve():
        return solve_ground_state_stage(
            problem, verbose=verbosity, report_files=ReportFiles.for_label(cluster_label, report_dir)
        )

    t_phase = time.perf_counter()
    result = solve() if restart is None else restart.ground_state(problem, basis.truncation_threshold, solve)
    report(f"Wall time: ground state {time.perf_counter() - t_phase:.1f} s", level=V_SUMMARY, flush=True)
    return result
