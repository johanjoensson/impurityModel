"""The valence ground-state problem every valence driver solves: one builder, so they cannot drift apart.

:func:`build_valence_problem` turns a derived solver basis (:func:`~impurityModel.ed.solver_basis.solver_basis_for`)
and the run's basis options into the :class:`~impurityModel.ed.gs_stage.GroundStateProblem` the self-energy and the
susceptibility solve: the same spec (P3: what decides which state is found), the same orbital layout and seed
window. The double-counting criteria build their own per-trial problems.
"""

from impurityModel.ed.groundstate import GS_DE2_MIN, GS_E_PT2_TOL
from impurityModel.ed.gs_stage import GroundStateProblem, GroundStateSpec, OrbitalLayout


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
