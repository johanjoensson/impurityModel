"""What a single-particle basis costs the ground-state solve, measured on the model itself.

The impurity problem can be posed in any unitary rotation of the impurity orbitals. The Coulomb tensor's
term count and the one-particle block partition are cheap proxies for how hard the many-body problem is,
but neither sees what decides it: how many determinants the ground state needs (its compactness) and
how many rows ``H`` reaches from each of them (the sparsity of the many-body Hamiltonian).
:func:`probe_basis_cost` measures both on a model, the way the solve itself would see them, so that a
caller holding several candidate rotations can compare them.

The probe runs the production ground-state expansion (:func:`~impurityModel.ed.groundstate.solve_sector`,
the nominal sector, ``Lowest``) under two small determinant caps and reads, at each, the residual PT2
energy the cap left behind. A compact ground state leaves less behind at the same size. The two points fix
a power law ``residual ~ n^-a``, extrapolated to the production tolerance: the determinants the converged
ground state would need. Multiplied by the measured stored elements per determinant
(:func:`~impurityModel.ed.gs_connectivity.measure_gs_connectivity`) that is the size of the ground-state
Hamiltonian; every Green's-function column pays it again on its excited states.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from impurityModel.ed import config
from impurityModel.ed.eigensolvers import Lowest
from impurityModel.ed.groundstate import GS_DE2_MIN, GS_E_PT2_TOL, solve_sector
from impurityModel.ed.gs_connectivity import measure_gs_connectivity
from impurityModel.ed.memory_estimate import quiet_memory_warnings
from impurityModel.ed.solver_basis import prepare_solver_basis

#: Default largest probe cap. The smaller probe runs at a quarter of it.
PROBE_DET_BUDGET = 10_000

#: The extrapolated determinant count is never put above this many times the probe's largest cap: a
#: flat residual curve (exponent near zero) would otherwise send it to infinity and decide on noise.
_MAX_EXTRAPOLATION = 1_000.0


@dataclass(frozen=True)
class BasisCost:
    """The measured cost of one basis; smaller ``cost`` is cheaper.

    ``points`` are the probe's ``(determinants, residual PT2, energy)`` triples, smallest cap first.
    ``n_dets_est`` is the extrapolated size of the converged ground state at ``e_pt2_tol``;
    ``nnz_per_state`` the measured stored Hamiltonian elements per determinant; ``gf_columns`` the
    impurity orbitals of the inequivalent Green's-function blocks (each one a column the GF solves
    for). ``cost = n_dets_est * nnz_per_state * (1 + gf_columns)``.
    """

    cost: float
    n_dets_est: float
    nnz_per_state: float
    selection_fanout: float
    gf_columns: int
    e_pt2_tol: float
    points: tuple = field(default_factory=tuple)
    seconds: float = 0.0

    @property
    def energy(self):
        """The variational energy at the larger probe cap."""
        return self.points[-1][2] if self.points else float("nan")

    @property
    def residual_pt2(self):
        """The residual PT2 energy at the larger probe cap."""
        return self.points[-1][1] if self.points else float("nan")


def extrapolate_determinants(points, e_pt2_tol, ceiling):
    """Determinants needed for ``residual <= e_pt2_tol`` from ``(n, residual)`` probe points.

    A point already at the tolerance is the answer (the smallest such ``n``). Otherwise fit
    ``log residual = c - a log n`` through the last two points; a non-decreasing residual or a missing
    second point gives ``ceiling``. The result lies in ``[n_last, ceiling]``.
    """
    pts = [(float(n), float(r)) for n, r in points if n > 0]
    if not pts:
        return float(ceiling)
    for n, r in pts:
        if r <= e_pt2_tol:
            return n
    if len(pts) < 2:
        return float(ceiling)
    (n1, r1), (n2, r2) = pts[-2], pts[-1]
    if n2 <= n1 or r2 <= 0 or r1 <= r2:
        return float(ceiling)
    slope = (np.log(r1) - np.log(r2)) / (np.log(n2) - np.log(n1))
    n_est = n2 * (r2 / e_pt2_tol) ** (1.0 / slope)
    return float(min(max(n_est, n2), ceiling))


def probe_basis_cost(model, basis, *, comm=None, det_budget=PROBE_DET_BUDGET, verbosity=0):
    """Measure :class:`BasisCost` of ``model`` (an :class:`~impurityModel.ed.model.ImpurityModel`).

    ``basis`` is the run's :class:`~impurityModel.ed.model.BasisOptions`: the nominal occupation, chain
    restriction, Slater weight floor and PT2 tolerance are the solve's own; its ``truncation_threshold`` is
    not used (the probe sets its own caps). Collective on ``comm``; every rank returns the same value.
    """
    start = time.perf_counter()
    sb = prepare_solver_basis(
        model.h0,
        model.dc,
        model.u4,
        model.impurity_orbitals,
        basis.nominal_occ,
        rot_to_spherical=model.rot_to_spherical,
        verbosity=0,
        rank=comm.rank if comm is not None else 0,
        comm=comm,
        shell_ls=model.shell_ls,
        interaction_merges_blocks=basis.interaction_merges_blocks,
        bath_split=model.bath_states,
        operators=model.operators,
    )
    connectivity = measure_gs_connectivity(
        sb.h, sb.impurity_orbitals, sb.bath_states, sb.nominal_occ, comm, frozen_occupations=sb.seed_window
    )
    e_pt2_tol = GS_E_PT2_TOL if basis.e_pt2_tol is None else basis.e_pt2_tol
    de2_min = GS_DE2_MIN if basis.de2_min is None else basis.de2_min
    points = []
    for cap in (max(det_budget // 4, 1), int(det_budget)):
        with quiet_memory_warnings():  # the caps bind on purpose
            solved = solve_sector(
                sb.h,
                sb.impurity_orbitals,
                sb.bath_states,
                sb.nominal_occ,
                tau=0.0,
                chain_restrict=basis.chain_restrict,
                dense_cutoff=config.GS_DENSE_CUTOFF,
                manifold=Lowest(),
                comm=comm,
                verbose=verbosity > 1,
                truncation_threshold=cap,
                slaterWeightMin=basis.slater_weight_min,
                frozen_occupations=sb.seed_window,
                de2_min=de2_min,
                e_pt2_tol=e_pt2_tol,
                spin_layout=sb.spin_layout,
            )
        report = solved.solver.convergence_report or {}
        residual = report.get("residual_pt2")
        n_dets = len(solved.basis)
        energy = float(np.min(np.real(solved.es))) if len(solved.es) else float("inf")
        points.append((int(n_dets), float(residual if residual is not None else 0.0), energy))
        if residual is not None and residual <= e_pt2_tol:
            break  # converged under the small cap: the larger one has nothing to add
    inequivalent = [sb.block_structure.blocks[i] for i in sb.block_structure.inequivalent_blocks]
    gf_columns = int(sum(len(b) for b in inequivalent))
    n_est = extrapolate_determinants(
        [(n, r) for n, r, _ in points], e_pt2_tol, ceiling=_MAX_EXTRAPOLATION * max(det_budget, 1)
    )
    cost = n_est * connectivity.nnz_per_state * (1 + gf_columns)
    result = BasisCost(
        cost=float(cost),
        n_dets_est=float(n_est),
        nnz_per_state=float(connectivity.nnz_per_state),
        selection_fanout=float(connectivity.selection_fanout),
        gf_columns=gf_columns,
        e_pt2_tol=float(e_pt2_tol),
        points=tuple(points),
        seconds=time.perf_counter() - start,
    )
    # Every input above is replicated and every step collective, but rank 0's copy is the reference.
    return comm.bcast(result, root=0) if comm is not None and comm.size > 1 else result
