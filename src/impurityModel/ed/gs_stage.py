"""The ground-state stage: solve the charge-sector ensemble to completion and hand back everything after it.

:func:`solve_ground_state_stage` runs the HF-seed-then-walk search through
:func:`~impurityModel.ed.gs_ensemble.solve_charge_sector_ensemble`, measures each member with
:class:`_MeasureVisitor`, prints the ground-state report and returns a :class:`GroundStateResult`: every member's
thermal states on its own basis, the realised ensemble, the density matrices and the report data. What runs on the
ground state afterwards (a Green's function, spectra, a susceptibility) is a separate stage that consumes the result
and may :meth:`GroundStateResult.release` each member once it is done with it.
"""

import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from impurityModel.ed import config
from impurityModel.ed.basis_restrictions import (
    build_weighted_restrictions,
)
from impurityModel.ed.block_structure import BlockStructure
from impurityModel.ed.groundstate import GS_DE2_MIN, GS_E_PT2_TOL
from impurityModel.ed.gs_ensemble import solve_charge_sector_ensemble
from impurityModel.ed.gs_report import (
    finalize_members,
    limited_by_words,
    measure_member,
    sharpen_for_report,
)
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState
from impurityModel.ed.memory_estimate import CapPolicy
from impurityModel.ed.node_memory import release_freed_heap
from impurityModel.ed.sector_ensemble import (
    resolve_mixed_valence,
)
from impurityModel.ed.spin_pairs import spin_layout
from impurityModel.ed.utils import (
    V_SUMMARY,
)


@dataclass(frozen=True)
class GroundStateSpec:
    """What decides *which state* the ground-state stage finds, apart from the model.

    One per driver, built explicitly so the differences between drivers (spectra solves at a Slater
    weight of 0 and builds its restrictions at another; susceptibility never chain-restricts) are
    visible values instead of the accident of which keys a call site happened to pass. Deliberately
    absent: ``comm``, ``verbose``, ``plan_store``, ``shift`` (how, not what), ``shell_ls`` and the
    per-shell N0 (owned by ``SolverBasis``), and the impurity/bath layout (the model).

    The weighted restrictions are stored as their *inputs* (``cost_budget``,
    ``restriction_slater_weight_min``): the built list depends on ``h_op``, which differs between the
    ``dc_guess`` a DC search builds at and the final ``dc`` a self-energy builds at.

    Attributes
    ----------
    tau : float
        Temperature (thermal window width).
    chain_restrict, dense_cutoff, use_hf_seed, e_pt2_tol, de2_min :
        As in :func:`~impurityModel.ed.groundstate.solve_sector`.
    truncation_threshold : int, float, CapPolicy or None
        The determinant cap, or the caller-resolved policy (P10).
    cost_budget, restriction_slater_weight_min :
        Inputs of :func:`~impurityModel.ed.basis_restrictions.build_weighted_restrictions`.
    """

    tau: float
    chain_restrict: bool = False
    dense_cutoff: int = config.GS_DENSE_CUTOFF
    use_hf_seed: bool = True
    e_pt2_tol: float = GS_E_PT2_TOL
    de2_min: float = GS_DE2_MIN
    truncation_threshold: object = None
    cost_budget: Optional[float] = None
    restriction_slater_weight_min: Optional[float] = None
    mixed_valence: object = None

    def solve_kwargs(self, *names):
        """The keywords of a ground-state solve this spec decides (only ``names`` when given).

        A narrower entry (``find_ground_state_sector``, ``solve_sector``) takes a subset; naming it keeps
        the value in one place without handing a keyword to a function that does not have it.
        """
        kwargs = {
            "tau": self.tau,
            "chain_restrict": self.chain_restrict,
            "dense_cutoff": self.dense_cutoff,
            "use_hf_seed": self.use_hf_seed,
            "e_pt2_tol": self.e_pt2_tol,
            "de2_min": self.de2_min,
            "truncation_threshold": self.truncation_threshold,
        }
        if names:
            unknown = sorted(set(names) - set(kwargs))
            if unknown:
                raise KeyError(f"GroundStateSpec decides no {unknown}")
            kwargs = {name: kwargs[name] for name in names}
        return kwargs

    def weighted_restrictions(self, bath_states, h_op, impurity_orbitals):
        """The weighted restrictions for ``h_op``.

        ``None`` when no cost budget is requested; the excitation bounds are an output of the solve, not an input.
        """
        return build_weighted_restrictions(
            bath_states,
            cost_budget=self.cost_budget,
            h_op=h_op,
            impurity_orbitals=impurity_orbitals,
            slater_weight_min=self.restriction_slater_weight_min,
        )


class _MeasureVisitor:
    """The stage's visitor: measures each member for the report and keeps its thermal states.

    The member's raw block is taken from its :class:`MemberState` (which then holds no reference), redistributed
    and pruned once, measured (:func:`~impurityModel.ed.gs_report.measure_member`: only small per-state results
    are kept) and converted once to the width-1 ``states`` the second stage works on: the only copy of them.

    ``visit`` returns ``(measurement, truncation, convergence, states, basis)``; only the first visited member's
    measurement keeps its basis (it carries the report).
    """

    def __init__(self, problem, spins):
        self.problem = problem
        self.spins = spins
        # What a failure path can still report: the members measured so far, and the one being visited (None
        # between visits, i.e. the failure came from a solve).
        self.measured = []
        self.current = None

    def visit(self, member, state):
        self.current = member.total
        problem, layout, basis = self.problem, self.problem.layout, state.basis
        n = len(state.es)
        raw = state.take_psis()
        blk = basis.redistribute_block(raw if isinstance(raw, ManyBodyState) else ManyBodyState.from_states(list(raw)))
        del raw
        blk.prune_rows(0.0)
        blk, manifold_basis = sharpen_for_report(
            problem.h,
            basis,
            np.array(state.es),
            blk,
            layout.rot_to_spherical,
            self.spins,
            layout.shell_ls,
            problem.slater_weight_min,
        )
        measurement = measure_member(
            problem.h,
            basis,
            np.array(state.es),
            blk,
            problem.spec.tau,
            layout.block_structure,
            layout.rot_to_spherical,
            spin_layout=self.spins,
            shell_ls=layout.shell_ls,
            total=member.total,
            keep_basis=not self.measured,
            slater_weight_min=problem.slater_weight_min,
            manifold_basis=manifold_basis,
        )
        self.measured.append(measurement)
        states = blk.to_states()
        del blk
        # A rank that received no rows holds a width-0 block whose to_states() is []: keep len(es) states on every rank.
        states = states if states else [ManyBodyState(width=1) for _ in range(n)]
        if basis.comm is None or basis.comm.rank == 0:
            print(f"[N_imp={member.total}] ground state solved", flush=True)
        self.current = None
        return measurement, state.truncation, state.convergence, states, basis

    def report(self, measurements, verbose, report_files=None, truncation=None, convergence=None, **which):
        """The ground-state report over ``measurements`` (:func:`~impurityModel.ed.gs_report.finalize_members`)."""
        layout = self.problem.layout
        return finalize_members(
            self.problem.h,
            measurements,
            self.problem.spec.tau,
            layout.block_structure,
            layout.rot_to_spherical,
            verbose,
            report_files,
            truncation,
            convergence,
            spin_layout=self.spins,
            shell_ls=layout.shell_ls,
            **which,
        )


def _report_what_exists(measure, exc, verbose, failed_in=None):
    """Failure path of the ground-state stage: print the reports gathered so far; never raises, never communicates.

    A partial ground-state report over the members already measured (rank 0), or, when ``failed_in`` names a step
    after the last member, one line that says so. No collectives, so it cannot deadlock a run in which only some
    ranks failed; the statistics JSON is not written. Anything going wrong in here is reduced to one line on stderr
    so the original exception is the one that propagates.
    """
    try:
        comm = measure.problem.comm
        reason = f"({type(exc).__name__}: {exc})"
        if failed_in is not None:
            header = f"GROUND-STATE REPORT FAILED in {failed_in} {reason}"
        else:
            done = [m.total for m in measure.measured]
            where = f"N_imp={measure.current}" if measure.current is not None else "a member's ground-state solve"
            header = f"PARTIAL GROUND-STATE REPORT: members N_imp={done} measured; failed at {where} {reason}"
        if failed_in is None and measure.measured:
            measure.report(measure.measured, verbose, partial=header)
        elif comm is None or comm.rank == 0:
            print(header, flush=True)
    except BaseException as printing:
        print(f"(partial report not printed: {type(printing).__name__}: {printing})", file=sys.stderr, flush=True)


@dataclass(frozen=True)
class OrbitalLayout:
    """Where the impurity and the bath sit, and how the ground state is seeded: the problem's orbital facts.

    ``spin_layout`` ``None`` is resolved by the stage from the full operator (what spectroscopy relies on);
    ``frozen_occupations`` is a valence problem's seed window or a core-level problem's frozen shells.
    """

    impurity_orbitals: dict
    bath_states: object
    N0: dict
    block_structure: BlockStructure
    rot_to_spherical: np.ndarray
    shell_ls: Optional[tuple] = None
    spin_layout: object = None
    frozen_occupations: object = None


@dataclass(frozen=True)
class GroundStateProblem:
    """What the ground-state stage solves: the Hamiltonian, the orbital layout and what decides the state found.

    ``slater_weight_min`` is the solve's (and the report's) amplitude floor; ``comm`` the communicator every
    collective of the stage runs on. ``context`` is what the driver that built the problem hands its second stage
    (a :class:`~impurityModel.ed.gs_problem.ValenceContext` for a valence problem); the stage does not read it.
    """

    h: ManyBodyOperator
    layout: OrbitalLayout
    spec: GroundStateSpec
    slater_weight_min: float
    comm: Any
    context: object = None


class ReleasedMemberError(RuntimeError):
    """A member's states or basis were read after :meth:`GroundStateResult.release` dropped them."""


@dataclass(eq=False)
class GroundStateMember:
    """One charge-sector member of a finished ground state.

    ``member`` is the plan's :class:`~impurityModel.ed.sector_ensemble.EnsembleMember` (``total``, the walk's
    ``walk_weight``, ...); ``visit_index`` when it was solved (plan order) and ``realised_index`` its position in
    the realised order (lowest first). ``states`` are its thermal states, width 1, redistributed onto ``basis`` and
    arranged by the report's sharpening (``manifolds``), in the eigensolver's order; ``es`` their energies as this
    rank's eigensolver returned them, ``es_ref`` rank 0's copy (identical everywhere: what any decision that must
    agree across ranks reads). ``e0``, ``z`` and ``c_s`` are the realised lowest energy, partition function and
    ensemble weight, replicated.
    """

    member: object
    visit_index: int
    realised_index: int
    es: np.ndarray
    es_ref: np.ndarray
    manifolds: object
    truncation: Optional[dict]
    convergence: Optional[dict]
    e0: float
    z: float
    c_s: float
    _states: Optional[list] = field(default=None, repr=False)
    _basis: object = field(default=None, repr=False)
    _released_by: Optional[str] = field(default=None, repr=False)
    _size: Optional[int] = field(default=None, repr=False)

    @property
    def n_determinants(self):
        """The size of the member's basis, also after it was released (``None`` when it never had one)."""
        return self._size if self._basis is None else int(self._basis.size)

    @property
    def total(self):
        """The member's total electron count (its charge sector)."""
        return self.member.total

    @property
    def released(self):
        """Whether :meth:`GroundStateResult.release` has dropped this member's states and basis."""
        return self._released_by is not None

    def _check(self, what):
        if self._released_by is not None:
            raise ReleasedMemberError(
                f"the N_imp = {self.total} member's {what} were released by {self._released_by}; pass release=False "
                "to the consumer (or do not call GroundStateResult.release) to keep them for another stage"
            )

    @property
    def states(self):
        """The member's thermal states (raises :class:`ReleasedMemberError` once released)."""
        self._check("states")
        return self._states

    @property
    def basis(self):
        """The member's many-body basis (raises :class:`ReleasedMemberError` once released)."""
        self._check("basis")
        return self._basis


@dataclass(eq=False)
class GroundStateResult:
    """A finished ground state: every charge-sector member and the ensemble they form.

    ``members`` are in the realised order (the dominant member first). ``union_es`` are the energies of all members'
    states merged in ascending order (rank 0's), the order ``thermal_rho``'s ``rhos`` and ``gs_info["ensemble"]
    ["state_sector"]`` follow. ``gs_info`` is the report data (``rhos``, ``statistics``, ``truncation``, ...,
    ``ensemble``). ``mixed_valence`` is the resolved charge-sector switch. The result keeps no basis beside the
    members' own, so :meth:`release` frees each one.
    """

    members: tuple
    union_es: np.ndarray
    thermal_rho: np.ndarray
    gs_info: dict
    mixed_valence: bool
    problem: Optional[GroundStateProblem] = None

    @property
    def ensemble(self):
        """The ensemble summary (``gs_info["ensemble"]``): members, weights, ``e0``, ``state_sector``, ``es``."""
        return self.gs_info["ensemble"]

    def dominant(self):
        """The realised-lowest member."""
        return self.members[0]

    def dominant_es(self):
        """The dominant member's energies as the union orders them (ascending; rank 0's)."""
        total = self.members[0].total
        sector = self.gs_info["ensemble"]["state_sector"]
        return np.asarray(self.union_es)[[k for k, t in enumerate(sector) if t == total]]

    def release(self, member, by="the caller"):
        """Drop ``member``'s states and basis (rank-local, no collective, idempotent).

        Every rank must call it at the same point of the program (it is decided on replicated data), so a later read
        raises on every rank alike. ``by`` names who released it, for that error.
        """
        if member._released_by is None:
            member._size = member.n_determinants
            member._states = None
            member._basis = None
            member._released_by = by
            release_freed_heap()

    def release_all(self, by="the caller"):
        """:meth:`release` every member."""
        for member in self.members:
            self.release(member, by=by)

    def summary(self):
        """A JSON-ready summary: ``e0``, ``tau``, the determinant cap (``None``: there was none) and who set it; per
        member its ``N_imp``, weight, lowest energy, state count, the size of its basis, how much energy that is
        estimated to leave out and, if it stopped before that was within the tolerance, what stopped it."""
        ens = self.ensemble
        cap = CapPolicy.coerce(None if self.problem is None else self.problem.spec.truncation_threshold)

        def solve(member):
            found = member.convergence or {}
            residual, limit = found.get("residual_pt2"), found.get("limited_by")
            return {
                "n_determinants": member.n_determinants,
                "residual_pt2": None if residual is None else float(residual),
                "converged": found.get("converged"),
                "stopped_by": None if limit is None else limited_by_words(limit),
            }

        return {
            "e0": float(ens["e0"]),
            "tau": float(ens["tau"]),
            "mixed_valence": bool(self.mixed_valence),
            "refused_reason": ens.get("refused_reason"),
            "n_imp_interval": ens.get("n_imp_interval"),
            "determinant_cap": None if cap.source == "unlimited" or cap.gs is None else int(cap.gs),
            "cap_set_by": {"auto": "the free memory", "user": "you"}.get(cap.source),
            "members": [
                {"n_imp": int(m.total), "weight": float(m.c_s), "e0": float(m.e0), "n_states": len(m.es), **solve(m)}
                for m in self.members
            ],
        }


def _spins_of(problem):
    """The problem's spin layout, or, when its driver did not resolve one, that of the full operator (collective)."""
    layout = problem.layout
    if layout.spin_layout is not None:
        return layout.spin_layout
    blocks = [b for part in layout.impurity_orbitals.values() for b in part]
    bath = [b for baths in layout.bath_states for part in baths.values() for b in part]
    n_orb = 1 + max(
        max((o for term in problem.h.keys() for o, _ in term), default=-1),
        max((o for block in blocks + bath for o in block), default=-1),
    )
    return spin_layout(
        problem.h,
        layout.impurity_orbitals,
        layout.bath_states,
        layout.rot_to_spherical,
        n_orb,
        comm=problem.comm,
        shell_ls=layout.shell_ls,
    )


def _ensemble_record(solved, mixed_valence, tau):
    """The ensemble as plain numbers: its members and, per state of their union in ascending energy, the sector."""
    measurements = [visited[0] for visited in solved.visited]
    # The union's order, from rank 0's copy of the energies (identical on every rank); one member keeps its own.
    union_es = np.concatenate([m.es_ref for m in measurements])
    union = np.arange(len(union_es)) if len(measurements) == 1 else np.argsort(union_es, kind="stable")
    labels = np.concatenate([np.full(len(m.es), m.total) for m in measurements])
    return {
        "mixed_valence": mixed_valence,
        "tau": tau,
        "e0": float(min(solved.realised)),
        "error_bar": solved.error_bar,
        "n_imp_interval": None if solved.n_imp_interval is None else [float(x) for x in solved.n_imp_interval],
        "refused_reason": solved.refused_reason,
        "members": [
            {
                "total": member.total,
                "weight": float(weight),
                "e0": float(e0),
                "walk_energy": member.walk_energy,
                "residual_pt2": member.residual,
                "error_bar": member.error_bar,
                "n_states": len(measurement.es),
                "converged": (convergence or {}).get("converged") is not False,
                "truncation": truncation,
            }
            for member, weight, e0, (measurement, truncation, convergence, _, _) in zip(
                solved.members, solved.weights, solved.realised, solved.visited
            )
        ],
        # "es" is the union, the energies `rhos` belongs to (review H-MV4).
        "state_sector": [int(labels[k]) for k in union],
        "es": [float(e) for e in union_es[union]],
    }


def _members_of(solved):
    """The solved ensemble's members with their states and bases, the lowest first."""
    n = len(solved.members)
    visit_index = solved.visit_index or range(n)
    z = solved.z or (np.nan,) * n
    return tuple(
        GroundStateMember(
            member=member,
            visit_index=int(visit_index[k]),
            realised_index=k,
            es=np.asarray(measurement.es),
            es_ref=np.asarray(measurement.es_ref),
            manifolds=measurement.manifold_basis,
            truncation=truncation,
            convergence=convergence,
            e0=float(solved.realised[k]),
            z=float(z[k]),
            c_s=float(solved.weights[k]),
            _states=states,
            _basis=basis,
        )
        for k, (member, (measurement, truncation, convergence, states, basis)) in enumerate(
            zip(solved.members, solved.visited)
        )
    )


def clear_masks(h):
    """Take every occupation mask off ``h``: a consumer calls it before each member's work.

    Masks are sticky on the operator and cannot be read back, so whatever the ground-state solve, an earlier
    consumer or the previous member's Green's functions left on it would otherwise steer a reader that applies
    ``h`` without setting its own (``spectra._component_seed_moments``, for one). Each member starts unmasked,
    as the first one does.
    """
    h.set_restrictions(None)
    h.set_weighted_restrictions(None)


def solve_ground_state_stage(problem: GroundStateProblem, *, verbose, report_files=None) -> GroundStateResult:
    """Solve the ground state of ``problem`` to completion: the first of the two stages of a calculation.

    Collective on ``problem.comm``. Prints the ground-state report (and writes ``report_files``) before it
    returns; nothing of the stage (the walk's handoff certificates, the search, the report's measurement tapes)
    outlives it except what the :class:`GroundStateResult` holds.
    """
    config.assert_uniform(problem.comm)
    layout, spec = problem.layout, problem.spec
    on_rank_0 = problem.comm is None or problem.comm.rank == 0
    mixed_valence, switch_note = resolve_mixed_valence(spec.mixed_valence, driver_default="on")
    if switch_note is not None and on_rank_0:
        print(switch_note, flush=True)
    spins = _spins_of(problem)
    spins_note = spins.provenance_note()
    if spins_note is not None and verbose >= V_SUMMARY and on_rank_0:
        print(spins_note, flush=True)
    restrictions = spec.weighted_restrictions(layout.bath_states, problem.h, layout.impurity_orbitals)
    measure = _MeasureVisitor(problem, spins)
    try:
        # One definition of "the ground state of this model", shared with the double-counting criteria: it owns the
        # sector walk, its cutoff, the eigensolver choice and the width of the thermal manifold.
        solved = solve_charge_sector_ensemble(
            problem.h,
            layout.impurity_orbitals,
            layout.bath_states,
            layout.N0,
            mixed_valence=mixed_valence,
            visitor=measure,
            slaterWeightMin=problem.slater_weight_min,
            frozen_occupations=layout.frozen_occupations,
            weighted_restrictions=restrictions,
            spin_layout=spins,
            comm=problem.comm,
            verbose=verbose,
            **spec.solve_kwargs(),
        )
    except BaseException as exc:
        _report_what_exists(measure, exc, verbose)
        raise
    try:
        ensemble = _ensemble_record(solved, mixed_valence, spec.tau)
        union_es, thermal_rho, gs_info = measure.report(
            [visited[0] for visited in solved.visited],
            verbose,
            report_files,
            solved.truncation,
            solved.convergence,
            # The statistics and the printed overview describe an ensemble only when one was asked for.
            ensemble=ensemble if mixed_valence else None,
        )
    except BaseException as exc:
        # Every member is done; what failed is the report itself.
        _report_what_exists(measure, exc, verbose, failed_in="the report's assembly")
        raise
    gs_info["ensemble"] = ensemble
    return GroundStateResult(
        members=_members_of(solved),
        union_es=np.asarray(union_es),
        thermal_rho=thermal_rho,
        gs_info=gs_info,
        mixed_valence=mixed_valence,
        problem=problem,
    )
