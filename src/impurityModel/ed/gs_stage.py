"""The ground-state stage: solve the charge-sector ensemble to completion and hand back everything after it.

:func:`solve_ground_state_stage` runs the HF-seed-then-walk search through
:func:`~impurityModel.ed.gs_ensemble.solve_charge_sector_ensemble`, measures each member with
:class:`_MeasureVisitor`, prints the ground-state report and returns a :class:`GroundStateResult`: every member's
thermal states on its own basis, the realised ensemble, the density matrices and the report data. What runs on the
ground state afterwards (a Green's function, spectra, a susceptibility) is a separate stage that consumes the result
and may :meth:`GroundStateResult.release` each member once it is done with it.

:func:`~impurityModel.ed.gs_calc.calc_gs` is the single-sector view of the same stage (the dominant member's
states, its energies and basis), kept for its callers.
"""

import contextlib
import io
import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from impurityModel.ed import config
from impurityModel.ed.basis_restrictions import (
    build_weighted_restrictions,
)
from impurityModel.ed.block_structure import BlockStructure
from impurityModel.ed.groundstate import GS_DE2_MIN, GS_E_PT2_TOL
from impurityModel.ed.gs_ensemble import DrivenState, _agree_on_switch, solve_charge_sector_ensemble
from impurityModel.ed.gs_report import (
    finalize_members,
    measure_member,
    sharpen_for_report,
)
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState
from impurityModel.ed.sector_ensemble import (
    resolve_mixed_valence,
)
from impurityModel.ed.spin_pairs import spin_layout
from impurityModel.ed.utils import (
    V_SUMMARY,
)


@dataclass(frozen=True)
class GroundStateSpec:
    """What decides *which state* ``solve_ground_state`` finds, apart from the model (A1).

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
        As in :func:`solve_ground_state`.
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
        """The ``solve_ground_state`` keywords this spec decides (only ``names`` when given).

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


class _HeldBack(io.StringIO):
    """A driver's stdout, held back until the ground-state report has printed.

    ``WARNING`` lines are also written to stderr at once, so they are not lost if the job is killed.
    """

    def __init__(self):
        super().__init__()
        self._line = ""

    def write(self, text):
        n = super().write(text)
        *whole, self._line = (self._line + text).split("\n")
        for line in whole:
            if line.startswith("WARNING"):
                print(line, file=sys.stderr, flush=True)
        return n


class _MeasureVisitor:
    """The ground-state report's own visitor: measures each member, then runs the driver's on the same states.

    The member's raw block is taken from its :class:`MemberState` (which then holds no reference), redistributed
    and pruned once, measured (:func:`~impurityModel.ed.gs_report.measure_member`: only small per-state results
    are kept) and converted once to the width-1 ``states`` the driver works on. No other copy of the thermal
    states is alive while the driver runs, and none is kept after it returns unless there is no driver
    (``states`` is then the caller's return value).

    ``visit`` returns ``(measurement, truncation, convergence, driver_result, states, basis)``; only the first
    visited member's measurement keeps its basis (it carries the report). ``states`` and ``basis`` are ``None`` when
    a driver consumed them; without a driver ``basis`` is the member's own, so the caller can hand back a member's
    states together with the basis they were redistributed onto.
    """

    def __init__(self, report_args, driver_visitor=None):
        self.report_args = report_args
        self.driver = driver_visitor
        self.count = 0
        # (total, text) per driven member, in visit order: what each driver printed, held back so the ground-state
        # report comes first. Appended when the driver returns or raises, so a failing member's text is here too.
        self.captured = []
        # What a failure path can still report: the members measured so far, and the one being visited (None
        # between visits, i.e. the failure came from a solve).
        self.measured = []
        self.current = None

    def visit(self, member, state):
        self.current = member.total
        basis, n = state.basis, len(state.es)
        raw = state.take_psis()
        blk = basis.redistribute_block(raw if isinstance(raw, ManyBodyState) else ManyBodyState.from_states(list(raw)))
        del raw
        blk.prune_rows(0.0)
        blk, manifold_basis = sharpen_for_report(
            self.report_args["Hop"],
            basis,
            np.array(state.es),
            blk,
            self.report_args["rot_to_spherical"],
            self.report_args["spin_layout"],
            self.report_args["shell_ls"],
            self.report_args.get("slater_weight_min"),
        )
        measurement = measure_member(
            self.report_args["Hop"],
            basis,
            np.array(state.es),
            blk,
            self.report_args["tau"],
            self.report_args["block_structure"],
            self.report_args["rot_to_spherical"],
            spin_layout=self.report_args["spin_layout"],
            shell_ls=self.report_args["shell_ls"],
            total=member.total,
            keep_basis=self.count == 0,
            slater_weight_min=self.report_args.get("slater_weight_min"),
            manifold_basis=manifold_basis,
        )
        self.count += 1
        self.measured.append(measurement)
        states = blk.to_states()
        del blk
        # A rank that received no rows holds a width-0 block whose to_states() is []: keep len(es) states on every rank.
        states = states if states else [ManyBodyState(width=1) for _ in range(n)]
        driven = None
        if self.driver is not None:
            if basis.comm is None or basis.comm.rank == 0:
                print(f"[N_imp={member.total}] ground state measured; running the driver ...", flush=True)
            # stdout of the driver is held back on every rank (a split-communicator colour root prints from any
            # rank); stderr, WARNINGs included, stays live.
            buffer = _HeldBack()
            self.captured.append((member.total, buffer))
            with contextlib.redirect_stdout(buffer):
                driven = self.driver.visit(
                    member,
                    DrivenState(basis, state.es, states, state.occupation, state.truncation, state.convergence),
                )
            states = None
        self.current = None
        return measurement, state.truncation, state.convergence, driven, states, (basis if states is not None else None)


def _replay_driver_output(captured, with_headers):
    """Print what the drivers wrote while the members ran (held back by :class:`_MeasureVisitor`), per rank."""
    for total, buffer in captured:
        text = buffer.getvalue()
        if text:
            if with_headers and len(captured) > 1:
                print(f"--- N_imp = {total} ---")
            print(text, end="" if text.endswith("\n") else "\n", flush=True)


def _report_what_exists(
    measure, exc, Hop, tau, block_structure, rot_to_spherical, verbose, layout, shell_ls, comm=None, stage="solve"
):
    """Failure path of :func:`calc_gs`: print the reports gathered so far; never raises, never communicates.

    A partial ground-state report over the members already measured (rank 0), then every rank's own held-back
    driver text (the failing member's up to the failure). No collectives, so it cannot deadlock a run in which
    only some ranks failed; the statistics JSON is not written. Anything going wrong in here is reduced to one
    line on stderr so the original exception is the one that propagates.
    """
    try:
        done = [m.total for m in measure.measured]
        if stage != "solve":
            where = stage
        else:
            where = f"N_imp={measure.current}" if measure.current is not None else "a member's ground-state solve"
        header = (
            f"PARTIAL GROUND-STATE REPORT: members N_imp={done} measured; "
            f"failed at {where} ({type(exc).__name__}: {exc})"
        )
        if stage != "solve":
            header = f"GROUND-STATE REPORT FAILED in {stage} ({type(exc).__name__}: {exc}); driver output follows"
        if measure.measured and stage == "solve":
            finalize_members(
                Hop,
                measure.measured,
                tau,
                block_structure,
                rot_to_spherical,
                verbose,
                None,
                None,
                None,
                spin_layout=layout,
                shell_ls=shell_ls,
                partial=header,
            )
        else:
            print(header, flush=True)
        _replay_driver_output(measure.captured, True)
    except BaseException as printing:
        import sys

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
    comm: object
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
    ensemble weight, replicated. ``driven`` is what a driver visitor returned for it (``None`` without one), and
    ``states``/``basis`` are then ``None``.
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
    driven: object = None
    _states: Optional[list] = field(default=None, repr=False)
    _basis: object = field(default=None, repr=False)
    _released_by: Optional[str] = field(default=None, repr=False)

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
    ``ensemble``, ``member_results``). ``report_basis`` is the basis the report read its layout from (the first
    member visited). ``mixed_valence`` is the resolved charge-sector switch.
    """

    members: tuple
    union_es: np.ndarray
    thermal_rho: np.ndarray
    gs_info: dict
    mixed_valence: bool
    report_basis: object
    problem: Optional[GroundStateProblem] = None

    @property
    def ensemble(self):
        """The ensemble summary (``gs_info["ensemble"]``): members, weights, ``e0``, ``state_sector``, ``es``."""
        return self.gs_info["ensemble"]

    def dominant(self):
        """The realised-lowest member."""
        return self.members[0]

    def dominant_es(self):
        """The dominant member's energies as the union orders them (ascending; rank 0's): ``calc_gs``'s ``es``."""
        total = self.members[0].total
        sector = self.gs_info["ensemble"]["state_sector"]
        return np.asarray(self.union_es)[[k for k, t in enumerate(sector) if t == total]]

    def release(self, member, by="the caller"):
        """Drop ``member``'s states and basis (rank-local, no collective, idempotent).

        Every rank must call it at the same point of the program (it is decided on replicated data), so a later read
        raises on every rank alike. ``by`` names who released it, for that error.
        """
        if member._released_by is None:
            member._states = None
            member._basis = None
            member._released_by = by
            from impurityModel.ed.memory_estimate import release_freed_heap

            release_freed_heap()

    def release_all(self, by="the caller"):
        """:meth:`release` every member."""
        for member in self.members:
            self.release(member, by=by)

    def summary(self):
        """A JSON-ready summary: per member its ``N_imp``, weight, lowest energy and state count; ``e0`` and ``tau``."""
        ens = self.ensemble
        return {
            "e0": float(ens["e0"]),
            "tau": float(ens["tau"]),
            "mixed_valence": bool(self.mixed_valence),
            "refused_reason": ens.get("refused_reason"),
            "n_imp_interval": ens.get("n_imp_interval"),
            "members": [
                {"n_imp": int(m.total), "weight": float(m.c_s), "e0": float(m.e0), "n_states": len(m.es)}
                for m in self.members
            ],
        }


def _run_stage(
    Hop,
    basis_setup,
    block_structure,
    rot_to_spherical,
    verbose,
    slaterWeightMin,
    shell_ls,
    spec,
    visitor,
    report_files,
):
    """The ground-state stage on a normalised ``basis_setup`` (see :func:`~impurityModel.ed.gs_calc.calc_gs`)."""
    basis_setup = dict(basis_setup)
    if spec is not None:
        merged = spec.solve_kwargs()
        merged["weighted_restrictions"] = spec.weighted_restrictions(
            basis_setup["bath_states"], Hop, basis_setup["impurity_orbitals"]
        )
        clash = sorted(set(merged) & set(basis_setup))
        if clash:
            raise ValueError(f"calc_gs: {clash} given both in basis_setup and in the GroundStateSpec")
        basis_setup.update(merged)
    # The charge-sector switch is not a solve_ground_state keyword (J4): it picks the driver's path here.
    mv_given = basis_setup.pop("mixed_valence", None)
    if mv_given is None and spec is not None:
        mv_given = spec.mixed_valence
    mixed_valence, mv_note = resolve_mixed_valence(mv_given, driver_default="on")
    _agree_on_switch(mixed_valence, basis_setup.get("comm"))
    if mv_note is not None and (basis_setup.get("comm") is None or basis_setup["comm"].rank == 0):
        print(mv_note, flush=True)
    tau = basis_setup["tau"]
    layout = basis_setup.get("spin_layout")
    if layout is None:
        # Not resolved by a driver (spectroscopy): resolve here, once, from the full operator.
        blocks = [b for part in basis_setup["impurity_orbitals"].values() for b in part]
        bath = [b for baths in basis_setup["bath_states"] for part in baths.values() for b in part]
        n_orb = 1 + max(
            max((o for term in Hop.keys() for o, _ in term), default=-1),
            max((o for block in blocks + bath for o in block), default=-1),
        )
        layout = spin_layout(
            Hop,
            basis_setup["impurity_orbitals"],
            basis_setup["bath_states"],
            rot_to_spherical,
            n_orb,
            comm=basis_setup.get("comm"),
            shell_ls=shell_ls,
        )
        basis_setup["spin_layout"] = layout
    note = layout.provenance_note()
    if note is not None and verbose >= V_SUMMARY and (basis_setup.get("comm") is None or basis_setup["comm"].rank == 0):
        print(note, flush=True)
    # One definition of "the ground state of this model", shared with the double-counting
    # criteria (see solve_charge_sector_ensemble): it owns the sector walk, its cutoff, the eigensolver choice
    # and the width of the thermal manifold. `basis_setup` is the caller's dict, so pass it through
    # rather than re-listing its keys.
    measure = _MeasureVisitor(
        {
            "Hop": Hop,
            "tau": tau,
            "block_structure": block_structure,
            "rot_to_spherical": rot_to_spherical,
            "spin_layout": layout,
            "shell_ls": shell_ls,
            "slater_weight_min": slaterWeightMin,
        },
        visitor,
    )
    try:
        result = solve_charge_sector_ensemble(
            Hop,
            verbose=verbose,
            slaterWeightMin=slaterWeightMin,
            mixed_valence=mixed_valence,
            visitor=measure,
            **basis_setup,
        )
    except BaseException as exc:
        _report_what_exists(
            measure,
            exc,
            Hop,
            tau,
            block_structure,
            rot_to_spherical,
            verbose,
            layout,
            shell_ls,
            comm=basis_setup.get("comm"),
        )
        raise
    try:
        kept = result.visited
        measurements = [k[0] for k in kept]
        converged = [(k[2] or {}).get("converged") is not False for k in kept]
        # The union's order, from rank 0's copy of the energies (identical on every rank); one member keeps its own.
        union_es = np.concatenate([m.es_ref for m in measurements])
        union = np.arange(len(union_es)) if len(measurements) == 1 else np.argsort(union_es, kind="stable")
        labels = np.concatenate([np.full(len(m.es), m.total) for m in measurements])
        info = {
            "mixed_valence": bool(mixed_valence),
            "tau": tau,
            "e0": float(min(result.realised)),
            "error_bar": result.error_bar,
            "n_imp_interval": None if result.n_imp_interval is None else [float(x) for x in result.n_imp_interval],
            "refused_reason": result.refused_reason,
            "members": [
                {
                    "total": member.total,
                    "weight": float(w),
                    "e0": float(e0),
                    "walk_energy": member.walk_energy,
                    "residual_pt2": member.residual,
                    "error_bar": member.error_bar,
                    "n_states": len(m.es),
                    "converged": ok,
                    "truncation": k[1],
                }
                for member, w, e0, m, k, ok in zip(
                    result.members, result.weights, result.realised, measurements, kept, converged
                )
            ],
            # Per state of the merged union, which is ascending in energy (rank 0's order); "es" is that
            # union, the energies `rhos` belongs to (review H-MV4).
            "state_sector": [int(labels[k]) for k in union],
            "es": [float(e) for e in union_es[union]],
        }
        _, es, basis, thermal_rho, gs_info = finalize_members(
            Hop,
            measurements,
            tau,
            block_structure,
            rot_to_spherical,
            verbose,
            report_files,
            result.truncation,
            result.convergence,
            spin_layout=layout,
            shell_ls=shell_ls,
            # The statistics and the printed overview describe an ensemble only when one was asked for.
            ensemble=info if mixed_valence else None,
        )
    except BaseException as exc:
        # Every member is done; what failed is the report itself. The drivers' text must not die with it.
        _report_what_exists(
            measure,
            exc,
            Hop,
            tau,
            block_structure,
            rot_to_spherical,
            verbose,
            layout,
            shell_ls,
            comm=basis_setup.get("comm"),
            stage="the report's assembly",
        )
        raise
    gs_info["ensemble"] = info
    gs_info["member_results"] = [k[3] for k in kept]
    _replay_driver_output(measure.captured, mixed_valence)
    visit_index = result.visit_index or tuple(range(len(kept)))
    z = result.z or tuple(np.nan for _ in kept)
    members = tuple(
        GroundStateMember(
            member=member,
            visit_index=int(visit_index[k]),
            realised_index=k,
            es=np.asarray(m.es),
            es_ref=np.asarray(m.es_ref),
            manifolds=m.manifold_basis,
            truncation=kept[k][1],
            convergence=kept[k][2],
            e0=float(result.realised[k]),
            z=float(z[k]),
            c_s=float(result.weights[k]),
            driven=kept[k][3],
            _states=kept[k][4],
            _basis=kept[k][5],
        )
        for k, (member, m) in enumerate(zip(result.members, measurements))
    )
    del kept, measurements
    return GroundStateResult(
        members=members,
        union_es=np.asarray(es),
        thermal_rho=thermal_rho,
        gs_info=gs_info,
        mixed_valence=bool(mixed_valence),
        report_basis=basis,
    )


def basis_setup_of(problem: GroundStateProblem) -> dict:
    """``problem``'s orbital layout as :func:`~impurityModel.ed.gs_calc.calc_gs`'s ``basis_setup`` dict."""
    layout = problem.layout
    basis_setup = {
        "impurity_orbitals": layout.impurity_orbitals,
        "bath_states": layout.bath_states,
        "N0": layout.N0,
        "comm": problem.comm,
    }
    if layout.spin_layout is not None:
        basis_setup["spin_layout"] = layout.spin_layout
    if layout.frozen_occupations is not None:
        basis_setup["frozen_occupations"] = layout.frozen_occupations
    return basis_setup


def solve_ground_state_stage(problem: GroundStateProblem, *, verbose, report_files=None) -> GroundStateResult:
    """Solve the ground state of ``problem`` to completion: the first of the two stages of a calculation.

    Collective on ``problem.comm``. Prints the ground-state report (and writes ``report_files``) before it
    returns; nothing of the stage (the walk's handoff certificates, the search, the report's measurement tapes)
    outlives it except what the :class:`GroundStateResult` holds.
    """
    config.assert_uniform(problem.comm)
    layout = problem.layout
    result = _run_stage(
        problem.h,
        basis_setup_of(problem),
        layout.block_structure,
        layout.rot_to_spherical,
        verbose,
        problem.slater_weight_min,
        layout.shell_ls,
        problem.spec,
        None,
        report_files,
    )
    result.problem = problem
    return result
