"""One charge sector of an impurity model, solved: its energy, or every state of its thermal window."""

from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np

from impurityModel.ed import cap_policy, config, solver_trace
from impurityModel.ed.basis_generation import SeedWindow
from impurityModel.ed.basis_restrictions import (
    build_excited_restrictions,
)
from impurityModel.ed.cap_policy import CapPolicy, cap_value
from impurityModel.ed.cipsi_budget import StepPrices
from impurityModel.ed.cipsi_solver import DEFAULT_E_PT2_TOL, CIPSISolver
from impurityModel.ed.eigensolvers import Lowest
from impurityModel.ed.lie_algebra import tensors_to_operator
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, OccupationWindow, SlaterDeterminant
from impurityModel.ed.mpi_root import on_root
from impurityModel.ed.orbits import build_orbits
from impurityModel.ed.sector_certify import WINDOW_OVERTAKE_WARN, certification_plan, describe_plan, window_overtake
from impurityModel.ed.sector_solver import solve_certified
from impurityModel.ed.seed_sectors import _images as seed_images
from impurityModel.ed.seed_sectors import gather_seed
from impurityModel.ed.truncation_flags import cap_ever_hit, is_cap_bound

#: Residual Epstein-Nesbet PT2 energy a *converged* solve is expanded to: the production ground
#: state, and every sector energy a double-counting criterion differences.
#:
#: This is the accuracy the answer is quoted at, so it is the accuracy anything the answer is
#: derived from has to be computed at. It bounds the *sum* of the PT2 contributions left out
#: (:meth:`CIPSISolver.expand`'s ``e_pt2_tol``), which is what bounds the energy error -- and,
#: measured, the Matsubara self-energy error, which follows the residual one to one (see
#: :data:`~impurityModel.ed.cipsi_solver.DEFAULT_E_PT2_TOL` for the measurements behind 1e-5).
GS_E_PT2_TOL = DEFAULT_E_PT2_TOL

#: Per-determinant Epstein-Nesbet PT2 floor for the same solves: off. It used to be the accuracy
#: control at ``1e-8``, and it cannot be one: it bounds each discarded candidate, not their sum.
#: The SrMnO3 production ground state stopped "PT2-converged" at this floor with 5.1e-4 of PT2
#: energy left below it (``doc/plans/dc_smo_memory.md``). Callers may still pass a floor to
#: loosen a solve deliberately; :data:`GS_E_PT2_TOL` is what converges it.
GS_DE2_MIN = 0.0


def sector_key(trial_N0, frozen_occupations=None):
    """The sector a trial impurity occupation actually selects.

    :func:`basis_generation.generate_initial_basis` pins each *frozen* group at its own value
    and, when two or more groups are left unfrozen, lets every one of them range over its whole
    ``[0, group_size]``, fixing only the **total** impurity charge. So two trial occupations that
    differ only in how the same total is split across unfrozen groups generate a **bit-identical
    determinant set** and are one sector solve, not several: the solve is a function of this key.

    With one or zero unfrozen groups the frozen values plus the total determine the remaining group
    uniquely, so the key stays injective and merges nothing.

    Every component is an ``int``. That is not incidental: a float anywhere in the key would make
    a cache hit depend on roundoff, and one rank taking the cached value while another runs the
    collective sector solve is an immediate deadlock.
    """
    frozen_occupations = frozen_occupations or set()
    total = sum(int(occ) for occ in trial_N0.values())
    pinned = tuple(sorted((i, int(trial_N0[i])) for i in trial_N0 if i in frozen_occupations))
    return total, pinned


@dataclass(frozen=True, eq=False)
class SectorModel:
    """The model whose charge sectors are solved and the accuracy they are solved to.

    Everything here is the same for all sector solves of one calculation: the search over the sectors, the energies
    a double-counting criterion compares and the thermal ground state. What differs between two solves (the
    occupation, the states wanted) is an argument of the solve.

    Attributes
    ----------
    h_op : ManyBodyOperator
        The Hamiltonian.
    impurity_orbitals, bath_states : dict, tuple of dict
        The impurity orbitals and the ``(valence, conduction)`` baths by orbital group.
    comm : MPI.Comm or None
        The communicator every collective of a solve runs on; ``None``: serial.
    frozen_occupations : set or SeedWindow, optional
        Groups held out of every charge move: frozen shells keep their nominal occupation in the seed, those of a
        :class:`~impurityModel.ed.basis_generation.SeedWindow` stay within its width together.
    weighted_restrictions : list, optional
        Weighted occupation bounds of every basis (:class:`~impurityModel.ed.ManyBodyUtils.OccupationWindow`).
    spin_layout : SpinLayout, optional
        Which orbitals are spin partners; ``None``: read off ``h_op``.
    tau : float
        The temperature. It is stored on the bases, where the Green's-function stage reads it. It does not decide
        how many states a solve returns: the ``manifold`` argument does.
    chain_restrict : bool
        Whether excited bases are restricted along the bath chains.
    dense_cutoff : int
        Bases up to this size are diagonalized densely.
    slater_weight_min : float
        Amplitudes below this are dropped from the eigenstates.
    de2_min, e_pt2_tol : float, float or None
        Convergence of an expansion: an optional floor on a determinant's own second-order energy, and the residual
        second-order energy it converges to. The search over the sectors runs at the same accuracy as the final
        solve, since the order of the sectors is its answer.
    truncation_threshold : int, float, CapPolicy or None
        The cap on the number of determinants. ``None``: derived from the memory, ``np.inf``: none.
    plan_store : SectorPlanStore, optional
        For a search over a shift ``H - shift * N_imp`` (``h_op`` is shifted already): a sector is certified once,
        and at other shifts only the classes that can still be lowest are expanded.
    shift : float
        That shift.
    """

    h_op: ManyBodyOperator
    impurity_orbitals: dict
    bath_states: tuple
    comm: Any = None
    frozen_occupations: Any = None
    weighted_restrictions: Any = None
    spin_layout: Any = None
    tau: float = 0.0
    chain_restrict: bool = False
    dense_cutoff: int = config.GS_DENSE_CUTOFF
    slater_weight_min: float = 1e-12
    de2_min: Any = GS_DE2_MIN
    e_pt2_tol: Any = GS_E_PT2_TOL
    truncation_threshold: Any = None
    plan_store: Any = None
    shift: float = 0.0

    @property
    def on_root(self) -> bool:
        """Whether this rank prints."""
        return self.comm is None or self.comm.rank == 0

    @property
    def frozen(self) -> set:
        """The groups a freeze really pins: none for a :class:`~impurityModel.ed.basis_generation.SeedWindow`.

        A seed window holds its groups out of the search (they stay in the sector key and in the bounds check) but
        says nothing about the physics: Hartree-Fock finds their filling by energy, the report does not call them
        frozen, and the leak warning does not apply.
        """
        return set() if isinstance(self.frozen_occupations, SeedWindow) else set(self.frozen_occupations or ())

    @cached_property
    def group_sizes(self) -> dict:
        """The number of orbitals of each impurity group."""
        return {i: sum(len(block) for block in blocks) for i, blocks in self.impurity_orbitals.items()}

    def key(self, occupation):
        """The sector that ``occupation`` selects (:func:`sector_key`)."""
        return sector_key(occupation, self.frozen_occupations)

    def attainable_total(self, total, occupation) -> bool:
        """Whether ``total`` impurity electrons are possible when the groups held out of the charge moves keep what
        they have in ``occupation``."""
        held = [i for i in occupation if i in (self.frozen_occupations or ())]
        room = sum(n for i, n in self.group_sizes.items() if i not in held)
        least = sum(occupation[i] for i in held)
        return max(least, 0) <= total <= min(least + room, sum(self.group_sizes.values()))

    def attainable(self, occupation) -> bool:
        """Whether a basis with this impurity occupation exists.

        The groups share their electrons freely, so only the total is bounded, by the whole impurity: ``{0: 1, 1:
        7}`` and ``{0: 4, 1: 4}`` are the same sector of groups of 4 and 6 orbitals. Only a group that is held out
        of the charge moves has to fit by itself."""
        held = self.frozen_occupations or ()
        return 0 <= sum(occupation.values()) <= sum(self.group_sizes.values()) and all(
            0 <= n <= self.group_sizes[i] for i, n in occupation.items() if i in held
        )


def build_basis_and_solver(model, N0, manifold, *, verbose=False):
    """The seed basis of the occupation ``N0``, with the window its expansion keeps to, and a solver on it.

    A seed above the cap is cut to it, by whole symmetry orbits when a thermal ``manifold`` is wanted. Collective."""
    basis = Basis.from_occupation(
        model.impurity_orbitals,
        model.bath_states,
        N0,
        frozen_occupations=model.frozen_occupations,
        tau=model.tau,
        chain_restrict=model.chain_restrict,
        truncation_threshold=cap_value(model.truncation_threshold),
        verbose=verbose,
        comm=model.comm,
        window=OccupationWindow(None, model.weighted_restrictions),
    )
    solver = CIPSISolver(basis)
    if basis.size > basis.truncation_threshold:
        # The restrictions are not set yet, so no member of an orbit is filtered.
        solver.orbits = _orbits_for(model, basis, manifold)
    solver.truncate_initial(model.h_op, manifold, dense_cutoff=model.dense_cutoff)
    solver.orbits = None

    basis.window = OccupationWindow(
        build_excited_restrictions(basis, model.h_op, psis=None, es=None, slater_weight_min=model.slater_weight_min),
        model.weighted_restrictions,
    )
    return basis, solver


class SectorSolve(NamedTuple):
    """One charge sector, solved: ``(es, psis, basis, solver)``.

    ``es`` and ``psis`` are rank-local solver output (``es`` is replicated only to roundoff);
    ``([inf], [])`` when the sector admits no determinants. The basis is whole, not collapsed onto
    the eigenvector support: collapsing it threw away every determinant below ``slaterWeightMin``
    that the next expansion would have to rediscover by PT2 selection.
    """

    es: np.ndarray
    psis: object
    basis: Basis
    solver: CIPSISolver


def _orbits_for(model, basis, manifold):
    """The symmetry orbits a ``Within`` (thermal) solve selects and truncates by, or ``None``. Collective.

    They are the closure of the detected symmetries of ``H`` and, with total spin conserved, every spin arrangement of
    a pair-occupation pattern at ``|2 S_z|`` up to the seed's (:mod:`impurityModel.ed.orbits`). The thermal states then
    keep every symmetry of ``H`` under a binding cap, at the cost of some energy; picking determinants one by one
    splits a degenerate multiplet there. ``None`` for a ``Lowest`` solve, and when ``H`` has no symmetry.
    """
    if isinstance(manifold, Lowest):
        return None
    orbits = build_orbits(model.h_op, basis, spin_layout=model.spin_layout)
    if orbits is not None:
        _report_orbit_notes(orbits, basis)
    return orbits


#: Orbit degradations already reported by this process (one line per distinct note, not one per solve).
_REPORTED_ORBIT_NOTES: set[str] = set()


def _report_orbit_notes(orbits, basis):
    """Say, once per process on rank 0, what the orbit closure left out (review GS11).

    ``Orbits.notes`` records that the selection and truncation are *not* closed over some symmetry
    (unpaired orbitals, a symmetry that does not map spin pairs, a group over ``GROUP_CAP``). The
    orbit-closed guarantee then no longer holds for the solve, which the user must be able to see.
    Rank-local print only, no collective.
    """
    comm = basis.comm if basis.is_distributed else None
    if comm is not None and comm.rank != 0:
        return
    for note in orbits.notes:
        if note not in _REPORTED_ORBIT_NOTES:
            _REPORTED_ORBIT_NOTES.add(note)
            print(f"  WARNING: symmetry orbit closure is degraded: {note}", flush=True)


def widen_by_single_excitations(basis, *, max_seed):
    """``(wide basis or None, too_big)``: ``basis`` widened by every single excitation (collective).

    The seed of a closed shell (d0, d10, one determinant) spans one symmetry class of ``H``, and the
    ground state can sit in another one. ``H|seed>`` cannot help: ``H`` conserves what defines the class,
    so the whole Krylov space of the seed stays in it (review S1: the expansion closed on a 15-determinant
    span holding 2e-30 of the exact ground state, which lies on the sector's other determinant
    component). A single excitation does not conserve it: the determinants it adds span the other
    classes, and the plan made on the widened seed expands each one.

    The excitations are generated on rank 0 under the seed's own restrictions and broadcast;
    ``Basis.add_states`` routes each determinant to its owner and drops duplicates, so the replicated
    list is safe on a rank that holds none of the seed. ``(None, False)`` when there is nothing to add;
    ``(None, True)`` when the widened seed would be above ``max_seed`` (no plan can be made on it): the
    caller keeps the seed it has and must not call the sector certified.
    """
    comm = basis.comm if basis.is_distributed else None
    seed = gather_seed(basis)

    def _excitations():
        n = basis.num_spin_orbitals
        excite = tensors_to_operator(np.ones((n, n)))
        known = set(seed)
        found = set()
        for det in seed:
            found.update(key for key in seed_images(excite, det, basis.window) if key not in known)
            if len(seed) + len(found) > max_seed:
                break  # decided on rank 0: the rest of the shell is never built or broadcast
        return False if len(seed) + len(found) > max_seed else sorted(found)

    # A rank-0 failure is raised on every rank before the broadcast of the result.
    shell = on_root(comm, _excitations)
    if comm is not None:
        shell = comm.bcast(shell, root=0)
    if shell is False:
        solver_trace.note("widen_skipped", n_seed=len(seed), max_seed=max_seed)
        return None, True
    if not shell:
        return None, False
    return basis.clone(initial_basis=[SlaterDeterminant(det) for det in seed + shell]), False


def solve_sector(model, N0, manifold, *, verbose=True, prune_above=None, handoff=None):
    """One charge sector, solved for the requested ``manifold``: :class:`SectorSolve`.

    The one body behind the search over the sectors, the double-counting sector energies and the production ground
    state: build the basis, expand it for ``manifold``, read the manifold off the last eigensolve. Collective.

    Parameters
    ----------
    model : SectorModel
    N0 : dict
        The impurity occupation of the sector, by orbital group.
    manifold : Lowest or Within
        What the sector is solved *for*, and so what its expansion refines the basis for.
        :class:`~impurityModel.ed.eigensolvers.Lowest`: the ground level's energy and one
        eigenvector, no claim about the level's degeneracy -- what an energy comparison between
        sectors needs. :class:`~impurityModel.ed.eigensolvers.Within`: every state inside the
        window, certified complete -- what a thermal average needs (``Within.thermal(tau)``).
    prune_above : float or None
        For a certified ``Lowest`` solve: the energy above which the sector no longer matters (the walk's lowest
        so far plus its thermal window, replicated). A sector whose every class bound lies above it stops after
        pass 1, its solver's ``convergence_report`` says ``pruned``, and it is not recorded in ``model.plan_store``:
        its verdicts are pass-1 bounds, not a certification another shift may skip classes on.
    handoff : GsHandoff or None
        One ground-state call's certificates (:class:`~impurityModel.ed.sector_solver.GsHandoff`). A certified
        ``Lowest`` solve certifies for ``handoff.window`` and files its certificate there; a certified ``Within``
        solve of the same sector, shift and operator takes it and skips the class expansions.
    """
    config.assert_uniform(model.comm)  # public entry (review H-GS3)
    # One call is one *sector solve* -- the unit the occupation walk and the double-counting search
    # are both counted in. The nested timers say which of build / expand / diagonalize the cost
    # sits in; all are no-ops outside a solver_trace.tracing() block.
    with solver_trace.timed("sector_solve", n0=tuple(sorted(N0.items()))) as sector_fields:
        with solver_trace.timed("build"):
            basis, solver = build_basis_and_solver(model, N0, manifold, verbose=verbose)
        if len(basis) == 0:
            sector_fields["n_dets"] = 0
            return SectorSolve(np.array([np.inf]), [], basis, solver)
        expand_kwargs = dict(
            dense_cutoff=model.dense_cutoff,
            de2_min=model.de2_min,
            e_pt2_tol=model.e_pt2_tol,
            slaterWeightMin=model.slater_weight_min,
            # What the basis may take of the node's memory. It can hold the basis below a cap that was derived
            # from memory; a cap the user has set is final, and too much memory in use only warns.
            memory=CapPolicy.coerce(model.truncation_threshold).watch(model.comm),
            step_prices=StepPrices(),
        )
        if cap_policy.SECTOR_CERTIFY:
            certified = _CertifiedSolve(model, N0, manifold, basis, verbose, prune_above, handoff)
            if certified.n_classes > 1:
                solved, sector_fields["certified_classes"] = certified.solve(expand_kwargs)
                sector_fields["n_dets"] = len(solved.basis)
                return solved
            if certified.basis is not basis:  # widened, and still one class
                basis, solver = certified.basis, CIPSISolver(certified.basis)
        solver.orbits = _orbits_for(model, basis, manifold)
        with solver_trace.timed("expand"):
            solver.expand(model.h_op, manifold, **expand_kwargs)
        with solver_trace.timed("eigensolve"):
            es, psis = solver.get_eigenvectors(
                model.h_op,
                manifold,
                dense_cutoff=model.dense_cutoff,
                slaterWeightMin=model.slater_weight_min,
                psi_refs=solver.psi_refs,
                # `expand` ended on a certified solve of this very determinant set whenever it did not
                # truncate afterwards; the generation check inside decides, and a wider request than
                # the one it solved is solved afresh.
                reuse_last=True,
            )
        sector_fields["n_dets"] = len(basis)
        return SectorSolve(es, psis, basis, solver)


class _CertifiedSolve:
    """One sector solved symmetry class by symmetry class, so that it cannot stop in an excited one.

    Making the object plans the classes on the seed basis (collective): ``plan`` is ``None`` for a seed too large to
    plan, and ``basis`` the seed, widened when it spanned a single class. With more than one class (``n_classes``)
    :meth:`solve` expands them; with one, the plain expansion of the caller is certified as it stands."""

    def __init__(self, model, N0, manifold, basis, verbose, prune_above, handoff):
        self.model, self.N0, self.manifold = model, N0, manifold
        self.verbose, self.prune_above, self.handoff = verbose, prune_above, handoff
        self.store = model.plan_store
        self.lowest = isinstance(manifold, Lowest)
        self.window = 0.0 if self.lowest else float(manifold.max_energy)
        #: The jobs to expand at this shift when the store holds an earlier certification; ``None``: all.
        self.only = None
        self.basis = basis
        self._make_plan()
        skipped = False
        if self.n_classes == 1 and not self.recorded:
            # One class on the seed does not make one class in the sector: a closed-shell seed (d0,
            # d10, a single determinant) spans one symmetry class of H, and the ground state can
            # sit in another one that H|seed> never reaches (review S1: the expansion closed on an
            # H-invariant span that held 2e-30 of the exact ground state). So the seed is widened,
            # once, by its single excitations, and the plan is made again on it: the added
            # determinants span the other classes, and each is expanded.
            wide, skipped = widen_by_single_excitations(basis, max_seed=config.GS_CERTIFY_MAX_SEED.get())
            if skipped:  # The trapped-class risk stays: say so, as for a seed too large to plan.
                self._not_certified("the seed's single excitations exceed")
            if wide is not None:
                self.basis = wide
                self._make_plan()
        if self.n_classes == 1 and self.store is not None and not skipped:
            # Still one class, on the widened seed where there was a shell to widen by: certified
            # as it stands. No verdicts, so no shift ever skips its expansion.
            self.store.record(self.key, self.plan, model.shift, ())

    @property
    def n_classes(self):
        """How many classes the plan has (a plan always covers one); 0 without a plan."""
        return 0 if self.plan is None else max(len(self.plan.jobs), 1)

    def _make_plan(self):
        """The class plan of the seed: the store's, or a new one."""
        model, seed = self.model, self.basis
        # A record holds for the seed and the accuracy it was certified at, so both are in its
        # key (every component replicated). The seed is a function of the key (the sector and, with a
        # seed window, the window's fixed groups) and the plan is the same at every shift, which is
        # shell-diagonal. The shift's slope is not constant on the seed; the store measures it per
        # class over its active orbitals.
        self.key = (
            model.key(self.N0),
            len(seed),
            float(model.de2_min or 0.0),
            float(model.e_pt2_tol or 0.0),
            float(model.slater_weight_min),
            seed.truncation_threshold,
            int(model.dense_cutoff),
        )
        self.plan = self.store.plan(self.key) if self.store is not None else None
        self.recorded = self.plan is not None
        self.only = self.store.jobs_at(self.key, model.shift, window=self.window) if self.recorded else None
        if self.plan is None:
            max_seed = config.GS_CERTIFY_MAX_SEED.get()
            with solver_trace.timed("certify_plan"):
                self.plan = certification_plan(model.h_op, seed, max_seed=max_seed, spin_layout=model.spin_layout)
            if self.plan is None:
                # `len(seed)` is replicated, so is this branch. Said, because the single
                # expansion that follows can stop in an excited symmetry class.
                solver_trace.note("certify_skipped", n0=self.key[0], n_seed=len(seed))
                self._not_certified(f"seed of {len(seed):,} determinants is above")

    def _not_certified(self, why):
        if self.store is not None:
            self.store.uncertified.add(self.key)
        if self.verbose and self.model.on_root:
            print(
                f"  sector {self.key[0]}: {why} GS_CERTIFY_MAX_SEED = {config.GS_CERTIFY_MAX_SEED.get():,}; "
                "solved by one expansion, not certified",
                flush=True,
            )

    def solve(self, expand_kwargs):
        """``(SectorSolve, number of classes with a verdict)``: every class that may matter expanded, then the
        manifold. Collective."""
        model, store = self.model, self.store
        if self.verbose and model.on_root:
            print(f"  sector {self.key[0]}: {describe_plan(self.plan)}", flush=True)
        orbits = _orbits_for(model, self.basis, self.manifold)
        # The walk certifies for the thermal window and files the certificate; the thermal solve of the same sector,
        # shift and operator takes it instead of certifying again. `take` is collective and reached on every rank
        # (`handoff` and `manifold` are replicated).
        certificate = None
        if self.handoff is not None and not self.lowest:
            certificate = self.handoff.take(self.key, model.shift, model.h_op, self.window, model.comm)
            if certificate is not None:
                self.only = None
                solver_trace.note("certificate_reused", n0=self.key[0])
        replace_record = False
        with solver_trace.timed("certify"):
            solved, verdicts, held = self._run(orbits, expand_kwargs, certificate)
            if self.only is not None and store.violated(self.key, model.shift, verdicts):
                # Some class came out above its certified tangent: the classes this shift
                # skipped cannot be trusted either. Certify the sector afresh, as a full record.
                solver_trace.note("certify_tangent_violation", n0=self.key[0])
                store.recertified.add(self.key)
                self.only, replace_record = None, True
                solved, verdicts, held = self._run(orbits, expand_kwargs)
        if not (solved.solver.convergence_report or {}).get("pruned"):
            if held is not None:
                self.handoff.put(self.key, model.shift, model.h_op, held)
            if store is not None:
                store.record(self.key, self.plan, model.shift, verdicts, replace=replace_record)
            if self.only is None:
                self._warn_overtake(verdicts)
        _report_capped_classes(solved.solver, verdicts)
        return solved, len(verdicts)

    def _run(self, orbits, expand_kwargs, certificate=None):
        """``(SectorSolve, verdicts, certificate for the handoff or None)`` of one certified solve."""
        model = self.model
        certify_window = self.handoff.window if self.handoff is not None and self.lowest and self.only is None else None
        es, psis, basis, solver, verdicts, *held = solve_certified(
            model.h_op,
            self.basis,
            self.plan,
            self.manifold,
            orbits=orbits,
            expand_kwargs=expand_kwargs,
            dense_cutoff=model.dense_cutoff,
            slater_weight_min=model.slater_weight_min,
            verbose=self.verbose,
            only=self.only,
            occupation_orbitals=None if self.store is None else self.store.active_orbitals,
            prune_above=self.prune_above,
            certify_window=certify_window,
            certificate=certificate,
        )
        return SectorSolve(es, psis, basis, solver), verdicts, held[0] if held else None

    def _warn_overtake(self, verdicts):
        """After a full certification: whether the seed window had room to spare."""
        overtake, store = window_overtake(self.plan, verdicts), self.store
        if overtake is None:
            return
        if store is not None:
            store.overtake = overtake if store.overtake is None else max(store.overtake, overtake)
        if overtake > WINDOW_OVERTAKE_WARN and self.model.on_root:
            print(
                f"WARNING: sector {self.key[0]}: a symmetry class overtook a lower-lying one by "
                f"{overtake:.2f} of the seed window: a class outside the window could win the same "
                "way. Raise GS_CERTIFY_WINDOW_FACTOR to check.",
                flush=True,
            )


def _report_capped_classes(solver, verdicts):
    """Say on ``solver.truncation_report`` when the cap or the memory limit held a class high.

    That class may have lost because of it, and a comparison the cap decided must not be taken for a converged one.
    The report the final solve has itself (a cut of the thermal union, say) must not hide that either."""
    capped = [v for v in verdicts if cap_ever_hit(v.truncation_report)]
    if not capped:
        return
    own = solver.truncation_report
    solver.truncation_report = dict(
        capped[0].truncation_report if own is None else own,
        cap_bound=(own is not None and is_cap_bound(own)) or any(v.cap_bound for v in capped),
        losing_class=repr(capped[0].job),
        memory_bound=(own is not None and bool(own.get("memory_bound"))) or any(v.memory_bound for v in capped),
    )


class SectorEnergy(NamedTuple):
    """What a ``Lowest`` solve of one sector says about its energy: ``(energy, truncation_report, residual_pt2,
    certified, cap_bound)``.

    ``residual_pt2`` is the expansion's residual PT2 energy -- the error bar of ``energy`` (``None`` when no round
    ran or the source does not know it) -- and ``certified`` is ``convergence_report["converged"]``: ``True`` when
    that residual was measured on the final basis and is within ``e_pt2_tol``, ``False`` when it is not, ``None``
    when unknown. ``cap_bound`` says the cap or the memory guard held the final basis
    (:func:`~impurityModel.ed.truncation_flags.is_cap_bound` of ``truncation_report``), which is also what a
    source that has no report to give (the double-counting search's cached solves) can still tell.
    ``pruned`` says the solve stopped after pass 1 because no class could reach the walk's window
    (:func:`solve_sector`'s ``prune_above``): ``energy`` is then an upper bound and ``energy - residual_pt2`` the
    lowest the sector may reach. All six are rank-replicated.
    """

    energy: float
    truncation_report: dict | None
    residual_pt2: float | None = None
    certified: bool | None = None
    cap_bound: bool = False
    pruned: bool = False


def calc_energy(model, N0, *, verbose=True, prune_above=None, handoff=None):
    """The ground-state energy of one charge sector: a :class:`SectorEnergy`. Collective.

    :func:`solve_sector` for :class:`~impurityModel.ed.eigensolvers.Lowest`, reduced to its energy:
    one converged eigenpair, nothing about the level's degeneracy, and no basis or solver retained --
    the occupation walk holds numbers and nothing else. ``truncation_report`` is the expansion's
    (``None`` when the cap never bound), so a caller can tell a cap-limited energy from a converged
    one; ``residual_pt2`` and ``certified`` say how far from converged it is.

    The energy is **broadcast**, not merely returned. A Lanczos eigenvalue is replicated across ranks
    only to roundoff, and every caller compares it against something: the occupation walk against
    the running best, and the double-counting criteria against a tolerance *derived from it*, which
    gates every branch deciding whether the next collective solve happens. Enforcing it here stops
    the next caller inheriting the trap. One float against a whole CIPSI expansion.
    """
    solved = solve_sector(model, N0, Lowest(), verbose=verbose, prune_above=prune_above, handoff=handoff)
    truncation = solved.solver.truncation_report
    convergence = getattr(solved.solver, "convergence_report", None) or {}
    residual = convergence.get("residual_pt2")
    certified = convergence.get("converged")
    detail = (
        float(np.min(solved.es)),
        None if residual is None else float(residual),
        None if certified is None else bool(certified),
        bool(convergence.get("pruned")),
    )
    # One broadcast carries all four: the residual and the verdict are replicated by construction (allreduced
    # selection statistics), but the energy is replicated only to roundoff, and they are read together.
    e0, residual, certified, pruned = detail if model.comm is None else model.comm.bcast(detail, root=0)
    return SectorEnergy(e0, truncation, residual, certified, is_cap_bound(truncation), pruned)
