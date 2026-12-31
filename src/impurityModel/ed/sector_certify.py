"""Certification of a fixed-N sector: the plan of symmetry classes, their expansions and verdicts.

Split from :mod:`impurityModel.ed.sector_solver` (see its docstring for the method); this module
holds the plan, ``certify_sector`` and the error bars of a verdict. It does not import ``sector_solver``.
"""

import time
from dataclasses import dataclass, field, replace

import numpy as np

from impurityModel.ed import config, label_symmetries, seed_sectors, solver_trace
from impurityModel.ed.cipsi_solver import (
    CIPSISolver,
)
from impurityModel.ed.density_matrices import occupations as state_occupations
from impurityModel.ed.eigensolvers import Lowest, Within
from impurityModel.ed.ManyBodyUtils import SlaterDeterminant
from impurityModel.ed.mpi_root import from_root
from impurityModel.ed.orbits import _bits, _keys_of, _pair_closed
from impurityModel.ed.spin_pairs import _spin_symmetric, bath_spin_pairs, impurity_spin_pairs
from impurityModel.ed.spin_pairs import spin_layout as resolve_spin_layout
from impurityModel.ed.symmetries import (
    PARITY_TERM_TOL,
    conserved_parities,
    conserves_sz,
    parity_labels,
    sz_weighted_restriction,
)
from impurityModel.ed.thermal_union import KeptClass, state_weights
from impurityModel.ed.truncation_flags import is_cap_bound
from impurityModel.ed.utils import V_DETAIL, Reporter

#: A class expansion whose state has left its seed span (seed weight below
#: :data:`seed_sectors.DRIFT_TOL`) stops once its energy has settled (:data:`LEAK_PLATEAU_TOL`) this
#: close above an energy another class already converged to: it has leaked into that class's state
#: and can only re-derive it. On the NiO 10-bath d6 sector six of twelve class expansions stopped
#: this way (459 s to 113 s, the same ground state).
LEAK_ENERGY_TOL = 1e-3


#: ...and only once its energy moved by less than this over the last cycle. Without it a state still
#: descending towards a *new*, lower level would be stopped as it passed through the band above an
#: existing one (review: the band is as wide as the sector spacings that matter).
LEAK_PLATEAU_TOL = 1e-5


#: Pass 1 of a certification stops a class once its last :data:`RANK_PATIENCE` per-cycle energy
#: drops are all below :data:`RANK_DROP_TOL` and shrinking: its energy is then known well enough
#: to rank it. The rest of its convergence -- most of its cycles, on its largest bases -- is spent
#: only on the classes that can still win (pass 2). Replayed on the recorded NiO 10-bath d5 and d6
#: trajectories this keeps every sector's winner and cuts the expansion work to 0.45 and 0.34. A
#: single small drop is not enough: d6's winner dropped 0.16, 0.021, then 0.042 and 0.064 as it
#: crossed into the ground state.
RANK_PATIENCE = 3


RANK_DROP_TOL = 1e-3


#: The remaining drop of a ranked class is bounded by a geometric tail of its recent drops, at the largest recent
#: drop ratio but at least this one (a slower decay than any measured).
RANK_RATIO_CAP = 0.9


#: Added to that tail: what a ranked class's energy may still fall by, beyond the extrapolation.
RANK_FLOOR = 1e-3


#: A class pass 1 stops at the ranking cap has not settled: what it may still fall by is this multiple of the larger
#: of its Epstein-Nesbet PT2 (``scored_pt2`` of its last selection round) and the geometric tail of its *last* drop,
#: at least :data:`RANK_FLOOR` -- or, when its trajectory is not monotone or too short to extrapolate, as much as it
#: has already fallen. A calibrated margin, not a bound: on the 170 capped classes of the 2026-12 replays (UO2, SMO2,
#: alpha-Ce, FCC Ni; ``debug/gs_uo2_2026-12/findings.md``) the PT2 alone undershot the true remaining drop in 35, by
#: up to 100x, and the geometric tail alone by 3-5x; their maximum at this multiple cut no class that the full
#: solve put within 10 mRy of its sector's lowest. The tail of the *largest* recent drop -- the first, before the
#: decay -- overshot by up to 1e4 (2.5 Ry on UO2), so nothing was ever cut.
RANK_KAPPA = 2.0


effective_ranking_cap = config.effective_ranking_cap


def _cap_tail(energies, selection):
    """How far a class stopped at the ranking cap may still fall (:data:`RANK_KAPPA`; see there).

    ``energies`` is the class's variational energy after each cycle; ``selection`` its solver's
    ``last_selection`` (the round that grew the basis to the cap), or ``None``.
    """
    selection = selection or {}
    # The whole PT2 of the scored references; `discarded_de2_mass` is part of `residual_pt2`, and both are part of
    # this. Older stats (no `scored_pt2`) fall back to the residual alone.
    pt2 = abs(float(selection.get("scored_pt2", selection.get("residual_pt2")) or 0.0))
    tail = max(RANK_KAPPA * pt2, RANK_FLOOR)
    drops = [energies[i] - energies[i + 1] for i in range(len(energies) - 1)]
    recent = drops[len(drops) - RANK_PATIENCE :]
    if len(recent) == RANK_PATIENCE and min(recent) >= -1e-9:
        ratios = [recent[i] / recent[i - 1] for i in range(1, len(recent)) if recent[i - 1] > 1e-12]
        if not any(r > 1.0 for r in ratios):
            rho = min(max([RANK_RATIO_CAP] + ratios), 1.0 - 1e-6)
            return max(tail, RANK_KAPPA * recent[len(recent) - 1] * rho / (1.0 - rho))
    # Not monotone, or too short to extrapolate: it may fall as far again as it already has.
    return max(tail, float(energies[0] - energies[len(energies) - 1]) if energies else 0.0)


def _ranking_remaining(energies):
    """How far a class's energy may still fall, once its trajectory has settled; ``None`` before.

    ``energies`` is the class's variational energy after each cycle. Settled: the last
    :data:`RANK_PATIENCE` drops are non-negative, below :data:`RANK_DROP_TOL`, and none larger than
    the one before it. The bound is the geometric tail of the largest of them at the largest ratio
    between them, capped below by :data:`RANK_RATIO_CAP`, plus :data:`RANK_FLOOR`.
    """
    if len(energies) < RANK_PATIENCE + 1:
        return None
    tail = energies[len(energies) - RANK_PATIENCE - 1 :]
    drops = [tail[i] - tail[i + 1] for i in range(RANK_PATIENCE)]
    if min(drops) < -1e-9 or max(drops) >= RANK_DROP_TOL:
        return None
    ratios = [drops[i] / drops[i - 1] for i in range(1, len(drops)) if drops[i - 1] > 1e-12]
    if any(r > 1.0 for r in ratios):
        return None
    rho = max([RANK_RATIO_CAP] + ratios)
    rho = min(rho, 1.0 - 1e-6)
    return max(drops) * rho / (1.0 - rho) + RANK_FLOOR


def _memory_cut(selection):
    """Whether a selection round (its ``last_selection``) had to leave out candidates because of memory."""
    cap = (selection or {}).get("memory_admit_cap")
    return cap is not None and cap < selection["n_candidates"] and selection["n_admitted"] < selection["n_candidates"]


@dataclass(frozen=True)
class CertificationJob:
    """One class expansion: the seed states of ``seed_class`` inside the hard label ``(two_sz, parity)``."""

    two_sz: int | None  # None when S_z is not conserved
    parity: tuple
    seed_class: int | None  # index into the label's class plan; None: the label's whole seed
    n_seed: int
    #: Index of the job this one is the symmetry image of (:mod:`label_symmetries`): it is not
    #: expanded, and its verdict is that job's. ``None`` for a job that is expanded.
    image_of: int | None = None


@dataclass(frozen=True)
class ClassVerdict:
    """What one class expansion found. Replicated (every field is broadcast)."""

    job: CertificationJob
    energy: float
    n_dets: int
    residual_pt2: float
    cap_bound: bool
    memory_bound: bool
    #: ``<N_imp>`` of the class's lowest state: ``-dE/dmu`` for a shift ``-mu N_imp``.
    n_imp: float = float("nan")
    #: Its state left its class -- the leak test stopped it, or its final state kept less than
    #: :data:`seed_sectors.DRIFT_TOL` of its seed weight in the class. Its energy is then another
    #: class's state's, reached first by whichever class happened to run first, and bounds nothing
    #: at another shift.
    stopped_early: bool = False
    #: The expansion's ``truncation_report`` (replicated scalars), when a cap or the memory guard
    #: limited it: a class can *lose* because it was held high, which the winner's own report misses.
    truncation_report: dict | None = None
    #: Pass 1 stopped this class as settled (:func:`_ranking_remaining`): ``energy`` is an upper bound,
    #: ``lower`` what it may still fall to, and ``residual_pt2`` includes the difference.
    ranked: bool = False
    lower: float = float("nan")
    #: The class basis's energies inside the thermal window above its lowest (:func:`_class_window_levels`), when
    #: it was asked for them (pass 2 only: a class that converges unranked in pass 1 keeps it empty and counts as one
    #: state, a weaker but sound bound); empty otherwise. They are the class's penalised Ritz values, measured from
    #: its own penalised lowest, not from ``energy``.
    levels: tuple = ()
    #: Pass 1 stopped this class when its basis reached this size (:func:`effective_ranking_cap`, or what memory
    #: allowed if that was less), and pass 2 did not continue it: ``energy`` is an upper bound at that size, ``lower``
    #: what it may still fall to. ``None`` for a class that converged, settled, or was continued at the full cap.
    ranking_cap: int | None = None
    #: Where ``energy``'s error bar comes from: ``"converged"`` (the expansion's own residual PT2), ``"settled"``
    #: (:func:`_ranking_remaining`), ``"ranking cap"`` or ``"memory"`` (:func:`_cap_tail`) or ``"leaked"`` (its state
    #: left its class).
    bound_source: str = "converged"
    #: For a class stopped at the ranking cap or by memory: the Epstein-Nesbet PT2 of its last selection round
    #: (``scored_pt2``), which :func:`sector_lower_bound` bounds the sector by. ``nan`` otherwise.
    cap_pt2: float = float("nan")


@dataclass(frozen=True)
class CertificationPlan:
    """The jobs of one seed, replicated on every rank."""

    jobs: list
    labels: dict  # seed determinant (chunk tuple) -> (two_sz, parity)
    pairs: list
    su2: bool
    class_plans: dict  # (two_sz, parity) -> seed_sectors.SeedClassPlan or None
    #: Mirror job index -> the :class:`label_symmetries.SignedPermutation` taking the problem of the
    #: job it is the image of onto its own (maps that job's determinants onto this label's).
    images: dict = field(default_factory=dict)
    #: The :class:`~impurityModel.ed.spin_pairs.SpinLayout` the spin labels were judged under.
    layout: object = None
    #: ``{orbital: +-1}`` 2 S_z signs of the labels (``None`` when the labels carry no ``S_z``). Not derived
    #: from ``pairs``: a spin-polarised bath can be labelled without being paired.
    sz_weights: dict | None = None


def _respects_sz(sp, sign):
    """Whether the permutation maps the ``2 S_z`` sign vector onto itself (or, for a spin flip, its negative).

    The label of an image determinant is the mirrored label only if the permutation carries ``2 S_z``
    along; a generator built from other pairs than the ones that label would map the wrong labels.
    """
    image = np.zeros_like(sign)
    image[list(sp.perm)] = sign
    return bool(np.array_equal(image, -sign if sp.flips_spin else sign))


def _label_window(basis, sz_weights, two_sz):
    """``basis``'s weighted restrictions plus ``2 S_z = two_sz`` over ``sz_weights`` (``{orbital: +-1}`` or pairs)."""
    window = list(basis.weighted_restrictions or [])
    if two_sz is not None:
        window.append(sz_weighted_restriction(sz_weights, two_sz))
    return window


def _label_keys(labels, label, basis):
    """This rank's seed determinants with the hard label ``label``."""
    return [d for d in basis.local_basis if labels.get(tuple(int(c) for c in d)) == label]


def certification_plan(h_op, basis, *, max_seed=1000, spin_layout=None):
    """The class expansions a sector solve on the seed ``basis`` needs (collective), or ``None``.

    Rank 0 gathers the seed, detects the hard labels and decides which are needed; then every needed
    label's seed is partitioned into its soft classes. ``h_op``'s
    restrictions are left set to ``basis``'s on every rank. ``None`` when the seed is empty or larger
    than ``max_seed`` (the plan is built from dense seed matrices): the caller then runs a single,
    uncertified expansion.

    ``spin_layout`` is the :class:`~impurityModel.ed.spin_pairs.SpinLayout` the caller resolved from the
    solver basis (``SolverBasis.spin_layout``). ``None``: resolved here, on rank 0, from the index
    convention and the full ``H``, which is right for a dn-then-up layout and misses the pairing of a
    per-spin grouped impurity.
    """
    comm = basis.comm if basis.is_distributed else None
    if len(basis) == 0 or len(basis) > max_seed:
        # Dense seed matrices are what the plan is built from; above max_seed the sector is solved
        # by a single expansion and reported uncertified (``None``), never refused.
        return None
    seed = seed_sectors.gather_seed(basis)

    def _plan_head():
        n_orb = max(basis.num_spin_orbitals, max((o for term in h_op.keys() for o, _ in term), default=-1) + 1)
        index_imp = impurity_spin_pairs(basis.impurity_orbitals)
        index_bath = bath_spin_pairs(basis.bath_states)
        layout = spin_layout
        if layout is None:
            layout = resolve_spin_layout(h_op, basis.impurity_orbitals, basis.bath_states, None, n_orb)
        # The layout was judged on the solver basis' H; `h_op` here may differ (a chemical-potential
        # shift, say), so the two spin gates are re-run on it -- cheap, exact, and on rank 0 only.
        # The labels need one 2 S_z sign per orbital, not a pairing: a spin-polarised bath whose dn and up
        # chains differ in length is labelled although it cannot be paired (SpinLayout.two_sz).
        sz_ok = layout.labelled and conserves_sz(h_op, layout.sz_weights, PARITY_TERM_TOL)
        su2 = (
            sz_ok
            and layout.su2
            and layout.paired
            and _spin_symmetric(h_op, layout.pairs)
            and _pair_closed(layout.pairs, basis)  # a restriction on one orbital of a spin pair is not S^2-invariant
        )
        # Only pairs that make H conserve S_z may label; at grade "none" the index pairs remain as the
        # spatial-orbital candidates of the label symmetries, which is_symmetry then verifies.
        pairs = list(layout.pairs) if sz_ok else index_imp + index_bath
        sz_weights = layout.sz_weights if sz_ok else None
        parities = conserved_parities(h_op)
        bits = _bits([SlaterDeterminant(d) for d in seed], n_orb).astype(np.int64)
        par = parity_labels(bits, parities) if parities else np.zeros((len(seed), 0), dtype=np.int64)
        if sz_ok:
            sign = np.zeros(n_orb, dtype=np.int64)
            for o, w in sz_weights.items():
                sign[o] = w
            two_sz = bits @ sign
        labels = {
            det: ((int(two_sz[i]) if sz_ok else None), tuple(int(x) for x in par[i])) for i, det in enumerate(seed)
        }
        needed = sorted(set(labels.values()), key=lambda lab: ((lab[0] or 0), lab[1]))
        if su2:
            two_min = min(abs(lab[0]) for lab in needed)
            needed = [lab for lab in needed if lab[0] == two_min]
        orbit_of = {}
        if label_symmetries.CERTIFY_LABEL_SYMMETRY and len(needed) > 1:
            # A partial bath pairing is not a spatial-orbital structure: the index pairs stand in, verified.
            generators = label_symmetries.symmetry_generators(
                h_op,
                list(layout.imp_pairs) if sz_ok else index_imp,
                list(layout.bath_pairs) if sz_ok and layout.bath_paired else index_bath,
                n_orb,
                restrictions=basis.restrictions,
                weighted_restrictions=basis.weighted_restrictions,
            )
            if sz_ok:
                generators = [sp for sp in generators if _respects_sz(sp, sign)]
            if generators:
                orbit_of = label_symmetries.label_orbits(needed, generators, parities)
        return (labels, needed, pairs, su2, orbit_of, layout, sz_weights)

    # Decided on rank 0: which labels are expanded must be identical on every rank.
    labels, needed, pairs, su2, orbit_of, layout, sz_weights = from_root(comm, _plan_head)
    mirrors = [lab for lab in needed if lab in orbit_of and orbit_of[lab][0] != lab]
    class_plans, jobs = {}, []
    for lab in needed:
        if lab in mirrors:
            continue
        # Collective: every rank builds the label's seed and its class plan, whatever its share.
        sub = basis.clone(
            initial_basis=_label_keys(labels, lab, basis),
            window=basis.window.with_weighted(_label_window(basis, sz_weights, lab[0])),
        )
        plan = seed_sectors.seed_class_plan(h_op, sub, max_seed=max_seed)
        class_plans[lab] = plan
        n_label = sum(1 for v in labels.values() if v == lab)
        # Every class inside the window, "partner" classes too: a partner is judged on seed spectra,
        # which do not see the bath energies, so skipping it can skip the ground state.
        inside = [] if plan is None else [k for k, cls in enumerate(plan.classes) if cls.status != "window"]
        if len(inside) <= 1:
            jobs.append(CertificationJob(lab[0], lab[1], None, n_label))
        else:
            for k in inside:
                span = plan.classes[k].span
                n = int(np.count_nonzero(np.max(np.abs(span), axis=1) > seed_sectors.COUPLING_TOL))
                jobs.append(CertificationJob(lab[0], lab[1], k, n))
    # A label that a verified symmetry maps from an expanded one is a unitary copy of its problem:
    # one mirror job per job of its representative, never expanded (see certify_sector).
    images = {}
    for lab in mirrors:
        rep, to_lab = orbit_of[lab]
        for k, job in [(k, job) for k, job in enumerate(jobs) if (job.two_sz, job.parity) == rep]:
            images[len(jobs)] = to_lab
            jobs.append(CertificationJob(lab[0], lab[1], job.seed_class, job.n_seed, image_of=k))
    return CertificationPlan(jobs, labels, pairs, su2, class_plans, images, layout, sz_weights)


def describe_plan(plan):
    """One line for a log: the hard labels, the jobs, and the classes the seed window left out.

    The window is the certifier's one heuristic (:func:`seed_sectors._window`): a class outside it
    is never expanded. Its edge -- the lowest seed energy left out, above the label's lowest -- is
    what a reader needs to judge whether it was wide enough.
    """
    outside, edge, windows = 0, None, []
    for class_plan in plan.class_plans.values():
        if class_plan is None:
            continue
        windows.append(class_plan.window)
        e_min = class_plan.classes[0].energy
        for cls in class_plan.classes:
            if cls.status == "window":
                outside += 1
                gap = cls.energy - e_min
                edge = gap if edge is None else min(edge, gap)
    spin = "SU(2)" if plan.su2 else ("S_z" if any(job.two_sz is not None for job in plan.jobs) else "none")
    if plan.layout is not None and plan.layout.labelled and plan.layout.pairs_source():
        spin += ", " + plan.layout.pairs_source()
    expanded = [j for j in plan.jobs if j.image_of is None]
    text = (
        f"certifying: {len({(j.two_sz, j.parity) for j in plan.jobs})} hard labels (spin: {spin}), "
        f"{len(expanded)} class expansions"
    )
    mirrored = len(plan.jobs) - len(expanded)
    if mirrored:
        n_labels = len({(j.two_sz, j.parity) for j in plan.jobs if j.image_of is not None})
        text += f" ({mirrored} more mirrored from them by symmetry, {n_labels} label(s))"
    if windows:
        text += f", window {max(windows):.4g}"
    if outside:
        text += f", {outside} classes outside it (nearest {edge:.4g} above its label's lowest)"
    return text


#: Fraction of the seed window, in units of the classes' hybridization spread, that a measured
#: overtake may reach before the window is flagged as too narrow (:func:`window_overtake`).
WINDOW_OVERTAKE_WARN = 2.0 / 3.0


def window_overtake(plan, verdicts):
    """How close the certification came to needing a wider seed window: a ratio, or ``None``.

    A class enters the expansion only if its seed energy lies within the window above its label's
    lowest class, ``window = factor * sigma_max``. Hybridization lowers a class by an amount set by
    its own spread ``sigma``; one that ends up *below* a class that started lower has overtaken it.
    For every expanded class this measures its overtake of the label's seed-lowest class,
    ``((s_c - s_0) - (E_c - E_0)) / sigma_c`` (seed energies ``s``, converged ``E``; differences
    within one label, so no shift enters), and returns the largest, divided by the window's own
    ``window / sigma_max``. A class outside the window can only win by overtaking by more than that
    window, so a ratio near 1 says the window had little to spare. On the NiO 10-bath d6 sector the
    winner overtook by 2.05 sigma against a 3 sigma window (0.68). ``None`` when no label had two
    expanded classes to compare.
    """
    by_job = {v.job: v for v in verdicts if not v.stopped_early}
    worst = None
    for label, class_plan in plan.class_plans.items():
        if class_plan is None or len(class_plan.classes) < 2:
            continue
        jobs = {job.seed_class: job for job in plan.jobs if (job.two_sz, job.parity) == label}
        base = by_job.get(jobs.get(0))
        sigma_max = max(cls.sigma for cls in class_plan.classes)
        if base is None or sigma_max <= 0.0 or class_plan.window <= 0.0:
            continue
        reach = class_plan.window / sigma_max
        s_0 = class_plan.classes[0].energy
        for k, job in jobs.items():
            verdict = by_job.get(job)
            cls = class_plan.classes[k] if k is not None else None
            if verdict is None or cls is None or k == 0 or cls.sigma <= 0.0:
                continue
            overtake = ((cls.energy - s_0) - (verdict.energy - base.energy)) / cls.sigma
            ratio = overtake / reach
            worst = ratio if worst is None else max(worst, ratio)
    return worst


def _has_leaked(weight, energy, previous_energy, finished):
    """Whether a class expansion has leaked into a state another class already converged to.

    Its seed weight left the class (``weight`` below :data:`seed_sectors.DRIFT_TOL`), its energy has
    settled (moved less than :data:`LEAK_PLATEAU_TOL` since ``previous_energy``), and it sits within
    :data:`LEAK_ENERGY_TOL` above one of the ``finished`` energies.
    """
    settled = abs(energy - previous_energy) < LEAK_PLATEAU_TOL
    near = any(0.0 <= energy - e < LEAK_ENERGY_TOL for e in finished)
    return weight < seed_sectors.DRIFT_TOL and settled and near


def _job_keys(plan, job, basis):
    """This rank's seed determinants of ``job``: its class's support, or its whole hard label."""
    label = (job.two_sz, job.parity)
    if job.seed_class is None:
        return _label_keys(plan.labels, label, basis)
    class_plan = plan.class_plans[label]
    return seed_sectors.class_seed_keys(class_plan, class_plan.classes[job.seed_class], basis)


class _ClassWatch:
    """Looks at one class expansion after every cycle (the solver's ``cycle_hook``) and says when it can stop: when its
    state has left the class, when its energy has settled enough to rank it, or at the ranking cap. Collective."""

    def __init__(self, job, class_plan, finished, rank, ranking_cap):
        self.class_plan = class_plan
        self.cls = None if class_plan is None else class_plan.classes[job.seed_class]
        # Only this label's: H conserves the label, so a state cannot leak into another label's.
        self.reached = finished.get((job.two_sz, job.parity), ())
        self.rank, self.ranking_cap = rank, ranking_cap  # the cap is `None` where it does not stop this expansion
        self.energies = []
        #: Rounds in a row that memory did not cut short.
        self.uncut = 0
        #: How far the energy may still fall; ``None`` while the class is not ranked.
        self.remaining = None
        #: ``"ranking cap"`` or ``"memory"``, for a class that one of them stopped.
        self.stopped_by = None
        #: How much of its state is in the class's seed states.
        self.weight = 1.0
        self.cap_pt2 = float("nan")

    @property
    def needed(self):
        return self.cls is not None or self.rank

    def __call__(self, solver, e_ref, psi_refs):
        e0 = float(np.min(e_ref))
        stop = False
        if self.cls is not None:
            self.weight = seed_sectors.class_weight(self.class_plan, self.cls, solver.basis, psi_refs)  # collective
            previous = self.energies[len(self.energies) - 1] if self.energies else np.inf
            stop = _has_leaked(self.weight, e0, previous, self.reached)
        self.energies.append(e0)
        self.uncut = 0 if _memory_cut(solver.last_selection) else self.uncut + 1
        if stop or not self.rank:
            return stop
        self.remaining = _ranking_remaining(self.energies) if self.uncut >= RANK_PATIENCE else None
        if self.remaining is None and self.ranking_cap is not None and solver.basis.size >= self.ranking_cap:
            self.rank_as_it_is(solver.last_selection, "ranking cap")
        return self.remaining is not None

    def rank_as_it_is(self, selection, what):
        """The class goes no further while it is ranked: bound it by its last selection round, a standard PT2
        estimate of its basis, and continue it only if it can still win."""
        self.remaining = _cap_tail(self.energies, selection)
        self.cap_pt2 = abs(float((selection or {}).get("scored_pt2", (selection or {}).get("residual_pt2")) or 0.0))
        self.stopped_by = what

    def outcome(self, stopped_early):
        """``(leaked, ranked, tail, bound_source)`` of the finished expansion."""
        ranked = self.remaining is not None and (stopped_early or self.stopped_by == "memory")
        # Left its class, whether or not the leak test stopped it: its energy is another class's state's.
        # Only the first class to reach a state leaks into it unstopped -- nothing had finished there yet
        # -- and which one that is depends on the order, so its energy bounds nothing at another shift.
        leaked = (stopped_early and not ranked) or (self.cls is not None and self.weight < seed_sectors.DRIFT_TOL)
        source = "leaked" if leaked else (self.stopped_by or "settled") if ranked else "converged"
        return leaked, ranked, self.remaining if ranked else 0.0, source


def _expand_job(
    h_op,
    basis,
    plan,
    job,
    finished,
    expand_kwargs,
    dense_cutoff,
    slater_weight_min,
    comm,
    rank=False,
    keys=None,
    window=None,
    occupation_orbitals=None,
    ranking_cap=None,
    memory_cap=None,
):
    """One class expansion: ``(verdict, es, psis, class_basis, solver)`` (collective).

    ``rank`` stops it once settled (pass 1, :func:`_ranking_remaining`), which only rounds that memory did not cut
    short can tell: a small step gives a small drop. ``keys`` continues it from
    those determinants instead of its seed (pass 2). With ``ranking_cap`` a ranking class is also stopped
    when its basis reaches that size (nothing is truncated), bounded by :func:`_cap_tail`; the basis
    carries the cap only for this expansion, so a pass 2 clone from the seed basis runs at the full one.
    A class that memory stops before that gets the same bound. Pass 2 improves it at the size it has: ``memory_cap``.

    ``window`` (a thermal window width) makes a finished class report the energies of its basis within it of
    its lowest state (:func:`_class_window_levels`, review C7), which the verdict counts.

    ``occupation_orbitals`` are the orbitals whose occupation is the verdict's ``n_imp`` (the slope of the energy
    in the shift): the shift's own, the active shells'. ``None`` is the whole impurity.
    """
    class_basis = basis.clone(
        initial_basis=_job_keys(plan, job, basis) if keys is None else keys,
        window=basis.window.with_weighted(
            _label_window(basis, plan.sz_weights if plan.sz_weights is not None else plan.pairs, job.two_sz)
        ),
    )
    # A seed already at the ranking cap is ranked like any other: the cap would truncate it at once.
    capped = bool(rank) and ranking_cap is not None and class_basis.size < ranking_cap
    if capped:
        class_basis.truncation_threshold = ranking_cap
    solver = CIPSISolver(class_basis)
    solver.stop_at_cap = capped
    # The penalty holds the expansion in its class, so the faster solver that stays in its start's
    # symmetry sector is the right one there (``eigensolvers._LOWEST_SOLVER = "auto"``). A whole-label job has no
    # penalty: it is a plain expansion inside the hard label, where spin and orbital traps remain
    # and only Lanczos growing the generic start vector escapes them.
    solver.davidson = job.seed_class is not None
    class_plan = None
    if job.seed_class is not None:
        class_plan = plan.class_plans[(job.two_sz, job.parity)]
        solver.matrix_hook = seed_sectors.ClassPenalty(class_plan, class_plan.classes[job.seed_class])
    watch = _ClassWatch(job, class_plan, finished, rank, ranking_cap if capped else None)
    if watch.needed:
        solver.cycle_hook = watch
    with solver_trace.timed("class_expand", label=(job.two_sz, job.parity), seed_class=job.seed_class) as fields:
        solver.expand(h_op, Lowest(), memory_cap=memory_cap, **expand_kwargs)
        fields["n_dets"] = len(class_basis)
        fields["stopped_early"] = bool(solver.stopped_early)
        fields["ranking_cap"] = int(ranking_cap) if capped else None
    report = solver.truncation_report or {}
    converged = (solver.convergence_report or {}).get("converged")
    if capped and not solver.stopped_early and report.get("memory_bound") and not converged:
        watch.rank_as_it_is(solver.last_selection, "memory")
    solver.cycle_hook = None
    solver.stop_at_cap = False
    levels = ()
    if window is not None and not rank and not solver.stopped_early:
        levels = _class_window_levels(solver, h_op, window, dense_cutoff, slater_weight_min)
    solver.matrix_hook = None
    solver.eig = None
    # The verdict is the unpenalized lowest state of the whole class basis, whatever sector it is in:
    # Lanczos, whose generic start vector reaches every sector, on rank 0 for a small basis.
    solver.davidson = False
    solver.sparse_lowest = True
    with solver_trace.timed("class_eigensolve", seed_class=job.seed_class):
        es, psis = solver.get_eigenvectors(
            h_op, Lowest(), dense_cutoff=dense_cutoff, slaterWeightMin=slater_weight_min, psi_refs=solver.psi_refs
        )
    energy = float(np.min(es)) if len(es) else np.inf
    residual = float((solver.convergence_report or {}).get("residual_pt2") or 0.0)
    if occupation_orbitals is None:
        impurity = [orb for blocks in basis.impurity_orbitals.values() for block in blocks for orb in block]
    else:
        impurity = list(occupation_orbitals)
    # Collective (one Allreduce), entered on every rank: `psis.width` is replicated.
    n_imp = float(state_occupations(class_basis, psis, impurity).sum(axis=1)[0]) if psis.width else float("nan")
    # The watch's last word decided why the expansion stopped (rank 0's, broadcast by `expand`).
    leaked, ranked, tail, bound_source = watch.outcome(bool(solver.stopped_early))
    fields = (
        energy,
        residual + tail,
        is_cap_bound(solver.truncation_report),
        bool(report.get("memory_bound")),
        n_imp,
        leaked,
        None if solver.truncation_report is None else dict(solver.truncation_report),
        ranked,
        energy - tail if ranked else float("nan"),
        levels,
        None if watch.stopped_by is None else min(int(ranking_cap), len(class_basis)),
        bound_source,
        watch.cap_pt2,
    )
    if comm is not None:
        fields = comm.bcast(fields, root=0)
    return ClassVerdict(job, fields[0], len(class_basis), *fields[1:]), es, psis, class_basis, solver


def _class_window_levels(solver, h_op, within, dense_cutoff, slater_weight_min):
    """The class basis's energies within ``within`` of its lowest, ascending (collective, replicated result).

    No expansion: these are the Ritz values of the basis the class already converged for its lowest state.
    By interlacing, ``k`` of them inside a window mean at least ``k`` true states of the class inside it, so
    counting them keeps :func:`window_deficit`'s ``expected`` a lower bound. A state the basis has no overlap
    with is not among them -- the limit of what a class expansion can see (review C7, oracle seed 1 m8).
    """
    es, _psis = solver.get_eigenvectors(
        h_op, Within(float(within)), dense_cutoff=dense_cutoff, slaterWeightMin=slater_weight_min
    )
    es = np.sort(np.real(np.asarray(es, dtype=complex)))
    return tuple(float(e) for e in es if e - es[0] <= within + 1e-12)


class _Certification:
    """The class expansions of one sector: two passes over the jobs of its plan. Collective.

    Pass 1 (:meth:`rank`) expands every job until its energy has settled enough to rank it; pass 2
    (:meth:`continue_contenders`) continues, from its own determinants, every class that can still win or lie in the
    window. Only their determinants are held between the passes, and only the best solve so far is kept alive.
    """

    def __init__(self, h_op, basis, plan, within, verbose, ranking_cap, **settings):
        self.h_op, self.basis, self.plan, self.within = h_op, basis, plan, within
        self.reach = 0.0 if within is None else float(within)
        self.ranking_cap = ranking_cap
        #: What every expansion takes unchanged (:func:`_expand_job`).
        self.settings = settings
        self.comm = basis.comm if basis.is_distributed else None
        self.say = Reporter.on(self.comm, verbose)
        self.verdict_of = {}
        #: Hard label -> the energies its classes reached.
        self.finished = {}
        #: The determinants of the classes that may be continued, or are in the window.
        self.keys = {}
        #: The weight of a class's lowest state on each of its ``keys``, kept only for a window solve: what the
        #: thermal union's cut ranks its orbits by.
        self.weights = {}
        self.seconds = {}
        #: The lowest solve so far: its job, and ``(es, psis, basis, solver)``.
        self.best_job, self.best = None, None
        #: The sector's lower bound, where it lies so high that no class was continued.
        self.pruned_at = None

    @property
    def lowest(self):
        return min(v.energy for v in self.verdict_of.values())

    def _drop(self, k):
        del self.keys[k]
        self.weights.pop(k, None)

    def _expand(self, k, start=None):
        """Expand class ``k`` from its seed until it can be ranked, or from the determinants ``start`` to the end."""
        ranking = start is None
        job = self.plan.jobs[k]
        t_class = time.perf_counter()
        before, memory_cap = self.verdict_of.get(k), None
        if not ranking:
            if before.bound_source == "memory":
                memory_cap = before.n_dets
            if self.best_job == k:  # this solve replaces that one, whose states and basis only take room meanwhile
                self.best = None
        verdict, es, psis, class_basis, solver = _expand_job(
            self.h_op,
            self.basis,
            self.plan,
            job,
            self.finished,
            comm=self.comm,
            rank=ranking,
            keys=start,
            window=self.within,
            ranking_cap=self.ranking_cap if ranking else None,
            memory_cap=memory_cap,
            **self.settings,
        )
        # A pass-2 solve of the best job replaces it: the continued basis is the one at the full cap, and the
        # variational energy cannot have risen beyond noise.
        best = self.verdict_of.get(self.best_job)
        self.verdict_of[k] = verdict
        if best is None or verdict.energy < best.energy or (not ranking and self.best_job == k):
            self.best_job, self.best = k, (es, psis, class_basis, solver)
        self.seconds.setdefault(k, []).append(time.perf_counter() - t_class)
        self.finished.setdefault((job.two_sz, job.parity), []).append(verdict.energy)
        if verdict.ranked or self.within is not None:
            self.keys[k] = class_basis.packed_keys()
            if self.within is not None:
                self.weights[k] = state_weights(class_basis, psis)
        # Drop the keys of every class that can no longer reach the lowest energy (plus the window):
        # the lowest energy only falls, so a class dropped here stays out. A class stopped at the ranking cap
        # is decided once, between the passes (:func:`_ranking_contenders`): a class tied with a contender is
        # continued with it even though its own bound does not reach the lowest energy.
        lowest = self.lowest
        for q in list(self.keys):
            v = self.verdict_of[q]
            if v.ranking_cap is None and _bound(v) - lowest > self.reach + _bound_error(v):
                self._drop(q)
        self._print_expansion(k, ranking)

    def rank(self, only):
        """Pass 1, over the jobs ``only`` (``None``: all). A mirror job is never expanded: asking for it asks for the
        job it is the image of."""
        jobs = self.plan.jobs
        wanted = None if only is None else {k if jobs[k].image_of is None else jobs[k].image_of for k in only}
        for k, job in enumerate(jobs):
            if job.image_of is None and (wanted is None or k in wanted):
                self._expand(k)

    def prune(self, above):
        """Skip pass 2 when no class can bring the sector to the energy ``above``."""
        if above is None or not self.verdict_of:
            return
        bound = sector_lower_bound(self.verdict_of.values())
        if bound > above:
            self.pruned_at = bound
            self.say(
                f"  pass 2 skipped: the sector's lowest bound {bound:.8f} is "
                f"{1e3 * (bound - above):.3f} mRy above the walk's lowest energy plus its window",
                level=V_DETAIL,
            )

    def continue_contenders(self):
        """Pass 2, most promising first."""
        candidates = sorted(
            (k for k, v in self.verdict_of.items() if v.ranked and not v.stopped_early and self.pruned_at is None),
            key=lambda k: self.verdict_of[k].lower,
        )
        contenders = _ranking_contenders(self.verdict_of, candidates, self.reach)
        for q in [q for q in self.keys if self.verdict_of[q].ranking_cap is not None and q not in contenders]:
            self._drop(q)

        def reaches(k):
            # A class stopped at the ranking cap is a contender by the pass-1 verdicts; any other by the lowest
            # energy found so far, which only falls: so this is asked again before each.
            v = self.verdict_of[k]
            if k not in self.keys:
                return False
            return (
                k in contenders if v.ranking_cap is not None else v.lower - self.lowest <= self.reach + _bound_error(v)
            )

        if candidates and self.say.enabled(V_DETAIL):
            n_in = sum(1 for k in candidates if reaches(k))
            self.say(
                f"  pass 2: {n_in} of {len(candidates)} ranked class(es) reach E_min + {self.reach:.4g} (+ their error "
                f"bars); {len(candidates) - n_in} cut",
                level=V_DETAIL,
            )
        for k in candidates:
            if reaches(k):
                self.weights.pop(k, None)
                self._expand(k, self.keys.pop(k))

    def mirror(self):
        """Give every mirror job its verdict: under a verified symmetry its problem is its representative's."""
        for k, job in enumerate(self.plan.jobs):
            if job.image_of in self.verdict_of:
                self.verdict_of[k] = replace(self.verdict_of[job.image_of], job=job)
        if self.verdict_of and self.say.enabled(V_DETAIL):
            self._print_table()

    def classes_in_window(self):
        """A :class:`~impurityModel.ed.thermal_union.KeptClass` for every class inside the window and each of its
        images; ``None`` for a pruned sector. Takes the held determinants."""
        if self.pruned_at is not None:
            return None
        jobs = self.plan.jobs
        inside = _classes_in_window(self.verdict_of, self.keys, self.lowest, self.within)
        n_orb, n_bytes = self.basis.num_spin_orbitals, self.basis.n_bytes
        kept = []
        for source in dict.fromkeys([self.best_job, *inside]):
            keys, weights = self.keys[source], self.weights[source]
            kept.append(KeptClass((jobs[source].two_sz, jobs[source].parity), source, keys, weights))
            # The states of a mirror label are the images of its source's: without them the window solve would hold
            # the source's half of a degenerate level only.
            for k, job in enumerate(jobs):
                if job.image_of == source:
                    image = _keys_of(self.plan.images[k].map_bits(_bits(keys, n_orb)), n_bytes)
                    kept.append(KeptClass((job.two_sz, job.parity), source, image, weights))
        self.keys.clear()
        self.weights.clear()
        return kept

    def winner(self):
        """``(es, psis, basis, solver)`` of the lowest class."""
        es, psis, basis, solver = self.best
        if self.pruned_at is not None:
            # The sector's error bar reaches down to its bound: `energy - residual_pt2` is what it may still fall to.
            residual = float(self.verdict_of[self.best_job].energy - self.pruned_at)
            solver.convergence_report = dict(
                solver.convergence_report or {}, residual_pt2=residual, converged=False, pruned=True
            )
        # The winner carries the full cap whatever pass solved it: later users of its basis (the thermal window,
        # the sector's state) grow it under the cap the caller asked for.
        basis.truncation_threshold = self.basis.truncation_threshold
        basis.window = self.basis.window
        return es, psis, basis, solver

    def _print_expansion(self, k, ranking):
        verdict, job, seconds = self.verdict_of[k], self.plan.jobs[k], self.seconds[k]
        label = f"2Sz={job.two_sz} parity={''.join(map(str, job.parity))}"
        cls = "" if job.seed_class is None else f" class {job.seed_class}"
        note = " (leaked)" if verdict.stopped_early else (" (ranked)" if verdict.ranked else "")
        bound = ", memory-bound" if verdict.memory_bound else (", cap-bound" if verdict.cap_bound else "")
        # A ranked class's error bar is a margin on what it may still fall by, not its PT2: say which.
        error = (
            f"bound {verdict.energy - verdict.lower:.1e} ({verdict.bound_source})"
            if verdict.ranked
            else f"PT2 {verdict.residual_pt2:.1e}"
        )
        self.say(
            f"  [pass {1 if ranking else 2}] {label}{cls}: E = {verdict.energy:.8f} ({verdict.n_dets:,} "
            f"determinants{bound}, {error}, {seconds[len(seconds) - 1]:.0f} s){note}",
            level=V_DETAIL,
        )

    def _print_table(self):
        self.say("  class table: label, class, E, E-E_min [mRy], dets, PT2, bound, passes, seconds", level=V_DETAIL)
        for k in sorted(self.verdict_of):
            v, job = self.verdict_of[k], self.plan.jobs[k]
            tag = f"2Sz={job.two_sz} parity={''.join(map(str, job.parity))} class {job.seed_class}"
            bound = "memory" if v.memory_bound else ("cap" if v.cap_bound else "-")
            spent = self.seconds.get(job.image_of if k not in self.seconds else k, [])
            self.say(
                f"    {tag}: {v.energy:.8f}  {1e3 * (v.energy - self.lowest):9.3f}  {v.n_dets:>10,}  "
                f"{v.residual_pt2:.1e}  {bound}  {len(spent)}  {sum(spent):.0f}",
                level=V_DETAIL,
            )


def certify_sector(
    h_op,
    basis,
    plan,
    *,
    expand_kwargs,
    dense_cutoff,
    slater_weight_min,
    verbose=False,
    within=None,
    only=None,
    occupation_orbitals=None,
    ranking_cap=None,
    prune_above=None,
):
    """Expand every job of ``plan`` from ``basis`` (the seed) and return the lowest.

    Returns ``(es, psis, class_basis, class_solver, verdicts)``: the winner's unpenalized lowest
    eigenpair on its own basis, that basis (with the sector's window put back) and solver, and one
    :class:`ClassVerdict` per job expanded. Every branch reads a broadcast value. Collective.

    Two passes. Pass 1 expands every job until its energy has settled enough to rank it
    (:func:`_ranking_remaining`), which bounds what it may still fall to. Pass 2 continues, from
    its own determinants and under its own penalty, every class whose bound still reaches the
    lowest energy found (plus ``within``): the classes that can win, or lie in the thermal window.
    Only their keys are held between the passes, and only the best solve so far is kept alive.

    ``within`` (an energy window) also returns, as a sixth element, a :class:`~impurityModel.ed.thermal_union.KeptClass`
    for every class inside the window above the winner and for each of its images (``None`` for a pruned sector).
    ``only`` (job indices) restricts the expansions to those jobs (:meth:`SectorPlanStore.jobs_at`).

    ``ranking_cap`` (:func:`effective_ranking_cap`) ends a pass-1 expansion when its basis reaches that size,
    bounded by :func:`_cap_tail`. The contenders for pass 2 among those classes are fixed once, on the pass-1
    energies, and closed under "tied within both error bars" -- the members of a degenerate level are
    continued together or not at all -- because the lowest energy falls during pass 2 and would otherwise
    cut a class on a margin that one member's head start made. Pass 2 runs at the basis's full cap, from the
    pass-1 keys, and its solve replaces the pass-1 one of the same job even when it is not lower.

    ``prune_above`` (an energy, replicated) is where the sector stops mattering: the
    occupation walk's lowest energy so far plus its thermal window. When every class's lower bound after pass 1
    (:func:`sector_lower_bound`) lies above it, pass 2 is skipped -- the sector can neither win nor enter the
    window -- and the winner's solver reports ``pruned`` with ``residual_pt2`` the distance from its energy down
    to that bound, so ``energy - residual_pt2`` is the bound. The bound is per sector, never per class: on the
    2026-12 replays a class's PT2 undershot its own remaining drop by up to 100x, while the sector's lowest class
    bound held in every sector (``debug/gs_uo2_2026-12/findings.md``, S0.2).
    """
    run = _Certification(
        h_op,
        basis,
        plan,
        within,
        verbose,
        ranking_cap,
        expand_kwargs=expand_kwargs,
        dense_cutoff=dense_cutoff,
        slater_weight_min=slater_weight_min,
        occupation_orbitals=occupation_orbitals,
    )
    run.rank(only)
    run.prune(prune_above)
    run.continue_contenders()
    run.mirror()
    verdicts = [run.verdict_of[k] for k in sorted(run.verdict_of)]
    if within is None:
        return *run.winner(), verdicts
    kept = run.classes_in_window()
    return *run.winner(), verdicts, kept


def _ranking_contenders(verdict_of, candidates, reach):
    """The jobs among ``candidates`` stopped at the ranking cap that pass 2 must continue, fixed on pass-1 energies.

    A class is a contender when its lower bound reaches the lowest pass-1 energy (plus ``reach`` and its error
    bar); any capped class tied with a contender within both error bars joins it, to a fixed point.
    """
    capped = [k for k in candidates if verdict_of[k].ranking_cap is not None]
    if not capped:
        return set()
    floor = min(v.energy for v in verdict_of.values())
    contenders = {k for k in capped if verdict_of[k].lower - floor <= reach + _bound_error(verdict_of[k])}
    # A class that was not stopped at the ranking cap is final: it anchors the tie closure when it reaches the
    # floor, so a capped degenerate partner of the (converged) lowest class is continued with it.
    anchors = contenders | {
        k for k, v in verdict_of.items() if v.ranking_cap is None and v.energy - floor <= reach + _energy_error(v)
    }
    grown = True
    while grown:
        grown = False
        for k in capped:
            if k in contenders:
                continue
            vk = verdict_of[k]
            if any(
                abs(vk.energy - verdict_of[c].energy) <= _energy_error(vk) + _energy_error(verdict_of[c])
                for c in anchors
            ):
                contenders.add(k)
                anchors.add(k)
                grown = True
    return contenders


def _classes_in_window(verdict_of, keys, floor, within):
    """The job indices, lowest energy first, of the classes inside the thermal window that still hold keys.

    A class is inside by what is known of *its* state (:func:`_state_bound`): the largest residual of any other class
    does not widen the window (review B2), as that admitted classes it does not contain.
    """
    return sorted(
        (k for k, v in verdict_of.items() if _state_bound(v, verdict_of.values()) - floor <= within and k in keys),
        key=lambda k: verdict_of[k].energy,
    )


def _state_bound(verdict, verdicts):
    """The lowest energy the state that ``verdict``'s class ended in may still reach.

    A class that leaked ended in the state of another class of its hard label. Where that class was expanded too (it
    did not leak, and lies at most :data:`LEAK_ENERGY_TOL` below), its error bar says more about the state than the
    leaked one's, which is extrapolated from a trajectory that led from one state to another: on NiO 9 mRy, enough to
    solve a whole symmetry block 4 mRy above the window.
    """
    own = verdict.energy - _energy_error(verdict)
    if not verdict.stopped_early:
        return own
    label = (verdict.job.two_sz, verdict.job.parity)
    hosts = [
        v.energy - _energy_error(v)
        for v in verdicts
        if not v.stopped_early
        and (v.job.two_sz, v.job.parity) == label
        and 0.0 <= verdict.energy - v.energy < LEAK_ENERGY_TOL
    ]
    return max(own, min(hosts, default=own))


def sector_lower_bound(verdicts):
    """The lowest energy any class of a sector may still reach, by the sector-level rule (replicated with the verdicts).

    A class stopped at the ranking cap contributes ``energy - max(RANK_KAPPA * cap_pt2, RANK_FLOOR)`` less its
    error bar; any other its :func:`_bound` less :func:`_bound_error` (a converged class: its energy less its error
    bar). Not the class's own :func:`_cap_tail`: its trajectory term exists to keep a *class* from being cut, and on
    UO2, where pass 1 reaches the cap in three or four cycles that each grow the basis 6-10x, it extrapolated
    0.09-0.37 Ry and pruned no sector 76-127 mRy out. The PT2 rule held as a *sector* bound in all 19 sectors of
    the 2026-12 replays, by 1e-5 to 0.2 Ry, at ``RANK_KAPPA`` (``debug/gs_uo2_2026-12/findings.md``, S0.2).
    """

    def bound(v):
        if v.ranking_cap is not None and np.isfinite(v.cap_pt2):
            return v.energy - max(RANK_KAPPA * v.cap_pt2, RANK_FLOOR) - _bound_error(v)
        return _bound(v) - _bound_error(v)

    return min((bound(v) for v in verdicts), default=float("inf"))


def _bound(verdict):
    """The lowest a class's energy may still reach: its ranked bound, else its energy."""
    return verdict.lower if verdict.ranked else verdict.energy


def _bound_error(verdict):
    """The error bar of :func:`_bound`: :func:`_energy_error` less the ranking tail ``_bound`` already took.

    A ranked class's ``residual_pt2`` includes that tail (``energy - lower``), so counting it again
    against ``lower`` let pass 2 continue every class within twice its tail of the lowest energy.
    """
    tail = verdict.energy - verdict.lower if verdict.ranked else 0.0
    return _energy_error(verdict) - tail


def _energy_error(verdict):
    """The error bar of a class energy: its residual PT2 plus :data:`EXPANSION_ENERGY_FLOOR`."""
    return verdict.residual_pt2 + EXPANSION_ENERGY_FLOOR


#: Floor on a class energy's error bar, added to the largest residual PT2: an eigensolve that
#: stagnated rather than converged is good to its residual norm, measured up to 5e-6 on the NiO
#: 10-bath d6 classes.
EXPANSION_ENERGY_FLOOR = 1e-5
