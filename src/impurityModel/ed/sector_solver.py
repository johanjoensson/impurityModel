r"""Certified fixed-N sector solves: every symmetry class that can hold the ground state is expanded.

A CIPSI expansion admits only determinants in the support of ``H|psi_ref>``, and its reference is,
from the first cycle on, the lowest state of its own truncated basis: an expansion therefore never
leaves the symmetry class that state is in (a class *diagonal on determinants*), or grows only
slowly towards another one (a class that is not). The seed's lowest state -- the atomic multiplet,
before hybridization -- is in the wrong class whenever hybridization reorders the multiplets. On the
NiO 10-bath gap-DC archive every sector from d5 to d9 converged on an exact excited level of another
symmetry, up to 0.17 above the ground state (hole-space exact diagonalization, d6-d9).

Nothing about the symmetries is assumed; they are detected from ``H``, in two kinds:

* **Hard labels**, diagonal on determinants: ``2 S_z`` when ``H`` conserves it, and the occupation
  parities ``(-1)^{N_A}`` it conserves (:func:`symmetries.conserved_parities`). An expansion seeded
  inside one label never leaves it, exactly. When total spin is also a symmetry (``[H, S_+] = 0``)
  only the labels at the smallest ``|2 S_z|`` are needed: every multiplet has a member there.
* **Soft classes**, every other symmetry ``H`` has, known or not: inside each hard label the seed is
  partitioned by ``P H P`` and ``P H Q H P`` (:func:`seed_sectors.seed_class_plan`, with no
  spin assumption), and each class is expanded from its own seed states, held there by the class
  penalty.

Total spin is deliberately *not* used as a soft label: it need not be a good quantum number, and
where it is, a ``lambda S^2`` penalty on a truncated basis -- not closed under ``S_+-`` -- steered the
NiO d7 sector into a spin-mixed state 0.053 high at three of four shifts while being necessary for
d6.

Each class reports its unpenalized lowest eigenvalue -- variational whatever the penalty did -- and
the lowest class wins. Nothing is deduplicated: two labels or classes with equal *seed* spectra are
not equivalent (the bath energies enter only through ``Q H Q``; review measured a label merged that
way dropping the ground state by 0.04-0.12 on a toy with differently fitted bath levels). What keeps
the cost near a single expansion's is that a class whose state has left its seed span and
re-converged on an energy another class already found stops early (:data:`LEAK_ENERGY_TOL`).
"""

import copy
from dataclasses import dataclass

import numpy as np

from impurityModel.ed.basis_transcription import comm_support_filter
from impurityModel.ed.cipsi_budget import StepPrices
from impurityModel.ed.cipsi_solver import (
    DEGENERACY_TOL,
    DEGENERACY_TOL_MARGIN,
    CIPSISolver,
    _degeneracy_tol,
    _energy_cut_indices,
)
from impurityModel.ed.degeneracy import degenerate_groups
from impurityModel.ed.eigensolvers import Lowest, Within
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.node_memory import emit_memory_warning, measured_phase
from impurityModel.ed.observables import (
    casimir_operator,
    casimir_to_quantum_number,
    make_spin_operators,
    manifold_observable_values,
)
from impurityModel.ed.orbits import _bits
from impurityModel.ed.packed_keys import PackedKeys
from impurityModel.ed.sector_certify import (
    CertificationPlan,
    _energy_error,
    _label_window,
    _state_bound,
    certify_sector,
    effective_ranking_cap,
)
from impurityModel.ed.symmetries import (
    conserved_parities,
    parity_labels,
    two_sz_weights,
)
from impurityModel.ed.thermal_union import add_classes
from impurityModel.ed.truncation_flags import cap_ever_hit, is_cap_bound


def manifold_deficit(plan, verdicts, es, psis, basis):
    """``(found, expected)``: the states a ``Within`` solve holds in its lowest level, and a lower bound.

    The bound comes from what certification measured, with no symmetry assumed beyond the detected
    ones. Every hard label with a class at the winning energy (within both error bars) holds a row
    of the lowest level of its own -- labels are exact, so those rows are orthogonal -- and when total
    spin is a symmetry each such row is one ``S_z`` member of a ``2S + 1`` multiplet, ``S`` read
    off ``<S^2>`` on the level. A short manifold misweights every thermal average without changing
    its energy. Collective: every rank must call it (the ``<S^2>`` evaluation reduces).
    """
    comm = basis.comm if basis.is_distributed else None
    finished = [v for v in verdicts if not v.stopped_early] or list(verdicts)
    lowest = min(finished, key=lambda v: v.energy)
    labels = {
        (v.job.two_sz, v.job.parity)
        for v in finished
        if v.energy - lowest.energy <= _energy_error(v) + _energy_error(lowest)
    }
    es = np.real(np.asarray(es, dtype=complex))
    if comm is not None:
        es = comm.bcast(es, root=0)
    tol = _energy_error(lowest)
    level = np.flatnonzero(es - np.min(es) <= tol)
    multiplicity = 1
    if plan.su2 and plan.pairs:
        s2 = _total_spin_casimir(plan)
        # The level's columns only, and S^2 applied onto their own support: the matrix of S^2 on the
        # level is all that is read, and the rest of S^2 |n> is a transient as large as the window.
        block = basis.redistribute_block(psis.select([int(i) for i in level]))
        keep = comm_support_filter([block], comm)
        values = manifold_observable_values(
            block,
            es[level],
            lambda blk: s2.apply_block(blk, 0, keep),
            degeneracy_tol=tol,
            comm=comm,
            redistribute=basis.redistribute_block if comm is not None else None,
        )
        # The smallest S on the level: a lower bound stays one if the level is accidentally mixed.
        spin = casimir_to_quantum_number(float(np.min(np.real(values))))
        multiplicity = round(2 * spin + 1)
        if comm is not None:
            multiplicity = comm.bcast(multiplicity, root=0)
    return len(level), len(labels) * multiplicity


def _plan_sz_weights(plan):
    """The plan's ``{orbital: +-1}`` 2 S_z signs; from its pairs for a plan made before it carried them."""
    weights = getattr(plan, "sz_weights", None)
    return dict(weights) if weights is not None else two_sz_weights(plan.pairs)


def _total_spin_casimir(plan):
    """``S^2`` over the plan's spin pairs, unrestricted (it is applied to states, not used to build a basis)."""
    return casimir_operator(*make_spin_operators(plan.pairs))


def roundoff_tol(es, *, dense, slater_weight_min):
    """How far apart two exactly degenerate eigenvalues of one solve can come back: its own accuracy.

    A dense ``eigh`` is exact to rounding, ``DEGENERACY_TOL_MARGIN * eps * max|E|`` (floored at
    :data:`~impurityModel.ed.cipsi_solver.DEGENERACY_TOL`); an iterative window solve to its residual,
    :func:`~impurityModel.ed.cipsi_solver._degeneracy_tol`. Pure: the caller passes replicated ``es``.
    """
    if not dense:
        return _degeneracy_tol(es, slater_weight_min)
    e = np.real(np.asarray(es, dtype=complex))
    scale = float(np.max(np.abs(e))) if e.size else 0.0
    return max(DEGENERACY_TOL, DEGENERACY_TOL_MARGIN * float(np.finfo(float).eps) * scale)


def split_multiplets(energies, two_s, roundoff):
    """The decision of :func:`multiplet_split` on per-state energies and ``2S``: ``None`` or the split record. Pure.

    Clusters at ``roundoff``; for each ``2S`` the *partial* clusters are those holding a count of that ``S`` that is
    not a multiple of ``2S + 1``. One partial cluster is an incomplete level, two or more a split multiplet; the
    spread is taken across the partial clusters of that ``S`` only.
    """
    energies = np.asarray(energies, dtype=float)
    two_s = np.asarray(two_s, dtype=int)
    order = np.argsort(energies, kind="stable")
    clusters = [order[c] for c in degenerate_groups(energies[order], roundoff, anchor="first")]
    bad, spread = [], 0.0
    for ts in sorted(set(two_s.tolist())):
        partial = [c for c in clusters if int(np.count_nonzero(two_s[c] == ts)) % (ts + 1)]
        if len(partial) > 1:
            bad.append(int(ts))
            members = np.concatenate([c[two_s[c] == ts] for c in partial])
            spread = max(spread, float(np.ptp(energies[members])))
    return {"two_s": bad, "spread": spread, "roundoff": float(roundoff)} if bad else None


def multiplet_split(plan, verdicts, es, psis, basis, roundoff, *, certified=True):
    """The spin multiplets of the lowest level that the solve split, or ``None`` (review S2, detection).

    Under requirement SYM the members of one ``2S + 1`` multiplet are degenerate to the solve's own accuracy
    ``roundoff``, whatever the cap did: the selection and the cuts act on whole symmetry orbits. So group the
    lowest level (the states within the winning class's error bar, as :func:`manifold_deficit`) into clusters
    at ``roundoff``, read ``S`` of every state from ``S^2`` diagonalised on its cluster, and count: every cluster
    holds a multiple of ``2S + 1`` states of each ``S``. One cluster that does not is an *incomplete* level (copies
    missing: :func:`manifold_deficit`'s business, not a split); two or more that do not hold parts of a multiplet
    that came back at different energies -- a split, which under SYM can only come from a symmetry-breaking basis.
    An uncertified window solve (``certified=False``: stagnated above its tolerance, so ``roundoff`` overstates
    its accuracy) is not judged. ``certified`` is read on rank 0 only; the ``S^2`` evaluation runs regardless.

    Only when total spin is a symmetry (``plan.su2``); without it (spin-orbit coupling, CrI3) nothing is
    checked and ``None`` is returned. Returns ``{"two_s": [...], "spread": float, "roundoff": float}``:
    the split ``2S`` values and the largest energy spread across the partial clusters of one ``S``. Replicated:
    decided on rank 0 and broadcast. Collective when ``plan.su2`` (the ``S^2`` evaluation reduces).
    """
    if not (plan.su2 and plan.pairs):
        return None
    comm = basis.comm if basis.is_distributed else None
    finished = [v for v in verdicts if not v.stopped_early] or list(verdicts)
    lowest = min(finished, key=lambda v: v.energy)
    es = np.real(np.asarray(es, dtype=complex))
    if comm is not None:
        es = comm.bcast(es, root=0)
    level = np.flatnonzero(es - np.min(es) <= _energy_error(lowest))
    s2 = _total_spin_casimir(plan)
    block = basis.redistribute_block(psis.select([int(i) for i in level]))
    keep = comm_support_filter([block], comm)
    values = manifold_observable_values(
        block,
        es[level],
        lambda blk: s2.apply_block(blk, 0, keep),
        degeneracy_tol=roundoff,
        comm=comm,
        redistribute=basis.redistribute_block if comm is not None else None,
    )
    split = None
    if (comm is None or comm.rank == 0) and certified:
        two_s = np.array([round(2 * casimir_to_quantum_number(float(np.real(x)))) for x in values])
        split = split_multiplets(es[level], two_s, roundoff)
    if comm is not None:
        split = comm.bcast(split, root=0)
    return split


def _record_union_cut(solver, union_cut, cap, retained):
    """Say in the solver's reports what the cap did to the thermal union (review S3).

    A union that left out or cut a class is a truncated basis: ``truncation_report`` gets ``union_cut``, and the
    convergence report is no longer ``converged``. The ``manifold_check`` rides on the convergence report, which
    is what reaches the ground-state JSON.
    """
    conv = solver.convergence_report
    if conv is None:
        conv = solver.convergence_report = {}
    check = getattr(solver, "manifold_check", None)
    if check is not None:
        conv["manifold_check"] = dict(check)
        # A state that is known to be incomplete, split or uncertified is not a converged one, whatever the PT2
        # residual says (review GS8): the flag is what the ensemble plan, the DC record and the report read.
        why = _manifold_degradation(check)
        if why is not None and union_cut is None and conv.get("converged") is not False:
            conv["converged"] = False
            conv["limited_by"] = conv.get("limited_by") or why
    if union_cut is None:
        return
    report = dict(
        solver.truncation_report
        or {
            "cycles": 0,
            "memory_bound": False,
            "discarded_de2_mass": 0.0,
            "discarded_de2_mass_total": 0.0,
            "n_candidates_last": 0,
            "residual_pt2": float(conv.get("residual_pt2") or 0.0),
        }
    )
    if "per_label" in union_cut:
        # Solved label by label (`_solve_window_per_label`): the labels' own flags decide, not the union's size.
        report.update(cap_hit=True, union_cut=dict(union_cut), retained=int(retained))
        report.setdefault("cap_bound", False)
        report.setdefault("threshold", int(cap) if cap is not None and np.isfinite(cap) else int(retained))
        solver.truncation_report = report
        # The blocks converged one by one; missing or split states of the merged level still degrade the state.
        why = _manifold_degradation(check) if check is not None else None
        if why is not None and conv.get("converged") is not False:
            conv["converged"] = False
            conv["limited_by"] = conv.get("limited_by") or why
        return
    report.update(cap_hit=True, cap_bound=True, union_cut=dict(union_cut), retained=int(retained))
    report.setdefault("threshold", int(cap) if cap is not None and np.isfinite(cap) else int(retained))
    solver.truncation_report = report
    conv["converged"] = False
    conv["limited_by"] = conv.get("limited_by") or "cap"


def _manifold_degradation(check):
    """Why a thermal manifold's ``manifold_check`` says the state is degraded (``None``: it does not)."""
    if check.get("multiplet_split") is not None:
        return "multiplet_split"
    if check.get("found", 0) < check.get("expected", 0) or check.get("window_complete") is False:
        return "incomplete_manifold"
    if check.get("certified") is False:
        return "uncertified"
    return None


def _raise_cap_advice(verdicts, *, widen):
    """What to do about a window the cap or the memory guard cut short.

    For a class that the memory limit stopped below its cap (``memory_bound``), raising ``truncation_threshold`` cannot
    help: the advice then names the memory.
    """
    if any(v.memory_bound for v in verdicts):
        return (
            "The memory limit held a class below its determinant cap, so raising truncation_threshold "
            f"will not help: give each rank more memory (fewer ranks per node, or more nodes), or {widen}."
        )
    return f"Raise the determinant cap (truncation_threshold), or {widen}."


def _label(verdict):
    return verdict.job.two_sz, verdict.job.parity


def _same_level(below, above):
    """Whether two classes, the second not lower than the first, are within each other's error bars."""
    return above.energy - below.energy <= _energy_error(above) + _energy_error(below)


def _classes_inside(verdicts, within):
    """The lowest class, and those in the window by their own error bars, by energy: ``(class, levels it has there)``.

    Classes that leaked into another class's state are left out: their energy is that class's."""
    finished = [v for v in verdicts if not v.stopped_early] or list(verdicts)
    lowest = min(finished, key=lambda v: v.energy)
    inside = []
    for v in sorted(finished, key=lambda v: v.energy):
        reach = within + _energy_error(v)
        if v.energy - lowest.energy <= reach:
            inside.append((v, max(1, sum(1 for e in v.levels if e - lowest.energy <= reach))))
    return lowest, inside


def window_deficit(verdicts, es, within, lowest_expected):
    """``(found, expected)`` for the whole thermal window, not only its lowest level (review C7).

    ``expected`` is a lower bound: the lowest level's bound ``lowest_expected`` plus one state per hard label
    in every further cluster of distinct class energies inside the window (:func:`_classes_inside`).
    Labels are exact, so the states of different labels at one energy are different states; a
    class's multiplicity above the lowest level is not read (it is one at least). ``found`` counts the
    eigenvalues within the window. Pure and replicated: no collective.
    """
    lowest, inside = _classes_inside(verdicts, within)
    clusters = []  # the labels of each level
    for i, (v, _n) in enumerate(inside):
        if i and _same_level(inside[i - 1][0], v):
            clusters[-1].add(_label(v))
        else:
            clusters.append({_label(v)})
    expected = int(lowest_expected) + sum(len(c) for c in clusters[1:])
    # A class that converged its window holds every state of its label there: labels are exact, so the sum over
    # labels of the most any one class of the label found is a bound of its own (the classes of a label may
    # share states, hence the max and not the sum).
    per_label = {}
    for v, n in inside:
        per_label[_label(v)] = max(per_label.get(_label(v), 0), n)
    expected = max(expected, sum(per_label.values()))
    es = np.sort(np.real(np.asarray(es, dtype=complex)))
    top = lowest.energy + within + max((_energy_error(v) for v, _n in inside), default=0.0)
    # The same absolute edge `expected` counts to: `es[0]` can sit below `lowest.energy` once the union is solved.
    found = int(np.count_nonzero(es <= top)) if len(es) else 0
    return found, expected


def expected_window(verdicts, within, multiplicity, labels=None):
    """``(states, copies)``: about how many states the classes put into the window, and how many share a level.

    What the first window solve is prepared for (:meth:`~impurityModel.ed.cipsi_solver.CIPSISolver.expect_window`), and
    no bound: every class inside counts with each of its levels there, ``multiplicity`` times (the most members a spin
    multiplet can have, of which a class holds one), and classes within each other's error bars count as one level.
    With ``labels`` only classes of those hard labels do. Pure and replicated."""
    _lowest, inside = _classes_inside(verdicts, within)
    inside = [(v, n) for v, n in inside if labels is None or _label(v) in labels]
    widest = run = 0
    for i, (v, _n) in enumerate(inside):
        run = run + 1 if i and _same_level(inside[i - 1][0], v) else 1
        widest = max(widest, run)
    return multiplicity * sum(n for _v, n in inside), min(multiplicity * widest, _MOST_COPIES)


#: The most copies of a level that a first window solve is prepared for: its start block is one wider.
_MOST_COPIES = 31


def _label_blocks(plan, kept, basis, orbits, parities, n_orb):
    """``(nodes_of, block_of)``: the blocks of hard labels the window can be solved in one by one. Collective.

    A node is ``(2 S_z or None, parity)`` (``2 S_z`` is part of it only when the labels carry one). The orbit group may
    map the determinants of a node onto those of another (a spin flip changes both labels), and a block must hold whole
    orbits, so the nodes one orbit touches share a block. ``nodes_of(bits)`` is the node of every row; ``block_of``
    maps the hard label of each of ``kept`` to the frozenset of the nodes of its block.
    """
    sign = np.zeros(n_orb, dtype=np.int64)
    for o, w in _plan_sz_weights(plan).items():
        sign[o] = w
    # Not with spin-orbit coupling, where S_z is not conserved: the node of a determinant must be comparable with a
    # label's.
    has_sz = any(c.label[0] is not None for c in kept)

    def nodes_of(bits):
        par = parity_labels(bits, parities) if parities else np.zeros((len(bits), 0), dtype=np.int64)
        sz = np.asarray(bits, dtype=np.int64) @ sign if has_sz else np.zeros(len(bits), dtype=np.int64)
        return [(int(z) if has_sz else None, tuple(int(c) for c in row)) for z, row in zip(sz, par)]

    def node(label):
        return (label[0] if has_sz else None, label[1])

    joined = []
    if orbits is not None:
        probe = PackedKeys(np.concatenate([keys.words[:64] for keys in (*(c.keys for c in kept), basis.packed_keys())]))
        for pattern in np.unique(orbits.pattern(_bits(probe, n_orb)), axis=0):
            members = orbits.members(pattern[None, :])
            if len(members):
                joined.append(sorted(set(nodes_of(members)), key=repr))
    if basis.comm is not None:
        joined = [group for part in basis.comm.allgather(joined) for group in part]
    block = {n: frozenset([n]) for n in {node(c.label) for c in kept}}
    for group in joined:
        merged = frozenset(group).union(*(block.get(n, ()) for n in group))
        block.update(dict.fromkeys(merged, merged))
    return nodes_of, {c.label: block[node(c.label)] for c in kept}


class _ThermalWindow:
    """Every state of one sector within a window above its lowest, from the classes a certification kept.

    The window is solved on one basis, the union of what the classes hold, or, where that does not fit under the cap and
    holds several hard labels, one block of labels at a time. :meth:`solve` leaves the states in ``es`` and ``psis``,
    ``basis`` and ``solver``; :meth:`check` counts them against the certification. Collective.
    """

    def __init__(
        self, h_op, seed, plan, width, verdicts, kept, orbits, *, expand_kwargs, dense_cutoff, slater_weight_min
    ):
        self.h_op, self.seed, self.plan, self.width = h_op, seed, plan, float(width)
        #: The classes inside the window: consumed by :meth:`solve`.
        self.verdicts, self.kept, self.orbits = verdicts, kept, orbits
        self.expand_kwargs, self.dense_cutoff, self.slater_weight_min = expand_kwargs, dense_cutoff, slater_weight_min
        self.comm = seed.comm
        self.on_root = self.comm is None or self.comm.rank == 0
        self.cap = seed.truncation_threshold
        #: The most determinants there seems to be memory for: where a basis starts, or, for a block, ends.
        self.memory_cap = np.inf
        # The certification's own error bar: a level split by more than roundoff but less than this is one level.
        lowest = min((v for v in verdicts if not v.stopped_early), key=lambda v: v.energy, default=verdicts[0])
        self.group_tol = _energy_error(lowest)
        # The most members a spin multiplet can have: the largest 2 S_z of the seed bounds 2 S.
        self.multiplicity = max(abs(label[0] or 0) for label in plan.labels.values()) + 1 if plan.su2 else 1
        self.basis = self.solver = self.es = self.psis = None
        #: Whether the eigensolver certified every state it returned.
        self.certified = True
        #: What the report says about a union that did not fit; ``None``: it did.
        self.union_cut = None

    @property
    def start_cap(self):
        """How large a basis may start: under the cap, and where memory seems to have room."""
        return min(self.cap, self.memory_cap)

    def _prepare(self, basis, orbits, labels=None):
        """A solver for ``basis`` that expects as many states as the classes (of ``labels``) promise."""
        solver = CIPSISolver(basis)
        solver.orbits, solver.group_tol = orbits, self.group_tol
        solver.expect_window(*expected_window(self.verdicts, self.width, self.multiplicity, labels))
        return solver

    def _room(self, solver, **share):
        """``memory_cap`` for a window solve, but neither below the seed, which always stays, nor so low that the solves
        would be dense."""
        limits = self.expand_kwargs.get("memory"), self.expand_kwargs.get("step_prices")
        return max(solver.cap_for_window(*limits, **share), self.seed.size, self.dense_cutoff)

    def _expand_and_solve(self, solver, reach, **limit):
        """``(energies, states, whether they are certified)`` within ``reach`` of the lowest, on the expanded basis."""
        solver.expand(self.h_op, Within(reach), **limit, **self.expand_kwargs)
        es, psis = solver.get_eigenvectors(
            self.h_op,
            Within(reach),
            dense_cutoff=self.dense_cutoff,
            slaterWeightMin=self.slater_weight_min,
            reuse_last=True,
        )
        eig = getattr(solver, "eig", None)
        return es, psis, solver.basis.size < self.dense_cutoff or eig is None or bool(eig.certified)

    def solve(self, verbose):
        """Solve for the states of the window, on the union of the classes or block by block."""
        union = self.seed.clone()
        solver = self._prepare(union, self.orbits)
        self.memory_cap = self._room(solver)
        by_memory = self.memory_cap < self.cap
        whole = add_classes(union, self.kept, self.orbits, self.start_cap)
        blocks = None
        if not whole:
            self.union_cut = {"classes": len(self.kept)}
            if verbose and self.on_root:
                print(
                    f"  thermal window: starts at the {'memory limit' if by_memory else 'cap'} ({union.size:,} of "
                    f"{int(self.start_cap):,} determinants): the "
                    f"{len(self.kept)} class(es) inside the window were cut to a common share",
                    flush=True,
                )
            n_orb = self.seed.num_spin_orbitals
            blocks = _label_blocks(self.plan, self.kept, self.seed, self.orbits, conserved_parities(self.h_op), n_orb)
        n_blocks = 0 if blocks is None else len(set(blocks[1].values()))
        if n_blocks > 1:
            # Labels are exact symmetries, so each block is its own problem under the full cap, and a level whose
            # members live in different blocks is degenerate to each solve's convergence (review S2).
            self.memory_cap = self._room(solver, blocks=n_blocks)
            del union, solver
            sizes = self._solve_by_blocks(*blocks, verbose=verbose)
            self.union_cut["per_label"] = n_blocks
            self._warn_split(sizes, by_memory)
            return
        self.kept.clear()
        # What memory seemed to have room for was where to start: the guard measures the window's own steps, and the
        # basis grows as far as it lets it. That finds more determinants for the states it has; a class whose states
        # the cut has lost altogether stays missing, and the count of the window's states below says so.
        self.basis, self.solver = union, solver
        self.es, self.psis, self.certified = self._expand_and_solve(solver, self.width)
        if by_memory:
            self.union_cut = None

    def _solve_by_blocks(self, nodes_of, block_of, verbose):
        """Solve the window one block of hard labels at a time (:func:`_label_blocks`) and merge the states. Returns the
        sizes of the blocks' bases.

        Labels are exact symmetries, so a label's window problem is unitarily equivalent to its symmetry partner's
        whether or not the code detected the symmetry: solving each label to convergence under the full cap makes a
        level whose members live in different labels degenerate to the solves' accuracy, where one common cut of the
        union split it (FeO: 5 of 15 states).

        The blocks that hold the lowest level come first. After the first, each is solved only as far above its own
        lowest state as the window reaches there, by the energies of its classes and their error bars; where its lowest
        state turns out lower than that, it is solved again for the whole window. No block is larger than the memory
        there is for one of them; where memory stops one, the ones after it are not larger. One block's solver and
        basis are alive at a time.
        """
        classes = {}
        for c in self.kept:
            classes.setdefault(block_of[c.label], []).append(c)
        self.kept.clear()
        labels_of = {block: {c.label for c in members} for block, members in classes.items()}
        verdicts_of = {block: [v for v in self.verdicts if _label(v) in labels] for block, labels in labels_of.items()}
        lowest_in = {block: min(v.energy for v in mine) for block, mine in verdicts_of.items()}
        # Which of the blocks of one level comes first is not up to rounding.
        ground = min(lowest_in.values()) + self.group_tol
        solved = []
        for block in sorted(classes, key=lambda block: (lowest_in[block] > ground, sorted(map(repr, block)))):
            reach = self.width
            if solved:
                bound = min(_state_bound(v, self.verdicts) for v in verdicts_of[block])
                reach = min(reach, max(self.group_tol, min(b.es[0] for b in solved) + self.width - bound))
            solved.append(self._solve_block(block, classes.pop(block), labels_of[block], nodes_of, solved, reach))
            if verbose and self.on_root:
                done = solved[len(solved) - 1]
                print(
                    f"  thermal window, block {block}: {done.size:,} determinants, {len(done.es)} state(s)",
                    flush=True,
                )
        self._merge_blocks(solved)
        return [b.size for b in solved]

    def _solve_block(self, block, classes, labels, nodes_of, solved, reach):
        """One block's states within ``reach`` of its lowest, or in the whole window if that is lower than expected."""
        seed, comm = self.seed, self.comm
        restrictions = list(seed.weighted_restrictions or [])
        two_szs = {n[0] for n in block}
        if len(two_szs) == 1 and None not in two_szs:
            restrictions = _label_window(seed, _plan_sz_weights(self.plan), next(iter(two_szs)))

        def in_block(bits):
            return np.array([n in block for n in nodes_of(bits)], dtype=bool)

        own = seed.packed_keys()
        union = seed.clone(
            initial_basis=own.take(in_block(_bits(own, seed.num_spin_orbitals))),
            window=seed.window.with_weighted(restrictions),
        )
        orbits = None
        if self.orbits is not None:
            orbits = copy.copy(self.orbits)
            orbits.weighted_restrictions = list(restrictions)
            orbits.det_filter = in_block
        # Where memory stopped one block, the ones after it are not larger.
        memory_cap = min([self.memory_cap, *(b.threshold for b in solved)])
        add_classes(union, classes, orbits, min(self.cap, memory_cap))
        limit = {"memory_cap": memory_cap if memory_cap < self.cap else None}
        lowest = min((b.es[0] for b in solved), default=np.inf)
        while True:
            solver = self._prepare(union, orbits, labels)
            es, psis, certified = self._expand_and_solve(solver, reach, **limit)
            es = np.real(np.asarray(es, dtype=complex))
            es = es if comm is None else comm.bcast(es, root=0)
            if reach >= min(lowest - es[0], 0.0) + self.width:
                break
            reach = self.width
        return _SolvedBlock(
            es=es,
            psis=psis,
            keys=union.packed_keys(),
            size=int(union.size),
            threshold=union.truncation_threshold,
            certified=certified,
            converged=(solver.convergence_report or {}).get("converged") is not False,
            truncation_report=solver.truncation_report,
            n_references=int((solver.last_selection or {}).get("n_references", 0)),
        )

    def _merge_blocks(self, blocks):
        """The states of all blocks within the window of the lowest, on the union of the bases they were found in: just
        enough to hold and measure them, not to expand. It may exceed the cap."""
        es_all = np.concatenate([b.es for b in blocks])
        where = [(b, i) for b, block in enumerate(blocks) for i in range(len(block.es))]
        keep = _energy_cut_indices(
            es_all, self.width, max(_degeneracy_tol(es_all, self.slater_weight_min), self.group_tol)
        )
        keep = sorted(keep, key=lambda j: (es_all[j], j))
        merged = self.seed.clone()
        for b in sorted({where[j][0] for j in keep}):
            merged.add_states(blocks[b].keys)
        states = [blocks[b].psis.select([i]).to_states()[0] for b, i in (where[j] for j in keep)]
        psis = merged.redistribute_block(ManyBodyState.from_states(states))
        psis.prune_rows(0.0)
        es = es_all[keep]
        solver = CIPSISolver(merged)
        solver.orbits = self.orbits
        solver.psi_refs = psis
        # The references the blocks' last selection rounds scored, together: the merged window is not wider than them.
        solver.last_selection = {"n_references": sum(b.n_references for b in blocks)}
        hit = [b.truncation_report for b in blocks if cap_ever_hit(b.truncation_report)]
        if hit:
            solver.truncation_report = dict(
                hit[0],
                cap_bound=any(is_cap_bound(r) for r in hit),
                memory_bound=any(bool(r.get("memory_bound")) for r in hit),
                retained=int(merged.size),
            )
        # The window the states were cut from: its width and the lowest level *outside* it (None when every solved
        # level was kept), so a reader can tell "nothing else within the window" from "the window was full".
        above = np.delete(es_all, keep)
        converged = all(b.converged for b in blocks)
        solver.convergence_report = {
            "converged": converged,
            "residual_pt2": max([float(r.get("residual_pt2", 0.0)) for r in hit] + [0.0]),
            "window": {
                "width": self.width,
                "n_states": len(keep),
                "next_level_above": float(above.min() - es[0]) if len(above) else None,
            },
        }
        if not converged:
            solver.convergence_report["limited_by"] = "cap" if any(is_cap_bound(r) for r in hit) else "de2_min"
        self.basis, self.solver, self.es, self.psis = merged, solver, es, psis
        self.certified = all(b.certified for b in blocks)

    def _warn_split(self, sizes, by_memory):
        if by_memory:
            limit_text = "the memory there is"
            advice = "Use more nodes"
        else:
            limit_text = f"the determinant cap of {int(self.cap):,}"
            advice = (
                "Raise truncation_threshold above the union size (TOML [many_body_basis] truncation_threshold, "
                "RSPt `truncation_threshold N`, CLI --truncation_threshold N)"
            )
        emit_memory_warning(
            f"WARNING thermal window: the in-window union of the sector's symmetry classes does not fit "
            f"{limit_text}, so the window was solved separately in "
            f"{len(sizes)} symmetry block(s) "
            f"(largest {max(sizes):,} determinants), each under the full cap, and the states "
            "merged; a level whose members sit in different blocks stays degenerate to each solve's "
            f"convergence. {advice} to solve it in one basis.",
            root=self.on_root,
            kind="union-split",
        )

    def check(self):
        """Count the states against what the certification found, and warn where some are missing or split."""
        basis, solver, verdicts = self.basis, self.solver, self.verdicts
        found, expected = manifold_deficit(self.plan, verdicts, self.es, self.psis, basis)
        es = self.es if self.comm is None else self.comm.bcast(self.es, root=0)
        roundoff = roundoff_tol(es, dense=basis.size < self.dense_cutoff, slater_weight_min=self.slater_weight_min)
        split = multiplet_split(self.plan, verdicts, self.es, self.psis, basis, roundoff, certified=self.certified)
        in_window, in_window_expected = window_deficit(verdicts, es, self.width, expected)
        solver.manifold_check = {
            "found": found,
            "expected": expected,
            "multiplet_split": split,
            "certified": bool(self.certified),
            "window_found": in_window,
            "window_expected": in_window_expected,
            "window_complete": in_window >= in_window_expected,
        }
        _record_union_cut(solver, self.union_cut, self.start_cap, basis.size)
        if not self.on_root:
            return
        if split is not None:
            spins = ", ".join(f"S = {ts / 2:g}" for ts in split["two_s"])
            cause = (
                "the selection or a truncation broke it (a bug: orbit closure is on)"
                if self.orbits is not None
                else "the selection or a truncation broke it (no symmetry orbits were built here)"
            )
            print(
                f"ERROR: the thermal manifold splits the {spins} multiplet(s) of its lowest level by "
                f"{split['spread']:.2e}, above the solve's own accuracy {split['roundoff']:.1e}. The Hamiltonian has "
                f"total-spin symmetry, so its eigenstates cannot split this way: {cause}. Thermal averages and the "
                "Green's functions built on these states can carry a spurious spin polarization.",
                flush=True,
            )
        if found < expected:
            print(
                f"WARNING: the thermal manifold holds {found} states of its lowest level, but certification "
                f"found that level in rows that make at least {expected}: thermal averages over it are "
                f"misweighted. {_raise_cap_advice(verdicts, widen='widen the thermal window')}",
                flush=True,
            )
        if in_window < in_window_expected:
            print(
                f"WARNING: the thermal window holds {in_window} states, but certification found classes in it that "
                f"make at least {in_window_expected}: states of the higher levels are missing. "
                f"{_raise_cap_advice(verdicts, widen='narrow the thermal window')}",
                flush=True,
            )


@dataclass
class _SolvedBlock:
    """What is kept of one block's window solve: its states, its basis and how the expansion ended."""

    es: np.ndarray
    psis: ManyBodyState
    keys: PackedKeys
    size: int
    threshold: float
    certified: bool
    converged: bool
    truncation_report: dict | None
    n_references: int


def solve_certified(
    h_op,
    basis,
    plan,
    manifold,
    *,
    expand_kwargs,
    dense_cutoff,
    slater_weight_min,
    verbose=False,
    only=None,
    orbits=None,
    occupation_orbitals=None,
    prune_above=None,
    certify_window=None,
    certificate=None,
):
    """A certified sector solve for ``manifold``: ``(es, psis, basis, solver, verdicts)``.

    ``Lowest`` is :func:`certify_sector`'s winner. ``Within`` needs every state of the window, and a class expansion
    holds the lowest state of one ``S_z`` row of one hard label only, so the window is solved on the union of the seed
    and the symmetry orbits of every class inside the window (:func:`~impurityModel.ed.thermal_union.add_classes`),
    expanded for the window. The window solve costs more per determinant than a class expansion, so the basis's cap
    bounds the union too: where it does not fit, the window is solved block by block
    (:class:`_ThermalWindow`), or, with one block, every class is cut to the same share, from which the
    expansion goes on under the cap and in the memory there is. Collective.

    ``prune_above`` is :func:`certify_sector`'s, for ``Lowest`` only (a ``Within`` solve is never pruned).

    ``certify_window`` (``Lowest`` only, a window width): certify the classes as a ``Within`` solve of that window
    would -- every class inside it continued, its keys and weights kept -- and return a sixth element, the
    :class:`WindowCertificate` a later ``Within`` solve of the same sector, shift and window starts from (``None``
    for a pruned sector). ``certificate`` (``Within`` only): that certificate; the class expansions are not run
    again, only the thermal union and its window solve.
    """
    comm = basis.comm
    verbose_memory = bool(verbose) and (comm is None or comm.rank == 0)
    settings = {"expand_kwargs": expand_kwargs, "dense_cutoff": dense_cutoff, "slater_weight_min": slater_weight_min}

    def certify(within, prune_above=None):
        with measured_phase("class expansions", comm, verbose=verbose_memory) as phase:
            result = certify_sector(
                h_op,
                basis,
                plan,
                **settings,
                verbose=verbose,
                within=within,
                only=only,
                occupation_orbitals=occupation_orbitals,
                ranking_cap=effective_ranking_cap(basis.truncation_threshold),
                prune_above=prune_above,
            )
            phase.dets = result[2].size
        return result

    if isinstance(manifold, Lowest):
        if certify_window is None:
            return certify(None, prune_above)
        *result, kept = certify(float(certify_window), prune_above)
        if kept is not None:
            kept = WindowCertificate(result[4], kept, float(certify_window), expand_kwargs.get("step_prices"))
        return *result, kept
    if certificate is not None:
        # The walk certified this sector for this very window (:class:`GsHandoff`): its classes are not run again.
        verdicts, kept = certificate.verdicts, certificate.kept
        settings["expand_kwargs"] = {**expand_kwargs, "step_prices": certificate.prices}
    else:
        verdicts, kept = certify(float(manifold.max_energy))[4:]  # not the winner's solve, which only takes room here
    window = _ThermalWindow(h_op, basis, plan, manifold.max_energy, verdicts, kept, orbits, **settings)
    with measured_phase("thermal window", comm, verbose=verbose_memory) as phase:
        window.solve(verbose)
        phase.dets = window.basis.size
    window.check()
    return window.es, window.psis, window.basis, window.solver, verdicts


@dataclass
class WindowCertificate:
    """A sector's class certification for a thermal window, as :func:`solve_certified`'s ``Within`` solve uses it.

    ``verdicts`` is every class's verdict, ``kept`` the :class:`~impurityModel.ed.thermal_union.KeptClass` of each
    inside ``window``. Consumed once: the window solve clears ``kept``. ``prices`` is what the steps of the class
    expansions have taken (:class:`~impurityModel.ed.cipsi_budget.StepPrices`).
    """

    verdicts: list
    kept: list
    window: float
    prices: StepPrices | None = None


class GsHandoff:
    """The walk's window certificates, held for the thermal solves of one ground-state call and then dropped.

    The occupation walk certifies each sector with the thermal window (``window``) instead of for its lowest state
    alone, so the in-window classes keep their pass-2 keys; the thermal solve of the winner (or of each ensemble
    member) starts from them instead of certifying the sector a second time (UO2: 208 s). A certificate is filed
    under ``(sector key, shift)`` and handed out only to a solve of the same operator object, shift and window,
    agreed on every rank. It never outlives the call that made it: the next DMFT iteration, double-counting shift or
    Sigma evaluation certifies afresh (no warm start across calls).
    """

    def __init__(self, window):
        self.window = float(window)
        self._held = {}

    def put(self, store_key, shift, h_op, certificate):
        self._held[(store_key, float(shift))] = (h_op, certificate)

    def take(self, store_key, shift, h_op, window, comm):
        """The certificate of ``store_key`` at ``shift`` for this operator and window, removed; else ``None``.

        Collective on ``comm``: every rank must agree that it holds a matching one, or none is used.
        """
        held = self._held.pop((store_key, float(shift)), None)
        match = held is not None and held[0] is h_op and abs(held[1].window - float(window)) <= 1e-12 * max(1.0, window)
        if comm is not None:
            from mpi4py import MPI

            match = comm.allreduce(match, op=MPI.LAND)
        return held[1] if match else None

    def keep_only(self, sector_keys):
        """Drop every certificate whose sector (``store_key[0]``) is not in ``sector_keys``."""
        for key in [k for k in self._held if k[0][0] not in sector_keys]:
            del self._held[key]

    def clear(self):
        self._held.clear()

    def __len__(self):
        return len(self._held)


#: Added to the measured spread of the classes' ``<N_imp>`` when bounding how far two class energies
#: can move relative to each other under a shift (:meth:`SectorPlanStore.jobs_at`). The spread is a
#: property of the classes' states at the certified shift, not a bound at another one; this is the
#: margin for that, in electrons.
N_IMP_SPREAD_SAFETY = 0.5


@dataclass(frozen=True)
class SectorRecord:
    """One sector's certification: the plan, the shift it ran at and what every class found."""

    plan: CertificationPlan
    mu: float
    verdicts: tuple


class SectorPlanStore:
    """Certify each sector of a search once; at other shifts expand only the classes that can win.

    A search over a shift ``mu`` (``H(mu) = H - mu N_imp``) solves the same sectors again and again.
    The certification plan of a sector does not depend on the shift: it is the symmetry labels of ``H``
    and the partition of the seed into classes, and the shift ``-mu P`` is diagonal in the orbitals and
    the same on every orbital of a shell, so it commutes with every label that respects the shells. (It
    is not a constant on the seed: a :class:`~basis_generation.SeedWindow` seed holds determinants with
    different active-shell counts, and a single-shell seed too once the sector's charge is not fixed.
    The slope below is therefore measured per class, never assumed.) A class's lowest energy moves
    with the shift by ``-<N_active>`` of its state (Hellmann-Feynman), so from the certified energies the classes that
    can still be lowest at another shift are known: those whose predicted energy is within
    ``|mu - mu_c| * (spread of <N_imp> + N_IMP_SPREAD_SAFETY)``, plus the classes' error bar, of the
    leader's. The margin widens with the distance from the certified shift, so a far shift expands
    every class again. Every class is expanded from the seed, never from another shift's basis, so a
    solve does not depend on which shifts came before. Records hold replicated scalars only.
    """

    def __init__(self, active_orbitals=None):
        self.records = {}
        #: The orbitals the shift acts on, whose occupation is the energy's slope in it (``None``: the whole
        #: impurity). Fixed at construction: it belongs to the shift operator, so one store never mixes two.
        self.active_orbitals = None if active_orbitals is None else tuple(int(o) for o in active_orbitals)
        #: Sectors solved by a single expansion because their seed was too large to certify.
        self.uncertified = set()
        #: Sectors whose uncertified thermal ground state was already announced (one WARNING per sector, B10).
        self.announced_uncertified = set()
        #: Sectors certified again because a solve contradicted the record (:meth:`violated`).
        self.recertified = set()
        #: The largest :func:`window_overtake` ratio of any certification.
        self.overtake = None

    def plan(self, key):
        """The certification plan of sector ``key``, or ``None`` if it was never certified."""
        record = self.records.get(key)
        return None if record is None else record.plan

    def record(self, key, plan, mu, verdicts, replace=False):
        """Keep the first, full certification of sector ``key``; later partial ones add nothing.

        ``replace`` is for a recertification, which supersedes the record its tangent violation invalidated.
        """
        if replace or key not in self.records:
            self.records[key] = SectorRecord(plan, float(mu), tuple(verdicts))

    def clear(self):
        self.records.clear()
        self.uncertified.clear()
        self.announced_uncertified.clear()
        self.recertified.clear()
        self.overtake = None

    def summary(self):
        """Counts for a result record: sectors certified, solved uncertified, and re-certified.

        Keyed by sector, not by setting: a sector certified at two caps of a ladder counts once.
        """

        def sectors(keys):
            return len({key[0] if isinstance(key, tuple) else key for key in keys})

        return {
            "certified_sectors": sectors(self.records),
            "uncertified_sectors": sectors(self.uncertified),
            "recertified_sectors": sectors(self.recertified),
            "window_overtake": self.overtake,
        }

    @staticmethod
    def _error(verdict):
        return _energy_error(verdict)

    def jobs_at(self, key, mu, window=0.0):
        """Indices of the jobs worth expanding at ``mu``, or ``None`` (no usable record: expand all).

        ``window`` widens the margin by a thermal window, for a ``Within`` solve. A class that was
        stopped early (it leaked into another class's state) has an energy that bounds nothing: it
        is expanded whenever the class it leaked into is.
        """
        record = self.records.get(key)
        if record is None:
            return None
        verdicts = record.verdicts
        if not verdicts or not all(np.isfinite(v.energy) and np.isfinite(v.n_imp) for v in verdicts):
            return None
        shift = float(mu) - record.mu
        finished = [v for v in verdicts if not v.stopped_early]
        if not finished:
            return None
        predicted = {id(v): v.energy - shift * v.n_imp for v in finished}
        lead = min(finished, key=lambda v: predicted[id(v)])
        spread = max(v.n_imp for v in verdicts) - min(v.n_imp for v in verdicts)
        reach = abs(shift) * (spread + N_IMP_SPREAD_SAFETY) + float(window)
        keep = [
            v for v in finished if predicted[id(v)] - predicted[id(lead)] <= reach + self._error(v) + self._error(lead)
        ]
        jobs = {record.plan.jobs.index(v.job) for v in keep}
        for v in verdicts:
            if v.stopped_early:
                host = min(finished, key=lambda f: abs(f.energy - v.energy))
                if any(host is k for k in keep):
                    jobs.add(record.plan.jobs.index(v.job))
        return jobs

    def violated(self, key, mu, verdicts):
        """Whether a solve at ``mu`` contradicts the record: some class came out above its tangent.

        The lowest energy of ``H - mu N_imp`` on a fixed class is concave in ``mu``, so its tangent at
        the certified shift, ``E_c - (mu - mu_c) <N_imp>_c``, bounds it from above. A solve landing
        higher than that (beyond both error bars) has missed what the certified one found -- a trap
        or a truncation -- and the classes this shift did not expand can no longer be trusted.
        """
        record = self.records.get(key)
        if record is None:
            return False
        shift = float(mu) - record.mu
        certified = {v.job: v for v in record.verdicts if not v.stopped_early}
        for v in verdicts:
            ref = certified.get(v.job)
            if ref is None or v.stopped_early:
                continue
            if v.energy > ref.energy - shift * ref.n_imp + self._error(ref) + self._error(v):
                return True
        return False
