r"""Green's-function distribution engine: partition GF work into units and run them MPI-parallel.

This is the *distribution* half of the Green's-function machinery. It enumerates the
independent GF "units" a spectrum needs (:func:`enumerate_gf_units`, :class:`GFUnit`),
estimates their relative cost (:func:`unit_cost_weights`), and drives them across a
color-split communicator with per-unit basis rebuild + seed redistribution
(:func:`run_units_distributed`). The per-unit resolvent kernels live in
:mod:`impurityModel.ed.gf_solvers`; the top-level drivers that call this engine live in
:mod:`impurityModel.ed.greens_function`.
"""

import contextlib
import time
import traceback
from dataclasses import dataclass
from itertools import pairwise
from typing import Callable, Optional

import numpy as np
from mpi4py import MPI

from impurityModel.ed.basis_restrictions import union_windows, window_dimension
from impurityModel.ed.basis_split import (
    _SEED_BATCH_BYTES,
    _SEED_TRANSIT_BYTES_PER_ROW,
    _pack_units,
    split_basis_and_redistribute_psi,
)
from impurityModel.ed.BlockLanczosCore import apply_and_redistribute, matvec_cut_after_sum
from impurityModel.ed.gf_recurrence import GROWTH_PRICE_FACTOR, unit_need_bytes
from impurityModel.ed.gf_solvers import mean_fanout
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, OccupationWindow
from impurityModel.ed.mpi_comm import gather_distributed_results
from impurityModel.ed.mpi_root import collective_finally, everyone_is_here, raise_on_every_rank, ranks_text
from impurityModel.ed.node_memory import format_bytes, release_freed_heap, settle_memory_limit
from impurityModel.ed.work_queue import UnitQueue, queue_order

#: How Green's-function units are handed to the MPI colors. ``"queue"``: equal-width colors take the
#: next unit, largest excited sector first, as they go idle (:mod:`impurityModel.ed.work_queue`), so a
#: wrong cost prediction costs at most the tail. ``"static"``: packed up front by predicted cost, each
#: color's rank count proportional to its packed cost. The queue cut the GF phase 1.32x at 64 ranks on
#: the SrMnO3 self-energy and matched ``static`` at 128 (doc/plans/gf_load_balancing.md). Tests patch it.
_SCHEDULER = "queue"
_SCHEDULERS = ("static", "queue")

#: Eigenstates stacked into one block-Lanczos work unit. Stacking shares the matvec/Krylov build but
#: grows the per-step reorthogonalization with the block width, so the optimum is workload-dependent
#: (doc/plans/calc_selfenergy_performance.md). 1 gives each eigenstate its own unit. Tests patch it.
_EIGENSTATE_GROUP = 1


def gf_cap(basis):
    """The determinant cap of a Green's-function unit built from ``basis``: the user's, or ``inf`` when there is none
    and the memory alone stops a unit.

    It is the cap the driver was asked for (:class:`~impurityModel.ed.cap_policy.CapPolicy`, which the
    ground-state solve attaches to its basis), *not* the ``basis.truncation_threshold`` that solve leaves behind: that
    says how large a ground state the memory allowed, and nothing about a Green's-function unit. Inheriting it is how
    a 120-determinant ground state once froze every SrMnO3 unit at 120 determinants and made Sigma acausal. Without a
    policy (a basis built directly) the basis's own cap.
    """
    policy = getattr(basis, "cap_policy", None)
    return getattr(basis, "truncation_threshold", np.inf) if policy is None else policy.gf


def _describe_gf_cap(basis, cap, layout):
    """The ``determinant cap:`` line for a GF stage, or ``None`` for a basis without a policy."""
    policy = getattr(basis, "cap_policy", None)
    if policy is None:
        return None
    if not np.isfinite(cap):
        size = "none; a unit grows until it has converged or the memory is used up"
    elif policy.from_memory:
        size = f"{int(cap):,} per unit (set by you), or less where the memory is used up before"
    else:
        size = f"{int(cap):,} per unit (set by you; final)"
    return f"determinant cap: GF {size}; {layout}"


def _groups_with_room(basis, unit_weights, has_room, equal_widths=False):
    """The most groups of ranks to share the units out to such that ``has_room(ranks)`` holds for the number of ranks
    of every one of them; 1 when it does not even hold for two. ``None`` where there is nothing to share out.

    It goes by the packing that the split will make (:func:`~impurityModel.ed.basis_split._pack_units`). Every input
    is replicated.
    """
    most = min(basis.comm.size, len(unit_weights))
    if most <= 1:
        return None
    for n_groups in range(most, 1, -1):
        _subgroups, procs = _pack_units(
            unit_weights, basis.comm.size, basis.split_threshold, n_groups, equal_widths=equal_widths
        )
        if procs is None:
            return 1
        if has_room(int(min(procs))):
            return n_groups
    return 1


@contextlib.contextmanager
def _gf_settings(target, cap, memory):
    """The units run on ``target`` with the cap ``cap`` and the limit ``memory`` in this block. When it ends, also with
    an error, ``target`` has its own back, which matters when it is the caller's ``basis`` itself: a GF cap left there
    would lower the cap of the next spectrum computed from it."""
    before = target.truncation_threshold, target.memory_limit
    target.truncation_threshold, target.memory_limit = cap, memory
    try:
        yield
    finally:
        target.truncation_threshold, target.memory_limit = before


def _memory_may_stop_a_unit(basis):
    """Whether a unit stops growing where the memory is used up: not below a cap the user has set, which is final."""
    policy = getattr(basis, "cap_policy", None)
    return policy is None or policy.from_memory


@dataclass(frozen=True)
class GFUnit:
    """One distributable Green's-function work unit: a (possibly wide) block-Lanczos recurrence.

    A unit stacks the transition-operator seeds of ``chunk`` thermal eigenstates from one
    operator group into a single recurrence of width ``len(chunk) * n_ops``. Units are the atoms of the MPI
    distribution: :func:`run_units_distributed` never splits one across colors.

    Attributes
    ----------
    group_i : int
        Index into the caller's operator-group list (e.g. block x spectral side, or a
        transition-operator index).
    chunk : tuple of int
        Thermal-eigenstate indices whose seeds this unit stacks.
    n_ops : int
        Seed columns per eigenstate.
    delta : float
        Signed broadening of this unit's recurrence (sign selects addition/removal).
    """

    group_i: int
    chunk: tuple[int, ...]
    n_ops: int
    delta: float


#: A queue wait longer than this is flagged in the queue's summary line: rank 0 then computed that
#: long without reaching :func:`work_queue.queue_progress`, so a hook site is missing.
_QUEUE_WAIT_REPORT_SECONDS = 10.0


def unit_cost_weights(unit_seeds: list[list[ManyBodyState]], comm) -> np.ndarray:
    """Predicted block-Lanczos cost per work unit -- the single source of truth for split weights.

    The per-step cost is dominated by two terms that are both known at split time: the matvec
    (~ excited-basis size x block width) and the block reorthogonalization (~ width^2, firing on
    nearly every step on a near-degenerate spectrum). The total seed mass (sum of per-column nnz)
    is the cheapest per-unit correlate of the reachable excited-sector size, so

        weight = seed_mass * width + 1.0

    (the +1 floor keeps an all-empty seed set from zeroing the weight norm). Because seed mass
    already scales ~linearly with the column count this is ~ per-column mass * width^2, matching
    matvec + reort. This replaced the old ``log10(len)+1`` compression, which crushed 10-100x true
    cost spreads into a <2.3x band -- nearly equalizing units and burying the exactly-known block
    width -- so the widest block became the straggler color. Only the seed mass varies per rank
    and needs the Allreduce; the width is a structural, per-rank-identical count.
    """
    lengths = np.array([sum(len(s) for s in seeds) for seeds in unit_seeds], dtype=float)
    if comm is not None:
        comm.Allreduce(MPI.IN_PLACE, lengths, op=MPI.SUM)
    widths = np.array([len(seeds) for seeds in unit_seeds], dtype=float)
    return lengths * widths + 1.0


#: State bound for :func:`unit_sector_dimensions`' count (see ``window_dimension``): beyond it the
#: queue falls back to the seed-mass weights rather than stall every rank at GF entry.
_DIMENSION_MAX_STATES = 20_000


def unit_sector_dimensions(unit_seeds, unit_windows, basis) -> Optional[np.ndarray]:
    """Determinant count of each unit's excited sector: its window at its seeds' electron number.

    The queue's dispatch order. A unit's cost follows the sector its Krylov space can explore, not
    its seed: on the SrMnO3 archive the seeds of removal and addition units are alike, but their
    sectors hold 2,760,681 and 73,815 determinants, and they ran ~3,350 s and 20-450 s. Ranked by
    this count, every removal unit came before every addition unit (the current seed-mass weight
    misranked some, and a heavy unit dispatched last is the queue's one bad case).

    The electron number is read from one seed determinant per unit (a seed is ``c^(dagger) psi`` of
    a fixed-N state) and taken as the MAX over ``basis.comm``, since a rank may hold none of a
    unit's seed. Collective on ``basis.comm`` (one Allreduce); the result is replicated. A unit with
    an empty seed everywhere gets 0. ``None`` when some window is too entangled to count within
    :data:`_DIMENSION_MAX_STATES` (the windows are replicated, so every rank agrees).
    """
    n_electrons = np.full(len(unit_seeds), -1, dtype=np.int64)
    n_bytes = basis.n_bytes
    for u, seeds in enumerate(unit_seeds):
        for seed in seeds:
            det = next(iter(seed.keys()), None)
            if det is not None:
                n_electrons[u] = int.from_bytes(bytes(det.to_bytearray()[:n_bytes]), "big").bit_count()
                break
    if basis.comm is not None:
        basis.comm.Allreduce(MPI.IN_PLACE, n_electrons, op=MPI.MAX)
    dims = []
    counted: dict = {}  # units share windows (every removal unit of a block, typically)
    for u, n in enumerate(n_electrons):
        if n < 0:
            dims.append(0.0)
            continue
        window = unit_windows[u]
        key = (frozenset((k, tuple(v)) for k, v in window.items()) if window else None, int(n))
        if key not in counted:
            counted[key] = window_dimension(window, int(n), basis.num_spin_orbitals, max_states=_DIMENSION_MAX_STATES)
        if counted[key] is None:
            return None
        dims.append(float(counted[key]))
    return np.array(dims)


def enumerate_gf_units(
    op_groups: list[tuple[list[ManyBodyOperator], float]],
    psis: list[ManyBodyState],
    group_restrictions: list,
    weighted_restrictions,
    slaterWeightMin: float,
    per_state_restrictions: Optional[list] = None,
    basis: Optional[Basis] = None,
) -> tuple[list[GFUnit], list[list[ManyBodyState]], list]:
    """Enumerate the flat work units of a Green's-function calculation.

    Applies each operator group's transition operators to every thermal state (collective on
    the full basis), then chunks the eigenstates into groups of ``_EIGENSTATE_GROUP`` -- each
    chunk seeds one (possibly wide) block-Lanczos recurrence and is one work unit. This is the
    single global decomposition that is load-balanced across the full
    (operator group x eigenstate) cross-product -- important when there are many small symmetry
    blocks (the typical production case).

    Parameters
    ----------
    op_groups : list of (list of ManyBodyOperator, float)
        One ``(tOps, signed_delta)`` entry per operator group (e.g. per block x spectral side,
        or per transition operator).
    psis : list of ManyBodyState
        Thermal eigenstates.
    group_restrictions : list
        Excited-sector restriction dict per operator group, used both when applying the
        group's operators and as the unit fallback window.
    weighted_restrictions
        Weighted (e.g. S_z) excited-sector restrictions, shared by all groups.
    slaterWeightMin : float
        Determinant-weight cutoff for the seed application.
    per_state_restrictions : list, optional
        Per-eigenstate excited windows; when given, each unit's window is the union
        (:func:`basis_restrictions.union_windows`) over the eigenstates it stacks instead of the group
        fallback.
    basis : Basis, optional
        The basis ``psis`` are distributed on. With a distributed one
        the seeds are summed over the ranks and cut on whole amplitudes -- a many-term operator sends
        determinants on several ranks to one seed row -- and come back owner-distributed (collective).
        ``None``: the states are not distributed.

    Returns
    -------
    tuple
        ``(units, unit_seeds, unit_restrictions)`` -- the :class:`GFUnit` metadata, the flat
        seed-column list per unit in (eigenstate, operator) order, and the excited window per
        unit.
    """
    group = _gf_eigenstate_group()
    n_psis = len(psis)
    units: list[GFUnit] = []
    unit_seeds: list[list[ManyBodyState]] = []
    for g, (tOps, delta_signed) in enumerate(op_groups):
        block_v = _apply_transition_ops(
            tOps, psis, group_restrictions[g], weighted_restrictions, slaterWeightMin, basis
        )
        n_ops = len(tOps)
        for chunk_start in range(0, n_psis, group):
            chunk = tuple(range(chunk_start, min(chunk_start + group, n_psis)))
            units.append(GFUnit(g, chunk, n_ops, delta_signed))
            unit_seeds.append([block_v[j][i] for j in chunk for i in range(n_ops)])

    # Per-unit excited window: the union of the per-state windows over the eigenstates the unit
    # stacks (exactly that state's window for a single-state unit). Falls back
    # to the group window when per-state restrictions are disabled or state-independent.
    if per_state_restrictions is not None:
        unit_restrictions = [union_windows([per_state_restrictions[ei] for ei in u.chunk]) for u in units]
        # The seeds above were cut by the group window, but the unit's recurrence runs under its
        # own (per-state) window. A seed row outside the recurrence window sees P H, which has no
        # diagonal and a one-way coupling there -- the Lanczos operator is no longer Hermitian on
        # the seed (review ledger C5). Re-cut each such unit's seeds by the window it runs under.
        # Collective on a distributed basis (_apply_transition_ops redistributes): safe because
        # the per-state windows are built from globally reduced data, so every rank skips the
        # same units.
        for u, unit in enumerate(units):
            if unit_restrictions[u] == group_restrictions[unit.group_i]:
                continue
            tOps, _delta = op_groups[unit.group_i]
            block_v = _apply_transition_ops(
                tOps,
                [psis[ei] for ei in unit.chunk],
                unit_restrictions[u],
                weighted_restrictions,
                slaterWeightMin,
                basis,
            )
            unit_seeds[u] = [block_v[p][i] for p in range(len(unit.chunk)) for i in range(unit.n_ops)]
    else:
        unit_restrictions = [group_restrictions[u.group_i] for u in units]
    return units, unit_seeds, unit_restrictions


#: Bytes per seed row once the split is done and the seed is a ManyBodyState on its rank (measured with the
#: transit figure :data:`~impurityModel.ed.basis_split._SEED_TRANSIT_BYTES_PER_ROW`, 220 B, which the batched
#: split pays only for one batch at a time).
_SEED_HELD_BYTES_PER_ROW = 25
#: The share of the memory a rank may take that the queue's replicated seeds may use (held, plus one batch in
#: transit) before the split falls back to the static assignment, whose colors each receive only their own units' seeds.
_QUEUE_SEED_HEADROOM_SHARE = 0.25


@dataclass(frozen=True)
class _SplitPlan:
    """How the ranks are shared out to groups before the units run. The same on every rank."""

    #: Any group may take any unit, so all have the same number of ranks and every group gets every seed.
    any_unit: bool
    #: Most groups that all have room for a unit of ``expected_dets`` determinants; ``None``: memory is no concern.
    max_groups: Optional[int]
    expected_dets: int


def _seed_row_counts(comm, unit_seeds):
    """The number of rows of each seed on all ranks together, one array per unit (collective)."""
    local = np.array([len(s) for seeds in unit_seeds for s in seeds], dtype=np.int64)
    total = np.zeros_like(local)
    comm.Allreduce(local, total, op=MPI.SUM)
    return np.split(total, np.cumsum([len(seeds) for seeds in unit_seeds])[:-1])


def _plan_split(basis, unit_seeds, unit_weights, hOp, cap, growth):
    """Decide on the :class:`_SplitPlan` and print it (collective on ``basis.comm``).

    ``growth`` is the memory each rank may take. More groups mean less memory for each unit. The queue balances better
    than units dealt out in advance, but it lets any group run any unit, so each rank receives the seed rows divided by
    the number of ranks of its group. With 68 thermal states on a ground state of 2.97M determinants that took the
    SrMnO3 calculation down before its first unit, so past a share of the memory each seed goes to one group only.
    """
    comm, size = basis.comm, basis.comm.size
    rows_of_unit = _seed_row_counts(comm, unit_seeds)
    seed_rows = sum(int(rows.sum()) for rows in rows_of_unit)
    longest_seed = max((int(rows.max()) for rows in rows_of_unit if rows.size), default=0)
    largest_unit = max((int(rows.sum()) for rows in rows_of_unit), default=0)
    expected_dets = int(cap) if np.isfinite(cap) else GROWTH_PRICE_FACTOR * largest_unit
    width = max((len(seeds) for seeds in unit_seeds), default=1)
    fanout = 0.0 if hOp is None else mean_fanout(basis, hOp)

    def pack(any_unit):
        """``(most groups, ranks of each group)``; the ranks are ``None`` for a single group."""
        max_groups = None
        if hOp is not None:
            max_groups = _groups_with_room(
                basis,
                unit_weights,
                lambda ranks: unit_need_bytes(expected_dets, ranks, fanout, width) <= growth,
                any_unit,
            )
        _units, ranks = _pack_units(unit_weights, size, basis.split_threshold, max_groups, equal_widths=any_unit)
        return max_groups, ranks

    any_unit = _SCHEDULER == "queue"
    max_groups, group_ranks = pack(any_unit)
    in_transit, held = _SEED_TRANSIT_BYTES_PER_ROW * seed_rows / size, None
    if any_unit and group_ranks is not None:
        # Every group holds every seed, and the split ships them in batches, of which one at a time is in transit.
        narrowest = int(min(group_ranks))
        held = _SEED_HELD_BYTES_PER_ROW * seed_rows / narrowest
        batch = min(
            max(_SEED_BATCH_BYTES, _SEED_TRANSIT_BYTES_PER_ROW * longest_seed / narrowest),
            _SEED_TRANSIT_BYTES_PER_ROW * seed_rows / narrowest,
        )
        # The collectives below depend on it, so rank 0 decides although every input is the same on all ranks.
        any_unit = bool(comm.bcast(held + batch <= _QUEUE_SEED_HEADROOM_SHARE * growth, root=0))
        if any_unit:
            in_transit = batch
        else:
            max_groups, group_ranks = pack(False)
            if comm.rank == 0:
                print(
                    f"GF scheduler: static instead of queue -- the queue sends every group of ranks all "
                    f"{seed_rows:,} seed rows: {format_bytes(held)}/rank held plus "
                    f"{format_bytes(batch)} in transit per batch on the smallest group of "
                    f"{narrowest} rank(s), {format_bytes(held + batch)} in all, more than "
                    f"{_QUEUE_SEED_HEADROOM_SHARE:g} x the {format_bytes(growth)} a rank may take.",
                    flush=True,
                )
            held = None
    # Printed every time and flushed before the split, so that a run killed inside it leaves these numbers behind.
    if comm.rank == 0:
        print(
            f"GF split: {len(unit_seeds)} units on {1 if group_ranks is None else len(group_ranks)} group(s) of ranks, "
            f"{'queue' if any_unit else 'static'}; {seed_rows:,} seed rows, "
            f"~{format_bytes(in_transit)}/rank in transit"
            + ("" if held is None else f", ~{format_bytes(held)}/rank held")
            + f"; each rank may take {format_bytes(growth)} of memory.",
            flush=True,
        )
    return _SplitPlan(any_unit, max_groups, expected_dets)


@dataclass
class _RankGroups:
    """The groups of ranks a stage's units run on, as one rank of them sees it."""

    #: The communicator of all ranks, and the basis spread over the ranks of this group only.
    comm: MPI.Comm
    basis: Basis
    #: The number of this group, and for each group its first rank and how many units it runs. Under the queue the
    #: number of units is known only when all are done.
    mine: int
    roots: list
    n_units: list
    #: The units of this group (without a queue), and the start vectors of every unit, those of other groups empty.
    units: list
    seeds: list

    @property
    def rank(self):
        """This rank within its group."""
        return 0 if self.basis.comm is None else self.basis.comm.rank

    @property
    def ranks(self):
        """The number of ranks of each group."""
        return [int(n) for n in np.diff([*self.roots, self.comm.size])]

    def gather(self, items, is_array=False):
        """The ``items`` of every group, in the order of the groups, on rank 0 (collective on ``comm``)."""
        return gather_distributed_results(self.comm, self.rank, self.roots, self.n_units, items, is_array=is_array)


def _split_ranks(basis, unit_seeds, unit_weights, plan):
    """Make the groups and send each the determinants and the start vectors it needs (collective)."""
    n_seeds = [len(seeds) for seeds in unit_seeds]
    units, roots, mine, n_units, split_basis, seeds = split_basis_and_redistribute_psi(
        basis,
        unit_weights,
        [s for seeds in unit_seeds for s in seeds],
        plan.max_groups,
        equal_widths=plan.any_unit,
        psi_items=None if plan.any_unit else np.repeat(np.arange(len(unit_seeds)), n_seeds),
    )
    assert seeds is not None  # seeds passed in are a (possibly empty) list, never None
    ends = np.cumsum([0, *n_seeds])
    return _RankGroups(basis.comm, split_basis, mine, roots, n_units, units, [seeds[a:b] for a, b in pairwise(ends)])


def _print_groups(groups, plan, basis, unit_weights, cap):
    """The ``determinant cap:`` line, with the groups and whether memory allowed fewer of them (rank 0)."""
    layout = f"{len(unit_weights)} units on {len(groups.roots)} group(s) of {groups.ranks} ranks"
    if plan.any_unit and len(groups.roots) > 1:
        layout += ", taken heaviest-first from a shared queue"
    if plan.max_groups is not None:
        _units, ranks = _pack_units(
            unit_weights, basis.comm.size, basis.split_threshold, None, equal_widths=plan.any_unit
        )
        n_free = 1 if ranks is None else len(ranks)
        if len(groups.roots) < n_free:
            layout += (
                f" (memory cut this from {n_free} groups, so that each has room for a unit of "
                f"{plan.expected_dets:,} determinants)"
            )
    line = _describe_gf_cap(basis, cap, layout)
    if line is not None:
        print(line, flush=True)


def _open_queue(groups, order):
    """``(queue, the units this group takes from it)``: the units in the order ``order`` (collective)."""
    # The counter's host must be the root of its group: any other rank would wait in the group's Bcast for a root that
    # waits for its answer.
    assert groups.comm.rank != 0 or groups.rank == 0, "the queue host (rank 0) is not the root of its group"
    # First round without messages: group c takes position c, and the counter starts after them. Fetched, every group's
    # first request waited for rank 0's first poke (rank 0 starts its own unit first), and which group got the heaviest
    # units depended on the order of arrival.
    n_first = min(len(groups.roots), len(order))
    queue = UnitQueue(groups.comm, len(order), is_client=groups.rank == 0, start=n_first)
    first = groups.mine if groups.mine < n_first else None
    return queue, _units_from_queue(queue, order, groups.basis.comm, first)


def _count_queued_units(groups, queue, n_mine):
    """Fill in how many units each group took from the queue, and print it (collective)."""
    counts = np.zeros(len(groups.roots), dtype=np.int64)
    if groups.rank == 0:
        counts[groups.mine] = n_mine
    groups.comm.Allreduce(MPI.IN_PLACE, counts, op=MPI.SUM)
    groups.n_units = [int(c) for c in counts]
    # A long wait means rank 0 computed without calling queue_progress: a hook site is missing.
    # Printed every time, so a clean run is told apart from one that never measured.
    longest_wait = groups.comm.allreduce(queue.max_wait, op=MPI.MAX)
    if groups.comm.rank == 0:
        blocked = longest_wait > _QUEUE_WAIT_REPORT_SECONDS
        print(
            f"GF unit queue: units per group of ranks {groups.n_units}; longest wait for a unit {longest_wait:.2f} s"
            + (" -- rank 0 ran that long without queue_progress" if blocked else ""),
            flush=True,
        )


def _collect_results(groups, units, results, reduce_fn):
    """The ``results`` of this group's ``units`` on rank 0 in the order of the units, or handed to ``reduce_fn`` there,
    one group at a time (collective). ``results`` is emptied as its content is passed on."""
    unit_of = groups.gather(np.array(units, dtype=np.int64), is_array=True)
    if reduce_fn is None:
        gathered = groups.gather(results)
        if groups.comm.rank != 0:
            return None
        in_order = [None] * len(gathered)
        for u, result in zip(unit_of, gathered):
            in_order[int(u)] = result
        return in_order
    if groups.comm.rank != 0:
        # Rank 0 skips a group without units; an empty send would be taken by a later receive.
        if groups.rank == 0 and results:
            groups.comm.send(results, dest=0)
            results.clear()
        return None
    offset = 0
    for count, root in zip(groups.n_units, groups.roots):
        if count:
            payload = results if root == 0 else groups.comm.recv(source=root)
            for i in range(count):
                reduce_fn(int(unit_of[offset + i]), payload[i])
            payload.clear()
            offset += count
    return True


def _run_units_serially(basis, unit_seeds, kernel, reduce_fn, cap, memory):
    """:func:`run_units_distributed` on one rank."""
    with _gf_settings(basis, cap, memory):  # the kernels clone `basis`
        line = _describe_gf_cap(basis, cap, f"{len(unit_seeds)} units, serial")
        if line is not None:
            print(line, flush=True)
        results = []
        for u, seeds in enumerate(unit_seeds):
            result = kernel(basis, u, seeds)
            release_freed_heap()  # see release_freed_heap: the next unit starts from a clean RSS
            if reduce_fn is not None:
                reduce_fn(u, result)
            else:
                results.append(result)
    return results if reduce_fn is None else True


def run_units_distributed(
    basis: Basis,
    unit_seeds: list[list[ManyBodyState]],
    unit_weights: np.ndarray,
    kernel: Callable,
    *,
    hOp: Optional[ManyBodyOperator],
    verbose: bool = False,
    reduce_fn: Optional[Callable] = None,
    unit_windows: Optional[list] = None,
) -> list | bool | None:
    """Distribute work units over MPI colors, run ``kernel`` per unit, gather to global rank 0.

    The one distribution primitive shared by every Green's-function driver (self-energy and
    spectra): ONE :func:`basis_split.split_basis_and_redistribute_psi` over all units, each color runs
    ``kernel(split_basis, unit_index, seeds)`` for its assigned units on its sub-communicator,
    and the per-unit results are gathered to global rank 0 in global unit order.

    ``kernel`` must be collective on ``split_basis.comm`` only (every rank of a color executes
    the identical unit list, so MPI stays in lock-step) and return a picklable object.

    ``reduce_fn(unit_index, unit_result)``, when given, is called on global rank 0 (and in the
    serial path) as each color's payload arrives, and the payload is dropped afterwards --
    rank 0 then never holds more than one color's results at a time instead of all units
    simultaneously (e.g. the caller accumulates into a preallocated output tensor).

    Under ``_SCHEDULER = "queue"`` (the default) the colors are equal-width and take units heaviest-first (by
    ``unit_weights``) from a shared counter as they go idle (:mod:`~impurityModel.ed.work_queue`)
    instead of running the ``static`` LPT assignment, so ``unit_weights`` only has to rank the units.
    Which color runs a unit then varies from run to run; with unequal color widths that can move a
    result by rounding. Given ``unit_windows`` (the excited window per unit), the order is by
    :func:`unit_sector_dimensions` first and ``unit_weights`` among equal sectors. The queue sends
    every color every seed; when that would take more than :data:`_QUEUE_SEED_HEADROOM_SHARE` of what
    each rank may take, the run takes the static assignment instead (printed), where each seed goes
    only to the color that runs its unit.

    The more colors there are, the less memory each of them has for a unit. There are only as many as have room for the
    size a unit is expected to reach: the determinant cap if there is one, else
    :data:`~impurityModel.ed.gf_recurrence.GROWTH_PRICE_FACTOR` times the largest set of seeds. It is priced with
    ``hOp``, the Hamiltonian the units apply (:func:`~impurityModel.ed.gf_recurrence.unit_need_bytes`; ``None``: they
    apply none, and memory is no concern). A unit that grows further than that stops where the memory is used up.

    A unit that fails on every rank of its color makes every rank raise, once the other colors have finished the
    units they are in; a rank that fails alone raises within seconds, by itself (:func:`_run_group_units`).

    Returns
    -------
    list or None
        On global rank 0 (and on every rank in the serial path): ``results[u]`` = kernel result
        for unit ``u``, or ``True`` when ``reduce_fn`` consumed the results. ``None`` on other
        ranks. The split communicator is freed collectively before returning.
    """
    if _SCHEDULER not in _SCHEDULERS:
        raise ValueError(f"_SCHEDULER={_SCHEDULER!r}; expected one of {_SCHEDULERS}")
    # One limit for the whole stage, settled by all ranks before they split up: a unit has the same memory whichever
    # color runs it and whenever.
    memory = settle_memory_limit(basis.comm, enforced=_memory_may_stop_a_unit(basis))
    cap = gf_cap(basis)
    if basis.comm is None or basis.comm.size <= 1:
        return _run_units_serially(basis, unit_seeds, kernel, reduce_fn, cap, memory)

    comm = basis.comm
    plan = _plan_split(basis, unit_seeds, unit_weights, hOp, cap, memory.growth)
    groups = _split_ranks(basis, unit_seeds, unit_weights, plan)
    # One group has nothing to balance, so it needs no counter.
    use_queue = plan.any_unit and len(groups.roots) > 1
    queue = None
    if verbose and comm.rank == 0:
        width = max((len(seeds) for seeds in unit_seeds), default=1)
        print(f"New unit roots: {groups.roots}")
        print(f"Units per group of ranks: {'taken from a shared queue' if use_queue else groups.n_units}")
        print(f"Ranks per group: {groups.ranks} (block width={width}).", flush=True)
        print("=" * 80, flush=True)

    def release():
        """What only all ranks together can free; left to Python's garbage collector it would go rank by rank."""
        if queue is not None:
            queue.free()
        if groups.basis.comm != comm:
            groups.basis.free_comm()

    # The basis of the group is `basis` itself when there is a single one.
    with _gf_settings(groups.basis, cap, memory), collective_finally(comm, release):
        if comm.rank == 0:
            _print_groups(groups, plan, basis, unit_weights, cap)

        results = []
        unit_times = []  # (unit, start, end, passes) seconds from t0, on every rank of the group
        comm.Barrier()  # a common origin: perf_counter is per process
        t0 = time.perf_counter()

        def run_unit(u):
            started = time.perf_counter() - t0
            results.append(kernel(groups.basis, u, groups.seeds[u]))
            unit_times.append((u, started, time.perf_counter() - t0, _take_unit_passes()))
            release_freed_heap()  # see release_freed_heap: the next unit starts from a clean RSS

        units = groups.units
        if use_queue:
            if unit_windows is None:
                order = queue_order(unit_weights)
            else:
                order = queue_order(unit_sector_dimensions(unit_seeds, unit_windows, basis), tiebreak=unit_weights)
            queue, units = _open_queue(groups, order)
        units = _run_group_units(units, run_unit, queue, groups.basis.comm, comm)
        if queue is not None:
            _count_queued_units(groups, queue, len(units))

        timing = groups.gather(unit_times)
        if comm.rank == 0:
            if timing:
                print(plain_unit_summary(list(timing)), flush=True)
            for line in format_unit_timing(
                list(timing), groups.n_units, verbose=bool(verbose), colour_ranks=groups.ranks
            ):
                print(line, flush=True)
        return _collect_results(groups, units, results, reduce_fn)


def _units_from_queue(queue, order, group, first):
    """The units this group takes from the shared queue, one each time it goes idle (the same on every rank of it).

    The group's root takes the next position of ``order`` and broadcasts it, so its ranks run the same units and leave
    the loop together. ``first`` is the position the group starts from without asking (``None``: it asks at once).
    """
    position = np.zeros(1, dtype=np.int64)
    while True:
        if first is not None:
            position[0], first = first, None  # replicated on the group: no Bcast needed, but harmless
        elif group.rank == 0:
            position[0] = queue.fetch()
        group.Bcast(position, root=0)
        if position[0] >= len(order):
            return
        yield int(order[position[0]])


def _run_group_units(units, run_unit, queue, group, comm):
    """Run this group's ``units`` one after the other. Returns them as a list once every group is done (collective).

    An error ends the calculation on every rank. When a unit fails on its whole group (a factorisation that broke
    down, the memory guard), the other groups finish the unit they are in, take no more from the ``queue``, and every
    rank raises. A rank that fails alone raises within seconds and leaves the others behind: the rest of its group is
    still inside the unit and cannot be told, so the program has to end the job.
    """
    done = []
    error = None
    try:
        for u in units:
            run_unit(u)
            done.append(u)
    except Exception as exc:
        if queue is not None and group.rank == 0:
            queue.stop()
        if not everyone_is_here(group):
            raise
        error = exc
        if group.rank == 0 and group.size < comm.size:
            # At once: the other groups can take long over the units they are in.
            print(
                f"ERROR on {ranks_text(range(comm.rank, comm.rank + group.size))}: {type(exc).__name__}: {exc}\n"
                "The other groups finish the work units they are in, then the calculation stops.\n"
                + traceback.format_exc(),
                flush=True,
            )
    if queue is not None:
        # Rank 0 may run out of units while other groups are still mid-unit: it answers their remaining
        # fetches here, before the collectives that follow, or they would wait forever.
        queue.finish()
    raise_on_every_rank(comm, error)
    return done


def _take_unit_passes():
    """The finished unit's pass summary (see ``gf_engine.last_unit_passes``), consumed: ``{}`` for a kernel that
    reports none."""
    from impurityModel.ed import gf_engine

    taken = dict(gf_engine.last_unit_passes)
    gf_engine.last_unit_passes.clear()
    return taken


def _passes_text(passes):
    """``growth 32,769 blk/19.5k s, restart 65,529 blk/11.8k s, status plateau`` from a pass summary."""
    if not passes or "growth_blocks" not in passes:
        return ""
    parts = [
        f"growth {passes['growth_blocks']:,} blk/{passes['growth_seconds']:.1f} s"
        + (" (stopped when the basis froze)" if passes.get("growth_stop") == "frozen" else ""),
        f"restart {passes.get('restart_blocks', 0):,} blk/{passes.get('restart_seconds', 0.0):.1f} s",
    ]
    if passes.get("status"):
        parts.append(f"status {passes['status']}")
    if passes.get("growth_rule"):
        parts.append(f"grown by the {passes['growth_rule']}")
    peak = passes.get("peak_shifts")
    freq = f"G at {peak['n_shifts']} self-energy-sensitive frequencies" if peak else ""
    if peak and peak["n_shifts"]:
        if peak.get("complete"):
            parts.append(f"{freq}: Krylov space complete (exact for the kept determinants)")
        elif peak["n_dropped"]:
            parts.append(
                f"{freq} changes by at most {peak['tail_change']:.1e} of its size without the last "
                f"{peak['n_dropped']} Lanczos steps (tests the recurrence only, not the determinant cap)"
            )
    if passes.get("peak_shifts_note"):
        parts.append(f"self-energy-sensitive frequencies not checked ({passes['peak_shifts_note']})")
    return ", " + ", ".join(parts)


def plain_unit_summary(records):
    """One sentence for a reader who does not know the scheduler: how many units ran and how long the slowest took.

    ``records`` are the ``(unit, start, end[, passes])`` tuples of :func:`format_unit_timing`; the technical table
    (colours, makespan, rank-seconds) follows it for anyone tuning the parallel layout. Pure.
    """
    if not records:
        return ""
    wall = max(r[2] for r in records)
    longest = max(r[2] - r[1] for r in records)
    return (
        f"Green's function: {len(records)} work units finished in {wall:.1f} s " f"(the slowest took {longest:.1f} s)."
    )


def format_unit_timing(records, units_per_color, verbose=False, colour_ranks=None):
    """Lines describing where a unit loop's wall time went, from ``(unit, start, end)`` records in colour order.

    ``start``/``end`` are seconds from a common origin. The summary names the makespan, each colour's busy share
    of it and the longest unit (its share of the makespan): a tail dominated by one unit is visible at once, and
    the per-unit lines (``verbose``) say which unit and on which colour. ``colour_ranks`` (ranks per colour)
    adds the total rank-seconds of work and the rank-weighted utilisation, ``rank_seconds / (makespan * ranks)``
    -- the number the busy shares hide when colours differ in width. Pure.
    """
    if not records:
        return []
    # A record is ``(unit, start, end)`` or, from the unit loop, ``(unit, start, end, passes)``.
    passes_of = [r[3] if len(r) > 3 else {} for r in records]
    records = [tuple(r[:3]) for r in records]
    makespan = max(end for _u, _start, end in records)
    colour_of, offset = [], 0
    for colour, count in enumerate(units_per_color):
        colour_of.extend([colour] * int(count))
        offset += int(count)
    busy = [0.0] * len(units_per_color)
    for (_u, start, end), colour in zip(records, colour_of):
        busy[colour] += end - start
    # Rank-weighted: a colour of w ranks busy for t seconds is w*t rank-seconds of work; the colour widths are not
    # in the records, so `colour_ranks` (when given) weights them, else every colour counts once.
    weights = list(colour_ranks) if colour_ranks is not None else [1] * len(units_per_color)
    rank_seconds = sum(w * b for w, b in zip(weights, busy))
    total_ranks = sum(weights)
    utilisation = 100.0 * rank_seconds / (makespan * total_ranks) if makespan > 0 and total_ranks > 0 else 0.0
    share = [100.0 * b / makespan if makespan > 0 else 0.0 for b in busy]
    u_long, s_long, e_long = max(records, key=lambda r: r[2] - r[1])
    longest = e_long - s_long
    lines = [
        f"GF unit timing: makespan {makespan:.1f} s; busy per group of ranks {[f'{x:.0f}%' for x in share]}; "
        f"{rank_seconds:,.0f} rank-s of work, {utilisation:.0f}% utilisation; longest unit "
        f"#{u_long} {longest:.1f} s ({100.0 * longest / makespan if makespan > 0 else 0.0:.0f}% of the makespan) "
        f"on group {colour_of[records.index((u_long, s_long, e_long))]}"
    ]
    if verbose or any(
        "growth_blocks" in p for p in passes_of
    ):  # a unit's passes are the one thing the summary line cannot show
        lines.extend(
            f"  unit #{u}: group {colour}, {start:.1f} -> {end:.1f} s ({end - start:.1f} s){_passes_text(passes)}"
            for (u, start, end), colour, passes in zip(records, colour_of, passes_of)
        )
    return lines


def _apply_transition_ops(tOps, psis, excited_restrictions, excited_weighted_restrictions, slaterWeightMin, basis=None):
    """Apply each transition operator to every thermal state, returning the seed blocks.

    Returns ``block_v`` indexed ``[j_psi][i_tOp]`` -- the excited state ``tOps[i] |psi_j>`` confined
    to the excited sector. These are the columns of each eigenstate's block-Lanczos seed.

    A many-term operator (an XAS dipole, a NIXS or rotated-orbital operator) sends determinants on
    different ranks to the same seed row, so on a distributed ``basis`` each rank holds partial
    amplitudes: the ``slaterWeightMin`` cut is then made on the summed rows
    (:func:`apply_and_redistribute`, the cut on summed rows; at cutoff 0 that drops the rows whose
    partials cancel), and the seeds come back owner-distributed. Replicated decision; collective
    when it redistributes.
    """
    # The thermal states share their support, so each transition operator is applied to
    # the whole block at once (term/sign/accumulator work once per determinant, near-flat
    # in the number of eigenstates — Phase 2 block-state matvec).
    psi_blk = ManyBodyState.from_states(list(psis))
    redistribute = basis is not None and matvec_cut_after_sum(basis.is_distributed, slaterWeightMin)
    block_v = [[ManyBodyState({}) for _ in tOps] for _ in psis]
    window = OccupationWindow(excited_restrictions, excited_weighted_restrictions)
    for i_tOp, tOp in enumerate(tOps):
        res_psis = apply_and_redistribute(tOp, psi_blk, basis, slaterWeightMin, redistribute, window).to_states()
        for j_psi, res_psi in enumerate(res_psis):
            block_v[j_psi][i_tOp] += res_psi
    return block_v


def _gf_eigenstate_group():
    r"""Number of thermal eigenstates stacked into one block-Lanczos recurrence (the
    "wide block" granularity knob).

    For a Green's-function block of ``n_ops`` transition operators, ``g = 1`` (the default)
    runs one width-``n_ops`` recurrence per thermal eigenstate -- the historical behavior.
    ``g > 1`` stacks ``g`` eigenstates' seeds into a single width-``g * n_ops`` block that
    shares one Krylov space: the shared block-tridiagonal coefficients ``(alphas, betas)``
    are reused for every eigenstate in the group, while each eigenstate keeps its own
    ``n_ops`` columns of the seed projection ``r`` and its own energy shift, so
    :func:`calc_G` reconstructs that eigenstate's ``n_ops x n_ops`` Green's-function block
    exactly (the block Krylov space of the stacked seed contains each eigenstate's own
    Krylov space). Stacking shares the matvec/Krylov build across eigenstates but grows the
    per-step reorthogonalization with the block width, so the optimum is workload-dependent
    (see ``doc/plans/calc_selfenergy_performance.md``). Override with
    :data:`_EIGENSTATE_GROUP`.
    """
    return max(1, int(_EIGENSTATE_GROUP))
