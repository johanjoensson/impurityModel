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
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from mpi4py import MPI

from impurityModel.ed import config
from impurityModel.ed.basis_restrictions import union_windows, window_dimension
from impurityModel.ed.basis_split import (
    _SEED_BATCH_BYTES,
    _SEED_TRANSIT_BYTES_PER_ROW,
    _pack_units,
    split_basis_and_redistribute_psi,
)
from impurityModel.ed.BlockLanczosCore import apply_and_redistribute, matvec_cut_after_sum
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState
from impurityModel.ed.memory_estimate import (
    DEFAULT_MEMORY_SAFETY,
    _node_available_bytes,
    _resident_adjusted_budget,
    available_bytes_per_rank,
    estimate_gf_peak_bytes,
    format_bytes,
    max_unit_dets_within_budget,
    ranks_per_node,
    release_freed_heap,
    resident_set_bytes,
    shared_memory_accounting,
)
from impurityModel.ed.mpi_comm import gather_distributed_results
from impurityModel.ed.mpi_root import collective_finally, everyone_is_here, raise_on_every_rank, ranks_text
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
    """The determinant cap a Green's-function unit basis built from ``basis`` runs under.

    When the ground-state solve attached its :class:`~impurityModel.ed.memory_estimate.CapPolicy`
    (``basis.cap_policy``, set by ``find_ground_state_sector``), that policy's ``gf`` cap -- the
    cap the driver resolved, *not* whatever ``basis.truncation_threshold`` the ground-state memory
    guard left behind. The guard may hold one ground-state expansion below its cap; that says
    nothing about what a Green's-function unit can afford, and inheriting it is how a 120-determinant
    ground state once froze every SrMnO3 GF unit at 120 determinants and made Sigma acausal.
    Without a policy (a basis built directly), the basis's own cap, as before.
    """
    policy = getattr(basis, "cap_policy", None)
    if policy is not None:
        # `gf is None` is an auto GF cap, sized at GF entry (`_auto_gf_cap`); until then, none.
        return np.inf if policy.gf is None else policy.gf
    return getattr(basis, "truncation_threshold", np.inf)


def _describe_gf_cap(basis, cap, layout):
    """The ``determinant cap:`` line for a GF stage, or ``None`` for a basis without a policy."""
    policy = getattr(basis, "cap_policy", None)
    if policy is None:
        return None
    if not np.isfinite(cap):
        how = "no cap; the GF memory guard may hold a unit lower"
    elif not policy.from_memory:
        how = "set by you; final"
    elif not _is_auto_gf(basis):
        how = "set by you; the GF memory guard may hold a unit lower"
    else:
        how = "auto, sized for the Green's-function path; the GF memory guard may hold a unit lower"
        fanout = _row_fanout(basis)
        how += f"; matvec fan-out {fanout:.2f} measured" if fanout is not None else "; matvec fan-out assumed"
    size = "unlimited" if not np.isfinite(cap) else f"{int(cap):,}"
    return f"determinant cap: GF {size} per unit ({how}); {layout}"


@dataclass
class GfRunState:
    """What one consumer of a ground state learns about its Green's-function path, kept for that consumer alone.

    ``pins`` are the auto GF caps, one per kernel (:func:`_pinned_auto_gf_cap`); ``row_fanout`` the matvec's
    measured row fan-out on the ground-state basis (:func:`measure_gf_row_fanout`), ``None`` until measured.
    Replicated: both come from collective, rank-invariant sizing.

    A consumer installs one on the ground-state basis for its scope (:func:`gf_run_scope`), so a held ground
    state carries nothing of one consumer's GF into the next. Without a scope, the first GF stage on a basis
    attaches one to it for the basis's life (what spectra and RIXS stages called directly rely on).
    """

    pins: dict = field(default_factory=dict)
    row_fanout: Optional[float] = None


def gf_run_state(basis) -> GfRunState:
    """The :class:`GfRunState` of ``basis``'s current GF scope (attached for the basis's life if none is open)."""
    state = basis.__dict__.get("_gf_run_state")
    if state is None:
        state = GfRunState()
        basis._gf_run_state = state
    return state


@contextlib.contextmanager
def gf_run_scope(basis, state=None):
    """Install ``state`` (a fresh :class:`GfRunState` when ``None``) on ``basis`` for the ``with`` block.

    Rank-local, no collective; every rank opens and closes it at the same point of the program. On exit the
    basis gets back what it had before (normally nothing). Yields the state, which outlives the scope.
    """
    state = GfRunState() if state is None else state
    previous = basis.__dict__.get("_gf_run_state")
    basis._gf_run_state = state
    try:
        yield state
    finally:
        if previous is None:
            del basis._gf_run_state
        else:
            basis._gf_run_state = previous


def _colors_affording(basis, unit_weights, width, reort, floor=None, equal_widths=False):
    """How many colors a GF stage may run so that every unit can afford ``floor`` determinants.

    ``floor`` is the unit cap for a cap the user set (or a basis without a policy); for an auto
    cap it defaults as described below.

    An auto GF cap is the largest unit basis the *smallest* color affords, so concurrency trades
    directly against it. The floor is the ground-state basis's actual size -- a unit's seeds are
    the union of ``c^dagger psi`` over its block, at least the ground state's support, so a GF cap
    below it would freeze units at their seeds -- or, once this kernel's cap is pinned for the
    calculation, that pinned cap. Not the ground state's *cap*: at 256 ranks an auto GS cap of
    tens of millions against a ground state of ~1M determinants would force two or three colors
    where the support needs no such restriction. The largest color count whose *real* packing
    (``_pack_units``, the same call the split makes) affords the floor on every color wins;
    ``None`` leaves the packing alone.

    Collective on ``basis.comm`` (memory probe, resident MAX); every input is replicated. The
    resident set is sampled before the split, while the cap is sized after it (the split
    replicates the ground-state basis into each color), so the floor is a target, not a guarantee.
    """
    if floor is None:
        pinned = gf_run_state(basis).pins.get(_pin_key(reort))
        floor = pinned[0] if pinned is not None else int(basis.size)
    candidates = min(basis.comm.size, len(unit_weights))
    if candidates <= 1:
        return None
    resident = basis.comm.allreduce(resident_set_bytes(), op=MPI.MAX)
    affordable = {}

    def afford(ranks):
        if ranks not in affordable:
            affordable[ranks] = max_unit_dets_within_budget(
                basis.num_spin_orbitals,
                width,
                reort,
                ranks,
                basis.comm,
                safety=_gf_sizing_safety(),
                resident_bytes=resident,
                row_fanout=_row_fanout(basis),
            )
        return affordable[ranks]

    for n_colors in range(candidates, 1, -1):
        _subgroups, procs = _pack_units(
            unit_weights, basis.comm.size, basis.split_threshold, n_colors, equal_widths=equal_widths
        )
        if procs is None:
            return 1
        if min(afford(int(p)) for p in procs) >= floor:
            return n_colors
    return 1


#: Ground-state determinants :func:`measure_gf_row_fanout` applies ``H`` to: the size of the
#: largest basis ``memory_estimate._GF_MATVEC_ROW_FANOUT_DEFAULT`` was measured on. The fan-out
#: falls as the block grows (its images overlap more), so a smaller sample over-states it -- the
#: safe direction -- and a larger one would be extrapolating past what was measured.
_ROW_FANOUT_SAMPLE_DETS = 100_000
#: Rows the measurement's apply may reach on rank 0 (~100 B each): CrI3's raw image is ~87 rows per
#: determinant, so a full sample would hold ~9M rows, about 1 GB, on a rank with 2.8 GiB in all.
#: A first apply on :data:`_ROW_FANOUT_PILOT_DETS` of the sample sizes the full one under this.
_ROW_FANOUT_MAX_ROWS = 1 << 21
_ROW_FANOUT_PILOT_DETS = 5_000


def measure_gf_row_fanout(basis, hOp):
    """The workload's whole-step de-duplicated row fan-out of one Green's-function matvec.

    The measurement behind ``memory_estimate._GF_MATVEC_ROW_FANOUT_DEFAULT`` (rows reached by
    ``hOp.apply_block`` on a unit-amplitude width-1 block over the ground-state basis, divided by
    the block's rows), repeated for this workload instead of borrowed from SrMnO3: a strided sample
    of up to :data:`_ROW_FANOUT_SAMPLE_DETS` determinants, each rank contributing its share, applied
    on rank 0 (thinned so the image stays under :data:`_ROW_FANOUT_MAX_ROWS` rows). Not each rank's
    own local block -- at 128 ranks that is ~2k determinants, whose images barely overlap, and
    would read ~2x high. Collective on ``basis.comm``; the result is
    broadcast, so it is replicated.

    ``hOp`` is applied under ``basis``'s own occupation windows, set here: masks are sticky on the operator and
    cannot be read back, so without the explicit set the measurement would take whatever window the last solve
    or GF unit left on it, and a ground state consumed twice would be priced at two different fan-outs.
    """
    hOp.set_restrictions(basis.restrictions)
    hOp.set_weighted_restrictions(getattr(basis, "weighted_restrictions", None))
    comm = basis.comm
    n_local = len(basis.local_basis)
    n_total = comm.allreduce(n_local, op=MPI.SUM) if comm is not None else n_local
    take = min(n_local, -(-_ROW_FANOUT_SAMPLE_DETS * n_local // max(n_total, 1)))
    positions = np.unique(np.linspace(0, n_local - 1, take).astype(np.int64)) if take > 0 else []
    local_basis = basis.local_basis
    sample = [local_basis[int(i)] for i in positions]
    gathered = comm.gather(sample, root=0) if comm is not None else [sample]
    fanout = None
    if comm is None or comm.rank == 0:
        dets = [d for part in gathered for d in part]

        def fanout_of(subset):
            return len(hOp.apply_block(ManyBodyState(dict.fromkeys(subset, 1.0)), 0.0)) / len(subset)

        if dets:
            # Strided subsets of the (already strided) sample. A smaller block over-states the
            # fan-out, so bounding the sample errs on the safe side.
            pilot = dets[:: max(1, len(dets) // _ROW_FANOUT_PILOT_DETS)]
            fanout = fanout_of(pilot)
            affordable = max(len(pilot), int(_ROW_FANOUT_MAX_ROWS / max(fanout, 1.0)))
            if len(dets) > len(pilot):
                fanout = fanout_of(dets[:: max(1, -(-len(dets) // affordable))])
    return comm.bcast(fanout, root=0) if comm is not None else fanout


def _row_fanout(basis):
    """The measured row fan-out on ``basis`` (:func:`measure_gf_row_fanout`), or ``None`` to use the
    SrMnO3-measured default."""
    return gf_run_state(basis).row_fanout


def _is_auto_gf(basis):
    """Whether the GF cap is auto: sized at GF entry from the GF path's own memory, not the GS cap."""
    policy = getattr(basis, "cap_policy", None)
    return policy is not None and policy.from_memory and policy.gf is None


def _pin_key(reort):
    """What an auto GF cap is pinned per: the kernel, whose per-determinant cost it was sized for."""
    return bool(reort)


def _pinned_auto_gf_cap(basis, rank_counts, width, reort, resident_bytes):
    """The calculation's auto GF cap for this kernel: sized by its first GF stage, reused after.

    A spectra or RIXS calculation runs several GF stages on one ground-state basis (IPS, PS, XAS,
    each adaptive incoming-energy round), and the resident set grows between them as caches are
    kept -- sizing each stage afresh would run parts of one spectrum at different caps. So the
    first stage of each kernel (reort on or off) pins its number in the basis's :class:`GfRunState` (one per
    consumer of the ground state, see :func:`gf_run_scope`), and later stages of that kernel reuse it. A later
    stage with wider units may not afford the pinned number even on one color spanning every
    rank; it is clamped to what that affords rather than trusted to a guard it may not have.
    Replicated: the sizing is collective and identical on every rank.
    """
    pins = gf_run_state(basis).pins
    key = _pin_key(reort)
    if key not in pins:
        pins[key] = (_auto_gf_cap(basis, rank_counts, width, reort, resident_bytes), resident_bytes)
    cap, pinned_resident = pins[key]
    # The clamp is for width, not for memory drift: it is evaluated against the resident set the
    # pin was taken with, so a grown resident set does not move the calculation's cap.
    all_ranks = basis.comm.size if basis.comm is not None else 1
    return min(cap, _auto_gf_cap(basis, [all_ranks], width, reort, pinned_resident))


def _auto_gf_cap(basis, rank_counts, width, reort, resident_bytes):
    """The largest unit basis the smallest of ``rank_counts`` can afford, with what is resident.

    Applied to every unit of a stage: equal treatment of equivalent blocks does not depend on
    which color a unit landed on, and the ground-state cap -- sized for a different path -- plays
    no part. Collective on ``basis.comm`` (the memory probe); ``rank_counts`` is replicated.
    """
    return min(
        max_unit_dets_within_budget(
            basis.num_spin_orbitals,
            width,
            reort,
            ranks,
            basis.comm,
            safety=_gf_sizing_safety(),
            resident_bytes=resident_bytes,
            row_fanout=_row_fanout(basis),
        )
        for ranks in sorted({int(r) for r in rank_counts})
    )


def _guard_safety():
    """``GS_MEMORY_BUDGET_SAFETY`` (default :data:`DEFAULT_MEMORY_SAFETY`); ``<= 0`` disables."""
    safety = config.GS_MEMORY_BUDGET_SAFETY.get()
    return DEFAULT_MEMORY_SAFETY if safety is None else safety


def _gf_sizing_safety():
    """The safety fraction an auto GF cap is sized with: the guard's, so the cap and the guard
    that polices it agree; the default when the guard is switched off."""
    safety = _guard_safety()
    return safety if safety > 0.0 else DEFAULT_MEMORY_SAFETY


def _gf_memory_budget(available, resident, safety=None):
    """Absolute per-rank RSS budget for the GF units' measured guard, or ``None`` when disabled.

    ``resident + _resident_adjusted_budget(safety, available, resident)``: the very headroom the
    auto GF cap was sized against (floor included), on top of what is resident at GF entry. A
    guard budget of ``safety * (available + resident)`` instead has no floor, so after a heavy
    ground state (``resident >= available`` at the default safety) it would sit at or below the
    resident set and freeze every auto unit at its seeds -- the round-9 failure, on the GF side.
    Pure; the caller samples ``available``/``resident`` collectively. ``safety`` overrides the
    guard's fraction (the frozen-CSR decision's :func:`_gf_csr_memory_budget`); the guard switched
    off returns ``None`` whatever it is.
    """
    guard = _guard_safety()
    if guard <= 0.0:
        return None
    return int(resident + _resident_adjusted_budget(guard if safety is None else safety, available, resident))


def _gf_csr_memory_budget(available, resident):
    """Absolute per-rank RSS budget for the frozen-CSR decision (``GF_CSR_MEMORY_SAFETY``), or
    ``None`` with the guard off. Never below the guard's own budget."""
    guard = _gf_memory_budget(available, resident)
    if guard is None:
        return None
    return max(guard, _gf_memory_budget(available, resident, safety=config.GF_CSR_MEMORY_SAFETY.get()))


def _set_gf_memory_guard(target, basis, budget, csr_budget=None):
    """Put the guard's budget and policy, and the frozen-CSR decision's budget, on ``target`` for
    the kernels; returns what to restore."""
    saved = (
        getattr(target, "gf_memory_budget", None),
        getattr(target, "gf_memory_policy", None),
        getattr(target, "gf_csr_memory_budget", None),
    )
    target.gf_memory_budget = budget
    target.gf_memory_policy = "tighten" if _may_lower_gf_cap(basis) else "warn"
    target.gf_csr_memory_budget = csr_budget
    return saved


def _refresh_unit_budgets(target, color_comm, node_ranks):
    """Re-derive the guard's and the frozen-CSR decision's budgets on ``target`` from memory as it
    is now, before the next unit.

    The stage sizes both once, at GF entry. Between units the resident set ratchets (measured
    +0.3-0.7 GiB per frozen-matrix unit on one SrMnO3 colour, heap ``release_freed_heap`` cannot
    return), and under the queue a colour runs any number of units; the node's free memory moves with
    every other colour on it too. The budgets are absolute shares, ``safety * (available +
    resident)``, so re-sampled they follow the node: a colour whose neighbours grew gets less.

    ``node_ranks`` is the ranks-per-node count of the *full* communicator (a colour counts only its
    own ranks on the node). Collective on ``color_comm`` (one reduction); the cap is untouched.
    Returns ``(available, resident)`` as used.
    """
    available = _node_available_bytes() // max(1, node_ranks)
    resident = resident_set_bytes()
    if color_comm is not None and color_comm.size > 1:
        both = np.array([available, -resident], dtype=np.int64)
        color_comm.Allreduce(MPI.IN_PLACE, both, op=MPI.MIN)
        available, resident = int(both[0]), int(-both[1])
    target.gf_memory_budget = _gf_memory_budget(available, resident)
    target.gf_csr_memory_budget = _gf_csr_memory_budget(available, resident)
    return available, resident


@contextlib.contextmanager
def _restoring_gf_caps(basis, target, saved_guard):
    """Give ``basis`` its cap and ``target`` its memory guard back when the block ends, also with an error."""
    caller_cap = basis.truncation_threshold
    try:
        yield
    finally:
        basis.truncation_threshold = caller_cap
        target.gf_memory_budget, target.gf_memory_policy, target.gf_csr_memory_budget = saved_guard


def _may_lower_gf_cap(basis):
    """Whether memory may size a GF unit below :func:`gf_cap`: not for a cap the user set."""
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
#: The share of the per-rank GF headroom the queue's replicated seeds may take (held, plus one batch in
#: transit) before the split falls back to the static assignment, whose colors each receive only their own units' seeds.
_QUEUE_SEED_HEADROOM_SHARE = 0.25


def run_units_distributed(
    basis: Basis,
    unit_seeds: list[list[ManyBodyState]],
    unit_weights: np.ndarray,
    kernel: Callable,
    verbose: bool = False,
    reduce_fn: Optional[Callable] = None,
    reort=None,
    unit_windows: Optional[list] = None,
    hOp: Optional[ManyBodyOperator] = None,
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
    every color every seed; when that would take more than :data:`_QUEUE_SEED_HEADROOM_SHARE` of the
    per-rank headroom, the run takes the static assignment instead (printed), where each seed goes
    only to the color that runs its unit.

    ``reort`` is the GF reorthogonalization mode the kernel will run with; it only feeds the memory model
    that caps the number of simultaneous colors (each color's unit basis may fill the same
    ``truncation_threshold`` on fewer ranks, so memory bounds the concurrency). ``hOp``, given with
    an auto GF cap, has the memory model priced at this workload's own matvec fan-out
    (:func:`measure_gf_row_fanout`) instead of SrMnO3's.

    A unit that fails on every rank of its color makes every rank raise, once the other colors have finished the
    units they are in; a rank that fails alone raises within seconds, by itself (:func:`_run_group_units`).

    Returns
    -------
    list or None
        On global rank 0 (and on every rank in the serial path): ``results[u]`` = kernel result
        for unit ``u``, or ``True`` when ``reduce_fn`` consumed the results. ``None`` on other
        ranks. The split communicator is freed collectively before returning.
    """
    # Collective on ``basis.comm`` the first time (cached on the communicator after): every rank enters here. The
    # whole calculation's ranks on the node, not a colour's: shared memory is one pool per node.
    node_ranks = 1 if basis.comm is None or basis.comm.size <= 1 else ranks_per_node(basis.comm)
    release_freed_heap()  # what earlier steps have freed must not count as used when the units are sized
    with shared_memory_accounting(node_ranks):
        return _run_units_distributed(
            basis, unit_seeds, unit_weights, kernel, verbose, reduce_fn, reort, unit_windows, hOp
        )


def _run_units_distributed(basis, unit_seeds, unit_weights, kernel, verbose, reduce_fn, reort, unit_windows, hOp):
    """The body of :func:`run_units_distributed`, inside its shared-memory accounting block."""
    n_units = len(unit_seeds)
    if hOp is not None and _is_auto_gf(basis) and _row_fanout(basis) is None:
        # The auto cap is sized below from the sparse path's per-determinant cost, whose largest
        # workload-dependent term is the matvec's fan-out: measured once per GF scope, here, on the
        # ground-state basis, and kept in the scope's run state like the pinned cap.
        gf_run_state(basis).row_fanout = measure_gf_row_fanout(basis, hOp)
    if basis.comm is None or basis.comm.size <= 1:
        # The kernels clone `basis`, so the GF cap has to be on it for the duration.
        saved_guard = (
            getattr(basis, "gf_memory_budget", None),
            getattr(basis, "gf_memory_policy", None),
            getattr(basis, "gf_csr_memory_budget", None),
        )
        resident = resident_set_bytes()
        width = max((len(s) for s in unit_seeds), default=1)
        with _restoring_gf_caps(basis, basis, saved_guard):
            basis.truncation_threshold = (
                _pinned_auto_gf_cap(basis, [1], width, reort, resident) if _is_auto_gf(basis) else gf_cap(basis)
            )
            available = available_bytes_per_rank(basis.comm)
            _set_gf_memory_guard(
                basis,
                basis,
                _gf_memory_budget(available, resident),
                _gf_csr_memory_budget(available, resident),
            )
            line = _describe_gf_cap(basis, basis.truncation_threshold, f"{n_units} units, serial")
            if line is not None:
                print(line, flush=True)
            results = []
            for u in range(n_units):
                _refresh_unit_budgets(basis, None, 1)
                result = kernel(basis, u, unit_seeds[u])
                release_freed_heap()  # see release_freed_heap: the next unit starts from a clean RSS
                if reduce_fn is not None:
                    reduce_fn(u, result)
                else:
                    results.append(result)
            return True if reduce_fn is not None else results

    seed_offsets = np.concatenate(([0], np.cumsum([len(s) for s in unit_seeds]))).astype(int)
    scheduler = _SCHEDULER
    if scheduler not in _SCHEDULERS:
        raise ValueError(f"_SCHEDULER={scheduler!r}; expected one of {_SCHEDULERS}")
    equal_widths = scheduler == "queue"
    # Every color's unit basis inherits the same truncation_threshold, so colors multiply
    # per-rank memory: each rank's share of a capped unit basis is threshold/(ranks/n_colors).
    # Cap the concurrency so a cap-filling unit basis still fits the per-rank budget. The
    # probe is collective on basis.comm; the gates (cap finiteness, unit/rank counts) are
    # replicated, so every rank computes the identical max_colors.
    cap = gf_cap(basis)
    width = max((len(s) for s in unit_seeds), default=1)

    def colors_affording(equal_widths):
        # One rule for every cap: the most colors whose real packing lets each unit afford its floor
        # (the user's cap exactly; for auto, the GS basis size or this kernel's pinned cap).
        if _is_auto_gf(basis):
            return _colors_affording(basis, unit_weights, width, reort, equal_widths=equal_widths)
        if np.isfinite(cap):
            return _colors_affording(basis, unit_weights, width, reort, floor=int(cap), equal_widths=equal_widths)
        return None

    max_colors = colors_affording(equal_widths)
    # The queue lets any color run any unit, so the split sends every color every seed: each rank
    # receives the seed rows divided by its color's rank count, and n_colors times what the static
    # assignment sends. With 68 thermal states on a 2.97M-determinant ground state that took the
    # SrMnO3 GF phase down before its first unit. Past a share of the headroom the seeds go static.
    # Every input is replicated (Allreduced sums and maxima, the replicated packing); rank 0's
    # verdict is broadcast all the same, as the collectives below depend on it.
    # Per-psi global row counts (one fixed-length int64 Allreduce, unconditional): the total prices the held
    # seeds, the largest psi prices a batch -- a psi over the batch budget ships as a batch of its own.
    local_psi_rows = np.array([len(s) for seeds in unit_seeds for s in seeds], dtype=np.int64)
    psi_rows = np.zeros_like(local_psi_rows)
    basis.comm.Allreduce(local_psi_rows, psi_rows, op=MPI.SUM)
    seed_rows = int(psi_rows.sum())
    max_psi_rows = int(psi_rows.max()) if psi_rows.size else 0
    entry_rss = basis.comm.allreduce(resident_set_bytes(), op=MPI.MAX)
    headroom = _resident_adjusted_budget(_gf_sizing_safety(), available_bytes_per_rank(basis.comm), entry_rss)
    _subgroups, procs = _pack_units(
        unit_weights, basis.comm.size, basis.split_threshold, max_colors, equal_widths=equal_widths
    )
    narrowest = basis.comm.size if procs is None else int(min(procs))
    copies = 1 if procs is None or not equal_widths else len(procs)
    seed_transit = _SEED_TRANSIT_BYTES_PER_ROW * seed_rows * copies / basis.comm.size
    if equal_widths and copies > 1:
        # What the queue costs: every colour holds every seed (seed_rows / narrowest rows a rank, ~25 B each once
        # built) and the batched split adds one batch in transit on top. The one-shot exchange used to be
        # priced here (220 B/row of ALL of them), which declined the queue on LMO at 360 MiB against a 275 MiB
        # limit when the held cost was 41 MiB.
        seed_held_queue = _SEED_HELD_BYTES_PER_ROW * seed_rows / narrowest
        seed_batch_queue = min(
            max(_SEED_BATCH_BYTES, _SEED_TRANSIT_BYTES_PER_ROW * max_psi_rows / narrowest),
            _SEED_TRANSIT_BYTES_PER_ROW * seed_rows / narrowest,
        )
        seed_cost_queue = seed_held_queue + seed_batch_queue
        equal_widths = bool(basis.comm.bcast(seed_cost_queue <= _QUEUE_SEED_HEADROOM_SHARE * headroom, root=0))
        if equal_widths:
            seed_transit = seed_batch_queue
        else:
            max_colors = colors_affording(False)
            _subgroups, procs = _pack_units(unit_weights, basis.comm.size, basis.split_threshold, max_colors)
            seed_transit = _SEED_TRANSIT_BYTES_PER_ROW * seed_rows / basis.comm.size
            if basis.comm.rank == 0:
                print(
                    f"GF scheduler: static instead of queue -- the queue sends every color all "
                    f"{seed_rows:,} seed rows: {format_bytes(seed_held_queue)}/rank held plus "
                    f"{format_bytes(seed_batch_queue)} in transit per batch on its narrowest color of "
                    f"{narrowest} rank(s), {format_bytes(seed_cost_queue)} in all, more than "
                    f"{_QUEUE_SEED_HEADROOM_SHARE:g} x the {format_bytes(headroom)} headroom.",
                    flush=True,
                )
    # Printed every time and flushed before the split, so a run killed inside it still leaves these
    # numbers behind (round 12 died here and left none).
    if basis.comm.rank == 0:
        print(
            f"GF split: {n_units} units, {seed_rows:,} seed rows, "
            f"{1 if procs is None else len(procs)} color(s), {'queue' if equal_widths else 'static'}; "
            f"seeds ~{format_bytes(seed_transit)}/rank in transit"
            + (f", ~{format_bytes(seed_held_queue)}/rank held" if equal_widths and copies > 1 else "")
            + f"; resident {format_bytes(entry_rss)}, "
            f"headroom {format_bytes(headroom)}/rank.",
            flush=True,
        )
    # Under the static assignment a color runs only its own units, so each seed goes to that color only.
    psi_items = None if equal_widths else np.repeat(np.arange(n_units), [len(s) for s in unit_seeds])
    (
        unit_indices,
        unit_roots,
        unit_color,
        units_per_color,
        split_basis,
        split_seeds,
    ) = split_basis_and_redistribute_psi(
        basis,
        unit_weights,
        [s for seeds in unit_seeds for s in seeds],
        max_colors,
        equal_widths=equal_widths,
        psi_items=psi_items,
    )
    # `split_basis` inherited the job-wide `cap` verbatim (sized for basis.comm.size ranks),
    # but this color runs on only its own share of them -- the mismatch that let a unit basis
    # grow ~n_colors x too large before the previous round's fix (doc/plans/dc_smo_memory.md,
    # "GF unit memory"). Re-derive the cap this color's own rank count can actually afford and
    # tighten (never loosen) `split_basis`'s cap to it. `max_unit_dets_within_budget` is
    # collective on `basis.comm` (it probes available memory); every input up to here is
    # replicated, so every rank of every color computes the identical bound and calls it
    # unconditionally, whether or not the print below fires.
    #
    # `split_basis` IS `basis` whenever the split collapses to a single color
    # (`basis_split._pack_units` returns `None` subgroups at `n_colors <= 1`, and
    # `split_basis_and_redistribute_psi` then hands the caller's own object back). Writing the
    # unit cap onto it would therefore outlive this call and silently ratchet the caller's cap
    # down -- `spectroscopy.calc_spectroscopy` reuses ONE basis across IPS/PS/XAS/NIXS/RIXS, so each
    # such call would tighten the next spectrum's basis, an order-dependent accuracy loss with
    # no opt-out. The cap is scoped to this GF phase instead: set below, restored by
    # `_restoring_gf_caps` on every path including an exception.
    n_colors = len(units_per_color)
    # Replicated (n_colors comes from the verified-rank-invariant packing): one color has nothing to
    # balance, so it keeps the static loop and needs no counter.
    use_queue = equal_widths and n_colors > 1
    unit_queue = None
    # `_pack_units` apportions ranks to colors proportionally to bin mass with a floor of 1
    # (basis_split.py's largest-remainder step), NOT evenly -- colors genuinely differ in rank
    # count. `split_basis.comm.size` is THIS color's real count (identical across every rank of
    # the color, since `split_basis_and_redistribute_psi` verified the packing is rank-invariant
    # before splitting); using the job-wide mean `basis.comm.size // n_colors` here (as a round-7
    # version of this function did) under-caps the larger colors and over-caps the smaller ones --
    # a round-8 SrMnO3 archive had two colors on 4 ranks while the mean said 5, a 25% miss. The
    # collective memory probe itself stays on `basis.comm` (`available_bytes_per_rank` splits a
    # shared-memory sub-communicator internally; calling it on `split_basis.comm` would blind the
    # ranks-per-node count to the OTHER colors sharing this node, which run simultaneously, and
    # over-estimate the per-rank budget) -- only the `ranks` argument fed to the pure bisection
    # after that probe varies per color.
    ranks_per_color = split_basis.comm.size if split_basis.comm is not None else 1
    if use_queue:
        # Under the queue any color may run any unit, and widths differ by up to one rank, so a
        # per-color cap would truncate the same unit differently depending on where it landed. Every
        # color sizes for the narrowest one instead (replicated: unit_roots is rank-invariant).
        ranks_per_color = int(min(np.diff(unit_roots + [basis.comm.size])))
    # What this rank already holds entering the GF phase (ground-state basis, eigenvectors,
    # stored Hamiltonian, the RSPt/Python floor). MAX over the communicator, because the cap
    # has to hold on the rank that is worst off. Sampled unconditionally, outside the
    # `np.isfinite(cap)` gate: it is the only collective here, and keeping it off a
    # conditional keeps the gate's rank-invariance from mattering (CLAUDE.md -- never gate a
    # collective on state that could differ). Without this the per-unit cap below cannot bind
    # at all; see `max_unit_dets_within_budget`'s `resident_bytes`.
    resident_bytes = basis.comm.allreduce(resident_set_bytes(), op=MPI.MAX)
    # Collective on basis.comm (same function max_unit_dets_within_budget calls below); sampled
    # here, unconditionally, purely to report it -- reconstructing this crash needed inverting
    # the color-count bound to recover a number the process had in hand the whole
    # time (doc/plans/dc_smo_memory.md, "GF unit memory", item 4). Printed once, before any unit
    # runs, alongside the block width and the rank-count spread across colors -- none of which
    # the split print recorded before this round, and round 7's own per-unit reporting never
    # fires when the kill lands inside the first unit.
    available_bytes = available_bytes_per_rank(basis.comm)
    node_ranks = ranks_per_node(basis.comm)  # cached by the call above; per-unit budgets divide by it
    if verbose and basis.comm.rank == 0:
        # Derived from `unit_roots` (already rank-invariant, verified in
        # split_basis_and_redistribute_psi) rather than a fresh collective -- the same
        # arithmetic (`np.diff(unit_roots + [comm.size])`) this round used to reconstruct the
        # crash's rank apportionment from the log alone.
        color_rank_counts = [int(d) for d in np.diff(unit_roots + [basis.comm.size])]
        print(f"New unit roots: {unit_roots}")
        print(f"Units per color: {'taken from a shared queue' if use_queue else units_per_color}")
        print(
            f"Ranks per color: {color_rank_counts} (block width={width}, "
            f"resident={format_bytes(resident_bytes)}, available={format_bytes(available_bytes)}/rank).",
            flush=True,
        )
        print("=" * 80, flush=True)
    guard = _set_gf_memory_guard(
        split_basis,
        basis,
        _gf_memory_budget(available_bytes, resident_bytes),
        _gf_csr_memory_budget(available_bytes, resident_bytes),
    )

    def release():
        """What only all ranks together can free; left to Python's garbage collector it would go rank by rank."""
        if unit_queue is not None:
            unit_queue.free()
        if split_basis.comm != basis.comm:
            split_basis.free_comm()

    with _restoring_gf_caps(basis, split_basis, guard), collective_finally(basis.comm, release):
        # Every color starts from the GF cap, not from the cap `split_basis` inherited from the
        # ground-state basis (which the memory guard may have lowered for the ground state).
        if _is_auto_gf(basis):
            # Replicated (derived from the verified-rank-invariant `unit_roots`), so every rank
            # makes the same collective memory-probe calls.
            rank_counts = [int(d) for d in np.diff(unit_roots + [basis.comm.size])]
            cap = _pinned_auto_gf_cap(basis, rank_counts, width, reort, resident_bytes)
        split_basis.truncation_threshold = cap
        if np.isfinite(cap) and _may_lower_gf_cap(basis) and not _is_auto_gf(basis):
            unit_cap = max_unit_dets_within_budget(
                basis.num_spin_orbitals,
                width,
                reort,
                ranks_per_color,
                basis.comm,
                resident_bytes=resident_bytes,
                row_fanout=_row_fanout(basis),
            )
            split_basis.truncation_threshold = min(float(cap), float(unit_cap))
            if verbose and basis.comm.rank == 0:
                per_rank = estimate_gf_peak_bytes(
                    int(split_basis.truncation_threshold),
                    basis.num_spin_orbitals,
                    width,
                    reort,
                    ranks=ranks_per_color,
                    row_fanout=_row_fanout(basis),
                )
                print(
                    f"{n_colors} simultaneous unit bases (rank 0's own color has "
                    f"{ranks_per_color} rank(s) -- see 'Ranks per color' above for the rest): "
                    f"unit basis capped at {int(split_basis.truncation_threshold):,} determinants "
                    f"(job-wide truncation_threshold={int(cap):,}; predicted per-rank GF peak "
                    f"{format_bytes(per_rank)}).",
                    flush=True,
                )
        if basis.comm.rank == 0:
            color_sizes = [int(d) for d in np.diff(unit_roots + [basis.comm.size])]
            layout = f"{n_units} units on {n_colors} color(s) of {color_sizes} ranks"
            if use_queue:
                layout += ", taken heaviest-first from a shared queue"
            if max_colors is not None:
                _unconstrained, procs = _pack_units(
                    unit_weights, basis.comm.size, basis.split_threshold, None, equal_widths=equal_widths
                )
                n_free = 1 if procs is None else len(procs)
                if n_colors < n_free:
                    layout += f" (memory cut this from {n_free} colors, so each unit can afford its cap)"
            line = _describe_gf_cap(basis, split_basis.truncation_threshold, layout)
            if line is not None:
                print(line, flush=True)
        sub_rank = split_basis.comm.rank if split_basis.comm is not None else 0

        assert split_seeds is not None  # seeds passed in are a (possibly empty) list, never None
        local_results = []
        unit_times = []  # (unit, start, end, passes) seconds from t0, on every rank of the colour
        basis.comm.Barrier()  # a common origin: perf_counter is per process
        t0 = time.perf_counter()

        def run_unit(u):
            _refresh_unit_budgets(split_basis, split_basis.comm, node_ranks)
            started = time.perf_counter() - t0
            local_results.append(kernel(split_basis, u, split_seeds[seed_offsets[u] : seed_offsets[u + 1]]))
            unit_times.append((u, started, time.perf_counter() - t0, _take_unit_passes()))
            release_freed_heap()  # see release_freed_heap: the next unit starts from a clean RSS

        if use_queue:
            # Every color already holds every unit's seeds (the split routes all of them to all
            # colors), so any color can run any unit. Rank 0 hosts the counter; its kernels call
            # work_queue.queue_progress once per block so other colors are not held up.
            dims = unit_sector_dimensions(unit_seeds, unit_windows, basis) if unit_windows is not None else None
            order = queue_order(unit_weights) if dims is None else queue_order(dims, tiebreak=unit_weights)
            # The counter's host must be a color root: as a non-root it would wait in its color's
            # Bcast for a root that waits for its answer. basis_split assigns colors by cumulative
            # rank count and splits with key=rank, so rank 0 is the root of color 0.
            assert basis.comm.rank != 0 or sub_rank == 0, "the queue host (rank 0) is not its color's root"
            # First round without messages: color c takes position c, and the counter starts after
            # them. Fetched, every color's first request waited for rank 0's first poke (rank 0
            # starts its own unit first), and which color got the head of the queue -- the
            # heaviest units -- depended on arrival order.
            n_first = min(n_colors, n_units)
            unit_queue = UnitQueue(basis.comm, n_units, is_client=sub_rank == 0, start=n_first)
            unit_indices = _units_from_queue(
                unit_queue, order, split_basis.comm, unit_color if unit_color < n_first else None
            )
        unit_indices = _run_group_units(unit_indices, run_unit, unit_queue, split_basis.comm, basis.comm)
        if unit_queue is not None:
            counts = np.zeros(n_colors, dtype=np.int64)
            if sub_rank == 0:
                counts[unit_color] = len(unit_indices)
            basis.comm.Allreduce(MPI.IN_PLACE, counts, op=MPI.SUM)
            units_per_color = [int(c) for c in counts]
            # A long wait means rank 0 computed without calling queue_progress: a hook site is missing.
            # Printed every time, so a clean run is told apart from one that never measured.
            longest_wait = basis.comm.allreduce(unit_queue.max_wait, op=MPI.MAX)
            if basis.comm.rank == 0:
                print(
                    f"GF unit queue: units per color {units_per_color}; longest wait for a unit "
                    f"{longest_wait:.2f} s"
                    + (
                        " -- rank 0 ran that long without queue_progress"
                        if longest_wait > _QUEUE_WAIT_REPORT_SECONDS
                        else ""
                    ),
                    flush=True,
                )
        unit_indices_per_color = gather_distributed_results(
            basis.comm, sub_rank, unit_roots, units_per_color, np.array(unit_indices, dtype=np.int64), is_array=True
        )

        # Collective on every rank (a colour with no unit sends nothing); rank 0 prints the summary.
        timing = gather_distributed_results(
            basis.comm, sub_rank, unit_roots, units_per_color, unit_times, is_array=False
        )
        if basis.comm.rank == 0:
            colour_ranks = [int(w) for w in np.diff(list(unit_roots) + [basis.comm.size])]
            if timing:
                print(plain_unit_summary(list(timing)), flush=True)
            for line in format_unit_timing(
                list(timing), units_per_color, verbose=bool(verbose), colour_ranks=colour_ranks
            ):
                print(line, flush=True)

        results = None
        if reduce_fn is None:
            gathered = gather_distributed_results(
                basis.comm, sub_rank, unit_roots, units_per_color, local_results, is_array=False
            )
            if basis.comm.rank == 0:
                results = [None] * n_units
                for i, u in enumerate(unit_indices_per_color):
                    results[int(u)] = gathered[i]
        elif basis.comm.rank == 0:
            # Streaming consume: receive one color's payload at a time (same color order and
            # send/recv pairing as gather_distributed_results), reduce it, drop it.
            offset = 0
            for count, root in zip(units_per_color, unit_roots):
                if count == 0:
                    continue
                payload = local_results if root == 0 else basis.comm.recv(source=root)
                for i in range(count):
                    reduce_fn(int(unit_indices_per_color[offset + i]), payload[i])
                payload = None
                offset += count
            local_results = None
            results = True
        elif sub_rank == 0 and local_results:
            # Root skips `count == 0` colors; an empty send would be taken by a later receive.
            basis.comm.send(local_results, dest=0)
            local_results = None
    return results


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
        f"GF unit timing: makespan {makespan:.1f} s; busy per colour {[f'{x:.0f}%' for x in share]}; "
        f"{rank_seconds:,.0f} rank-s of work, {utilisation:.0f}% utilisation; longest unit "
        f"#{u_long} {longest:.1f} s ({100.0 * longest / makespan if makespan > 0 else 0.0:.0f}% of the makespan) "
        f"on colour {colour_of[records.index((u_long, s_long, e_long))]}"
    ]
    if verbose or any(
        "growth_blocks" in p for p in passes_of
    ):  # a unit's passes are the one thing the summary line cannot show
        lines.extend(
            f"  unit #{u}: colour {colour}, {start:.1f} -> {end:.1f} s ({end - start:.1f} s){_passes_text(passes)}"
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
    for i_tOp, tOp in enumerate(tOps):
        tOp.set_restrictions(excited_restrictions)
        tOp.set_weighted_restrictions(excited_weighted_restrictions)
        res_psis = apply_and_redistribute(tOp, psi_blk, basis, slaterWeightMin, redistribute).to_states()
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
