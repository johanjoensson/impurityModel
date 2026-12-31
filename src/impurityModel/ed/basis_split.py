"""
Adaptive MPI splitting of a :class:`~impurityModel.ed.manybody_basis.Basis`
into per-color sub-communicators, with redistribution of wavefunctions onto
the split bases. `_pack_units` is the pure packing math (color cap, LPT unit
packing, largest-remainder rank apportionment); every rank computes the
identical packing. `split_basis_and_redistribute_psi` is collective over
``basis.comm``: it replicates the basis into every color, and sends each seed
either to every color or, given the unit each seed belongs to, only to the
color that runs that unit. Every row goes straight to the rank that owns it
within the color (`_send_to_colors`).
"""

from itertools import pairwise
from typing import Optional

import numpy as np
from mpi4py import MPI

from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyState, pack_block_fused_cy, unpack_block_fused_cy
from impurityModel.ed.mpi_comm import exchange_rows

#: Queue colour-count bound: no colour may be narrower than this many heaviest units' worth of ranks
#: (the colour count is at most ``floor(sum(w) / (margin * max(w)))``). A queue colour runs whole units,
#: so more colours than ``sum/max`` leaves the heaviest unit on a colour narrower than its fair share:
#: on the LMO logs 18 colours of 13 ranks took 3,128 s against 6-8 colours of 30-40 ranks, 1,490 s
#: (doc/plans/gf_load_balancing.md). The margin absorbs the error of the predicted weights. Tests patch it.
_QUEUE_COLOR_MARGIN = 2.0


def _pack_units(
    weights, comm_size: int, split_threshold: float, max_colors: Optional[int] = None, equal_widths: bool = False
) -> tuple[Optional[list[tuple[int, ...]]], Optional[np.ndarray]]:
    """Pack work units into per-color bins and allocate ranks to each color.

    Pure packing math behind :meth:`Basis.split_basis_and_redistribute_psi` — no MPI,
    so it is unit-testable, and every rank computes the identical packing from the
    (already Allreduced) weights.

    The number of colors is capped by the participation ratio (Σw)²/Σw² — the
    effective number of equally-weighted units — scaled by ``split_threshold``, so a
    few dominant units are not starved of ranks: better to run them on a larger
    sub-communicator (or unified). ``split_threshold=0`` forces a single unified
    communicator; ``=1`` is the legacy max-split for equal weights.

    Units are packed with LPT (Longest Processing Time): the next-heaviest unit goes
    to the currently lightest bin, ties to the lowest bin index. This bounds the
    heaviest bin at 4/3 of the optimal packing and reduces to round-robin dealing on
    uniform weights. Ranks are then apportioned to bins proportionally to bin mass by
    largest remainder, every bin keeping at least one rank.

    Parameters
    ----------
    weights : array_like of float
        Cost weight per unit (identical on every rank).
    comm_size : int
        Number of MPI ranks to distribute over.
    split_threshold : float
        Scale factor on the participation-ratio cap of the number of colors.
    max_colors : int, optional
        Hard cap on the color count: the fewer colors, the more memory each has for its
        units (``gf_units._groups_with_room``).
    equal_widths : bool, optional
        Give every color ``comm_size // n_colors`` ranks (the first ``comm_size % n_colors``
        colors one more) instead of apportioning by bin mass. For a pull queue
        (:mod:`~impurityModel.ed.work_queue`), where any color may run any unit and a
        mass-proportional width would bake the predicted costs back in. The color count and
        the LPT subgroups are the same either way. The color count is also bounded by
        ``floor(sum(w) / (_QUEUE_COLOR_MARGIN * max(w)))``: a queue color narrower than the heaviest
        unit's fair share makes that unit the makespan.

    Returns
    -------
    subgroups : list of tuple of int, or None
        Unit indices assigned to each color; ``None`` when the packing collapses to
        a single color (the caller should not split).
    procs_per_color : ndarray of int, or None
        Ranks per color, each at least 1, summing to ``comm_size``.
    """
    normalized = np.abs(np.asarray(weights, dtype=float))
    total = np.sum(normalized)
    if not np.isfinite(total) or total <= 0.0:
        # A NaN/inf weight silently reorders the argsort below and a zero sum makes the
        # normalization NaN; either way ranks would disagree on the packing. Fail loudly
        # and identically on every rank instead (weights are already Allreduced, so this
        # check is rank-invariant).
        raise ValueError(f"_pack_units: weights must be finite and sum to a positive value, got sum {total}")
    normalized /= total
    n_colors = min(comm_size, len(normalized))
    participation = 1.0 / np.sum(normalized**2)
    n_colors = min(n_colors, max(1, int(np.ceil(participation * split_threshold))))
    if max_colors is not None:
        n_colors = min(n_colors, max(1, max_colors))
    if equal_widths:
        # A queue colour runs whole units: more colours than sum/max (with a margin for the error of the
        # weights) leaves the heaviest unit on a colour narrower than its fair share, and it sets the makespan.
        # max(1.0, .) also turns a NaN margin into 1; the epsilon keeps an exact integer sum/max (93 equal units)
        # from flooring to one colour fewer.
        margin = max(1.0, float(_QUEUE_COLOR_MARGIN))
        n_colors = min(n_colors, max(1, int(np.floor(1.0 / (margin * normalized.max()) + 1e-9))))
    if n_colors <= 1:
        return None, None

    # LPT packing. The first n_colors units land in distinct empty bins, so no bin
    # is ever empty (n_colors <= number of units).
    sorted_idxs = np.argsort(normalized, kind="stable")[::-1]
    subgroups: list[tuple[int, ...]] = [tuple() for _ in range(n_colors)]
    bin_mass = np.zeros(n_colors)
    for u in sorted_idxs:
        c = int(np.argmin(bin_mass))
        subgroups[c] += (int(u),)
        bin_mass[c] += normalized[u]

    if equal_widths:
        procs_per_color = np.full(n_colors, comm_size // n_colors, dtype=int)
        procs_per_color[: comm_size % n_colors] += 1
        return subgroups, procs_per_color

    # Largest-remainder rank apportionment on the bin masses (they sum to 1).
    raw = comm_size * bin_mass
    floors = np.floor(raw).astype(int)
    procs_per_color = np.maximum(floors, 1)
    remainder = comm_size - int(np.sum(procs_per_color))
    if remainder > 0:
        # The floors sum to within n_colors of comm_size, so one pass over the
        # largest fractional parts places every leftover rank.
        order = np.argsort(-(raw - floors), kind="stable")
        procs_per_color[order[:remainder]] += 1
    else:
        # The max(1, .) floors over-allocated: reclaim ranks from the lightest bins
        # that can spare one, so the heaviest bins keep their proportional share.
        order = np.argsort(bin_mass, kind="stable")
        while remainder < 0:
            reclaimed = False
            for c in order:
                if procs_per_color[c] > 1:
                    procs_per_color[c] -= 1
                    remainder += 1
                    reclaimed = True
                    if remainder == 0:
                        break
            assert reclaimed, "rank apportionment failed to converge"
    assert np.sum(procs_per_color) == comm_size
    return subgroups, procs_per_color


#: Peak bytes per seed row a rank holds while a batch is shipped (:func:`_send_to_colors`), the finished rows not
#: counted: the packed rows it sends and receives with the arrays that order them, measured on 1.5M rows of 8-byte keys (67 B).
#: What a finished row takes is ``gf_units._SEED_HELD_BYTES_PER_ROW``.
_SEED_TRANSIT_BYTES_PER_ROW = 80

#: Per-rank transit budget of one batch of seeds in :func:`split_basis_and_redistribute_psi`.
_SEED_BATCH_BYTES = 64 * 2**20


def _seed_batches(total_rows, comm_size: int, budget_bytes: float) -> list[tuple[int, int]]:
    """Consecutive ``(lo, hi)`` ranges of psis whose rows fit ``budget_bytes`` of transit per rank each.

    ``total_rows`` is the replicated global row count of each psi. A batch takes psis until adding the next
    would pass the budget (``rows * _SEED_TRANSIT_BYTES_PER_ROW / comm_size``, where the caller passes the width of
    its narrowest receiving color: every rank of that color receives its share of the rows); a single psi over
    the budget is a batch of its own. Pure and replicated: every rank derives the same ranges. No psis, no batches.
    """
    batches: list[tuple[int, int]] = []
    lo, rows = 0, 0
    for i, n in enumerate(int(r) for r in total_rows):
        if i > lo and (rows + n) * _SEED_TRANSIT_BYTES_PER_ROW / comm_size > budget_bytes:
            batches.append((lo, i))
            lo, rows = i, 0
        rows += n
    if len(total_rows) > lo:
        batches.append((lo, len(total_rows)))
    return batches


def _check_packing(comm, ranks_of_color):
    """Raise on every rank when the ranks do not agree on the packing (collective).

    Every send and receive of the split follows from it. It is computed from replicated inputs, but where that ever
    went wrong some ranks would enter ``comm.Split`` and others not, which hangs. ``None``: a single color.
    """
    n_colors = 1 if ranks_of_color is None else len(ranks_of_color)
    if comm.allreduce(n_colors, op=MPI.MIN) != comm.allreduce(n_colors, op=MPI.MAX):
        raise RuntimeError(
            f"split_basis_and_redistribute_psi: ranks disagree on the unit packing "
            f"(rank {comm.rank} computed {n_colors} color(s)); the _pack_units inputs "
            f"(unit weights / max_colors / split_threshold) are not rank-invariant"
        )
    if ranks_of_color is None:
        return
    lowest, highest = np.empty_like(ranks_of_color), np.empty_like(ranks_of_color)
    comm.Allreduce(ranks_of_color, lowest, op=MPI.MIN)
    comm.Allreduce(ranks_of_color, highest, op=MPI.MAX)
    if not np.array_equal(lowest, highest):
        raise RuntimeError(
            f"split_basis_and_redistribute_psi: ranks disagree on procs_per_color (rank {comm.rank} computed "
            f"{list(ranks_of_color)}; communicator min {list(lowest)}, max {list(highest)})"
        )


def _send_to_colors(comm, blocks, colors_of_block, roots, ranks_of_color, n_words):
    """Send each of ``blocks`` to the colors in ``colors_of_block``, each row to the rank that owns it there.

    Returns this rank's rows of every block, no rows of a block that its color is not sent. Color ``c`` has
    ``ranks_of_color[c]`` ranks from rank ``roots[c]`` on; the blocks have one width and ``n_words`` words per
    determinant. Rows of one determinant from several ranks are summed in the order of the ranks. One exchange,
    **collective on** ``comm``.
    """
    width = blocks[0].width if blocks else 0
    row_bytes = 8 * n_words + 16 * width
    rows, block_of_row, target = [], [], []
    for i, (block, colors) in enumerate(zip(blocks, colors_of_block)):
        for c in colors:
            counts, packed = pack_block_fused_cy(block, int(ranks_of_color[c]), n_words)
            rows.append(packed.reshape(len(block), row_bytes))
            block_of_row.append(np.full(len(block), i, dtype=np.int32))
            target.append(np.repeat(roots[c] + np.arange(len(counts)), counts))
    if rows:
        rows, block_of_row, target = np.concatenate(rows), np.concatenate(block_of_row), np.concatenate(target)
    else:  # an exchange all the same: other ranks may have something to send
        rows = np.empty((0, row_bytes), dtype=np.uint8)
        block_of_row, target = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)
    counts, order = np.bincount(target, minlength=comm.size), np.argsort(target, kind="stable")
    rows, block_of_row = rows[order], block_of_row[order]
    del target, order  # as large as the rest where the determinants are short
    rows, block_of_row = exchange_rows(comm, counts, rows, block_of_row)
    # Back to one stretch per block, its rows in the order they arrived in.
    rows = rows[np.argsort(block_of_row, kind="stable")]
    ends = np.cumsum([0, *np.bincount(block_of_row, minlength=len(blocks))])
    received = []
    for lo, hi in pairwise(ends):
        n_rows = np.array([hi - lo], dtype=np.int64)
        block = unpack_block_fused_cy(1, width, n_rows, rows[lo:hi].reshape(-1), n_words) if hi > lo else None
        received.append(ManyBodyState(width=width) if block is None else block)
    return received


def split_basis_and_redistribute_psi(
    basis,
    priorities: list[float] | np.ndarray,
    psis: Optional[list[ManyBodyState]],
    max_colors: Optional[int] = None,
    equal_widths: bool = False,
    psi_items: Optional[np.ndarray] = None,
    seed_batch_bytes: Optional[float] = None,
) -> tuple[list[int], list[int], int, list[int], Basis, Optional[list[ManyBodyState]]]:
    """Split the basis and redistribute wavefunctions over a split communicator.

    Parameters
    ----------
    priorities : list of float
        The split priority weights for each block.
    psis : list of width-1 ManyBodyState, optional
        The wavefunctions to redistribute, or None.
    max_colors : int, optional
        Hard cap on the number of colors (see :func:`_pack_units`); must be identical
        on every rank of ``basis.comm``.
    equal_widths : bool, optional
        Equal rank counts per color (see :func:`_pack_units`); must be identical on every rank.
    psi_items : array_like of int, optional
        The item (index into ``priorities``) each of ``psis`` belongs to, identical on every rank.
        Each psi then goes only to the color its item is packed into, and comes back empty
        (width 1) on every other color. ``None``: every color receives every psi, which a
        scheduler that lets any color run any item needs, at ``n_colors`` times the memory.
    seed_batch_bytes : float, optional
        Transit budget per rank for one batch of seed psis (:data:`_SEED_BATCH_BYTES` when ``None``);
        identical on every rank. The psis are shipped in batches of whole psis within it.

    Returns
    -------
    indices : list of int
        Representative indices.
    split_roots : list of int
        The roots for the split communicators.
    color : int
        The split communicator color rank.
    items_per_color : list of int
        Number of items assigned to each color group.
    split_basis : Basis
        The new Basis associated with the split communicator.
    psis : list of ManyBodyState, optional
        Redistributed wavefunctions: this rank's rows of each on the split communicator.
    """

    comm = basis.comm
    all_items = list(range(len(priorities)))
    if (not basis.is_distributed) or len(priorities) <= 1:
        return all_items, [0], 0, [len(priorities)], basis, psis
    for p in psis or []:
        if p.width != 1:
            raise ValueError(f"split_basis_and_redistribute_psi: expected width-1 blocks, got width {p.width}")

    subgroups, ranks_of_color = _pack_units(priorities, comm.size, basis.split_threshold, max_colors, equal_widths)
    if ranks_of_color is not None:
        ranks_of_color = np.ascontiguousarray(ranks_of_color)
    _check_packing(comm, ranks_of_color)
    if subgroups is None or ranks_of_color is None:
        # All ranks process every item together.
        return all_items, [0], 0, [len(priorities)], basis, psis

    ends = np.cumsum(ranks_of_color)
    roots = [0, *ends[:-1].tolist()]
    color = int(np.argmax(comm.rank < ends))
    every_color = range(len(roots))
    n_words = basis.chunks_per_state

    # Each color gets the whole basis, every determinant at once on the rank that is to own it there.
    (keys,) = _send_to_colors(comm, [basis.key_block], [every_color], roots, ranks_of_color, n_words)
    split_basis = basis.clone_from_keys(keys, comm=comm.Split(color=color, key=comm.rank))

    if psis is not None:
        colors_of_psi: list = [every_color] * len(psis)
        if psi_items is not None:
            if len(psi_items) != len(psis):
                raise ValueError(f"psi_items has {len(psi_items)} entries for {len(psis)} psis")
            color_of_item = {item: c for c, subgroup in enumerate(subgroups) for item in subgroup}
            colors_of_psi = [[color_of_item[int(item)]] for item in psi_items]
        # In batches of whole psis, one unconditional exchange each: their number follows from the row counts of all
        # ranks together. Shipped in one go, LMO's 22.3M rows of start vectors would need many times what they hold.
        rows = np.array([len(p) for p in psis], dtype=np.int64)
        comm.Allreduce(MPI.IN_PLACE, rows, op=MPI.SUM)
        budget = _SEED_BATCH_BYTES if seed_batch_bytes is None else seed_batch_bytes
        sent = []
        for lo, hi in _seed_batches(rows, int(min(ranks_of_color)), budget):
            sent += _send_to_colors(comm, psis[lo:hi], colors_of_psi[lo:hi], roots, ranks_of_color, n_words)
        psis = sent

    return sorted(subgroups[color]), roots, color, [len(s) for s in subgroups], split_basis, psis
