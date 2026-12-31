"""``H X`` for a block whose determinants are spread over the ranks, by a plan that is made once.

:class:`~impurityModel.ed.ManyBodyUtils.SplitPlan` knows which rows a rank's determinants contribute to, and which rank
owns each. :class:`SplitProduct` adds the exchange: every rank is told once which determinants it will be sent the rows
of, and in what order, and works out once where in its part of the output each goes. After that a product sends
amplitudes only, and the owner of a row adds what it receives without looking anything up.
"""

from itertools import pairwise
from typing import NamedTuple

import numpy as np
from mpi4py import MPI

from impurityModel.ed import config
from impurityModel.ed.ManyBodyUtils import KeyIndex, SplitPlan, add_rows
from impurityModel.ed.mpi_comm import agreed_block_width
from impurityModel.ed.solver_trace import note as _trace_note
from impurityModel.ed.stage_timer import stage

_AMPLITUDE = MPI.C_DOUBLE_COMPLEX
_AMPLITUDE_BYTES = 16

#: Bound on the rows that are sent, and on those received, in one round of a product. They stay allocated between
#: products and count against the memory a growing basis may use; more rounds cost little, as each has its own parts
#: of the plan.
_ROUND_BYTES = 8 << 20


class Buffers:
    """Blocks that are used again by the next product, whose pages then exist already."""

    def __init__(self):
        self._kept = {}

    def block(self, name, rows, width):
        """An uninitialized complex ``(rows, width)`` array, valid until the next request for ``name``."""
        n = rows * width
        if len(self._kept.get(name, ())) < n:
            self._kept[name] = None  # the old one goes before the new one comes
            self._kept[name] = np.empty(n, dtype=complex)
        return self._kept[name][:n].reshape(rows, width) if n else np.empty((rows, width), dtype=complex)

    @property
    def nbytes(self):
        return sum(array.nbytes for array in self._kept.values())


class _Round(NamedTuple):
    """The parts ``[first, last)`` of the plan: how many rows go to every rank and come from it, and from which row of
    the buffers on. This rank's own rows (``own``) stay in the send buffer. The slots are rows of the output."""

    first: int
    last: int
    sent: np.ndarray
    sent_at: np.ndarray
    received: np.ndarray
    received_at: np.ndarray
    own: slice
    own_slots: np.ndarray
    slots: np.ndarray


def _starts(counts):
    return np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)


class SplitProduct:
    """``H X`` for any block ``X`` on one set of determinants. Made by :func:`split_product`.

    Parameters
    ----------
    plan : SplitPlan
        Of this rank's determinants.
    comm : mpi4py communicator or None
        ``None`` for one rank.
    width : int
        The widest block it will be asked for, equal on every rank.
    place : callable
        The row of this rank's output (``int32``) for each of the packed determinants it is given; ``-1`` leaves the
        row out. It is asked once per round, for determinants this rank owns.
    buffers : Buffers
        Where the rows go that are sent and received. A product goes through in rounds, of fewer rows each, when they
        would exceed :data:`_ROUND_BYTES` (or ``GS_MATVEC_EXCHANGE_BYTES``, if less) on some rank.

    Making one, and every product, is **collective**.
    """

    def __init__(self, plan, comm, width, place, buffers):
        self.plan = plan
        self.comm = comm
        self.width = int(width)
        self.buffers = buffers
        sent = plan.counts(0, len(plan))
        rows = int(sent.sum())
        if comm is not None:
            received = np.empty_like(sent)
            comm.Alltoall(sent, received)
            rows = agreed_block_width(comm, self.width, max(rows, int(received.sum())))
        limit = min(config.GS_MATVEC_EXCHANGE_BYTES.get(), _ROUND_BYTES)
        n_rounds = max(1, -(-rows * self.width * _AMPLITUDE_BYTES // limit))
        self.rounds = [self._round(int(first), int(last), place) for first, last in pairwise(plan.cut(n_rounds))]
        #: Rows this rank owns that ``place`` left out.
        self.left_out = sum(int(np.count_nonzero(s < 0)) for r in self.rounds for s in (r.own_slots, r.slots))

    def _round(self, first, last, place):
        plan, comm, words = self.plan, self.comm, self.plan.chunks_per_state
        sent = plan.counts(first, last)
        sent_at = _starts(sent)
        keys = np.empty(int(sent.sum()) * words, dtype=np.uint64)
        plan.keys(first, last, sent_at, keys)
        if comm is None:
            none = np.zeros(1, dtype=np.int64)
            return _Round(first, last, none, none, none, none, slice(None), place(keys), np.zeros(0, dtype=np.int32))
        received = np.empty_like(sent)
        comm.Alltoall(sent, received)
        own = slice(int(sent_at[comm.rank]), int(sent_at[comm.rank] + sent[comm.rank]))
        sent[comm.rank] = received[comm.rank] = 0
        received_at = _starts(received)
        theirs = np.empty(int(received.sum()) * words, dtype=np.uint64)
        comm.Alltoallv(
            [keys, sent * words, sent_at * words, MPI.UINT64_T],
            [theirs, received * words, received_at * words, MPI.UINT64_T],
        )
        own_slots = place(keys[own.start * words : own.stop * words])
        return _Round(first, last, sent, sent_at, received, received_at, own, own_slots, place(theirs))

    def __call__(self, X, out):
        """Overwrite ``out`` with this rank's rows of ``H X``. ``X`` has a row for each of the plan's determinants, in
        the order the plan was given them."""
        p = X.shape[1]
        if self.comm is not None:
            agreed_block_width(self.comm, p)
        if p > self.width:
            raise ValueError(f"made for blocks of up to {self.width} columns, not {p}")
        out[...] = 0.0
        for r in self.rounds:
            mine = self.buffers.block("sent", len(r.own_slots) + int(r.sent.sum()), p)
            with stage("split_sum"):
                self.plan.product(X, r.first, r.last, r.sent_at, mine)
            if self.comm is not None:
                theirs = self.buffers.block("received", len(r.slots), p)
                with stage("split_wire"):
                    self.comm.Alltoallv(
                        [mine, r.sent * p, r.sent_at * p, _AMPLITUDE],
                        [theirs, r.received * p, r.received_at * p, _AMPLITUDE],
                    )
                with stage("split_add"):
                    add_rows(r.slots, theirs, out)
            with stage("split_add"):
                add_rows(r.own_slots, mine[r.own], out)

    @property
    def nbytes(self):
        """Bytes this rank holds, the buffers not included."""
        return self.plan.nbytes + sum(r.slots.nbytes + r.own_slots.nbytes for r in self.rounds)


def split_product(op, keys, chunks_per_state, comm, width, place, buffers, window):
    """The :class:`SplitProduct` of ``op`` inside ``window`` on this rank's determinants ``keys`` (packed ``uint64``
    words), or ``None`` on every rank when the operator, or some rank's determinants, are not for :class:`SplitPlan`.
    Every rank raises when one has no memory left for its plan. **Collective**."""
    plan, error = None, None
    try:
        plan = SplitPlan(op, keys, chunks_per_state, 1 if comm is None else comm.size, None, window)
    except (ValueError, MemoryError) as e:
        error = e
    worst = 0 if error is None else 2 if isinstance(error, MemoryError) else 1
    if comm is not None:
        worst = comm.allreduce(worst, op=MPI.MAX)
    if worst == 2:
        raise error if isinstance(error, MemoryError) else MemoryError("another rank has no memory left for its plan")
    if worst == 1:
        _trace_note("split_plan_refused", why=str(error or ""))
        return None
    return SplitProduct(plan, comm, width, place, buffers)


def rows_reached(op, keys, chunks_per_state, comm, width, first=(), *, window):
    """The determinants ``op`` reaches from others, and the product with their amplitudes: ``(index, product)``.

    Parameters
    ----------
    op : ManyBodyOperator
    keys : np.ndarray
        This rank's determinants, packed.
    chunks_per_state : int
    comm : mpi4py communicator or None
    width : int
        The widest block of amplitudes the product will be asked for, equal on every rank.
    first : np.ndarray, optional
        Determinants of this rank that get the first rows, reached or not.
    window : OccupationWindow or None
        Which determinants ``op`` may reach.

    Returns
    -------
    index : KeyIndex
        The row of every determinant this rank owns: those of ``first``, then the others.
    product : SplitProduct
        ``product(X, out)`` overwrites ``out``, which has a row for each determinant of ``index``, with ``op X``. Row
        ``i`` of ``X`` belongs to the ``i``-th of ``keys``.

    ``None`` on every rank when the operator or some rank's determinants are not for :class:`SplitPlan`.
    **Collective**, and so is every product.
    """
    index = KeyIndex(chunks_per_state)
    if len(first):
        index.add(first)
    product = split_product(
        op, keys, chunks_per_state, comm, width, lambda rows: index.add(rows).astype(np.int32), Buffers(), window
    )
    return None if product is None else (index, product)
