"""The discovered-key matrix: ``H`` restricted to everything a unit has discovered, built incrementally.

``K`` is every determinant that the H-image of an admitted determinant has reached (hash-owned:
``routing_hash() % size``, owners never move); ``P`` is the admitted subset. This rank holds the
**columns of its admitted determinants** (``P_local``, the *P slots*) over **rows for all of K**
(the *K slots*, append-only per rank). A column is the complete restricted image ``H|D>`` at
``cutoff = 0``, stored once when ``D`` is admitted (:meth:`grow`). So ``M V`` for ``V`` on ``P`` is
exactly ``H V`` inside the unit's restrictions: rows in ``P`` are the Lanczos step, rows in
``F = K \\ P`` are the frontier amplitudes an admission decision reads.

**Row partition differs from column partition.** Entries store their row as
``owner << 32 | slot`` (int64). The matvec scatters through a per-call ``base[owner]`` table
(``mpi_comm.MatvecExchangePlan``'s send/self buffer offsets), so no row index is ever rewritten and
nothing is renumbered when ``K`` grows. ``rows="all"`` returns the ``K`` rows; ``rows="P"`` returns
only the rows that are in ``P`` (the frozen recurrence's ``P H P``), translated through a per-epoch
table of every rank's ``K -> P slot`` map.

**Elements.** ``H`` has few different couplings (56 to 138,000 in the materials measured, for any number of
determinants), so an element is its row (4 bytes, or 8 on huge bases) and the number of its value in a table of the
different ones (:class:`~impurityModel.ed.SparseScatter.ValueTable`): 2 bytes, or 4 in the segments that have a number
beyond 65,535. The diagonal is different for every determinant and has an array of its own.

**Reading instead of sending** (``MATVEC_DIRECT_READS``, on by default; ``rows="P"`` only). ``P H P`` is Hermitian, so
row ``j`` of the product is ``sum_i conj(H_ij) x_i`` over the stored column ``j``: a rank computes its own rows from
its own columns, given ``x``. The ranks of a node hold one copy of ``x`` together
(:class:`~impurityModel.ed.node_shared.NodeSharedVector`) and no partial sum is ever sent. While the frontier is
stored, the entries of each column with a row in ``P`` are moved to its front once per epoch, with a 4-byte note of
where each one reads, so that the product never walks over the others. The rows of ``K`` outside ``P`` have no column
to read, so ``rows="all"`` never reads.

**The operator instead of the columns** (``MATVEC_APPLY_PLAN``, on by default; ``rows="all"`` only). While the frontier
is stored, a product over all of ``K`` is ``H x`` itself, so it can come from the operator: from a plan of what ``H``
does to the determinants of ``P``, made once per epoch (:class:`~impurityModel.ed.split_product.SplitProduct`). Each
rank sums what its determinants contribute to a row before it sends that row, and sends no others; the stored columns
send a partial sum for every row of ``K``, reached or not. A matrix made with ``plan_width`` does not even store the
columns while it grows: the plan says which determinants they reach, and they are built once, when the growth is over
(:meth:`DistributedSparseMatrix.drop_frontier`) or something else asks for them.

**Collective contract.** :meth:`grow`, :meth:`drop_columns`, :meth:`compact_p_slots`,
:meth:`exchange_plan`, :meth:`matvec` and :meth:`to_scipy` are called on every rank, in the same
order, each with its own (possibly empty) arguments. The first three advance ``epoch``, which
invalidates the cached cross-rank tables; only a matrix whose ranks all made the same calls has
matching epochs.

``comm`` is ``None`` (or of size 1) for a matrix on one rank.
"""

import copy

import numpy as np
import scipy.sparse as sps
from mpi4py import MPI

from impurityModel.ed import config, memory_estimate
from impurityModel.ed.ManyBodyUtils import (
    KeyIndex,
    ManyBodyState,
    SplitPlan,
    packed_owners,
)
from impurityModel.ed.mpi_comm import MatvecExchangePlan, agreed_block_width, routed_index_lookup
from impurityModel.ed.node_shared import NodeSharedVector
from impurityModel.ed.packed_keys import PackedKeys
from impurityModel.ed.solver_trace import note as _trace_note
from impurityModel.ed.SparseScatter import (
    MOST_SHORT_NUMBERS,
    ValueTable,
    gather_discovered,
    place_columns,
    scatter_discovered,
    split_discovered,
)
from impurityModel.ed.split_product import Buffers, split_product
from impurityModel.ed.stage_timer import stage
from impurityModel.ed.work_queue import queue_progress

#: Matrix elements per collective key lookup in :meth:`DistributedSparseMatrix.grow`.
_GROW_BATCH = memory_estimate.MATRIX_BATCH_ELEMENTS

#: Determinants whose diagonal elements :meth:`DistributedSparseMatrix.k_diagonal` works out at once.
_DIAGONAL_BATCH = 1 << 16

#: Determinants in the first plan a matrix builds columns from, which shows how many elements a column has.
_FIRST_PLAN = 256

_SLOT_MASK = (1 << 32) - 1

#: How far the stored ``P H P`` may be from Hermitian, relative to the size of the products it is tested with, for a
#: product that reads (:meth:`DistributedSparseMatrix._stored_hermitian`). Rounding leaves about 1e-16.
_HERMITIAN_TOL = 1e-13

#: Rows a vector may have to be read: ``split_discovered`` numbers them in int32.
_MAX_READ_ROWS = 1 << 31

#: Kets between two answers to the GF unit queue while a column batch is built (``work_queue.queue_progress``): a
#: build runs for minutes with no Lanczos block in it, and the rank hosting the queue must still serve the other
#: colours' fetches.
_QUEUE_POKE_KETS = 4096


def _no_columns(packed):
    """``columns`` of :meth:`DistributedSparseMatrix._images` when there are none."""
    return np.zeros(1, dtype=np.int64), packed, np.zeros(0, dtype=complex)


def _in_batches(indptr):
    """``(e0, e1, columns)``: the entries of a segment about :data:`_GROW_BATCH` at a time, and the column of each."""
    for e0 in range(0, int(indptr[-1]), _GROW_BATCH):
        e1 = min(e0 + _GROW_BATCH, int(indptr[-1]))
        yield e0, e1, np.searchsorted(indptr, np.arange(e0, e1, dtype=np.int64), side="right") - 1


class _Layout:
    """What one matvec needs: the exchange plan (``None`` on one rank) and the row-index tables. With ``reads`` the
    product reads its input instead: from ``vector``, the node's shared copy, or on one rank (``None``) from the
    input itself; ``inside`` names the stored entries it reads (``None``: all of them)."""

    __slots__ = (
        "base",
        "epoch",
        "goff",
        "inside",
        "n_rows",
        "plan",
        "ptab",
        "reads",
        "rows",
        "send_rows",
        "use_ptab",
        "vector",
    )

    def __init__(self, rows, plan, base, goff, ptab, n_rows, epoch, use_ptab, reads=False, vector=None, inside=None):
        self.rows = rows
        self.reads = reads
        self.vector = vector
        self.inside = inside
        self.plan = plan
        self.base = base
        self.goff = goff
        self.ptab = ptab
        self.use_ptab = use_ptab
        self.n_rows = n_rows
        self.send_rows = 0 if plan is None else plan.total_send_rows
        self.epoch = epoch


class DistributedSparseMatrix:
    """See the module docstring.

    Parameters
    ----------
    hop : ManyBodyOperator
        The operator whose images are the columns. Its restrictions (and weighted restrictions)
        are applied at emission, so the stored image is the restricted one.
    chunks_per_state : int
        ``uint64`` words per determinant key.
    comm : mpi4py communicator, optional
        ``None`` (or size 1) for one rank.
    batch : int
        Matrix elements per collective key lookup in :meth:`grow`.
    keep_frontier : bool
        ``False`` stores only the rows that are in ``K`` when a column is built and never adds the rows an
        image reaches to ``K``: ``K = P`` and the matrix is ``P H P`` (build it in one :meth:`grow` /
        :meth:`build_columns`; a row admitted later is missing from the columns built before it).
    keep : KeyFilter, optional
        A filter that rules out image rows as they are generated (``keep_frontier=False`` builds: most rows outside
        the basis are never produced). It must admit every determinant of ``P``; the stored elements are
        bit-identical to the unfiltered build's.
    plan_width : int
        Not 0: the matrix may grow without storing its columns (``MATVEC_APPLY_PLAN``), and its products have blocks of
        up to this many columns. For a caller that needs only ``rows="all"`` products while the basis grows, and whose
        memory guard adds :attr:`pending_bytes` to what it measures: the columns are built when something else asks
        for them.
    window : OccupationWindow or None
        Which determinants ``hop`` may reach (``None``: all). It is asked for so that nobody forgets it.
    """

    def __init__(
        self,
        hop=None,
        chunks_per_state=0,
        comm=None,
        batch=_GROW_BATCH,
        keep_frontier=True,
        keep=None,
        plan_width=0,
        *,
        window,
    ):
        self.hop = hop
        self.window = window
        self._keyless = False
        self._shape = None
        self.cps = int(chunks_per_state)
        self.comm = comm if comm is not None and comm.size > 1 else None
        self.rank = 0 if self.comm is None else self.comm.rank
        self.size = 1 if self.comm is None else self.comm.size
        self._batch = int(batch)
        self.keep_frontier = bool(keep_frontier)
        self._keep = keep
        # Entries store their row as int32 ``owner << slot_bits | slot`` while every slot fits, else as
        # int64 ``owner << 32 | slot``; a segment's dtype says which.
        self._slot_bits = 31 - (self.size - 1).bit_length()
        # K: a determinant's slot is its number in the index, and keeps it.
        self._index = KeyIndex(self.cps) if self.cps else None
        self._sorted = None  # what sorted_k returned
        self._k_pslot = np.zeros(0, dtype=np.int64)  # K slot -> P slot, -1 outside P
        self._k_diag = np.zeros(0, dtype=complex)  # <D|H|D> of the K slots computed so far (see k_diagonal)
        # P columns without their diagonal: segments (col_begin, indptr, packed rows, value numbers), one per batch.
        self._segments = []
        self._diag = np.zeros(0, dtype=complex)  # the diagonal element of every P slot's column, 0 where none is stored
        self._table = ValueTable()
        self._values = self._table.values()
        self._alive = np.zeros(16, dtype=np.int8)
        self._p_kslot = np.zeros(0, dtype=np.int64)  # P slot -> K slot of the column's own key
        self.epoch = 0
        self.n_applied = 0  # hop applications, one per admitted key (tests count it)
        self._images_per_plan = _FIRST_PLAN  # determinants to plan the images of at once: about ``batch`` elements
        self._tables = None
        self._flags = None
        self._segment_owner_cache = {}
        self._node_memory = None  # where the node's copy of x goes; kept between layouts, freed with the matrix
        self._reads_checked = (-1, False)  # (epoch, whether a rows="P" product may read its input)
        self._inside = None  # split_discovered's list for this epoch, made by the first layout that reads
        self._split = None  # this epoch's SplitProduct, made by the first rows="all" product that uses one
        self._split_refused = False  # this operator is not for a SplitPlan
        self._buffers = Buffers()
        self._plan_width = int(plan_width)
        #: No column of ``P`` is stored (yet): all of them are or none, the same on every rank.
        self.columns_pending = self._plan_width > 0 and self.keep_frontier and bool(config.MATVEC_APPLY_PLAN.get())

    # -- sizes ----------------------------------------------------------------------------------

    @property
    def n_k_local(self):
        return int(self._k_pslot.shape[0])

    @property
    def n_p_local(self):
        """P slots, dead ones included until :meth:`compact_p_slots`."""
        return int(self._p_kslot.shape[0])

    @property
    def n_alive_local(self):
        return int(self._alive[: self.n_p_local].sum())

    @property
    def nnz(self):
        """Elements stored on this rank: none while :attr:`columns_pending`."""
        return int(sum(len(packed) for _, _, packed, _ in self._segments) + np.count_nonzero(self._diag))

    @property
    def nbytes(self):
        """Bytes this rank holds. What the first reading product adds (at most 4 per stored element, and this rank's
        share of the node's copy of the input) counts once it exists."""
        seg = sum(ip.nbytes + pk.nbytes + numbers.nbytes for _, ip, pk, numbers in self._segments)
        return int(
            seg
            + self._diag.nbytes
            + self._table.nbytes
            + self._values.nbytes
            + (self._index.nbytes if self._index is not None else 0)
            + (self._sorted[0].memory_bytes() + self._sorted[1].nbytes if self._sorted is not None else 0)
            + self._k_pslot.nbytes
            + self._k_diag.nbytes
            + self._p_kslot.nbytes
            + self._alive.nbytes
            + (self._tables[1][3].nbytes if self._tables is not None else 0)
            + (self._node_memory.n_bytes // self._node_memory.ranks if self._node_memory is not None else 0)
            + sum(row_ptr.nbytes + where.nbytes for row_ptr, where in self._inside or ())
            + (self._split.nbytes if self._split is not None else 0)
            + self._buffers.nbytes
        )

    @property
    def pending_bytes(self):
        """How much more this rank may hold once the columns are stored (:attr:`columns_pending`): all elements the plan
        knows of, less the plan itself, which goes first. Rank-local."""
        if self._split is None or not self.columns_pending:
            return 0
        columns = memory_estimate.stored_columns_bytes(self.n_p_local, self._split.plan.n_elements)
        return max(0, columns - self._split.nbytes - self._buffers.nbytes)

    def p_nnz(self):
        """Stored entries that are an operator element: live column, row in ``P`` (``nnz`` also counts the frontier
        rows of a ``keep_frontier`` matrix and the columns of dropped slots). **Collective** on a table-cache miss."""
        self.store_columns()
        _rc, _cc, goff, ptab, use_ptab = self._gather_tables("P")
        if not use_ptab:
            return self.nnz
        alive = self.alive()
        return sum(
            int(np.count_nonzero((ptab[goff[owners] + slots] >= 0) & alive[columns]))
            for columns, owners, slots, _values in self._elements()
        )

    def _elements(self):
        """``(columns, owners, slots, values)`` of the stored elements, dead columns included: a batch at a time, those
        on the diagonal last."""
        values = self._values_now()
        for c0, indptr, packed, numbers in self._segments:
            for e0, e1, columns in _in_batches(indptr):
                yield c0 + columns, *self._decode(packed[e0:e1]), values[numbers[e0:e1]]
        columns = np.flatnonzero(self._diag)
        yield columns, np.full(len(columns), self.rank), self._p_kslot[columns], self._diag[columns]

    def _values_now(self):
        """The value behind every number."""
        if len(self._values) != len(self._table):
            self._values = self._table.values()
        return self._values

    @property
    def dtype(self):
        return np.dtype(complex)

    def alive(self):
        """Boolean view over the P slots: is the column in use."""
        return self._alive[: self.n_p_local].astype(bool)

    # -- the K store ------------------------------------------------------------------------------

    def _slots_of_packed(self, buf, append=True):
        """K slot of every determinant packed in ``buf`` (``uint64`` chunks). One that is not in ``K`` gets the next
        slot (``append=False``: ``-1``)."""
        buf = np.ascontiguousarray(buf, dtype=np.uint64)
        if not append:
            return self._index.find(buf)
        slots = self._index.add(buf)
        new = len(self._index) - self.n_k_local
        if new:
            self._k_pslot = np.concatenate((self._k_pslot, np.full(new, -1, dtype=np.int64)))
        return slots

    def _lookup(self, keys, append=True):
        """Packed ``owner << 32 | slot`` of every determinant in ``keys`` (``uint64`` chunks, flat), appending the new
        ones to their owner's K store (``append=False``: ``-1`` for one that is not in ``K``). Collective."""

        def resolve(buf):
            slots = self._slots_of_packed(buf, append)
            return np.where(slots >= 0, (np.int64(self.rank) << 32) | np.maximum(slots, 0), -1)

        if self.comm is None:
            return resolve(keys)
        return routed_index_lookup(keys, self.cps, resolve, self.comm)

    def key_slots(self, keys):
        """K slot of each local ``key`` (this rank owns them all), ``-1`` for one not in K. Not collective."""
        self._need_keys("key_slots")
        return self._index.find(PackedKeys.of(keys, self.cps).flat)

    def p_slots(self, keys):
        """P slot of each local ``key``, ``-1`` for one not in P. Not collective."""
        kslots = self.key_slots(keys)
        found = kslots >= 0
        out = np.full(len(kslots), -1, dtype=np.int64)
        out[found] = self._k_pslot[kslots[found]]
        return out

    def slots_of(self, state):
        """K slot of each determinant of the :class:`ManyBodyState` ``state``, ``-1`` for one not in K. Rank-local."""
        self._need_keys("slots_of")
        return self._index.find(state.packed_keys(self.cps))

    def _packed_keys(self, kslots):
        """The determinants at K slots ``kslots``, packed."""
        return self._index.take(np.ascontiguousarray(kslots, dtype=np.int64))

    def keys_of(self, kslots):
        """The determinants at K slots ``kslots`` (:class:`~impurityModel.ed.packed_keys.PackedKeys`)."""
        self._need_keys("keys_of")
        return PackedKeys(self._packed_keys(kslots).reshape(-1, max(self.cps, 1)))

    def sorted_k(self):
        """``(keys, slots)``: the determinants of ``K`` in key order, as a :class:`ManyBodyState` without columns, and
        the K slot of each. Kept until ``K`` changes. Rank-local."""
        self._need_keys("sorted_k")
        if self._sorted is None or len(self._sorted[1]) != self.n_k_local:
            self._sorted = None
            self._sorted = self._in_key_order(np.arange(self.n_k_local))
        return self._sorted

    def _in_key_order(self, kslots):
        """The determinants at ``kslots`` (no two alike) as a width-0 :class:`ManyBodyState`, and ``order``: row ``i``
        is the one at ``kslots[order[i]]``."""
        keys, rows = ManyBodyState.from_packed_keys(self._packed_keys(kslots), self.cps)
        order = np.empty(len(rows), dtype=np.int64)
        order[rows] = np.arange(len(rows), dtype=np.int64)
        return keys, order

    def p_keys(self):
        """The determinant of every P slot, in slot order (dead slots included)."""
        self._need_keys("p_keys")
        return self.keys_of(self._p_kslot)

    def k_to_p_slot(self):
        """Copy of the K slot -> P slot map (``-1`` outside P)."""
        return self._k_pslot.copy()

    def p_to_k_slot(self):
        """Copy of the P slot -> K slot map."""
        return self._p_kslot.copy()

    # -- growth ---------------------------------------------------------------------------------

    def _need_keys(self, what):
        if self._keyless:
            raise TypeError(f"{what} needs determinant keys; this matrix was built from scipy/dense data")

    def _new_kslots(self, keys):
        """The K slots of the determinants of ``keys`` that are not in ``P``, in ascending key order. One that is new
        to ``K`` is registered there."""
        flat = PackedKeys.of(keys, self.cps).flat
        if self.size > 1 and np.any(packed_owners(flat, self.cps, self.size) != self.rank):
            raise ValueError("this takes determinants the rank owns")
        if not len(flat):
            return np.zeros(0, dtype=np.int64)
        in_order, _rows = ManyBodyState.from_packed_keys(flat, self.cps)
        kslots = self._slots_of_packed(in_order.packed_keys(self.cps))
        return kslots[self._k_pslot[kslots] < 0]

    def _images(self, kslots):
        """The operator applied to the first ``n`` determinants of ``kslots``, one after the other: about ``batch``
        matrix elements.

        Returns ``(n, keys, columns)``: the packed determinants to look up, and a function that takes where each is
        (packed ``owner << 32 | slot``, ``-1``: left out) and gives the columns as ``(indptr, packed, values)``."""
        unit = ManyBodyState()
        sizes, keys, values = [0], [np.zeros(0, dtype=np.uint64)], [np.zeros(0, dtype=complex)]
        elements = 0
        for i in range(len(kslots)):
            if elements >= self._batch:
                break
            if i % _QUEUE_POKE_KETS == 0:
                queue_progress()  # see _QUEUE_POKE_KETS
                some = self.keys_of(kslots[i : i + _QUEUE_POKE_KETS])  # objects for these only
            key = some[i % _QUEUE_POKE_KETS]
            unit[key] = 1.0
            image = self.hop.apply_block(unit, 0.0, self._keep, self.window)
            unit.erase(key)
            sizes.append(len(image))
            if len(image):
                keys.append(image.packed_keys(self.cps))
                values.append(np.asarray(image)[:, 0].copy())
            elements += len(image)
        n = len(sizes) - 1
        indptr, values = np.cumsum(sizes, dtype=np.int64), np.concatenate(values)

        def columns(packed):
            hit = packed >= 0
            if hit.all():
                return indptr, packed, values
            kept = np.concatenate(([0], np.cumsum(hit)))
            return kept[indptr], packed[hit], values[hit]

        return n, np.concatenate(keys), columns

    def _planned_images(self, kslots):
        """:meth:`_images` by a :class:`~impurityModel.ed.ManyBodyUtils.SplitPlan` of the first ``n`` determinants of
        ``kslots``: one that several of them reach is looked up once. ``None``: it is not for this operator."""
        n = min(len(kslots), self._images_per_plan)
        queue_progress()  # see _QUEUE_POKE_KETS
        try:
            plan = SplitPlan(self.hop, self._packed_keys(kslots[:n]), self.cps, self.size, self._keep, self.window)
        except ValueError as refusal:
            _trace_note("split_plan_refused", why=str(refusal))
            return None
        if n:
            self._images_per_plan = max(1, self._batch * n // max(plan.n_elements, 1))
        rows = plan.counts(0, len(plan))
        keys = np.empty(int(rows.sum()) * self.cps, dtype=np.uint64)
        plan.keys(0, len(plan), np.cumsum(rows) - rows, keys)
        return n, keys, plan.columns

    def _batches(self, kslots):
        """Apply the operator to each of the determinants at ``kslots`` and look the images up, a batch of about
        ``batch`` matrix elements at a time. Yields ``(batch_kslots, indptr, packed, values)``. **Collective**: every
        rank runs the same number of batches, a rank with nothing left enters each one empty, and every rank raises
        when one has no memory left to apply the operator."""
        done, planned = 0, config.MATVEC_APPLY_PLAN.get()
        while True:
            error = None
            try:
                images = self._planned_images(kslots[done:]) if planned else None
                planned = images is not None  # refused once: that will not change
                n, keys, columns = images or self._images(kslots[done:])
            except MemoryError as e:  # the other ranks are on their way to the exchange and hear of it after that
                error, n, keys, columns = e, 0, np.empty(0, dtype=np.uint64), _no_columns
            self.n_applied += n
            packed = self._lookup(keys, append=self.keep_frontier)
            yield kslots[done : done + n], *columns(packed)
            done += n
            state = 2 if error is not None else int(done < len(kslots))  # no memory, or something left, or nothing
            if self.size > 1:
                state = self.comm.allreduce(state, op=MPI.MAX)
            if state == 2:
                raise error if error is not None else MemoryError("another rank has no memory left for its columns")
            if not state:
                break

    def grow(self, keys):
        """Admit ``keys`` (determinants this rank owns) to ``P``: store each one's complete image as a
        column and (``keep_frontier``) add every key the images reach to ``K``. A key already in ``P`` is
        skipped, one that was dropped is re-admitted as a new column. Returns the P slots of the keys
        admitted, in the order of their columns (ascending key order). While :attr:`columns_pending` the plan of the
        products to come is made instead of the columns, and says what they reach. **Collective**."""
        self._need_keys("grow")
        self._split = None  # stale after this: its memory goes before the new columns come
        admitted = []
        with stage("grow"):
            kslots = self._new_kslots(keys)
            if self.columns_pending:
                admitted = self._append_slots(kslots)
                self._new_epoch()
                if self._operator_product(self._plan_width) is None:  # which has added what the images reach to K
                    self.store_columns()
                return np.asarray(admitted, dtype=np.int64)
            for batch in self._batches(kslots):
                admitted.extend(self._append_columns(*batch))
        self._new_epoch()
        return np.asarray(admitted, dtype=np.int64)

    def admit_keys(self, keys):
        """Admit ``keys`` to ``P`` **without** applying the operator: the columns are empty until
        :meth:`build_columns`. Returns the new P slots. Not collective in
        itself, but advances the epoch: every rank calls it, each with its own keys."""
        self._need_keys("admit_keys")
        kslots = self._new_kslots(keys)
        empty = np.zeros(len(kslots) + 1, dtype=np.int64)
        out = self._append_columns(kslots, empty, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=complex))
        self._new_epoch()
        return np.asarray(out, dtype=np.int64)

    def sort_p_slots(self):
        """Renumber the P slots in the sorted order of their determinants (every slot live). Returns ``order`` with
        ``order[i]`` the old slot now numbered ``i`` (``q = q[order]`` carries a dense block over). The K slots
        stay. The matvec's memory access follows the numbering: rows that ``H`` connects are neighbours in key
        order, so the sorted numbering is the cache-friendly one (the basis' own). **Collective** (epoch)."""
        if not self.alive().all():
            raise ValueError("sort_p_slots needs every P slot live (compact_p_slots first)")
        _keys, order = self._in_key_order(self._p_kslot)
        self._diag = self._diag[order]
        if self._segments:
            self._permute_columns(order)
        self._p_kslot = self._p_kslot[order]
        self._k_pslot[self._p_kslot] = np.arange(len(order), dtype=np.int64)
        self._new_epoch()
        return order

    def _permute_columns(self, order):
        """Reorder the built columns so that new column ``i`` is old column ``order[i]``, as one segment. Peak: the
        stored columns twice."""
        n = self.n_p_local
        counts = np.zeros(n, dtype=np.int64)
        for c0, indptr, _packed, _numbers in self._segments:
            counts[c0 : c0 + len(indptr) - 1] = np.diff(indptr)
        new_ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts[order], out=new_ptr[1:])
        first = np.empty(n, dtype=np.int64)  # where the entries of each old column go
        first[order] = new_ptr[:-1]
        # A narrow segment merged with a wide one is widened: rows of the two do not even decode alike.
        wide = any(packed.dtype != np.int32 for _, _, packed, _ in self._segments)
        number = np.result_type(*(numbers.dtype for _, _, _, numbers in self._segments))
        rows = np.empty(new_ptr[-1], dtype=np.int64 if wide else np.int32)
        numbers = np.empty(new_ptr[-1], dtype=number)
        self._segment_owner_cache = {}
        segments, self._segments = self._segments, []
        for c0, indptr, packed, old in segments:
            place_columns(
                indptr, self._as_width(packed, wide), old.astype(number, copy=False), first[c0:], rows, numbers
            )
        self._segments = [(0, new_ptr, rows, numbers)]

    def set_p_keys(self, keys):
        """Make ``P`` exactly ``keys`` (the determinants this rank owns): drop the columns of the keys that left,
        admit and build the columns of the new ones, and renumber the P slots in key order, so that a vector in
        the order of ``keys`` (sorted) is a block of this matrix. Keeps ``K``: a dropped key's row stays and a
        column built earlier keeps the rows of keys admitted later. **Collective**: every rank calls it, each with
        its own keys. Returns ``(added, dropped)`` counts on this rank."""
        self._need_keys("set_p_keys")
        keys = PackedKeys.of(keys, self.cps)
        pslots = self.p_slots(keys)
        new = keys.take(pslots < 0)
        keep = np.zeros(self.n_p_local, dtype=bool)
        keep[pslots[pslots >= 0]] = True
        gone = np.flatnonzero(self.alive() & ~keep)
        self.drop_columns(gone)
        self.grow(new)
        self.compact_p_slots()
        self.sort_p_slots()
        return len(new), len(gone)

    def build_columns(self):
        """Apply the operator to every live P column (in slot order) and store the images, replacing the
        columns :meth:`admit_keys` left empty. Rows outside ``K`` are dropped when ``keep_frontier`` is off
        (``K = P``: the ``P H P`` matrix). **Collective.**"""
        self._need_keys("build_columns")
        if not self.alive().all():
            raise ValueError("build_columns needs every P slot live (compact_p_slots first)")
        self._build_columns()

    def store_columns(self):
        """Build the columns of a matrix that has grown without (:attr:`columns_pending`); otherwise nothing happens.
        Everything that reads them on all ranks calls this itself. **Collective.**"""
        if self.columns_pending:
            self._split = None  # its memory goes first
            self._build_columns()

    def _need_columns(self, what):
        if self.columns_pending:
            raise RuntimeError(
                f"{what} reads the stored columns, and this matrix has grown without: store_columns() first"
            )

    def _build_columns(self):
        self.columns_pending = False
        self._segments = []
        self._segment_owner_cache = {}
        col_begin = 0
        with stage("build_columns"):
            for batch in self._batches(self._p_kslot):
                self._store(col_begin, *batch)
                col_begin += len(batch[0])
        self._new_epoch()

    def _store(self, col_begin, kslots, indptr, packed, elements):
        """Store the columns from P slot ``col_begin`` on, whose determinants are at ``kslots``."""
        if not len(kslots):
            return
        own = (np.int64(self.rank) << 32) | kslots
        indptr, packed, numbers, diagonal = self._table.split_off(indptr, packed, elements, own)
        self._diag[col_begin : col_begin + len(kslots)] = diagonal
        # Copies either way: what split_off returns are views of arrays with room for more.
        numbers = numbers.astype(np.uint16 if numbers.max(initial=0) < MOST_SHORT_NUMBERS else np.uint32)
        self._segments.append((col_begin, indptr, self._compact(packed), numbers))

    def plus(self, rows, block):
        """This matrix plus a small one: ``block[i, j]`` is added to the element in the row and the column of the
        determinants ``rows[i]`` and ``rows[j]`` of ``P``, which are numbered over all ranks.

        The result is for products only. It shares what it can with this matrix, stored columns without an added element
        among it, so it has to be done with before this matrix changes. **Collective**, with the same arguments on every
        rank."""
        self.store_columns()
        rows, block = np.asarray(rows, dtype=np.int64), np.asarray(block, dtype=complex)
        first, n = self.col_offset, self.n_p_local
        mine = np.flatnonzero((rows >= first) & (rows < first + n))
        mine = mine[np.argsort(rows[mine])]
        own = (np.int64(self.rank) << 32) | self._p_kslot
        packed = np.full(len(rows), -1, dtype=np.int64)
        packed[mine] = own[rows[mine] - first]
        if self.comm is not None:
            self.comm.Allreduce(MPI.IN_PLACE, packed, op=MPI.MAX)
        column, row = np.nonzero(block[:, mine].T)
        indptr = np.zeros(n + 1, dtype=np.int64)
        indptr[1 + rows[mine] - first] = np.bincount(column, minlength=len(mine))
        out = copy.copy(self)
        out._keyless = True
        out._table = self._table.copy()
        added = out._table.split_off(np.cumsum(indptr), packed[row], block[row, mine[column]], own)
        out._diag = self._diag + added[3]
        out._segments = [out._with_added(segment, *added[:3]) for segment in self._segments]
        out._segment_owner_cache = dict(self._segment_owner_cache)
        out._buffers = Buffers()
        out._new_epoch()
        return out

    def _with_added(self, segment, indptr, packed, numbers):
        """``segment`` with the entries of ``(indptr, packed, numbers)``, which describe all columns, behind its own."""
        c0, own_ptr, own_packed, own_numbers = segment
        n = len(own_ptr) - 1
        entries = slice(indptr[c0], indptr[c0 + n])
        if entries.start == entries.stop:
            return segment
        indptr = indptr[c0 : c0 + n + 1] - entries.start
        packed, numbers = self._compact(packed[entries]), numbers[entries]
        wide = np.int64 in (packed.dtype, own_packed.dtype)
        number = np.uint16 if own_numbers.dtype == np.uint16 and numbers.max() < MOST_SHORT_NUMBERS else np.uint32
        both = own_ptr + indptr
        out_packed = np.empty(both[n], dtype=np.int64 if wide else np.int32)
        out_numbers = np.empty(both[n], dtype=number)
        for ptr, entry, value, begin in (
            (own_ptr, own_packed, own_numbers, both[:n]),
            (indptr, packed, numbers, both[:n] + np.diff(own_ptr)),
        ):
            place_columns(
                ptr, self._as_width(entry, wide), value.astype(number, copy=False), begin, out_packed, out_numbers
            )
        return c0, both, out_packed, out_numbers

    def _compact(self, packed):
        """``packed`` (int64 ``owner << 32 | slot``) as int32 ``owner << slot_bits | slot`` when every slot fits."""
        packed = np.ascontiguousarray(packed, dtype=np.int64)
        if not len(packed):
            return packed.astype(np.int32)
        if self._slot_bits >= 1 and int((packed & _SLOT_MASK).max()) < (1 << self._slot_bits):
            return ((packed >> 32 << self._slot_bits) | (packed & _SLOT_MASK)).astype(np.int32)
        return packed.copy()

    def _as_width(self, packed, wide):
        """``packed`` re-encoded in the wide layout (``owner << 32 | slot``, int64) when ``wide``, else unchanged."""
        if not wide or packed.dtype != np.int32:
            return packed
        owner, slot = self._decode(packed)
        return (owner << 32) | slot

    def _decode(self, packed):
        """``(owner, slot)`` of a segment's entries, whichever width it is stored in."""
        if packed.dtype == np.int32:
            wide = packed.astype(np.int64)
            return wide >> self._slot_bits, wide & ((1 << self._slot_bits) - 1)
        return packed >> 32, packed & _SLOT_MASK

    def _append_columns(self, kslots, indptr, packed, elements):
        col_begin = self.n_p_local
        pslots = self._append_slots(kslots)
        self._store(col_begin, kslots, indptr, packed, elements)
        return pslots

    def _append_slots(self, kslots):
        """Give the determinants at ``kslots`` the next P slots, which are returned."""
        n = len(kslots)
        if n == 0:
            return []
        col_begin = self.n_p_local
        if col_begin + n > self._alive.shape[0]:
            grown = np.zeros(max(2 * self._alive.shape[0], col_begin + n), dtype=np.int8)
            grown[:col_begin] = self._alive[:col_begin]
            self._alive = grown
        self._alive[col_begin : col_begin + n] = 1
        self._p_kslot = np.concatenate((self._p_kslot, kslots))
        self._diag = np.concatenate((self._diag, np.zeros(n, dtype=complex)))
        pslots = col_begin + np.arange(n, dtype=np.int64)
        self._k_pslot[kslots] = pslots
        return pslots.tolist()

    def drop_columns(self, pslots):
        """Remove the columns at ``pslots`` from ``P``: the column is dead (skipped by the matvec) and
        its determinant stays in ``K``. The P slot stays allocated until :meth:`compact_p_slots`.
        **Collective** in the sense of the epoch: every rank calls it, with its own (possibly empty)
        slots."""
        pslots = np.asarray(pslots, dtype=np.int64)
        if pslots.size:
            live = self._alive[pslots].astype(bool)
            pslots = pslots[live]
            self._alive[pslots] = 0
            self._k_pslot[self._p_kslot[pslots]] = -1
        self._new_epoch()

    def compact_p_slots(self):
        """Drop the dead P slots for good and renumber the live ones in order. Returns the old P slots
        that were kept (``q = q[keep]`` carries a dense block over). **Collective** (epoch)."""
        alive = self.alive()
        keep = np.flatnonzero(alive)
        segments = []
        col_begin = 0
        for c0, indptr, packed, numbers in self._segments:
            n = len(indptr) - 1
            seg_alive = alive[c0 : c0 + n]
            n_keep = int(seg_alive.sum())
            if n_keep == 0:
                continue
            counts = np.diff(indptr)
            if n_keep == n:
                new = (col_begin, indptr, packed, numbers)
            else:
                entry = np.repeat(seg_alive, counts)
                new_ptr = np.zeros(n_keep + 1, dtype=np.int64)
                np.cumsum(counts[seg_alive], out=new_ptr[1:])
                new = (col_begin, new_ptr, packed[entry], numbers[entry])
            segments.append(new)
            col_begin += n_keep
        self._segments = segments
        self._segment_owner_cache = {}
        self._p_kslot = self._p_kslot[keep]
        self._diag = self._diag[keep]
        self._k_pslot[:] = -1
        self._k_pslot[self._p_kslot] = np.arange(len(keep), dtype=np.int64)
        self._alive = np.ones(max(16, len(keep)), dtype=np.int8)
        self._new_epoch()
        return keep

    def drop_frontier(self):
        """Drop every K row outside ``P`` for good: ``K`` becomes ``P``, K slot ``i`` is P slot ``i``, and the stored
        entries keep only their rows in ``P``, rewritten to P slots. A ``rows="P"`` matvec then scatters only the
        entries it keeps, with no translation through the global K -> P table, which it otherwise read once per
        stored entry, frontier entries included (SMO removal units, ``|K|/|P|`` ~ 3.6: 64% of a restart block).
        ``rows="all"`` returns the P rows from here on, and the matrix is ``P H P`` (``keep_frontier`` is off).

        Needs every P slot live on every rank; otherwise nothing changes and ``False`` is returned (replicated).
        The P slots, and so every dense block over them, are unchanged. A matrix that has grown without its columns
        builds them here, with their rows in ``P`` only. **Collective** (epoch)."""
        self._need_keys("drop_frontier")
        all_live = np.array([bool(self.alive().all())], dtype=np.int64)
        if self.comm is not None:
            self.comm.Allreduce(MPI.IN_PLACE, all_live, op=MPI.MIN)
        if not all_live[0]:
            return False
        if not self.columns_pending:
            self._leave_out_the_frontier()
        n_p = self.n_p_local
        index = KeyIndex(self.cps)
        index.add(self._packed_keys(self._p_kslot))  # K slot = P slot
        self._index, self._sorted = index, None
        if len(self._k_diag) == self.n_k_local:
            k_diag = np.array(self._k_diag[self._p_kslot])
            k_diag.flags.writeable = False
            self._k_diag = k_diag
        else:
            self._k_diag = np.zeros(0, dtype=complex)  # recomputed on the next k_diagonal()
        self._p_kslot = np.arange(n_p, dtype=np.int64)
        self._k_pslot = np.arange(n_p, dtype=np.int64)
        self.keep_frontier = False
        self._segment_owner_cache = {}
        self._flags = None
        self._new_epoch()
        if self.columns_pending:  # K is P by now, so only the rows in P are stored
            self._buffers = Buffers()
            self._build_columns()
        return True

    def _leave_out_the_frontier(self):
        """Keep of the stored columns only the rows in ``P``, as P slots. **Collective**."""
        _rc, _cc, goff, ptab, use_ptab = self._gather_tables("P")
        self._inside = None
        if use_ptab:
            # One segment at a time, its entries in batches: the transient is a batch's decode, not the matrix twice.
            for i, (c0, indptr, packed, numbers) in enumerate(self._segments):
                n = len(indptr) - 1
                if not len(packed):
                    continue
                kept_packed, kept_numbers, counts = [], [], np.zeros(n, dtype=np.int64)
                for e0, e1, col in _in_batches(indptr):
                    owner, slot = self._decode(packed[e0:e1])
                    new = ptab[goff[owner] + slot]
                    keep = new >= 0
                    counts += np.bincount(col[keep], minlength=n)
                    kept_packed.append((owner[keep] << 32) | new[keep])
                    kept_numbers.append(numbers[e0:e1][keep])
                new_ptr = np.zeros(n + 1, dtype=np.int64)
                np.cumsum(counts, out=new_ptr[1:])
                self._segments[i] = (
                    c0,
                    new_ptr,
                    self._compact(np.concatenate(kept_packed)),
                    np.concatenate(kept_numbers),
                )

    # -- the exchange layout ------------------------------------------------------------------------

    def _new_epoch(self):
        """The columns or their numbering changed: what was derived from the old ones is stale, and freed here."""
        self.epoch += 1
        self._tables = None
        self._inside = None
        self._split = None

    def _gather_tables(self, rows):
        """``(row_counts, col_counts, goff, ptab, use_ptab)`` for ``rows``; cached per ``(rows, epoch)``. Collective
        on a cache miss, and a miss is rank-invariant because the epoch is."""
        if rows not in ("all", "P"):
            raise ValueError(f"rows must be 'all' or 'P', got {rows!r}")
        if self._tables is not None and self._tables[0] == (rows, self.epoch):
            return self._tables[1]
        n_k, n_p = self.n_k_local, self.n_p_local
        # Identity (K row i is P slot i, nothing outside P, nothing dead) is decided on this rank's own map and
        # agreed with one Allreduce, so the global-length K -> P table is gathered only when a rank needs it.
        local_identity = bool(np.array_equal(self._k_pslot, np.arange(n_k, dtype=np.int64))) and n_k == n_p
        if self.comm is None:
            tables = (
                np.array([n_k if rows == "all" else n_p], dtype=np.int64),
                np.array([n_p], dtype=np.int64),
                np.zeros(1, dtype=np.int64),
                self._k_pslot if rows == "P" and not local_identity else np.zeros(0, dtype=np.int64),
                rows == "P" and not local_identity,
            )
        else:
            comm = self.comm
            counts = np.empty((comm.size, 2), dtype=np.int64)
            comm.Allgather(np.array([n_k, n_p], dtype=np.int64), counts)
            col_counts = counts[:, 1].copy()
            row_counts = (counts[:, 0] if rows == "all" else counts[:, 1]).copy()
            goff = np.concatenate(([0], np.cumsum(counts[:, 0])[:-1])).astype(np.int64)
            ptab = np.zeros(0, dtype=np.int64)
            use_ptab = False
            if rows == "P":
                identity = np.array([local_identity], dtype=np.int64)
                comm.Allreduce(MPI.IN_PLACE, identity, op=MPI.MIN)
                use_ptab = not identity[0]
                if use_ptab:
                    ptab = np.empty(int(counts[:, 0].sum()), dtype=np.int64)
                    comm.Allgatherv(self._k_pslot, [ptab, counts[:, 0].copy(), goff, MPI.INT64_T])
            tables = (row_counts, col_counts, goff, ptab, use_ptab)
        self._tables = ((rows, self.epoch), tables)
        return tables

    def _owner_flags(self, rows, goff, ptab, use_ptab):
        """Which ranks own a row some live column reaches; cached per ``(rows, epoch)``."""
        if self._flags is not None and self._flags[0] == (rows, self.epoch):
            return self._flags[1]
        present = self._reached_owners(goff, ptab, use_ptab)
        self._flags = ((rows, self.epoch), present)
        return present

    def _reached_owners(self, goff, ptab, use_ptab):
        present = np.zeros(self.size, dtype=bool)
        if use_ptab:
            # Depends on the K -> P table, which changes with the epoch: nothing to reuse (and no replaced
            # segment's cache entry is kept alive through a frozen phase).
            self._segment_owner_cache = {}
            for _, indptr, packed, _ in self._segments:
                for e0, e1, _columns in _in_batches(indptr):
                    owners, slots = self._decode(packed[e0:e1])
                    present[owners[ptab[goff[owners] + slots] >= 0]] = True
            return present
        # Every K row counts: a segment's owners never change once it is built, so each is decoded once and every
        # later epoch (one per ``grow``) only decodes the segments added since (measured: 35 of 75 s of NiO unit 3's
        # growth when this was recomputed over the whole matrix each epoch).
        cache = {}
        for _, indptr, packed, _ in self._segments:
            if not len(packed):
                continue
            hit = self._segment_owner_cache.get(id(packed))
            if hit is None or hit[0] is not packed:
                flags = np.zeros(self.size, dtype=bool)
                for e0, e1, _columns in _in_batches(indptr):
                    flags[self._decode(packed[e0:e1])[0]] = True
                hit = (packed, flags)
            cache[id(packed)] = hit
            present |= hit[1]
        self._segment_owner_cache = cache  # drops the segments a compaction replaced
        return present

    def exchange_plan(self, width, site="sparse_matrix", rows="P"):
        """The layout for blocks up to ``width`` columns wide returning ``rows`` (``"P"``, the default: the P
        rows, an operator's own; ``"all"``: every K row). **Collective** (three tiny collectives, plus the table
        gather when the epoch changed); build one per kernel call. ``site`` labels the trace note."""
        self.store_columns()
        with stage("plan_tables"):
            row_counts, col_counts, goff, ptab, use_ptab = self._gather_tables(rows)
        if rows == "P" and config.MATVEC_DIRECT_READS.get():
            layout = self._reading_layout(width, site, col_counts, goff, ptab, use_ptab)
            if layout is not None:
                return layout
        if self.comm is None:
            return _Layout(
                rows, None, np.zeros(1, dtype=np.int64), goff, ptab, int(row_counts[0]), self.epoch, use_ptab
            )
        with stage("plan_flags"):
            flags = self._owner_flags(rows, goff, ptab, use_ptab)
        with stage("plan_build"):
            plan = MatvecExchangePlan(
                self.comm,
                col_counts,
                flags,
                int(width),
                config.GS_MATVEC_EXCHANGE_BYTES.get(),
                row_counts=row_counts,
            )
        base = np.full(self.size, -1, dtype=np.int64)
        for i, dest in enumerate(plan.destinations):
            base[dest] = int(plan.send_row_offsets[i])
        base[self.rank] = plan.total_send_rows
        _trace_note("matvec_exchange", site=site, **plan.describe())
        return _Layout(rows, plan, base, goff, ptab, int(row_counts[self.rank]), self.epoch, use_ptab)

    def _reading_layout(self, width, site, counts, goff, ptab, use_ptab):
        """The layout of a ``rows="P"`` product that reads its input, or ``None`` when it has to be scattered: no
        memory to share, or a stored matrix that is not Hermitian (:meth:`_stored_hermitian`). The same answer on
        every rank. **Collective**."""
        checked, usable = self._reads_checked
        if (checked == self.epoch and not usable) or int(counts.sum()) > _MAX_READ_ROWS:
            return None
        vector = None
        if self.comm is not None:
            agreed_block_width(self.comm, int(width))
            vector = NodeSharedVector(
                self.comm, counts, width, config.GS_MATVEC_EXCHANGE_BYTES.get(), memory=self._node_memory
            )
            self._node_memory = vector.memory
            if vector.memory is None:
                self._reads_checked = (self.epoch, False)
                return None
        if use_ptab and self._inside is None:
            start = np.zeros(1, dtype=np.int64) if vector is None else vector.start
            with stage("split_columns"):
                self._inside = split_discovered(self._segments, start, goff, ptab, self._slot_bits)
        n_rows = self.n_p_local
        layout = _Layout("P", None, None, goff, ptab, n_rows, self.epoch, use_ptab, True, vector, self._inside)
        if checked != self.epoch:
            with stage("reads_check"):
                usable = self._stored_hermitian(layout)
            self._reads_checked = (self.epoch, usable)
            if not usable:
                self._node_memory = None
                self._inside = None
                _trace_note("matvec_reads_refused", site=site)
                return None
        rounds = 1 if vector is None else len(vector.rounds(width))
        _trace_note("matvec_reads", site=site, rounds=rounds)
        return layout

    def _stored_hermitian(self, layout):
        """Whether the stored ``P H P`` is Hermitian, which reading relies on: it multiplies by the conjugate of column
        ``j`` where row ``j`` is meant. The operator is Hermitian, but the stored columns need not be: a determinant
        of ``P`` outside the operator's restrictions has a column and no row, and without the frontier a column
        lacks the rows of determinants admitted after it. Tested on the product itself with random vectors ``U``:
        ``U^H (M U)`` is Hermitian for every ``U`` only if ``M`` is. The tolerance is relative to ``|U| |M U|``, so in
        a basis of ``N`` determinants one lone element below about ``N * _HERMITIAN_TOL`` times ``H`` passes. The cases
        above are far from that: they miss every coupling of a determinant. One product. **Collective**, replicated."""
        probe = np.random.default_rng((71, self.rank)).standard_normal((self.n_p_local, 4)).view(complex)
        image = self._read_product(probe, layout, np.empty_like(probe), False)
        sums = np.empty((3, 2), dtype=complex)
        sums[:2] = probe.conj().T @ image
        sums[2] = np.vdot(probe, probe), np.vdot(image, image)
        if self.comm is not None:
            self.comm.Allreduce(MPI.IN_PLACE, sums, op=MPI.SUM)
        gram = sums[:2]
        size = np.sqrt(sums[2, 0].real * sums[2, 1].real)
        hermitian = bool(np.abs(gram - gram.conj().T).max() <= _HERMITIAN_TOL * size)
        return hermitian if self.comm is None else self.comm.allreduce(hermitian, op=MPI.LAND)

    # -- the matvec -------------------------------------------------------------------------------

    def matvec(self, X, rows="all", plan=None, out=None, squared=False):
        """``Y = M X`` (see :meth:`_matvec`); ``squared=True`` applies ``|M|**2`` entrywise instead (the second
        moment of every row's coupling, which the importance probe's first-order self-energy sums)."""
        with stage("matvec_P" if rows == "P" else "matvec_all"):
            return self._matvec(X, rows, plan, out, squared)

    def _values_of(self, squared):
        """``(values, diagonal)`` of the matrix, or of the one with every element's squared size."""
        values = self._values_now()
        if not squared:
            return values, self._diag
        return tuple((v.real**2 + v.imag**2).astype(complex) for v in (values, self._diag))

    def _matvec(self, X, rows, plan, out, squared=False):
        """``Y = M X`` for a block ``X`` on the P slots, shape ``(n_p_local, p)``. Returns this rank's
        rows: ``(n_k_local, p)`` for ``rows="all"``, ``(n_p_local, p)`` for ``rows="P"``. ``plan`` is
        :meth:`exchange_plan`'s layout of a width at least ``p`` and the same ``rows``. **Collective**."""
        X = np.ascontiguousarray(X, dtype=complex)
        if X.ndim != 2 or X.shape[0] != self.n_p_local:
            raise ValueError(f"block has {X.shape} rows, the matrix has {self.n_p_local} P slots")
        p = X.shape[1]
        if rows == "P":
            self._split, self._buffers = None, Buffers()  # the basis has stopped growing
        elif plan is None and not squared:
            product = self._operator_product(p)
            if product is not None:
                if out is None:
                    out = np.empty((self.n_k_local, p), dtype=complex)
                alive = self.alive()
                product(X if alive.all() else X[alive], out)
                return out
        self.store_columns()
        if plan is None:
            with stage("plan_P" if rows == "P" else "plan_all"):
                plan = self.exchange_plan(p, "block_apply", rows=rows)
        if plan.rows != rows or plan.epoch != self.epoch:
            raise ValueError("the layout is stale or was built for other rows")
        if out is None:
            out = np.empty((plan.n_rows, p), dtype=complex)
        if plan.reads:
            return self._read_product(X, plan, out, squared)
        alive = self._alive[: self.n_p_local]
        values, diagonal = self._values_of(squared)
        own = self._p_kslot if rows == "all" else np.arange(self.n_p_local, dtype=np.int64)
        if plan.plan is None:
            out[...] = 0.0
            scatter_discovered(
                self._segments,
                values,
                diagonal,
                own,
                alive,
                X,
                0,
                p,
                plan.base,
                plan.goff,
                plan.ptab,
                plan.use_ptab,
                0,
                np.empty((0, p), dtype=complex),
                out,
                self._slot_bits,
            )
            return out
        ex = plan.plan
        for c0, c1 in ex.column_rounds(p):
            wc = c1 - c0
            send_view = ex.send_buffer(wc)
            self_view = ex.self_slot(wc)
            send_view[...] = 0.0
            self_view[...] = 0.0
            with stage("scatter_P" if rows == "P" else "scatter_all"):
                scatter_discovered(
                    self._segments,
                    values,
                    diagonal,
                    own,
                    alive,
                    X,
                    c0,
                    wc,
                    plan.base,
                    plan.goff,
                    plan.ptab,
                    plan.use_ptab,
                    plan.send_rows,
                    send_view,
                    self_view,
                    self._slot_bits,
                )
            with stage("exchange"):
                ex.exchange(wc)
                ex.accumulate(out[:, c0:c1], wc)
        return out

    def _operator_product(self, width):
        """The :class:`~impurityModel.ed.split_product.SplitProduct` over the live columns, for blocks of ``width``
        columns; ``None`` when the stored columns have to do: it is not for this operator, or reaches a determinant
        that no stored column does (one that reaches it first adds it to ``K`` while no column is stored). Made once
        per epoch. The same answer on every rank. **Collective**."""
        if not (config.MATVEC_APPLY_PLAN.get() and self.keep_frontier) or self._keyless or self._split_refused:
            return None
        if self._split is None or self._split.width < width:
            self._split = None
            with stage("split_plan"):
                self._split = split_product(
                    self.hop,
                    self._packed_keys(self._p_kslot[self.alive()]),
                    self.cps,
                    self.comm,
                    width,
                    lambda rows: self._slots_of_packed(rows, append=self.columns_pending).astype(np.int32),
                    self._buffers,
                    self.window,
                )
            if self._split is not None and self._agreed_any(self._split.left_out):
                _trace_note("split_plan_refused", why=f"{self._split.left_out} rows outside K")
                self._split = None
            self._split_refused = self._split is None
        return self._split

    def _agreed_any(self, here):
        """Whether ``here`` holds on any rank. **Collective**."""
        return bool(here) if self.comm is None else self.comm.allreduce(bool(here), op=MPI.LOR)

    def _read_product(self, X, plan, out, squared):
        """The ``rows="P"`` product by reading (see the module docstring). ``out`` is overwritten and returned."""
        alive = self._alive[: self.n_p_local]
        if sum(len(indptr) - 1 for _, indptr, _, _ in self._segments) < self.n_p_local:
            out[...] = 0.0  # the kernel writes the rows of stored columns only

        values, diagonal = self._values_of(squared)

        def gather(x, start, c0):
            with stage("gather_P"):
                gather_discovered(
                    self._segments,
                    values,
                    diagonal,
                    plan.inside,
                    alive,
                    x,
                    start,
                    int(start[self.rank]),
                    out,
                    c0,
                    self._slot_bits,
                )

        if plan.vector is None:
            gather(X, np.zeros(1, dtype=np.int64), 0)
            return out
        for c0, c1 in plan.vector.rounds(X.shape[1]):
            with stage("share"):
                x = plan.vector.share(X[:, c0:c1])
            gather(x, plan.vector.start, c0)
            with stage("share"):
                plan.vector.done()
        return out

    # -- the sparse-operator contract (what the eigensolvers and the array kernels read) ------------

    @property
    def is_distributed(self):
        return self.comm is not None

    @property
    def shape(self):
        """``(N, n_p_local)``: the P rows over all ranks and this rank's columns. ``N`` is a cached **collective**
        on a distributed matrix (rank-invariant: it follows the epoch)."""
        if self._shape is not None:
            return self._shape
        row_counts = self._gather_tables("P")[0]
        return (int(row_counts.sum()), self.n_p_local)

    @property
    def col_offset(self):
        """Global index of this rank's first P column (rank-contiguous numbering). Collective on a cache miss."""
        return self.row_offset("P")

    def apply(self, X, plan=None, out=None):
        """``Y = M X`` on the P rows (``X`` and ``Y`` are ``(n_p_local, p)``): the operator's own matvec."""
        return self.matvec(X, rows="P", plan=plan, out=out)

    def diagonal(self):
        """The stored diagonal entry of every P column, ``(n_p_local,)`` complex (0 for a dead or empty column):
        the entry whose row is the column's own determinant. Rank-local."""
        self._need_columns("diagonal")
        return np.where(self.alive(), self._diag, 0.0)

    def k_diagonal(self):
        """``<D|H|D>`` of every determinant of ``K``, ``(n_k_local,)`` complex in K-slot order, from the operator
        (a stored column holds it only for the P columns). Rank-local. The array is the matrix's own cache: read-only,
        and replaced (not resized) when ``K`` grows."""
        self._need_keys("k_diagonal")
        n = self.n_k_local
        if n > len(self._k_diag):
            # K slots are append-only and a determinant's diagonal never changes: only the slots appended since the
            # last call are computed (the growth rule asks at every scored decision; all of K each time was a quarter
            # of the growth's wall time on SMO).
            m = len(self._k_diag)
            diag = np.empty(n, dtype=complex)
            diag[:m] = self._k_diag
            for begin in range(m, n, _DIAGONAL_BATCH):  # a determinant takes several times its element on the way
                slots = np.arange(begin, min(begin + _DIAGONAL_BATCH, n))
                new, order = self._in_key_order(slots)
                diag[slots[order]] = self.hop.diagonal(new, self.window)
            diag.flags.writeable = False
            self._k_diag = diag
        return self._k_diag

    def toarray(self):
        """Dense ``(N, N)`` with this rank's columns filled and every other column zero: summed over the ranks it
        is the whole operator. **Collective** (the row tables) on a distributed matrix."""
        local = self.to_scipy("P").toarray()
        n = local.shape[0]
        out = np.zeros((n, n), dtype=complex)
        off = self.col_offset
        out[:, off : off + local.shape[1]] = local
        return out

    @classmethod
    def from_scipy(cls, mat, comm=None, col_offset=0):
        """A keyless matrix from a scipy sparse ``(N, n_local)``: this rank's columns, rows numbered globally and
        rank-contiguously (rank ``r`` owns rows ``[offset_r, offset_r + n_local_r)``, the ranks' ``n_local``
        counted in rank order). ``K = P``, ``slot = row - offset``; :meth:`grow` and the key accessors refuse.
        **Collective** on a distributed ``comm`` (the column counts), nothing otherwise. ``col_offset`` is
        accepted for the old signature and checked against the counted offset."""
        csc = sps.csc_array(mat)
        csc.sort_indices()
        n_rows, n_cols = csc.shape
        self = cls(None, 0, comm, window=None)
        if self.comm is None:
            counts = np.array([n_cols], dtype=np.int64)
        else:
            counts = np.empty(self.size, dtype=np.int64)
            self.comm.Allgather(np.array([n_cols], dtype=np.int64), counts)
        offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        if n_rows != int(offsets[-1]):
            raise ValueError(f"{n_rows} rows but the ranks' columns add up to {int(offsets[-1])}")
        if self.comm is not None and col_offset not in (0, int(offsets[self.rank])):
            raise ValueError(f"col_offset {col_offset} is not the rank-contiguous offset {int(offsets[self.rank])}")
        rows = np.asarray(csc.indices, dtype=np.int64)
        owner = np.searchsorted(offsets, rows, side="right") - 1
        packed = (owner << 32) | (rows - offsets[owner])
        self._keyless = True
        self._shape = (n_rows, n_cols)
        self._k_pslot = np.arange(n_cols, dtype=np.int64)
        self._p_kslot = np.arange(n_cols, dtype=np.int64)
        self._alive = np.ones(max(16, n_cols), dtype=np.int8)
        self._diag = np.zeros(n_cols, dtype=complex)
        self._store(
            0, self._p_kslot, np.asarray(csc.indptr, dtype=np.int64), packed, np.asarray(csc.data, dtype=complex)
        )
        self.keep_frontier = False
        return self

    @classmethod
    def from_dense(cls, a, comm=None, col_offset=0):
        """:meth:`from_scipy` of a dense ``(N, n_local)`` array. For small, replicated sectors."""
        return cls.from_scipy(sps.csc_array(np.asarray(a)), comm, col_offset)

    @classmethod
    def coerce(cls, h, comm=None):
        """``h`` as a matrix: a :class:`DistributedSparseMatrix` is returned as is; a scipy sparse or dense
        ``(N, n_local)``
        (the columns this rank owns) is converted once."""
        if isinstance(h, cls):
            return h
        comm = comm if comm is not None and comm.size > 1 else None
        if sps.issparse(h):
            return cls.from_scipy(h, comm)
        if isinstance(h, np.ndarray):
            return cls.from_dense(h, comm)
        raise TypeError(f"cannot use a {type(h).__name__} as a sparse matrix")

    # -- conversions (tests, small dense eigensolves) -----------------------------------------------

    def to_scipy(self, rows="P"):
        """This rank's live columns as a scipy CSC of shape ``(total rows, n_p_local)``; global row
        ``r`` is the rows of rank 0, then rank 1, ... (K slots or P slots in order). Dead columns are
        empty. **Collective** on a distributed matrix."""
        self.store_columns()
        row_counts, _cc, goff, ptab, use_ptab = self._gather_tables(rows)
        roff = np.concatenate(([0], np.cumsum(row_counts)))
        n_rows = int(roff[-1])
        alive = self.alive()
        cols, rws, vals = [], [], []
        for col, owner, slot, values in self._elements():
            row = ptab[goff[owner] + slot] if use_ptab else slot
            ok = alive[col] & (row >= 0)
            cols.append(col[ok])
            rws.append(roff[owner[ok]] + row[ok])
            vals.append(values[ok])
        out = sps.coo_array(
            (np.concatenate(vals), (np.concatenate(rws), np.concatenate(cols))), shape=(n_rows, self.n_p_local)
        ).tocsc()
        out.sum_duplicates()
        return out

    def row_offset(self, rows="all"):
        """Global index of this rank's first row in :meth:`to_scipy`'s numbering. **Collective** on a
        cache miss."""
        row_counts = self._gather_tables(rows)[0]
        return int(row_counts[: self.rank].sum())

    def __repr__(self):
        return (
            f"DistributedSparseMatrix(K_local={self.n_k_local}, P_local={self.n_p_local}, nnz={self.nnz}, "
            f"distributed={self.comm is not None})"
        )
