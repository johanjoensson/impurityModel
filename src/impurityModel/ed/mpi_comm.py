"""
This module contains help functions for MPI communication.
"""

import hashlib
from collections import OrderedDict

import numpy as np
from mpi4py import MPI

from impurityModel.ed.ManyBodyUtils import (
    ManyBodyState,
    pack_block_fused_cy,
    pack_determinants_ordered_cy,
    packed_owners,
    unpack_block_fused_cy,
)

# Cache of distributed-graph communicators for graph_alltoall_block. Building a dist_graph
# is a collective with real setup cost, so we keep one per *topology* rather than one per
# parent communicator.
#
# The earlier version kept a single entry per parent comm and rebuilt whenever the local
# neighbourhood differed from the previous call. Measured on a NiO 10-bath workload build,
# that missed 51% of the time -- 81 of 159 calls at 2 ranks, 79 of 155 at 3 -- because the
# neighbourhood is derived from whichever block is being redistributed and legitimately
# oscillates between self-only, all-ranks and empty. Every miss cost a collective
# Comm_free plus Create_dist_graph_adjacent on every rank. Keying on the topology turns
# that oscillation into hits, since the same few topologies recur.
#
# Keyed by id(parent comm) -> {global signature: graph comm}. The parent comm is pinned in
# the entry so its id stays valid while the cache holds it. Measured live count after
# mpi_infra+gf+lanczos at -n 3: 22 graph comms over 9 parents, against ~10 for the old
# single-entry design -- roughly 2x, not the 8x the cap allows, because most parents only ever
# see two or three distinct topologies.
_MAX_CACHED_GRAPHS = 8
_graph_comm_cache: "dict[int, tuple]" = {}

#: Keyed by id(comm) -> (comm, its :class:`NodeGroup`); pinned and freed as the graph cache is.
_node_group_cache: "dict[int, tuple]" = {}


def _cached_dist_graph(comm, sources, destinations):
    """Return a dist_graph communicator for this ``(sources, destinations)`` neighbourhood,
    reusing a cached one whenever this exact topology has been seen before.

    Both ``Create_dist_graph_adjacent`` and ``Comm_free`` are collective, so every rank must
    make the same create/evict decisions in the same order. A rank's own neighbourhood is not
    enough to decide that -- the graph is the *collection* of neighbourhoods -- so the lookup
    key is a global signature built with one ``allgather`` of the per-rank neighbourhoods.
    Every rank therefore computes an identical key, sees an identical cache state, and takes
    an identical branch. That ``Allgather`` replaces the previous version's ``Allreduce(LOR)``,
    so the per-call collective *count* is unchanged; it moves from O(log P) to O(P) bytes,
    which is why the signature is hashed to a fixed 8 bytes per rank rather than gathering the
    neighbourhood lists themselves. What changes is how often the expensive rebuild behind it
    fires: measured 51% -> 3% on a NiO 10-bath build.

    Eviction is least-recently-used past ``_MAX_CACHED_GRAPHS`` (a hit refreshes an entry, so a graph a
    caller built a plan on a moment ago is the last to go). It is safe for the same reason: the order
    of hits and insertions is identical on every rank, so all ranks free the same communicator together.
    """
    key = id(comm)
    local_sig = (tuple(sources), tuple(destinations))
    # Fixed-width digest, gathered through the *buffer* Allgather. The obvious spelling --
    # comm.allgather(local_sig) -- pickles each rank's neighbourhood lists, which are O(P) long
    # at P ranks, so the payload would be O(P^2) per call on every one of ~155 calls. That trades
    # 80 expensive rebuilds for 155 quadratic gathers, and a 3-rank gate would never show it.
    # Hashing to 8 bytes first keeps the collective at O(P) bytes.
    payload = repr(local_sig).encode()
    digest = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")
    sig_local = np.array([digest], dtype=np.uint64)
    sig_all = np.empty(comm.size, dtype=np.uint64)
    comm.Allgather(sig_local, sig_all)
    global_sig = sig_all.tobytes()

    entry = _graph_comm_cache.get(key)
    if entry is None:
        entry = (comm, OrderedDict())
        _graph_comm_cache[key] = entry
    _pinned_comm, graphs = entry

    cached = graphs.get(global_sig)
    if cached is not None:
        graphs.move_to_end(global_sig)  # least recently *used*: a hit must not leave a live graph first in line
        return cached

    graph_comm = comm.Create_dist_graph_adjacent(sources, destinations, reorder=False)
    graphs[global_sig] = graph_comm
    # Bounded, so a workload that keeps producing fresh topologies cannot leak communicators
    # into MPI's context-id space. Identical on every rank, so the Free below is collective.
    while len(graphs) > _MAX_CACHED_GRAPHS:
        _evicted_sig, evicted = graphs.popitem(last=False)
        evicted.Free()
    return graph_comm


class NodeGroup:
    """Which ranks of a communicator share this rank's node, and how a block vector reaches every node once.

    ``node`` is the communicator of this rank's node: the communicator itself when all of it lies on one node, so the
    usual Green's-function group makes no new one. Between nodes the ranks are paired: this rank sends its rows to one
    rank on every other node (``destinations``) and receives, for its whole node, the rows of ``sources``. A row then
    crosses to a node once, not once per rank that reads it. ``smallest`` is the least number of ranks on any node;
    it and ``one_node`` are the same on every rank. The nodes are numbered: this rank's is ``index`` with its
    ``ranks_here`` ranks, and ``ranks_on`` holds the number on each.
    """

    __slots__ = ("destinations", "index", "node", "one_node", "ranks_here", "ranks_on", "smallest", "sources")

    def __init__(self, comm):
        node = _split_by_node(comm)
        mine = np.array([node.allreduce(comm.rank, op=MPI.MIN), node.rank, node.size], dtype=np.int64)
        table = np.empty((comm.size, 3), dtype=np.int64)
        comm.Allgather(mine, table)
        sizes = {int(lead): int(size) for lead, _index, size in table}
        self.smallest = min(sizes.values())
        self.one_node = len(sizes) == 1
        leads = sorted(sizes)
        self.index = leads.index(int(mine[0]))
        self.ranks_here = int(mine[2])
        self.ranks_on = np.array([sizes[lead] for lead in leads], dtype=np.int64)
        if self.one_node:
            node.Free()
            node = comm
        self.node = node
        lead, index, size = (int(v) for v in mine)
        rank_at = {(int(other), int(i)): r for r, (other, i, _size) in enumerate(table)}
        self.destinations = [rank_at[other, index % n] for other, n in sorted(sizes.items()) if other != lead]
        self.sources = [r for r, (other, i, _size) in enumerate(table) if other != lead and i % size == index]

    def means(self, comm, values):
        """For each node the mean over its ranks of ``values`` (this rank's whole numbers): ``(nodes, len(values))``.

        **Collective on** ``comm``, the communicator the group was made from. The sums are exact, so every rank gets the
        same means to the last digit."""
        sums = np.zeros((len(self.ranks_on), len(values)), dtype=np.int64)
        sums[self.index] = values
        comm.Allreduce(MPI.IN_PLACE, sums, op=MPI.SUM)
        return sums / self.ranks_on[:, None]


def _split_by_node(comm):
    """The communicator of the ranks that can share memory with this one (tests replace it to pretend several nodes)."""
    return comm.Split_type(MPI.COMM_TYPE_SHARED)


def node_group(comm):
    """The :class:`NodeGroup` of ``comm``, made on first use and kept until :func:`forget_comm`.

    **Collective on** ``comm`` the first time, on every rank alike: the cache holds ``comm`` on all of them or on none.
    """
    entry = _node_group_cache.get(id(comm))
    if entry is None:
        entry = _node_group_cache[id(comm)] = (comm, NodeGroup(comm))
    return entry[1]


def forget_comm(comm):
    """Free and drop every cached dist-graph communicator built on ``comm``, and its node communicator.

    The cache pins its parent communicator and caps the graphs *per parent*, but nothing else
    removes a parent: every cloned communicator that ever redistributed states -- one per RIXS
    unit, bicgstab unit and split color -- kept its entry and up to ``_MAX_CACHED_GRAPHS``
    graph communicators for the rest of the process (review ledger M3). Call this before
    freeing ``comm``. **Collective on** ``comm``: the cached graphs span the same group, and
    their creation order -- hence this loop's order -- is identical on every rank.
    """
    entry = _graph_comm_cache.pop(id(comm), None)
    if entry is not None:
        _pinned_comm, graphs = entry
        for graph in graphs.values():
            graph.Free()
    entry = _node_group_cache.pop(id(comm), None)
    if entry is not None and not entry[1].one_node:
        entry[1].node.Free()


def ask_owners(comm, dest, questions, answer):
    """The answer to every row of ``questions``, given by rank ``dest[i]`` for row ``i``, in the order of the questions.

    ``answer`` is called once on every rank, with the questions it received (none, for some), and returns one row for
    each. **Collective on** ``comm``, also for a rank that asks nothing.
    """
    # Stable, so that the questions keep their order on the way. (16-bit keys: numpy's stable sort is then linear.)
    order = np.argsort(dest.astype(np.int16) if comm.size < 2**15 else dest, kind="stable")
    send_counts = np.bincount(dest, minlength=comm.size).astype(np.int64)
    recv_counts = _received_counts(comm, send_counts)
    received = _send_rows(comm, questions[order], send_counts, recv_counts)
    answers = np.asarray(answer(received))
    if len(answers) != len(received):
        raise ValueError(f"{len(answers)} answers to {len(received)} questions")
    back = _send_rows(comm, answers, recv_counts, send_counts)
    out = np.empty_like(back)
    out[order] = back
    return out


def routed_index_lookup(keys, chunks_per_state, resolve, comm):
    """Resolve every determinant in ``keys`` on the rank that owns it, over raw buffers.

    Parameters
    ----------
    keys : list[SlaterDeterminant] or np.ndarray
        This rank's queries, in any order; duplicates are kept and answered individually. An array holds them
        packed already (flat ``uint64``, ``chunks_per_state`` words each).
    chunks_per_state : int
        ``uint64`` words per determinant. Every key must have exactly this many.
    resolve : callable
        Takes the received ``uint64`` buffer and returns one ``int64`` answer per determinant
        packed in it. Runs on the rank that owns those determinants.
    comm : MPI.Intracomm

    Returns
    -------
    np.ndarray
        ``int64``, one answer per entry of ``keys``, in the caller's order.

    Notes
    -----
    **Collective on** ``comm``, also for a rank without queries.
    """
    if chunks_per_state < 1:
        raise ValueError(f"chunks_per_state must be >= 1, got {chunks_per_state}")
    # Everything that can fail on one rank alone (a key of the wrong width) fails before the first collective.
    if not isinstance(keys, np.ndarray):
        keys = pack_determinants_ordered_cy(list(keys), np.arange(len(keys), dtype=np.int64), chunks_per_state)
    elif keys.dtype != np.uint64 or keys.ndim != 1 or len(keys) % chunks_per_state:
        raise ValueError(f"packed keys must be flat uint64 words, {chunks_per_state} per determinant")
    owners = packed_owners(keys, chunks_per_state, comm.size)
    return ask_owners(
        comm,
        owners,
        keys.reshape(len(owners), chunks_per_state),
        lambda asked: np.asarray(resolve(asked.reshape(-1)), dtype=np.int64),
    )


def _received_counts(comm, send_counts):
    recv_counts = np.empty(comm.size, dtype=np.int64)
    comm.Alltoall(send_counts, recv_counts)
    return recv_counts


def _send_rows(comm, array, send_counts, recv_counts):
    """The rows this rank receives of ``array``, whose rows are ordered by destination. **Collective.**"""
    array = np.ascontiguousarray(array)
    out = np.empty((int(recv_counts.sum()), *array.shape[1:]), dtype=array.dtype)
    row = MPI.BYTE.Create_contiguous(int(array.dtype.itemsize * np.prod(array.shape[1:], dtype=np.int64))).Commit()
    comm.Alltoallv([array, send_counts, row], [out, recv_counts, row])
    row.Free()
    return out


def exchange_rows(comm, send_counts, *arrays):
    """Send rows of several arrays to the ranks that are to have them, and return the received arrays.

    The rows of each array are ordered by destination, ``send_counts[r]`` of them for rank ``r``, and arrive ordered by
    the rank they come from, in the order they had there. The arrays need one length, not one type or row shape. For
    data that goes from every rank to about every other, as what is spread by a hash does. **Collective on** ``comm``.
    """
    send_counts = np.asarray(send_counts, dtype=np.int64)
    recv_counts = _received_counts(comm, send_counts)
    return [_send_rows(comm, array, send_counts, recv_counts) for array in arrays]


def graph_alltoall_block(
    block: "ManyBodyState",
    n_bytes: int,
    comm: "MPI.Comm",
) -> "ManyBodyState":
    """Redistribute a shared-support block state across MPI ranks (Phase 2.3).

    One wire entry per shared-support ROW (``[det | width x complex amp]``, no
    per-entry psi index), ``routing_hash`` ownership, a cached dist-graph + single
    fused ``Neighbor_alltoallv(MPI.BYTE)``. Rows for the same determinant arriving
    from several ranks are summed per column. The one redistribution primitive
    ``Basis.redistribute_psis``/``redistribute_block`` route through -- every state
    is a block (``p == 1`` an ordinary case), so there is no separate flat-list path.
    """
    if comm is None or comm.size <= 1:
        return block.copy()

    size = comm.size
    width = int(block.width)
    chunks_per_state = (n_bytes + 7) // 8
    # One interleaved entry = state chunks + width complex amps.
    bytes_per_entry = chunks_per_state * 8 + width * 16

    # 1. Cython packing into a single rank-ordered byte buffer (counts are rows/rank).
    send_counts, send_buf = pack_block_fused_cy(block, size, chunks_per_state)

    # 2. Exchange counts
    recv_counts = np.empty(size, dtype=np.int64)
    comm.Alltoall(send_counts, recv_counts)

    # 3. Reuse (or build) the graph communicator over the send/recv neighbourhood.
    destinations = [r for r in range(size) if send_counts[r] > 0]
    sources = [r for r in range(size) if recv_counts[r] > 0]
    graph_comm = _cached_dist_graph(comm, sources, destinations)

    s_counts_nb = np.array([send_counts[r] for r in destinations], dtype=np.int64)
    s_displs_nb = (
        np.concatenate(([0], np.cumsum(s_counts_nb[:-1]))) if len(s_counts_nb) else np.array([], dtype=np.int64)
    )

    # 4. Allocate the single receive byte buffer
    total_recv = int(np.sum(recv_counts))
    recv_buf = np.empty(total_recv * bytes_per_entry, dtype=np.uint8)

    r_counts_nb = np.array([recv_counts[r] for r in sources], dtype=np.int64)
    r_displs_nb = (
        np.concatenate(([0], np.cumsum(r_counts_nb[:-1]))) if len(r_counts_nb) else np.array([], dtype=np.int64)
    )

    # 5. One fused exchange (BYTE); all ranks participate unconditionally.
    graph_comm.Neighbor_alltoallv(
        [send_buf, s_counts_nb * bytes_per_entry, s_displs_nb * bytes_per_entry, MPI.BYTE],
        [recv_buf, r_counts_nb * bytes_per_entry, r_displs_nb * bytes_per_entry, MPI.BYTE],
    )

    # 6. Unpack into a fresh block (duplicate rows summed in arrival order).
    return unpack_block_fused_cy(size, width, recv_counts, recv_buf, chunks_per_state)


def gather_distributed_results(
    comm, sub_comm_rank, roots, items_per_color, local_res, is_array=True, shape=None, dtype=None
):
    """
    Gather results computed across sub-communicators into the root communicator (rank 0).

    Parameters
    ----------
    comm : MPI.Comm
        The global communicator.
    sub_comm_rank : int
        The rank of the local process in its sub-communicator.
    roots : list of int
        The global rank of the root process for each sub-communicator color.
    items_per_color : list of int
        The number of items (e.g. frequencies) handled by each color. A color may have zero;
        its root then sends nothing, so ``len(local_res)`` on a color root must equal its count.
    local_res : ndarray or list
        The local result to be sent.
    is_array : bool, optional
        True if the data is a numpy array (uses comm.Recv/Send), False if python list (uses comm.recv/send).
    shape : tuple, optional
        The shape of the array to gather (if is_array is True). If not provided, it will be inferred from local_res.
    dtype : np.dtype, optional
        The data type (if is_array is True). If not provided, it will be inferred from local_res.

    Returns
    -------
    all_res : ndarray or list or None
        The gathered results on global rank 0, or None on other ranks.
    """
    if comm is None or comm.size <= 1:
        return local_res

    if comm.rank == 0:
        if is_array:
            if shape is None:
                shape = local_res.shape[1:] if len(local_res.shape) > 1 else ()
            if dtype is None:
                dtype = local_res.dtype
            total_items = sum(items_per_color)
            all_res = np.empty((total_items,) + shape, dtype=dtype)
        else:
            all_res = []

        offsets = [0] + list(np.cumsum(items_per_color))[:-1]

        for color, (count, root) in enumerate(zip(items_per_color, roots)):
            if count == 0:
                continue

            if root == 0:
                if is_array:
                    all_res[offsets[color] : offsets[color] + count] = local_res
                else:
                    all_res.extend(local_res)
            else:
                if is_array:
                    buf = np.empty((count,) + shape, dtype=dtype)
                    comm.Recv(buf, source=root)
                    all_res[offsets[color] : offsets[color] + count] = buf
                else:
                    res = comm.recv(source=root)
                    all_res.extend(res)
        return all_res
    else:
        # A color with nothing to report sends nothing: the root skips `count == 0` colors, so an
        # empty send here would stay unmatched and be taken by the next receive from this rank.
        if sub_comm_rank == 0 and len(local_res) > 0:
            if is_array:
                comm.Send(np.asarray(local_res), dest=0)
            else:
                comm.send(local_res, dest=0)
        return None


# ---------------------------------------------------------------------------------------------
# Sparse reduce-scatter for the distributed array matvec
# ---------------------------------------------------------------------------------------------

#: Upper clamp on ``GS_MATVEC_EXCHANGE_BYTES``. ``Neighbor_alltoallv`` takes C-``int`` element
#: counts; 1 GiB of complex128 is 2**26 elements, 32x below ``INT_MAX``, so no per-neighbour count
#: or displacement produced under this clamp can overflow.
MATVEC_EXCHANGE_MAX_BYTES = 1 << 30
_COMPLEX_BYTES = 16


def agreed_block_width(comm, width, largest=0):
    """The largest ``largest`` over the ranks; raises on every rank when they disagree about the block ``width``.
    One ``Allreduce``: **collective**."""
    probe = np.array([largest, width, -width], dtype=np.int64)
    comm.Allreduce(MPI.IN_PLACE, probe, op=MPI.MAX)
    if probe[1] != -probe[2]:
        raise RuntimeError(
            f"block width disagrees across ranks: this rank has width {width}, the communicator "
            f"spans [{-probe[2]}, {probe[1]}]"
        )
    return int(probe[0])


def matvec_column_chunk_width(need_max, width, budget_bytes):
    """Columns per exchange round so that neither the send nor the receive buffer exceeds
    ``budget_bytes``: ``need_max`` is the larger of the two buffers' row counts (rank-invariant by
    construction, see :class:`MatvecExchangePlan`), ``width`` the block width. At least one column
    per round; never more than the block has. Raises if even one column would overflow the C-int
    element counts ``Neighbor_alltoallv`` takes -- a rank owning more than ``budget/16`` rows, which
    is not a basis size this code runs at.
    """
    width = max(1, int(width))
    budget = min(int(budget_bytes), MATVEC_EXCHANGE_MAX_BYTES)
    if need_max <= 0:
        return width
    w_c = max(1, min(width, budget // (_COMPLEX_BYTES * int(need_max))))
    if int(need_max) * w_c >= 2**31:
        raise ValueError(
            f"matvec exchange: {need_max} rows x {w_c} columns exceeds the C-int element count "
            "Neighbor_alltoallv accepts; lower GS_MATVEC_EXCHANGE_BYTES or use more ranks"
        )
    return w_c


class MatvecExchangePlan:
    """One matvec's worth of sparse reduce-scatter over the coupling graph of ``H``.

    The distributed array kernels (``block_lanczos``, ``block_apply``'s array branch) hold
    ``H`` as a ``DistributedSparseMatrix`` of shape ``(global_N, N_local)`` -- every global row, this
    rank's columns -- so a block matvec is a reduce-scatter: rank ``s`` contributes
    ``H[rows of d, cols of s] @ V_s`` to every destination ``d``. ``routing_hash`` is linear in the
    occupied orbitals, so an operator term shifts an owner by a constant and most of those
    contributions are structurally zero (measured 11% dense at 256 ranks on SrMnO3). This plan
    sends only the nonzero ones, over one ``Neighbor_alltoallv`` per
    column round on a cached distributed-graph communicator, and sums what arrives in a fixed
    source order -- deterministic, independent of MPI's reduction trees.

    **Graph consistency.** Sources are learned from an ``Alltoall`` of the destination flags, never
    inferred from Hermitian symmetry of ``H``: a distributed graph whose in-edges do not match the
    out-edges declared elsewhere makes ``Neighbor_alltoallv`` hang rather than error.

    **Every call here is collective and unconditional.** A rank owning no determinants has no
    sources and no destinations, still builds the (empty) graph and still posts every zero-length
    exchange; an early return on an empty neighbourhood would deadlock the others.

    **Rank-invariant rounds.** The column chunk width is derived from one ``Allreduce(MAX)`` of the
    per-rank buffer need, so every rank runs the same number of rounds; the same Allreduce carries
    the block width and raises if the ranks disagree about it.

    **Not for reuse across kernel calls.** Building one costs three tiny collectives (the flags
    ``Alltoall``, the topology-cache ``Allgather``, the need ``Allreduce``). Holding a plan across
    calls would keep a graph communicator that ``_cached_dist_graph``'s FIFO eviction can ``Free()``
    behind it on a later redistribution, and ``H`` is rebuilt every CIPSI cycle anyway.

    The self contribution (this rank's rows from its own columns) never touches MPI: it goes into
    :meth:`self_slot` and is the first term of :meth:`accumulate`.
    """

    def __init__(self, comm, counts, dest_flags, width, budget_bytes, row_counts=None):
        self.comm = comm
        self.rank = comm.rank
        size = comm.size
        counts = np.asarray(counts, dtype=np.int64)
        self.counts = counts
        # The row partition: how many rows each rank receives. It is the column partition unless the
        # matrix keeps rows the columns do not have (a discovered-key matrix stores ``|K_local|`` rows
        # for ``|P_local|`` columns), in which case the caller passes it.
        if row_counts is None:
            row_counts = counts
        row_counts = np.asarray(row_counts, dtype=np.int64)
        if row_counts.shape != (size,):
            raise ValueError(f"row_counts must have one entry per rank ({size}), got shape {row_counts.shape}")
        self.row_counts = row_counts
        self.n_local = int(row_counts[self.rank])
        flags = np.asarray(dest_flags, dtype=bool).copy()
        if flags.shape != (size,):
            raise ValueError(f"dest_flags must have one entry per rank ({size}), got shape {flags.shape}")
        flags &= row_counts > 0
        flags[self.rank] = False
        send_flags = flags.astype(np.uint8)
        recv_flags = np.empty(size, dtype=np.uint8)
        comm.Alltoall(send_flags, recv_flags)
        self.destinations = [int(r) for r in np.flatnonzero(send_flags)]
        self.sources = [int(r) for r in np.flatnonzero(recv_flags)]
        self.graph = _cached_dist_graph(comm, self.sources, self.destinations)

        self.send_rows = row_counts[self.destinations] if self.destinations else np.zeros(0, dtype=np.int64)
        self.send_row_offsets = np.concatenate(([0], np.cumsum(self.send_rows))).astype(np.int64)
        self.total_send_rows = int(self.send_rows.sum())
        self.total_recv_rows = self.n_local * len(self.sources)

        self.need_max = agreed_block_width(comm, width, max(self.total_send_rows, self.total_recv_rows))
        self.width = int(width)
        self.w_c = matvec_column_chunk_width(self.need_max, self.width, budget_bytes)

        self._send_flat = np.empty(self.total_send_rows * self.w_c, dtype=complex)
        self._recv_flat = np.empty(self.total_recv_rows * self.w_c, dtype=complex)
        self._self_flat = np.empty(self.n_local * self.w_c, dtype=complex)

    # -- layout ---------------------------------------------------------------------------------

    def column_rounds(self, width):
        """``[(c0, c1), ...]`` column ranges, ``w_c`` wide except possibly the last."""
        return [(c0, min(c0 + self.w_c, width)) for c0 in range(0, int(width), self.w_c)]

    def _send_view(self, w):
        return self._send_flat[: self.total_send_rows * w].reshape(self.total_send_rows, w)

    def _recv_view(self, w):
        return self._recv_flat[: self.total_recv_rows * w].reshape(self.total_recv_rows, w)

    def send_buffer(self, w):
        """The whole ``(total_send_rows, w)`` send buffer, every destination's slot in order
        (``send_row_offsets``): a column-scatter matvec fills all of them in one pass."""
        return self._send_view(w)

    def self_slot(self, w):
        """C-contiguous ``(N_local, w)`` block for this rank's own rows from its own columns."""
        return self._self_flat[: self.n_local * w].reshape(self.n_local, w)

    # -- communication --------------------------------------------------------------------------

    def exchange(self, w):
        """One ``Neighbor_alltoallv`` of the current ``w`` columns. Collective on every rank."""
        n_dest = len(self.destinations)
        n_src = len(self.sources)
        s_counts = self.send_rows * w
        s_displs = self.send_row_offsets[:n_dest] * w
        r_counts = np.full(n_src, self.n_local * w, dtype=np.int64)
        r_displs = np.arange(n_src, dtype=np.int64) * (self.n_local * w)
        self.graph.Neighbor_alltoallv(
            [self._send_view(w), s_counts, s_displs, MPI.C_DOUBLE_COMPLEX],
            [self._recv_view(w), r_counts, r_displs, MPI.C_DOUBLE_COMPLEX],
        )

    def accumulate(self, out, w):
        """``out[:, :] = self contribution + sum over sources (ascending rank)`` for ``w`` columns.
        ``out`` is any ``(N_local, w)`` array view (a column slice of the result is fine)."""
        out[...] = self.self_slot(w)
        recv = self._recv_view(w)
        n = self.n_local
        for s in range(len(self.sources)):
            np.add(out, recv[s * n : (s + 1) * n], out=out)

    def describe(self):
        """Rank-local summary for a ``solver_trace`` note: the measured graph degree and the
        round structure this plan will run with."""
        return {
            "n_dest": len(self.destinations),
            "n_src": len(self.sources),
            "w_c": self.w_c,
            "rounds": len(self.column_rounds(self.width)),
            "send_bytes": self.total_send_rows * self.w_c * _COMPLEX_BYTES,
            "recv_bytes": self.total_recv_rows * self.w_c * _COMPLEX_BYTES,
        }
