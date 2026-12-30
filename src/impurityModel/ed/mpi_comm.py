"""
This module contains help functions for MPI communication.
"""

import hashlib
import math
import pickle
import time
from collections import OrderedDict
from itertools import islice

import numpy as np
from mpi4py import MPI

from impurityModel.ed.ManyBodyUtils import (
    ManyBodyState,
    SlaterDeterminant,
    pack_block_fused_cy,
    pack_determinants_cy,
    pack_determinants_ordered_cy,
    packed_owners,
    unpack_block_fused_cy,
    unpack_determinants_cy,
)
from impurityModel.ed.mpi_root import collective_finally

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
    it and ``one_node`` are the same on every rank.
    """

    __slots__ = ("destinations", "node", "one_node", "smallest", "sources")

    def __init__(self, comm):
        node = _split_by_node(comm)
        mine = np.array([node.allreduce(comm.rank, op=MPI.MIN), node.rank, node.size], dtype=np.int64)
        table = np.empty((comm.size, 3), dtype=np.int64)
        comm.Allgather(mine, table)
        sizes = {int(lead): int(size) for lead, _index, size in table}
        self.smallest = min(sizes.values())
        self.one_node = len(sizes) == 1
        if self.one_node:
            node.Free()
            node = comm
        self.node = node
        lead, index, size = (int(v) for v in mine)
        rank_at = {(int(other), int(i)): r for r, (other, i, _size) in enumerate(table)}
        self.destinations = [rank_at[other, index % n] for other, n in sorted(sizes.items()) if other != lead]
        self.sources = [r for r, (other, i, _size) in enumerate(table) if other != lead and i % size == index]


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


def dict_chunks_from_one_MPI_rank(data, comm, chunk_maxsize=1 * 10**6, root=0):
    """
    Divide up data in chunks for one MPI rank.

    Yields chunks of data.
    Each chunk will contain a maximum number of elements,
    which is determined by the user.
    The other MPI ranks yields the same number of chunks,
    but each such chunk is equal to None.

    Parameters
    ----------
    data : dict
    comm : MPI.Comm
        Communicator ``root`` belongs to. **Collective on** ``comm`` (the chunk count is broadcast).
    chunk_maxsize : int
    root : int

    """
    rank = comm.rank
    if rank == root:
        it = iter(data)
        n_chunks = math.ceil(len(data) / chunk_maxsize)
    else:
        n_chunks = None
    n_chunks = comm.bcast(n_chunks, root=root)
    for _ in range(n_chunks):
        if rank == root:
            yield {k: data[k] for k in islice(it, chunk_maxsize)}
        else:
            yield None


def allgather_dict(data, total, comm, chunk_maxsize=1 * 10**6):
    """
    Distribute data from all ranks to all ranks into variable total.

    The function performs "Allgather".
    However, since Allgather requires the same amount of data
    for all MPI ranks, it's done through simpler communications.

    Parameters
    ----------
    data : dict
        Contains different information for each MPI rank.
        Unique keys for each rank, i.e.
        a key for rank r does not exist as a key in data
        for any other rank other than rank r.
        Neither does it exist in the variable total.
    total : dict
        Will be updated with data from all MPI ranks.
    comm : MPI.Comm
        Communicator to gather over. **Collective on** ``comm``.
    chunk_maxsize : int
        The maximum number of dictionary elements to send at once.

    """
    # Measure time for constructing H in matrix form
    t0 = time.perf_counter()
    rank = comm.rank
    ranks = comm.size
    # Number of elements for each rank.
    n_ps_new = np.zeros(ranks, dtype=np.int64)
    comm.Allgather(np.array([len(data)], dtype=np.int64), n_ps_new)
    # Determine here if we can use a simple Allgather or need
    # to send the data in chunks.
    if max(n_ps_new) <= chunk_maxsize:
        if rank == 0:
            print("Allgather everything at once...")
        for r in range(ranks):
            total.update(comm.bcast(data, root=r))
    else:
        if rank == 0:
            print("Allgather chunks...")
        # MPI do not allow to messages bigger than about 2 GB.
        # Therefore we send the data in chunks.
        for r in range(ranks):
            # Data in rank r is broadcasted in chunks to all the other ranks.
            for chunk in dict_chunks_from_one_MPI_rank(data, comm, chunk_maxsize, r):
                total.update(comm.bcast(chunk, root=r))
    if rank == 0:
        print("time(Allgather H_dict) = {:.5f} seconds.".format(time.perf_counter() - t0))


def is_empty(x):
    """
    Check if a structure is empty.

    A structure is considered empty if it is None, a zero-length list,
    dict, or set, or a list containing only empty lists, dicts, or sets.

    Parameters
    ----------
    x : Any
        The object to check.

    Returns
    -------
    bool
        True if the object is empty, False otherwise.
    """
    if x is None:
        return True
    if isinstance(x, list):
        if len(x) == 0:
            return True
        if all(isinstance(i, (dict, list, set)) for i in x):
            return all(len(i) == 0 for i in x)
        return False
    if isinstance(x, (dict, set)):
        return len(x) == 0
    return False


def empty_clone(x):
    """
    Create an empty clone of the given data structure.

    Preserves the nested list/dict/set structure but strips the values.

    Parameters
    ----------
    x : Any
        The structure to clone.

    Returns
    -------
    Any
        An empty structure matching the container type of `x`.
    """
    if x is None:
        return None
    if isinstance(x, list):
        if len(x) > 0 and all(isinstance(i, dict) for i in x):
            return [{} for _ in x]
        if len(x) > 0 and all(isinstance(i, list) for i in x):
            return [[] for _ in x]
        return []
    if isinstance(x, dict):
        return {}
    if isinstance(x, set):
        return set()
    return None


def graph_alltoall(send_list, comm):
    """
    Perform sparse all-to-all communication of Python objects.

    Uses ``MPI_Dist_graph_create_adjacent`` (via
    ``comm.Create_dist_graph_adjacent``) to build a neighbourhood
    communicator that only connects ranks which actually exchange data.
    The actual transfer is done with ``Neighbor_alltoallv`` over raw
    bytes, so only participating pairs pay communication cost.

    If the communicator has 0 or 1 ranks the list is returned unchanged.

    Parameters
    ----------
    send_list : list[any]
        List of length ``comm.size``.  Element ``r`` is the object to
        send to rank ``r``.  Empty/None elements are skipped.
    comm : MPI.Comm

    Returns
    -------
    list[any]
        List of length ``comm.size``.  Element ``r`` is the object
        received from rank ``r``, or an empty clone of ``send_list[r]``
        when nothing was received.
    """
    if comm is None or comm.size <= 1:
        return send_list

    size = comm.size

    # ------------------------------------------------------------------
    # Step 1 - serialise the non-empty payloads and record their sizes.
    # ------------------------------------------------------------------
    send_bytes = [None] * size
    send_sizes = np.zeros(size, dtype=np.int64)
    for r in range(size):
        if not is_empty(send_list[r]):
            send_bytes[r] = pickle.dumps(send_list[r])
            send_sizes[r] = len(send_bytes[r])

    # ------------------------------------------------------------------
    # Step 2 - exchange sizes with a lean Alltoall so every rank learns
    #           how many bytes it will receive from every other rank.
    # ------------------------------------------------------------------
    recv_sizes = np.empty(size, dtype=np.int64)
    comm.Alltoall(send_sizes, recv_sizes)

    # ------------------------------------------------------------------
    # Step 3 - identify the sparse send/receive neighbourhood.
    # ------------------------------------------------------------------
    destinations = [r for r in range(size) if send_sizes[r] > 0]
    sources = [r for r in range(size) if recv_sizes[r] > 0]

    # ------------------------------------------------------------------
    # Step 4 - build a distributed-graph communicator so that only the
    #           actual (source, destination) pairs are represented.
    #           MPI_Dist_graph_create_adjacent lets MPI optimise the
    #           collective over this sparse neighbourhood.
    # ------------------------------------------------------------------
    graph_comm = comm.Create_dist_graph_adjacent(
        sources,  # in-edges  (ranks that will send to me)
        destinations,  # out-edges (ranks I will send to)
        reorder=False,
    )

    # ------------------------------------------------------------------
    # Step 5 - pack send buffer (bytes for each destination in order).
    # ------------------------------------------------------------------
    send_buf = bytearray().join(send_bytes[r] for r in destinations if send_bytes[r] is not None)
    s_counts = np.array([int(send_sizes[r]) for r in destinations], dtype=np.int64)
    s_displs = np.concatenate(([0], np.cumsum(s_counts[:-1]))) if len(s_counts) > 0 else np.array([], dtype=np.int64)

    # ------------------------------------------------------------------
    # Step 6 - allocate receive buffer.
    # ------------------------------------------------------------------
    r_counts = np.array([int(recv_sizes[r]) for r in sources], dtype=np.int64)
    r_displs = np.concatenate(([0], np.cumsum(r_counts[:-1]))) if len(r_counts) > 0 else np.array([], dtype=np.int64)
    recv_buf = bytearray(int(np.sum(r_counts)))

    # ------------------------------------------------------------------
    # Step 7 - neighbourhood all-to-all-v over the sparse graph.
    # ------------------------------------------------------------------
    graph_comm.Neighbor_alltoallv(
        [send_buf, s_counts, s_displs, MPI.BYTE],
        [recv_buf, r_counts, r_displs, MPI.BYTE],
    )

    # ------------------------------------------------------------------
    # Step 8 - free the neighbourhood communicator.
    # ------------------------------------------------------------------
    graph_comm.Free()

    # ------------------------------------------------------------------
    # Step 9 - deserialise and build result list.
    # ------------------------------------------------------------------
    result = [None] * size
    offset = 0
    for r, cnt in zip(sources, r_counts):
        result[r] = pickle.loads(recv_buf[offset : offset + cnt])
        offset += cnt

    for r in range(size):
        if result[r] is None:
            result[r] = empty_clone(send_list[r])

    return result


def routed_index_lookup(keys, chunks_per_state, resolve, comm):
    """Resolve every determinant in ``keys`` on its owning rank, over raw buffers.

    The buffer-based counterpart of routing the same queries through
    :func:`graph_alltoall`. That path ``pickle.dumps`` its payload, so a lookup pickles
    ``SlaterDeterminant`` objects outbound, reconstructs them on the receiving rank, and
    pickles a list of boxed Python ints back -- two object round trips per lookup. Measured on
    a 484k-determinant basis at two ranks, that accounted for 596 MiB of
    ``build_sparse_matrix``'s ~783 MiB peak.

    Here the queries travel as packed ``uint64`` chunks, are looked up without ever becoming
    Python objects on the far side (``ManyBodyState.find_rows_packed``), and the answers come
    back as ``int64``.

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
    Collective, and unconditionally so: every rank runs the same sequence of calls
    (``Alltoall``, ``Create_dist_graph_adjacent``, two ``Neighbor_alltoallv``, ``Free``)
    whatever its own query count, including none at all.
    """
    size = comm.size
    if chunks_per_state < 1:
        raise ValueError(f"chunks_per_state must be >= 1, got {chunks_per_state}")

    # Packed BEFORE the first collective, deliberately. `pack_determinants_ordered_cy`
    # validates every determinant's width and raises on a mismatch; raising after a collective
    # has run leaves the other ranks waiting in an exchange this one has already left, which
    # turns a loud local error into a hang. Everything that can fail locally fails here.
    if not isinstance(keys, np.ndarray):
        keys = pack_determinants_ordered_cy(list(keys), np.arange(len(keys), dtype=np.int64), chunks_per_state)
    elif keys.dtype != np.uint64 or keys.ndim != 1 or len(keys) % chunks_per_state:
        raise ValueError(f"packed keys must be flat uint64 words, {chunks_per_state} per determinant")
    dest = packed_owners(keys, chunks_per_state, size)
    n = len(dest)
    # Stable, so queries keep their relative order inside each destination bucket and the
    # packed layout matches the per-destination counts below. (16-bit keys: numpy's stable sort is then linear.)
    order = np.argsort(dest.astype(np.int16) if size < 2**15 else dest, kind="stable")
    send_counts = np.bincount(dest, minlength=size).astype(np.int64) if n else np.zeros(size, dtype=np.int64)
    send_buf = keys.reshape(-1, chunks_per_state)[order].ravel()

    recv_counts = np.empty(size, dtype=np.int64)
    comm.Alltoall(send_counts, recv_counts)

    # One symmetric neighbourhood serves both legs: whoever I query answers me, so the
    # forward graph's destinations are the return leg's sources and vice versa. Ranks that
    # appear in only one direction contribute a zero count in the other.
    neighbors = [r for r in range(size) if send_counts[r] > 0 or recv_counts[r] > 0]
    s_cnt = np.array([send_counts[r] for r in neighbors], dtype=np.int64)
    r_cnt = np.array([recv_counts[r] for r in neighbors], dtype=np.int64)
    s_dsp = np.concatenate(([0], np.cumsum(s_cnt[:-1]))) if s_cnt.size else np.zeros(0, dtype=np.int64)
    r_dsp = np.concatenate(([0], np.cumsum(r_cnt[:-1]))) if r_cnt.size else np.zeros(0, dtype=np.int64)

    recv_buf = np.empty(int(r_cnt.sum()) * chunks_per_state, dtype=np.uint64)

    graph_comm = comm.Create_dist_graph_adjacent(neighbors, neighbors, reorder=False)
    with collective_finally(comm, graph_comm.Free):  # never from the garbage collector
        w = chunks_per_state * 8
        graph_comm.Neighbor_alltoallv(
            [send_buf, s_cnt * w, s_dsp * w, MPI.BYTE],
            [recv_buf, r_cnt * w, r_dsp * w, MPI.BYTE],
        )
        answers = np.ascontiguousarray(resolve(recv_buf), dtype=np.int64)
        if answers.shape[0] != int(r_cnt.sum()):
            raise ValueError(
                f"resolve returned {answers.shape[0]} answers for {int(r_cnt.sum())} received determinants"
            )
        back = np.empty(n, dtype=np.int64)
        graph_comm.Neighbor_alltoallv(
            [answers, r_cnt * 8, r_dsp * 8, MPI.BYTE],
            [back, s_cnt * 8, s_dsp * 8, MPI.BYTE],
        )

    result = np.empty(n, dtype=np.int64)
    result[order] = back
    return result


def distribute_determinants(
    dets: "list[SlaterDeterminant]",
    n_bytes: int,
    comm: "MPI.Intracomm",  # graph-topology helpers (Create_dist_graph_adjacent) live on Intracomm
) -> "list[list[SlaterDeterminant]]":
    """
    Partition and distribute SlaterDeterminants across MPI ranks.
    """
    if comm is None or comm.size <= 1:
        return [dets]

    size = comm.size
    chunks_per_state = (n_bytes + 7) // 8

    # 1. Pack in Cython (handles hash partitioning)
    send_counts, state_send = pack_determinants_cy(dets, size)

    # 2. Exchange counts
    recv_counts = np.empty(size, dtype=np.int64)
    comm.Alltoall(send_counts, recv_counts)

    # 3. Build graph
    destinations = [r for r in range(size) if send_counts[r] > 0]
    sources = [r for r in range(size) if recv_counts[r] > 0]
    graph_comm = comm.Create_dist_graph_adjacent(sources, destinations, reorder=False)

    # 4. Buffers
    s_counts_nb = np.array([send_counts[r] for r in destinations], dtype=np.int64)
    s_displs_nb = (
        np.concatenate(([0], np.cumsum(s_counts_nb[:-1]))) if len(s_counts_nb) else np.array([], dtype=np.int64)
    )

    total_recv = int(np.sum(recv_counts))
    state_recv = np.empty(total_recv * chunks_per_state, dtype=np.uint64)

    r_counts_nb = np.array([recv_counts[r] for r in sources], dtype=np.int64)
    r_displs_nb = (
        np.concatenate(([0], np.cumsum(r_counts_nb[:-1]))) if len(r_counts_nb) else np.array([], dtype=np.int64)
    )

    # 5. Exchange
    graph_comm.Neighbor_alltoallv(
        [state_send, s_counts_nb * chunks_per_state * 8, s_displs_nb * chunks_per_state * 8, MPI.BYTE],
        [state_recv, r_counts_nb * chunks_per_state * 8, r_displs_nb * chunks_per_state * 8, MPI.BYTE],
    )
    graph_comm.Free()

    # 6. Unpack
    if total_recv > 0:
        return unpack_determinants_cy(size, recv_counts, state_recv, chunks_per_state)
    else:
        return [[] for _ in range(size)]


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


def get_job_tasks(rank, ranks, tasks_tot):
    """
    Return a tuple of job task indices for a particular rank.

    This function distribute the job tasks in tasks_tot
    over all the ranks.

    Note
    ----
    This is a primerly a MPI help function.

    Parameters
    ----------
    rank : int
        Current MPI rank/worker.
    ranks : int
        Number of MPI ranks/workers in total.
    tasks_tot : list
        List of task indices.
        Length is the total number of job tasks.

    """
    n_tot = len(tasks_tot)
    nj = n_tot // ranks
    rest = n_tot % ranks
    tasks = [tasks_tot[i] for i in range(nj * rank, nj * rank + nj)]
    if rank < rest:
        tasks.append(tasks_tot[n_tot - rest + rank])
    return tuple(tasks)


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
            f"spans [{-probe[2]}, {probe[1]}]. The width is set by block_tsqr's retained rank, "
            "computed from a replicated R, and must be rank-invariant."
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

    def __init__(self, comm, counts, offsets, dest_flags, width, budget_bytes, row_counts=None):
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

    def send_slot(self, i, w):
        """C-contiguous ``(counts[destinations[i]], w)`` block to fill with this rank's contribution
        to destination ``i``'s rows for the current ``w`` columns."""
        r0 = int(self.send_row_offsets[i])
        r1 = int(self.send_row_offsets[i + 1])
        return self._send_view(w)[r0:r1]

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
