"""One copy per node of a block vector whose rows are spread over the ranks.

A rank that needs other ranks' rows can have them sent, or read them where they are. Within a node the second is far
cheaper: :class:`NodeSharedVector` lays the rows of all ranks out in memory that every rank of the node maps, each rank
writes its own rows, and after a barrier all of them read. Rows from other nodes are sent once per node, straight into
that memory (:class:`~impurityModel.ed.mpi_comm.NodeGroup`).

The memory is a file in ``/dev/shm`` that is unlinked as soon as every rank has mapped it, so it goes with the last
rank's last reference. An MPI shared-memory window would need a collective ``Free``, which the garbage collector must
never run (see the MPI rules in ``CLAUDE.md``).
"""

import mmap
import os
import tempfile

import numpy as np
from mpi4py import MPI

from impurityModel.ed.memory_estimate import charge_once_per_node, peak_rss_bytes
from impurityModel.ed.mpi_comm import _cached_dist_graph, node_group
from impurityModel.ed.SparseScatter import memory_fence

_SHM_DIR = "/dev/shm"
_COMPLEX_BYTES = 16


class NodeSharedMemory:
    """``n_bytes`` that the ``ranks`` ranks of a node map together. Made by :func:`node_shared_memory`; freed with its
    last reference, by each rank on its own."""

    def __init__(self, buffer, n_bytes, ranks):
        self._buffer = buffer
        self.n_bytes = int(n_bytes)
        self.ranks = int(ranks)
        #: Bytes from the start that have been in use: what this rank's resident set can hold of the memory.
        self.touched = 0
        #: This rank's peak resident set before the memory existed.
        self.peak_before = peak_rss_bytes()
        charge_once_per_node(self)

    def block(self, rows, width):
        """The first ``rows * width`` complex numbers as a ``(rows, width)`` array."""
        self.touched = max(self.touched, rows * width * _COMPLEX_BYTES)
        return np.frombuffer(self._buffer, dtype=complex, count=rows * width).reshape(rows, width)


def _reserve(fd, n_bytes, rank, size):
    """Allocate this rank's part of the file now: a full file system is an error here, where it would be a crash at the
    first write later, and the pages end up spread over the memory of all the node's processors."""
    begin, end = (n_bytes * r // size for r in (rank, rank + 1))
    if end > begin:
        os.posix_fallocate(fd, begin, end - begin)


def node_shared_memory(node, n_bytes):
    """:class:`NodeSharedMemory` over the communicator ``node``, or ``None`` on every rank when any of them cannot have
    it. **Collective on** ``node``, whose ranks must be able to share memory."""
    n_bytes = max(int(n_bytes), 1)
    path, fd, buffer = None, -1, None
    if node.rank == 0:
        try:
            fd, path = tempfile.mkstemp(prefix="impurityModel-", dir=_SHM_DIR)
            os.ftruncate(fd, n_bytes)
        except OSError:
            pass  # told to the others below: they find no path, or a file too short to map
    path = node.bcast(path, root=0)
    if path is not None:
        try:
            if node.rank != 0:
                fd = os.open(path, os.O_RDWR)
            _reserve(fd, n_bytes, node.rank, node.size)
            buffer = mmap.mmap(fd, n_bytes)
        except (OSError, ValueError):
            pass
    everyone = node.allreduce(buffer is not None, op=MPI.LAND)
    if node.rank == 0 and path is not None:
        os.unlink(path)
    if fd >= 0:
        os.close(fd)
    return NodeSharedMemory(buffer, n_bytes, node.size) if everyone else None


class NodeSharedVector:
    """A block vector's rows of all ranks, readable by every rank: rank ``r``'s are at ``start[r]`` and on.

    Parameters
    ----------
    comm : mpi4py communicator
        The ranks that hold the vector; they may be on several nodes.
    counts : (comm.size,) int ndarray
        Rows per rank.
    width : int
        The widest block it will be asked for, equal on every rank.
    bytes_per_rank : int
        Bound on the memory, per rank on a node. A wider block goes through in rounds of :attr:`columns` columns.
    memory : NodeSharedMemory, optional
        Memory to reuse if it is large enough.

    ``memory`` is ``None`` afterwards, on every rank, when some rank could not have it. Making one, :meth:`share` and
    :meth:`done` are **collective**.
    """

    def __init__(self, comm, counts, width, bytes_per_rank, memory=None):
        self.rank = comm.rank
        self.group = node_group(comm)
        self.counts = np.asarray(counts, dtype=np.int64)
        self.start = np.concatenate(([0], np.cumsum(self.counts)[:-1])).astype(np.int64)
        self.n_total = int(self.counts.sum())
        column = max(self.n_total, 1) * _COMPLEX_BYTES
        #: Columns per round: the same on every rank, as every number that goes into it is.
        self.columns = max(1, min(max(int(width), 1), self.group.smallest * int(bytes_per_rank) // column))
        need = column * self.columns
        if memory is None or memory.n_bytes < need:
            memory = node_shared_memory(self.group.node, need)
            if not comm.allreduce(memory is not None, op=MPI.LAND):
                memory = None
        self.memory = memory
        self.graph = None
        if memory is not None and not self.group.one_node:
            self.graph = _cached_dist_graph(comm, self.group.sources, self.group.destinations)

    def rounds(self, width):
        """``[(c0, c1), ...]``: the columns of a ``width``-wide block that go through together."""
        return [(c0, min(c0 + self.columns, width)) for c0 in range(0, int(width), self.columns)]

    def share(self, rows):
        """Put this rank's ``rows`` in place and return the ``(n_total, width)`` block once all ranks' are there. It
        stays valid until this rank calls :meth:`done`."""
        n, width = rows.shape
        x = self.memory.block(self.n_total, width)
        mine = x[self.start[self.rank] : self.start[self.rank] + n]
        mine[...] = rows
        if self.graph is not None:
            to, of = self.group.destinations, self.group.sources
            one_row = MPI.C_DOUBLE_COMPLEX.Create_contiguous(
                width
            ).Commit()  # displacements count rows: they fit an int
            self.graph.Neighbor_alltoallv(
                [mine, np.full(len(to), n, dtype=np.int64), np.zeros(len(to), dtype=np.int64), one_row],
                [x, self.counts[of], self.start[of], one_row],
            )
            one_row.Free()
        self._barrier()
        return x

    def done(self):
        """This rank has read what it needs; nobody overwrites the block before every rank of the node says so."""
        self._barrier()

    def _barrier(self):
        memory_fence()
        self.group.node.Barrier()
        memory_fence()
