# ===========================================================================
# MPI pack/unpack + dense multi-state helpers
# ===========================================================================
# Buffer packing/unpacking of determinants and psis for the sparse graph-alltoall
# redistribution (MpiUtils.cpp), plus the dense multi-state utilities (inner_multi,
# add_scaled_multi).

from MpiUtils cimport pack_block_count as c_pack_block_count, pack_block_fill as c_pack_block_fill, unpack_block_fused as c_unpack_block_fused
import numpy as np


def pack_determinants_ordered_cy(list dets, int64_t[:] order, size_t chunks_per_state):
    """Pack ``dets[order[i]]`` into one flat ``uint64`` buffer, in the order given.

    Duplicates are kept: a lookup has to answer for every query it was given, in the order it was given them.
    """
    cdef Py_ssize_t n = order.shape[0]
    out = np.empty(<Py_ssize_t>(n * <Py_ssize_t>chunks_per_state), dtype=np.uint64)
    if n == 0 or chunks_per_state == 0:
        return out
    cdef uint64_t[::1] view = out
    cdef SlaterDeterminant sd
    cdef Py_ssize_t i, c, base
    for i in range(n):
        sd = <SlaterDeterminant?>dets[order[i]]
        if sd.s.size() != chunks_per_state:
            raise ValueError(
                f"determinant of {sd.s.size()} chunks packed into a {chunks_per_state}-chunk buffer"
            )
        base = i * <Py_ssize_t>chunks_per_state
        for c in range(<Py_ssize_t>chunks_per_state):
            view[base + c] = sd.s[c]
    return out


def packed_owners(const uint64_t[::1] buf, size_t chunks_per_state, int comm_size):
    """The rank that owns each determinant packed flat in ``buf`` (``routing_hash() % comm_size``), as ``int64``."""
    cdef Py_ssize_t n = 0 if chunks_per_state == 0 else buf.shape[0] // <Py_ssize_t>chunks_per_state
    out = np.empty(n, dtype=np.int64)
    cdef int64_t[::1] view = out
    cdef Py_ssize_t i
    with nogil:
        for i in range(n):
            view[i] = <int64_t>(
                SlaterDeterminant_cpp[uint64_t].routing_hash_of(&buf[i * <Py_ssize_t>chunks_per_state], chunks_per_state)
                % <uint64_t>comm_size
            )
    return out


def inner_multi(states_a, states_b):
    """
    Compute inner products between two sequences of width-1 ``ManyBodyState`` blocks.
    Returns a complex numpy array of shape (len(states_a), len(states_b)).

    Non-list sequences (e.g. a SparseKrylovDense column store) are materialized into a
    list first. Each pair is merge-joined on its own supports (``columns_inner_cy``):
    no block over the union of the columns' supports is built, which for independently
    supported columns was (union rows x width) dense amplitudes and most of the time.
    """
    if not isinstance(states_a, list):
        states_a = list(states_a)
    if not isinstance(states_b, list):
        states_b = list(states_b)
    return columns_inner_cy(states_a, states_b)


def support_stats(list states):
    """Union-support statistics of a list of width-1 ``ManyBodyState`` blocks
    (rank-local, no MPI).

    Returns ``(union_size, total_nnz)``: the number of distinct determinants in the
    union support of ``states`` and the total number of stored coefficients. The dense
    fill ratio of the block is ``total_nnz / (union_size * len(states))`` — the fraction
    of a dense ``(union_size x len(states))`` coefficient matrix that is actually
    nonzero, which is the break-even measure for a columnar (dense-over-support)
    Krylov storage vs a list of independent width-1 blocks.
    """
    cdef vector[SlaterDeterminant_cpp[uint64_t]] support
    cdef ManyBodyState ms
    cdef size_t total_nnz = 0
    cdef Py_ssize_t row, nr
    for obj in states:
        ms = <ManyBodyState?>obj
        nr = <Py_ssize_t>ms.b.rows()
        total_nnz += <size_t>nr
        for row in range(nr):
            support.push_back(ms.b.key(row))
    sort(support.begin(), support.end())
    support.erase(unique(support.begin(), support.end()), support.end())
    return (<size_t>support.size(), total_nnz)
