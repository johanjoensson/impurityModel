"""``MATVEC_DIRECT_READS``: the ``rows="P"`` product computed by reading the other ranks' vectors.

``DistributedSparseMatrix`` stores columns, so its product normally sends partial sums of rows to their owners. The
stored ``P H P`` is Hermitian, so a rank can instead compute its own rows from its own columns once it can read the
whole input vector, of which the ranks of a node keep one copy (``node_shared.NodeSharedVector``).

Pinned here: the two products agree for every width, row format, translation table and dead column; they agree when
the block goes through in rounds, when a rank (rank 0 included) owns nothing, and across several nodes of unequal
size; reading reorders the stored columns without changing the matrix, and follows every change of it; a stored matrix
that is not Hermitian and a rank without shared memory send every rank back to the scattered product, never some of
them; and the memory guards charge the shared copy once per node.
"""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import DistributedSparseMatrix as matrix_module
from impurityModel.ed import mpi_comm, node_memory, node_shared
from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, OccupationWindow
from impurityModel.test.basis.test_discovered_matrix import _admitted, _owned
from impurityModel.test.basis.test_sparse_matrix_build import N_ORB, _operator
from impurityModel.test.support.comms import COMMS

needs_two_ranks = pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs a rank that differs from another")


@pytest.fixture
def world():
    """A communicator of this test's own: what is cached on it cannot come from another test."""
    comm = MPI.COMM_WORLD.Dup()
    yield comm
    mpi_comm.forget_comm(comm)
    comm.Free()


def _block(matrix, width, seed=5):
    rng = np.random.default_rng((seed, matrix.rank))
    return rng.standard_normal((matrix.n_p_local, 2 * width)).view(complex)


def _both(matrix, width, monkeypatch, reads=True, **kwargs):
    """``(scattered, read)`` products of one block; ``reads`` is whether the second is expected to read."""
    x = _block(matrix, width)
    monkeypatch.setenv("MATVEC_DIRECT_READS", "0")
    assert not matrix.exchange_plan(width).reads
    scattered = matrix.matvec(x, rows="P", **kwargs)
    monkeypatch.setenv("MATVEC_DIRECT_READS", "1")
    plan = matrix.exchange_plan(width)
    assert plan.reads == reads
    return scattered, matrix.matvec(x, rows="P", plan=plan, **kwargs)


def _agree(pair):
    scattered, read = pair
    np.testing.assert_allclose(read, scattered, rtol=0, atol=1e-13 * max(1.0, np.abs(scattered).max(initial=0.0)))


def _matrix(comm, admitted, op=None, stages=1, window=None, **kwargs):
    matrix = DistributedSparseMatrix(_operator() if op is None else op, 1, comm, window=window, **kwargs)
    mine = _owned(admitted, comm)
    for part in range(stages):
        matrix.grow(mine[part::stages])
    return matrix


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("wide_rows", [False, True], ids=["int32", "int64"])
@pytest.mark.parametrize("form", ["frontier", "no frontier", "dead columns"])
def test_reading_gives_the_scattered_product(comm, wide_rows, form, monkeypatch):
    matrix = DistributedSparseMatrix(_operator(), 1, comm, window=None)
    if wide_rows:
        matrix._slot_bits = 0
    mine = _owned(_admitted(150), comm)
    for part in range(3):  # several segments
        matrix.grow(mine[part::3])
    assert {packed.dtype.type for _, _, packed, _ in matrix._segments} <= {np.int64 if wide_rows else np.int32}
    if form == "no frontier":
        assert matrix.drop_frontier()
        if wide_rows:  # drop_frontier picks the narrow format again
            matrix._segments = [(c0, ip, matrix._as_width(pk, True), nr) for c0, ip, pk, nr in matrix._segments]
    elif form == "dead columns":
        matrix.drop_columns(np.arange(matrix.rank, matrix.n_p_local, 4))
    for width in (1, 2, 3, 4, 5, 6, 7, 8, 11):
        _agree(_both(matrix, width, monkeypatch))
    _agree(_both(matrix, 3, monkeypatch, squared=True))


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("wide_rows", [False, True], ids=["int32", "int64"])
def test_reading_only_reorders_the_stored_columns(comm, wide_rows, monkeypatch):
    """The entries with a row in ``P`` move to the front of their column. Everything else reads the same matrix: the
    scattered products are the same to the last bit, also for the rows outside ``P``."""
    matrix = DistributedSparseMatrix(_operator(), 1, comm, window=None)
    if wide_rows:
        matrix._slot_bits = 0
    mine = _owned(_admitted(150), comm)
    for part in range(2):
        matrix.grow(mine[part::2])
    x = _block(matrix, 3)
    monkeypatch.setenv("MATVEC_DIRECT_READS", "0")
    before = {rows: matrix.matvec(x, rows=rows) for rows in ("all", "P")}
    stored, diagonal = matrix.to_scipy("all"), matrix.diagonal()
    order = [packed.copy() for _, _, packed, _ in matrix._segments]
    monkeypatch.setenv("MATVEC_DIRECT_READS", "1")
    plan = matrix.exchange_plan(3)
    assert plan.reads and plan.inside is not None
    moved = any(not np.array_equal(old, new[2]) for old, new in zip(order, matrix._segments))
    assert moved if comm is None else comm.allreduce(moved, op=MPI.LOR)
    in_places = sum(len(where) for _, where in plan.inside)
    assert in_places + np.count_nonzero(matrix.diagonal()) == matrix.p_nnz()
    n_bytes, matrix._inside = matrix.nbytes, None
    assert n_bytes - matrix.nbytes == 4 * in_places + 8 * (matrix.n_p_local + len(matrix._segments))
    monkeypatch.setenv("MATVEC_DIRECT_READS", "0")
    for rows, product in before.items():
        np.testing.assert_array_equal(matrix.matvec(x, rows=rows), product)
    assert (matrix.to_scipy("all") != stored).nnz == 0
    np.testing.assert_array_equal(matrix.diagonal(), diagonal)


@pytest.mark.parametrize("comm", COMMS)
def test_reading_follows_every_change_of_the_matrix(comm, monkeypatch):
    """What reading keeps for one state of the matrix must not outlive it: a product after each kind of change."""
    matrix = DistributedSparseMatrix(_operator(), 1, comm, window=None)
    mine = _owned(_admitted(200), comm)
    changes = {
        "grown": lambda: matrix.grow(mine[: len(mine) // 2]),
        "grown again": lambda: matrix.grow(mine[len(mine) // 2 :]),
        "columns dropped": lambda: matrix.drop_columns(np.arange(matrix.rank, matrix.n_p_local, 3)),
        "compacted": matrix.compact_p_slots,
        "sorted": matrix.sort_p_slots,
        "another basis": lambda: matrix.set_p_keys(sorted(mine[1::2])),
        "frontier dropped": matrix.drop_frontier,
    }
    for name, change in changes.items():
        change()
        assert matrix._inside is None, name
        _agree(_both(matrix, 3, monkeypatch))
    assert matrix._inside is None, "without a frontier every stored entry is read"


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("columns", ["admitted, not built", "in no segment"])
def test_columns_that_are_not_stored_give_zero_rows(comm, columns, monkeypatch):
    """The product overwrites a reused output block: a row without a stored column must not keep what was there."""
    monkeypatch.setenv("MATVEC_DIRECT_READS", "1")
    if columns == "in no segment":
        matrix = _matrix(comm, _admitted(150))
        matrix._segments, matrix._diag = [], np.zeros(matrix.n_p_local, dtype=complex)
    else:
        matrix = DistributedSparseMatrix(_operator(), 1, comm, keep_frontier=False, window=None)
        matrix.admit_keys(_owned(_admitted(150), comm))
    plan = matrix.exchange_plan(3)
    assert plan.reads
    out = np.full((matrix.n_p_local, 3), np.nan + 0j)
    np.testing.assert_array_equal(matrix.matvec(_block(matrix, 3), rows="P", plan=plan, out=out), 0.0)


@pytest.mark.parametrize("comm", COMMS)
def test_more_rows_than_int32_numbers_are_scattered(comm, monkeypatch):
    matrix = _matrix(comm, _admitted(150))
    n_total = matrix.shape[0]
    monkeypatch.setattr(matrix_module, "_MAX_READ_ROWS", n_total - 1)
    scattered, fallen_back = _both(matrix, 2, monkeypatch, reads=False)
    np.testing.assert_array_equal(fallen_back, scattered)
    monkeypatch.setattr(matrix_module, "_MAX_READ_ROWS", n_total)
    _agree(_both(matrix, 2, monkeypatch))


@pytest.mark.mpi
def test_a_block_wider_than_the_bound_goes_through_in_rounds(world, monkeypatch):
    matrix = _matrix(world, _admitted(150))
    n_total = world.allreduce(matrix.n_p_local)
    sharing = mpi_comm.node_group(world).smallest  # the ranks that pay for a node's copy together
    for columns in (1, 2, 5):
        monkeypatch.setenv("GS_MATVEC_EXCHANGE_BYTES", str(-(-16 * n_total * columns // sharing)))
        monkeypatch.setenv("MATVEC_DIRECT_READS", "1")
        plan = matrix.exchange_plan(5)
        if world.size > 1:
            assert [c1 - c0 for c0, c1 in plan.vector.rounds(5)] == {1: [1] * 5, 2: [2, 2, 1], 5: [5]}[columns]
        _agree(_both(matrix, 5, monkeypatch))


@pytest.mark.mpi
@needs_two_ranks
@pytest.mark.parametrize("without", ["first", "last"])
def test_a_rank_without_rows_takes_part(world, without, monkeypatch):
    empty = 0 if without == "first" else world.size - 1
    admitted = [d for d in _admitted(200) if d.routing_hash() % world.size != empty]
    matrix = _matrix(world, admitted)
    assert (matrix.n_p_local == 0) == (world.rank == empty)
    for width in (1, 4):
        _agree(_both(matrix, width, monkeypatch))
    assert matrix.drop_frontier()
    _agree(_both(matrix, 4, monkeypatch))


@pytest.mark.mpi
@needs_two_ranks
@pytest.mark.parametrize("nodes", ["cyclic", "block", "single"])
def test_across_nodes_every_row_is_sent_once_per_node(world, nodes, monkeypatch):
    """Ranks that are told they are on different nodes: the vector has to cross, also between nodes of unequal size."""
    node_of = {"cyclic": lambda r, n: r % 2, "block": lambda r, n: 2 * r // n, "single": lambda r, n: r}[nodes]
    if not mpi_comm.node_group(world).one_node:
        pytest.skip("on several real nodes the other tests cross them, and ranks of two of them cannot share memory")
    mpi_comm.forget_comm(world)
    monkeypatch.setattr(mpi_comm, "_split_by_node", lambda comm: comm.Split(node_of(comm.rank, comm.size)))
    matrix = _matrix(world, _admitted(150))
    for width in (3, 1):
        _agree(_both(matrix, width, monkeypatch))
    group = mpi_comm.node_group(world)
    assert not group.one_node
    nodes = [node_of(r, world.size) for r in range(world.size)]
    assert sorted(nodes[d] for d in group.destinations) == sorted(set(nodes) - {nodes[world.rank]})
    received = [r for part, node in zip(world.allgather(group.sources), nodes) if node == nodes[0] for r in part]
    assert sorted(received) == [r for r in range(world.size) if nodes[r] != nodes[0]]


@pytest.mark.parametrize("comm", COMMS)
def test_a_matrix_that_is_not_hermitian_is_scattered(comm, monkeypatch):
    """Reading would multiply by the conjugate transpose. Three ways to store such a matrix."""
    hop = ManyBodyOperator({((0, "c"), (1, "a")): 0.3 + 0.1j, ((2, "c"), (2, "a")): 1.0})
    matrix = _matrix(comm, _admitted(150), hop)
    scattered, fallen_back = _both(matrix, 2, monkeypatch, reads=False)
    np.testing.assert_array_equal(fallen_back, scattered)

    # Determinants outside the window have a column, but no other column has their row.
    limited = OccupationWindow({frozenset(range(N_ORB // 2)): (0, 2)})
    matrix = _matrix(comm, _admitted(150), window=limited)
    scattered, fallen_back = _both(matrix, 2, monkeypatch, reads=False)
    np.testing.assert_array_equal(fallen_back, scattered)

    late = _matrix(comm, _admitted(150), stages=3, keep_frontier=False)  # early columns lack the later rows
    scattered, fallen_back = _both(late, 2, monkeypatch, reads=False)
    np.testing.assert_array_equal(fallen_back, scattered)


@pytest.mark.parametrize("comm", COMMS)
def test_one_small_asymmetric_element_is_noticed(comm, monkeypatch):
    matrix = _matrix(comm, _admitted(150))
    monkeypatch.setenv("MATVEC_DIRECT_READS", "1")
    assert matrix.exchange_plan(2).reads
    if matrix.rank == 0:  # one element of a column of rank 0, in a row that is another column
        for i, (first, indptr, packed, numbers) in enumerate(matrix._segments):
            owner, slot = matrix._decode(packed)
            column = np.repeat(np.arange(first, first + len(indptr) - 1), np.diff(indptr))
            other = np.flatnonzero((owner == 0) & (slot != matrix._p_kslot[column]) & (slot < matrix.n_k_local))
            other = other[matrix._k_pslot[slot[other]] >= 0]
            if len(other):
                one = np.array([0, 1]), np.array([-1]), matrix._values_now()[numbers[other[:1]]] + 1e-6j
                changed = numbers.copy()
                changed[other[0]] = matrix._table.split_off(*one, np.array([0]))[2][0]
                matrix._segments[i] = first, indptr, packed, changed
                break
        else:
            pytest.fail("rank 0 stores no element between two of its own columns")
    matrix.drop_columns([])  # a new epoch: the check runs again
    assert not matrix.exchange_plan(2).reads


@pytest.mark.mpi
@needs_two_ranks
@pytest.mark.parametrize("one_node", [True, False], ids=["one node", "several nodes"])
def test_one_rank_without_shared_memory_sends_every_rank_back(world, one_node, monkeypatch):
    """Also the ranks of the other nodes, whose own memory is fine."""
    if not one_node:
        monkeypatch.setattr(mpi_comm, "_split_by_node", lambda comm: comm.Split(comm.rank % 2))
    matrix = _matrix(world, _admitted(150))
    reserve = node_shared._reserve

    def full_on_the_last_rank(fd, n_bytes, rank, size):
        if world.rank == world.size - 1:
            raise OSError("no space left on device")
        reserve(fd, n_bytes, rank, size)

    monkeypatch.setattr(node_shared, "_reserve", full_on_the_last_rank)
    scattered, fallen_back = _both(matrix, 3, monkeypatch, reads=False)
    np.testing.assert_array_equal(fallen_back, scattered)
    monkeypatch.setattr(node_shared, "_SHM_DIR", "/nonexistent")
    matrix.drop_columns([])
    assert not matrix.exchange_plan(3).reads


@pytest.mark.mpi
@needs_two_ranks
def test_a_width_that_differs_between_ranks_is_an_error_on_all_of_them(world, monkeypatch):
    matrix = _matrix(world, _admitted(50))
    monkeypatch.setenv("MATVEC_DIRECT_READS", "1")
    with pytest.raises(RuntimeError, match="block width disagrees"):
        matrix.exchange_plan(1 + (world.rank == 0))


@pytest.mark.mpi
def test_the_shared_copy_is_charged_once_per_node_and_leaves_no_file(world):
    n_bytes, limit = 64 << 20, node_memory.MemoryLimit(np.inf, node_ranks=world.size)
    before, raw_before = limit.held(), node_memory.current_rss_bytes()
    memory = node_shared.node_shared_memory(world, n_bytes)
    if memory is None:  # the same on every rank
        pytest.skip(f"no room for {n_bytes >> 20} MiB in {node_shared._SHM_DIR}")
    block = memory.block(n_bytes // 32, 2)
    part = len(block) // world.size
    block[part * world.rank : part * (world.rank + 1)] = world.rank + 1
    world.Barrier()
    assert block[:: part or 1, 0][: world.size].real.tolist() == [r + 1.0 for r in range(world.size)]
    assert block.sum().real == 2 * part * sum(range(1, world.size + 1))  # every page read by every rank
    world.Barrier()
    slack = 12 << 20
    assert abs(node_memory.current_rss_bytes() - raw_before - n_bytes) < slack
    assert abs(limit.held() - before - n_bytes // world.size) < slack
    with open("/proc/self/maps") as maps:
        ours = [line for line in maps if "/impurityModel-" in line]
    assert ours and all(line.rstrip().endswith("(deleted)") for line in ours)
    del block, memory
    assert abs(node_memory.current_rss_bytes() - raw_before) < slack
    world.Barrier()


@pytest.mark.mpi
@needs_two_ranks
def test_forgetting_a_communicator_frees_its_node_communicator(monkeypatch):
    comm = MPI.COMM_WORLD.Dup()
    monkeypatch.setattr(mpi_comm, "_split_by_node", lambda c: c.Split(c.rank % 2))
    node = mpi_comm.node_group(comm).node
    assert mpi_comm.node_group(comm).node is node and node.size < comm.size
    mpi_comm.forget_comm(comm)
    assert node == MPI.COMM_NULL
    assert id(comm) not in mpi_comm._node_group_cache
    comm.Free()
