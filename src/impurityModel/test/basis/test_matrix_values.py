"""How the elements of a stored matrix are kept: a row and the number of the value, the diagonal apart."""

import numpy as np
import pytest
import scipy.sparse as sps
from mpi4py import MPI

from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.ManyBodyUtils import OccupationWindow
from impurityModel.ed.SparseScatter import MOST_SHORT_NUMBERS, ValueTable
from impurityModel.test.basis.test_discovered_matrix import _admitted, _owned
from impurityModel.test.basis.test_sparse_matrix_build import _operator
from impurityModel.test.support.comms import COMMS


def _split(table, rows, elements, own=-1):
    """One column through ``split_off``."""
    ends = np.array([0, len(rows)], dtype=np.int64)
    return table.split_off(ends, np.asarray(rows, dtype=np.int64), np.asarray(elements, dtype=complex), np.array([own]))


def test_every_value_is_kept_once_and_comes_back_to_the_last_bit():
    rng = np.random.default_rng(1)
    different = rng.standard_normal((5000, 2)).view(complex)[:, 0]
    different[:3] = 0.1, 0.1 + 1e-16j, np.nextafter(0.1, 1)  # as close as two values can be
    elements = different[np.concatenate((np.arange(5000), rng.integers(0, 5000, 20_000)))]
    table = ValueTable()
    for part in np.array_split(elements, 7):
        numbers = _split(table, np.zeros(len(part)), part)[2]
        assert table.values()[numbers].tobytes() == part.tobytes()
    assert len(table) == 5000
    np.testing.assert_array_equal(table.values(), different)


def test_a_nan_is_one_value():
    """It is not equal to itself, so a table that compared numbers would take a new entry for each."""
    table = ValueTable()
    numbers = _split(table, np.zeros(100), np.full(100, np.nan))[2]
    assert len(table) == 1 and not numbers.any() and np.isnan(table.values()).all()


def test_the_element_in_a_columns_own_row_is_taken_out():
    table = ValueTable()
    ends = np.array([0, 3, 3, 5], dtype=np.int64)  # the second column is empty, the third has no diagonal element
    rows = np.array([7, 4, 9, 4, 7], dtype=np.int64)
    indptr, kept, numbers, diagonal = table.split_off(ends, rows, np.array([1.0, 2, 3, 3, 1 + 1j]), np.array([4, 5, 6]))
    np.testing.assert_array_equal(indptr, [0, 2, 2, 4])
    np.testing.assert_array_equal(kept, [7, 9, 4, 7])
    np.testing.assert_array_equal(table.values()[numbers], [1, 3, 3, 1 + 1j])
    np.testing.assert_array_equal(diagonal, [2, 0, 0])


def _many_values(n_values):
    """A Hermitian matrix with ``n_values`` different values off the diagonal, dense and stored."""
    n = 600
    rng = np.random.default_rng(3)
    upper = np.zeros((n, n), dtype=complex)
    places = np.triu_indices(n, 1)
    # A value and its conjugate are two, a real value is one.
    values = np.arange(1, n_values // 2 + 1) * (1e-4 + 2e-4j)
    values = np.resize(np.concatenate((values, [0.5] * (n_values % 2))), len(places[0]))
    upper[places] = values + 1.0
    dense = upper + upper.conj().T + np.diag(rng.standard_normal(n))
    return dense, DistributedSparseMatrix.from_dense(dense)


@pytest.mark.parametrize("n_values, number", [(MOST_SHORT_NUMBERS, np.uint16), (MOST_SHORT_NUMBERS + 1, np.uint32)])
@pytest.mark.parametrize("width", [1, 3, 7])
def test_more_values_than_two_bytes_can_number(n_values, number, width, monkeypatch):
    dense, matrix = _many_values(n_values)
    assert len(matrix._table) == n_values
    assert [numbers.dtype for *_, numbers in matrix._segments] == [number]
    x = np.random.default_rng(4).standard_normal((len(dense), 2 * width)).view(complex)
    for reads in "01":
        monkeypatch.setenv("MATVEC_DIRECT_READS", reads)
        assert matrix.exchange_plan(width).reads == (reads == "1")
        np.testing.assert_allclose(matrix.apply(x), dense @ x, atol=1e-10)
        np.testing.assert_allclose(matrix.matvec(x, "P", squared=True), np.abs(dense) ** 2 @ x, atol=1e-10)
    assert (matrix.to_scipy().toarray() == dense).all()


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("wide_rows", [False, True], ids=["int32", "int64"])
def test_segments_with_short_and_long_numbers_are_put_in_order_together(comm, wide_rows, monkeypatch):
    """The first columns are stored before the table has grown past 65,536 values, the later ones after that."""
    op, admitted = _operator(), _admitted(150)
    mine = _owned(admitted, comm)
    plain = DistributedSparseMatrix(op, 1, comm, window=None)
    mixed = DistributedSparseMatrix(op, 1, comm, window=None)
    if wide_rows:
        plain._slot_bits = mixed._slot_bits = 0
    for part in (mine[:1], mine[1:40], mine[40:]):
        plain.grow(part)
        mixed.grow(part)
        if len(mixed._table) < MOST_SHORT_NUMBERS:  # one column needs few of the values
            _split(mixed._table, np.zeros(MOST_SHORT_NUMBERS), np.arange(MOST_SHORT_NUMBERS) + 0.123)
    kinds = {numbers.dtype for *_, numbers in mixed._segments}
    if comm is None:
        assert kinds == {np.dtype(np.uint16), np.dtype(np.uint32)}
    for matrix in (plain, mixed):
        matrix.drop_columns(np.arange(matrix.rank + 1, matrix.n_p_local, 5))
        matrix.compact_p_slots()
        matrix.sort_p_slots()
    assert (plain.to_scipy("all") != mixed.to_scipy("all")).nnz == 0
    np.testing.assert_array_equal(plain.diagonal(), mixed.diagonal())
    x = np.random.default_rng((5, mixed.rank)).standard_normal((mixed.n_p_local, 4)).view(complex)
    for reads in "01":
        monkeypatch.setenv("MATVEC_DIRECT_READS", reads)
        np.testing.assert_array_equal(mixed.apply(x), plain.apply(x))


@pytest.mark.parametrize("comm", COMMS)
def test_a_matrix_with_nothing_off_its_diagonal(comm, monkeypatch):
    """Segments without entries still have their diagonal, wherever the columns are put; rank 0 has no column at all
    when there are several ranks."""
    ranks, rank = (1, 0) if comm is None else (comm.size, comm.rank)
    n = 0 if rank == 0 and ranks > 1 else 5 + rank
    offsets = np.cumsum([0] + [0 if r == 0 and ranks > 1 else 5 + r for r in range(ranks)])
    diagonal = np.arange(1.0, n + 1) + 10 * rank
    columns = sps.coo_array(
        (diagonal, (offsets[rank] + np.arange(n), np.arange(n))), shape=(int(offsets[-1]), n), dtype=complex
    )
    matrix = DistributedSparseMatrix.from_scipy(columns, comm)
    x = np.arange(2 * n).reshape(n, 2) + 1j
    for reads in "01":
        monkeypatch.setenv("MATVEC_DIRECT_READS", reads)
        np.testing.assert_array_equal(matrix.apply(x), diagonal[:, None] * x)
    assert matrix.nnz == n and matrix.p_nnz() == n
    np.testing.assert_array_equal(matrix.diagonal(), diagonal)


@pytest.mark.parametrize("comm", COMMS)
def test_the_diagonal_follows_its_columns(comm):
    """Through every way of renumbering them, also those of determinants the operator's limits exclude, which have
    none."""
    op, admitted = _operator(), _admitted(150)
    matrix = DistributedSparseMatrix(op, 1, comm, batch=200, window=OccupationWindow({frozenset(range(4)): (0, 2)}))
    mine = _owned(admitted, comm)

    def check(what):
        dense, off = matrix.to_scipy("P").toarray(), matrix.row_offset("P")
        want = dense[off + np.arange(matrix.n_p_local), np.arange(matrix.n_p_local)]
        np.testing.assert_array_equal(matrix.diagonal(), want, err_msg=what)
        k_diagonal = matrix.k_diagonal()[matrix.p_to_k_slot()]
        stored = matrix.diagonal() != 0
        np.testing.assert_allclose(matrix.diagonal()[stored], k_diagonal[stored], atol=1e-13, err_msg=what)
        return int(stored.sum()), int((~stored).sum())

    for part in range(3):
        matrix.grow(mine[part::3])
    counts = [check("grown")]
    matrix.sort_p_slots()
    counts.append(check("sorted"))
    assert counts[0] == counts[1]
    totals = np.array(counts[0]) if comm is None else comm.allreduce(np.array(counts[0]), op=MPI.SUM)
    assert totals.min() > 0, "the limits must exclude some of the determinants and not all"
    matrix.drop_columns(np.arange(0, matrix.n_p_local, 3))
    check("some dead")
    matrix.compact_p_slots()
    check("compacted")
    matrix.set_p_keys(mine[::2])
    check("other columns")
    assert matrix.drop_frontier()
    check("without the frontier")
    matrix.build_columns()
    check("built again")


def test_an_element_takes_six_bytes():
    op = _operator()
    matrix = DistributedSparseMatrix(op, 1, None, keep_frontier=False, window=None)
    matrix.admit_keys(_owned(_admitted(200), None))
    matrix.build_columns()
    elements = sum(packed.nbytes + numbers.nbytes for _, _, packed, numbers in matrix._segments)
    assert elements == 6 * (matrix.nnz - np.count_nonzero(matrix.diagonal())) > 0
    held, matrix._segments = matrix.nbytes, []
    assert held - matrix.nbytes == elements + 8 * (matrix.n_p_local + 1)


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("many_values", ["never", "after", "before"])
@pytest.mark.parametrize("wide_rows", [False, True], ids=["int32", "int64"])
@pytest.mark.parametrize("frontier", [False, True], ids=["PHP", "frontier"])
def test_a_small_matrix_on_top(comm, many_values, wide_rows, frontier, monkeypatch):
    """The sum is another matrix: this one, whose columns it shares in part, stays what it was."""
    op, admitted = _operator(), _admitted(150)
    matrix = DistributedSparseMatrix(op, 1, comm, keep_frontier=frontier, window=None)
    if wide_rows:
        bits, matrix._slot_bits = matrix._slot_bits, 0
    mine = _owned(admitted, comm)
    others = np.arange(MOST_SHORT_NUMBERS) + 0.123
    if many_values == "before":
        _split(matrix._table, np.zeros(len(others)), others)
    if frontier:
        for part in (mine[:20], mine[20:60], mine[60:]):
            matrix.grow(part)
    else:
        matrix.admit_keys(mine)
        matrix.build_columns()
    if wide_rows:  # the entries to add are stored as int32
        matrix._slot_bits = bits
    before = matrix.toarray()
    if comm is not None:
        comm.Allreduce(MPI.IN_PLACE, before)
    n = len(before)
    rng = np.random.default_rng(6)
    rows = rng.permutation(n)[:12]
    block = rng.standard_normal((12, 24)).view(complex)
    block = block + block.conj().T
    if many_values == "before":  # its number is short, those of the stored columns are long
        block[:] = others[5]
    block[3, :] = block[:, 3] = 0
    want = before.copy()
    want[np.ix_(rows, rows)] += block
    if many_values == "after":
        _split(matrix._table, np.zeros(len(others)), others)

    x = np.random.default_rng(7).standard_normal((n, 6)).view(complex)
    first = matrix.row_offset("P")
    here = slice(first, first + matrix.n_p_local)

    def check(m, dense):
        for reads in "01":
            monkeypatch.setenv("MATVEC_DIRECT_READS", reads)
            assert m.exchange_plan(3).reads == (reads == "1")
            np.testing.assert_allclose(m.apply(x[here]), (dense @ x)[here], atol=1e-11)
        np.testing.assert_allclose(m.diagonal(), np.diag(dense)[here], atol=1e-13)
        np.testing.assert_allclose(m.to_scipy().toarray(), dense[:, here], atol=1e-13)

    monkeypatch.setenv("MATVEC_DIRECT_READS", "1")
    matrix.apply(x[here])  # orders the entries of its columns
    known = len(matrix._table)
    total = matrix.plus(rows, block)
    check(total, want)
    check(matrix, before)
    check(total, want)
    assert len(matrix._table) == known
    if frontier:  # not with the operator, which knows nothing of the block
        kept = matrix.p_to_k_slot()
        np.testing.assert_allclose(total.matvec(x[here], "all")[kept], (want @ x)[here], atol=1e-11)
    if many_values != "never" and comm is None:
        assert {numbers.dtype for *_, numbers in total._segments} >= {np.dtype(np.uint32)}
    shared = [i for i, segment in enumerate(matrix._segments) if total._segments[i] is segment]
    assert comm is not None or len(shared) < len(matrix._segments)


@pytest.mark.parametrize("comm", COMMS)
def test_a_small_matrix_shares_the_columns_it_does_not_change(comm):
    """Making it takes no more than the columns it changes: through scipy it was 80 bytes for each element."""
    matrix = DistributedSparseMatrix(_operator(), 1, comm, window=None)
    mine = _owned(_admitted(150), comm)
    for part in (mine[:10], mine[10:]):
        matrix.grow(part)
    rows = np.array([0, 3])  # rank 0's first segment
    total = matrix.plus(rows, np.full((2, 2), 0.7))
    changed = [total._segments[i] is not segment for i, segment in enumerate(matrix._segments)]
    assert changed == ([True, False] if matrix.rank == 0 else [False] * len(changed))
