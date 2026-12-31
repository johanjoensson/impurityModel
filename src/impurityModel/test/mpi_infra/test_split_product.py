"""``MATVEC_APPLY_PLAN``: the stored columns built from plans, and the ``rows="all"`` product computed from the operator
(``split_product.SplitProduct``).

While a basis grows, ``DistributedSparseMatrix`` can compute ``H x`` over all of ``K`` from a plan of what the operator
does to the admitted determinants, instead of from the stored columns.

Pinned here: columns from plans hold the same elements as columns made one determinant at a time, also when one rank
cannot make a plan; the two products agree on every row of ``K``, for every width, with and without restrictions, and
after every kind of change of the basis; one plan serves all products between two changes; a block goes through in
rounds when it has to; ranks that own nothing take part; when one rank cannot make a plan, all of them use the stored
columns, and none asks again; and what the products keep is counted, and freed once the basis has stopped growing.
"""

from itertools import pairwise

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import DistributedSparseMatrix as matrix_module
from impurityModel.ed import memory_estimate, split_product
from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.ManyBodyUtils import OccupationWindow, SlaterDeterminant
from impurityModel.test.basis.test_discovered_matrix import _admitted, _owned
from impurityModel.test.basis.test_sparse_matrix_build import _operator
from impurityModel.test.support.comms import COMMS

needs_two_ranks = pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs a rank that differs from another")

LIMITS = {frozenset(range(4)): (1, 3), frozenset(range(2, 12)): (4, 5)}


def _determinants(n, comm, words=1):
    """This rank's share of ``n`` determinants, padded with empty orbitals to ``words`` words."""
    padded = [SlaterDeterminant((*d, *[0] * (words - 1))) for d in _admitted(n)]
    return _owned(padded, comm)


def _matrix(comm, n=150, words=1, limits=None):
    matrix = DistributedSparseMatrix(_operator(), words, comm, window=OccupationWindow(limits))
    matrix.grow(_determinants(n, comm, words))
    return matrix


def _block(matrix, width, seed=5):
    rng = np.random.default_rng((seed, matrix.rank))
    return rng.standard_normal((matrix.n_p_local, 2 * width)).view(complex)


def _both(matrix, width, monkeypatch, refused=False):
    """``(stored, computed)`` products of one block, the second without a look at the stored columns."""
    x = _block(matrix, width)
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "0")
    stored = matrix.matvec(x, rows="all")
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")
    with monkeypatch.context() as patch:
        if not refused:
            patch.setattr(matrix_module, "scatter_discovered", None)
        out = np.full_like(stored, np.nan)
        assert matrix.matvec(x, rows="all", out=out) is out
    assert (matrix._split is None) == refused
    return stored, out


def _agree(pair):
    stored, computed = pair
    np.testing.assert_allclose(computed, stored, rtol=0, atol=1e-13 * max(1.0, np.abs(stored).max(initial=0.0)))


def _columns(matrix):
    """``{determinant: {determinant: element}}``: this rank's stored columns. **Collective**."""
    own = [tuple(map(int, det)) for det in matrix.keys_of(np.arange(matrix.n_k_local))]
    everywhere = [own] if matrix.comm is None else matrix.comm.allgather(own)
    columns = {}
    values, diagonal = matrix._values_now(), matrix.diagonal()
    for first, indptr, packed, numbers in matrix._segments:
        owner, slot = matrix._decode(packed)
        rows = [everywhere[r][s] for r, s in zip(owner.tolist(), slot.tolist(), strict=True)]
        for i, (a, b) in enumerate(pairwise(indptr.tolist())):
            column = dict(zip(rows[a:b], values[numbers[a:b]].tolist(), strict=True))
            assert len(column) == b - a, "a row comes twice"
            det = own[matrix.p_to_k_slot()[first + i]]
            assert det not in column, "the diagonal is not among the others"
            if diagonal[first + i]:
                column[det] = complex(diagonal[first + i])
            columns[det] = column
    assert len(columns) == matrix.n_p_local
    return columns


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("batch", [1 << 19, 300])
@pytest.mark.parametrize("words, limits", [(1, None), (2, LIMITS)], ids=["free", "limited"])
@pytest.mark.parametrize("refused", [False, True], ids=["planned", "one rank refused"])
def test_columns_from_plans_hold_the_same_elements(comm, batch, words, limits, refused, monkeypatch):
    def built(plan):
        monkeypatch.setenv("MATVEC_APPLY_PLAN", plan)
        matrix = DistributedSparseMatrix(_operator(), words, comm, batch=batch, window=OccupationWindow(limits))
        for n in (20, 150):
            matrix.grow(_determinants(n, comm, words))
        return matrix

    one_by_one = built("0")
    if refused and (comm is None or comm.rank == comm.size - 1):

        def no(*args):
            raise ValueError("too many different impurity parts")

        monkeypatch.setattr(matrix_module, "SplitPlan", no)
    else:
        monkeypatch.setattr(DistributedSparseMatrix, "_images", None)
    planned = built("1")
    if batch == 300 and (comm is None or comm.size == 1):
        assert len(planned._segments) > 5, "the fixture must span several plans"
    assert planned.n_applied == one_by_one.n_applied and planned.n_k_local == one_by_one.n_k_local
    want, got = _columns(one_by_one), _columns(planned)
    assert got.keys() == want.keys()
    for det, column in want.items():
        assert got[det].keys() == column.keys()
        assert max((abs(got[det][row] - element) for row, element in column.items()), default=0) < 1e-14


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("words", [1, 2])
@pytest.mark.parametrize("limits", [None, LIMITS], ids=["free", "limited"])
def test_the_operator_gives_the_stored_product(comm, words, limits, monkeypatch):
    matrix = _matrix(comm, 150, words, limits)
    for width in (1, 2, 3, 4, 5, 8):
        _agree(_both(matrix, width, monkeypatch))
    n_k = matrix.n_k_local if comm is None else comm.allreduce(matrix.n_k_local)
    n_p = matrix.n_p_local if comm is None else comm.allreduce(matrix.n_p_local)
    assert n_k > 1.5 * n_p, "no rows outside the basis: this tests nothing"
    assert matrix._split.left_out == 0  # K holds every determinant the operator reaches


@pytest.mark.parametrize("comm", COMMS)
def test_the_product_follows_every_change_of_the_basis(comm, monkeypatch):
    matrix = _matrix(comm, 40)
    mine = _determinants(200, comm)
    changes = {
        "as made": lambda: None,
        "grown": lambda: matrix.grow(mine[: len(mine) // 2]),
        "grown again": lambda: matrix.grow(mine[len(mine) // 2 :]),
        "columns dropped": lambda: matrix.drop_columns(np.arange(matrix.rank, matrix.n_p_local, 3)),
        "columns readmitted": lambda: matrix.grow(mine[::2]),
        "dropped again": lambda: matrix.drop_columns(np.arange(0, matrix.n_p_local, 5)),
        "compacted": matrix.compact_p_slots,
        "sorted": matrix.sort_p_slots,
        "another basis": lambda: matrix.set_p_keys(sorted(mine[1::2])),
    }
    for name, change in changes.items():
        change()
        assert matrix._split is None or name == "as made", name
        _agree(_both(matrix, 3, monkeypatch))
    assert matrix.drop_frontier()
    x = _block(matrix, 3)
    stored = matrix.matvec(x, rows="all")
    assert matrix._split is None, "without a frontier K is P: most rows of the operator's product would be thrown away"
    np.testing.assert_allclose(stored, matrix.matvec(x, rows="P"), atol=1e-13)


@pytest.mark.parametrize("comm", COMMS)
def test_one_plan_serves_every_product_until_the_basis_changes(comm, monkeypatch):
    made = []
    real = split_product.SplitPlan
    monkeypatch.setattr(split_product, "SplitPlan", lambda *args: made.append(1) or real(*args))
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")
    matrix = _matrix(comm, 60)
    for width, plans in ((3, 1), (2, 1), (3, 1), (1, 1), (5, 2), (4, 2)):  # a wider block needs larger rounds
        matrix.matvec(_block(matrix, width), rows="all")
        assert len(made) == plans, f"after a block of width {width}"
    matrix.grow(_determinants(100, comm))
    matrix.matvec(_block(matrix, 1), rows="all")
    assert len(made) == 3
    # What asks for its own layout, or for the squared elements, gets the stored columns.
    matrix.matvec(_block(matrix, 1), rows="all", squared=True)
    matrix.matvec(_block(matrix, 2), rows="all", plan=matrix.exchange_plan(2, rows="all"))
    assert len(made) == 3 and matrix._split.width == 1


@pytest.mark.parametrize("comm", COMMS)
def test_a_large_block_goes_through_in_rounds(comm, monkeypatch):
    matrix = _matrix(comm)
    _, whole = _both(matrix, 4, monkeypatch)
    assert len(matrix._split.rounds) == 1
    rows = int(matrix._split.plan.counts(0, len(matrix._split.plan)).sum())
    rows = rows if comm is None else comm.allreduce(rows, op=MPI.MAX)
    monkeypatch.setenv("GS_MATVEC_EXCHANGE_BYTES", str(16 * rows))  # one column of the largest rank's rows
    cut = _matrix(comm)
    _agree(_both(cut, 4, monkeypatch))
    n_rounds = len(cut._split.rounds)
    assert n_rounds >= 4 and (comm is None or comm.allgather(n_rounds) == [n_rounds] * comm.size)
    same = cut.key_slots(matrix.keys_of(np.arange(matrix.n_k_local)))  # the rows are numbered as they came
    np.testing.assert_allclose(cut.matvec(_block(cut, 4), rows="all")[same], whole, atol=1e-13)
    assert cut._buffers.nbytes < 0.7 * matrix._buffers.nbytes


@pytest.mark.mpi
@needs_two_ranks
@pytest.mark.parametrize("without", ["first", "last", "all but one"])
def test_a_rank_without_determinants_takes_part(without, monkeypatch):
    comm = MPI.COMM_WORLD
    empty = {"first": [0], "last": [comm.size - 1], "all but one": list(range(1, comm.size))}[without]
    matrix = DistributedSparseMatrix(_operator(), 1, comm, window=None)
    matrix.grow([] if comm.rank in empty else _determinants(200, comm))
    assert (matrix.n_p_local == 0) == (comm.rank in empty)
    for width in (1, 4):
        _agree(_both(matrix, width, monkeypatch))
    nothing = DistributedSparseMatrix(_operator(), 1, comm, window=None)
    nothing.grow([])
    assert _both(nothing, 2, monkeypatch)[1].shape == (0, 2)


@pytest.mark.parametrize("comm", COMMS)
def test_a_refusal_on_one_rank_sends_every_rank_to_the_stored_columns(comm, monkeypatch):
    asked = []
    real = split_product.SplitPlan

    def refusing(*args):
        asked.append(1)
        if comm is None or comm.rank == comm.size - 1:
            raise ValueError("too many different impurity parts")
        return real(*args)

    monkeypatch.setattr(split_product, "SplitPlan", refusing)
    matrix = _matrix(comm)
    for _ in range(2):
        stored, fallen_back = _both(matrix, 3, monkeypatch, refused=True)
        np.testing.assert_array_equal(fallen_back, stored)
        matrix.grow(_determinants(200, comm))
    assert len(asked) == 1, "an operator that was refused is not tried again"


@pytest.mark.mpi
@needs_two_ranks
def test_a_rank_without_memory_for_its_plan_is_an_error_on_all_of_them(monkeypatch):
    """Left to itself it would leave the others waiting for it. The matrix is as good as before."""
    comm, real = MPI.COMM_WORLD, split_product.SplitPlan
    matrix = _matrix(comm)
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")

    def failing(*args):
        if comm.rank == comm.size - 1:
            raise MemoryError("std::bad_alloc")
        if comm.rank == 0:
            raise ValueError("too many different impurity parts")  # which does not outvote the other
        return real(*args)

    with monkeypatch.context() as patch:
        patch.setattr(split_product, "SplitPlan", failing)
        with pytest.raises(MemoryError, match="bad_alloc" if comm.rank == comm.size - 1 else "another rank"):
            matrix.matvec(_block(matrix, 2), rows="all")
    _agree(_both(matrix, 2, monkeypatch))


@pytest.mark.mpi
@needs_two_ranks
@pytest.mark.parametrize("plan", ["0", "1"])
def test_a_rank_without_memory_for_its_columns_is_an_error_on_all_of_them(plan, monkeypatch):
    comm = MPI.COMM_WORLD
    monkeypatch.setenv("MATVEC_APPLY_PLAN", plan)
    matrix = DistributedSparseMatrix(_operator(), 1, comm, window=None)
    name = "_planned_images" if plan == "1" else "_images"
    images, calls = getattr(matrix, name), []

    def failing(kslots):
        calls.append(len(kslots))
        if comm.rank == comm.size - 1 and len(calls) == 2:
            raise MemoryError("std::bad_alloc")
        return images(kslots)

    monkeypatch.setattr(matrix, name, failing)
    matrix.grow(_determinants(150, comm))
    with pytest.raises(MemoryError, match="bad_alloc" if comm.rank == comm.size - 1 else "another rank"):
        matrix.grow(_determinants(200, comm))


@pytest.mark.parametrize("comm", COMMS)
def test_an_operator_that_no_longer_fits_the_columns_is_not_used(comm, monkeypatch):
    """The stored columns are what the operator did when they were made. If it now reaches a determinant they do not,
    on any rank, they decide."""
    matrix = _matrix(comm, 150, limits=LIMITS)
    matrix.window = None
    stored, computed = _both(matrix, 3, monkeypatch, refused=True)
    np.testing.assert_array_equal(computed, stored)


@pytest.mark.mpi
@needs_two_ranks
def test_a_width_that_differs_between_ranks_is_an_error_on_all_of_them(monkeypatch):
    comm = MPI.COMM_WORLD
    matrix = _matrix(comm)
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")
    for _ in ("when the plan is made", "later"):
        with pytest.raises(RuntimeError, match="block width disagrees"):
            matrix.matvec(_block(matrix, 1 + (comm.rank == 0)), rows="all")
        matrix.matvec(_block(matrix, 3), rows="all")


@pytest.mark.parametrize("comm", COMMS)
def test_what_the_products_keep_is_counted_and_freed_when_the_growth_is_over(comm, monkeypatch):
    matrix = _matrix(comm)
    before = matrix.nbytes
    _agree(_both(matrix, 4, monkeypatch))
    kept = matrix._split.nbytes + matrix._buffers.nbytes
    assert matrix._split.plan.nbytes > 0 and matrix.nbytes >= before + kept > before
    matrix.matvec(_block(matrix, 4), rows="P")
    assert matrix._split is None and matrix._buffers.nbytes == 0
    _agree(_both(matrix, 2, monkeypatch))  # and made anew should it go on after all


def _pair(comm, sizes, monkeypatch, words=1, limits=None, width=3):
    """``(stored, bare)``: a matrix that stores its columns and one that grows without, on the same determinants."""
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")
    op, window = _operator(), OccupationWindow(limits)
    stored, bare = (DistributedSparseMatrix(op, words, comm, plan_width=w, window=window) for w in (0, width))
    for n in sizes:
        for matrix in (stored, bare):
            matrix.grow(_determinants(n, comm, words))
    return stored, bare


def _k(matrix):
    return {tuple(map(int, det)) for det in matrix.keys_of(np.arange(matrix.n_k_local))}


def _same_rows(stored, bare, product):
    """``product(matrix, block)`` of both agrees, determinant by determinant: each numbers ``K`` in its own way."""
    x = _block(stored, 3)
    of_stored = stored.key_slots(bare.p_keys())
    want, got = product(stored, x), product(bare, x[stored.k_to_p_slot()[of_stored]])
    same = stored.key_slots(bare.keys_of(np.arange(len(got)) if len(got) == bare.n_k_local else bare.p_to_k_slot()))
    same = same if len(want) == stored.n_k_local else stored.k_to_p_slot()[same]
    np.testing.assert_allclose(got, want[same], rtol=0, atol=1e-13)
    assert stored.comm is None or stored.comm.allreduce(float(np.abs(want).sum())) > 1.0


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("words, limits", [(1, None), (2, LIMITS)], ids=["free", "limited"])
def test_a_matrix_can_grow_without_its_columns(comm, words, limits, monkeypatch):
    """Every rank knows the same ``K`` and gets the same product, and no element is stored."""
    for sizes in ((40,), (40, 90), (40, 90, 0, 200)):
        stored, bare = _pair(comm, sizes, monkeypatch, words, limits)
        assert _k(bare) == _k(stored) and bare.n_k_local == stored.n_k_local
        assert bare.columns_pending and bare.nnz == 0 and not stored.columns_pending
        np.testing.assert_array_equal(np.sort(bare.key_slots(bare.p_keys())), np.sort(bare.p_to_k_slot()))
        _same_rows(stored, bare, lambda m, x: m.matvec(x, rows="all"))
        assert bare.columns_pending, "a product over all of K needs no column"
        assert stored.pending_bytes == 0
        with monkeypatch.context() as patch:
            patch.setattr(memory_estimate, "MATRIX_ELEMENT_BYTES", 10**6)  # the plan is larger than so few columns are
            to_come = 10**6 * stored.nnz - bare._split.nbytes - bare._buffers.nbytes
            assert bare.pending_bytes >= max(0, to_come), "the memory guard has to see the columns coming"


ASKS_FOR_COLUMNS = {
    "a product within P": lambda m: m.matvec(_block(m, 2), rows="P"),
    "squared elements": lambda m: m.matvec(_block(m, 2), rows="all", squared=True),
    "a layout": lambda m: m.exchange_plan(2, rows="all"),
    "a scipy matrix": lambda m: m.to_scipy(),
    "a count": lambda m: m.p_nnz(),
    "the request": lambda m: m.store_columns(),
}


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("ask", ASKS_FOR_COLUMNS.values(), ids=list(ASKS_FOR_COLUMNS))
def test_the_columns_come_when_something_needs_them(comm, ask, monkeypatch):
    stored, bare = _pair(comm, (40, 150), monkeypatch)
    with pytest.raises(RuntimeError, match="stored columns"):
        bare.diagonal()
    ask(bare)
    assert not bare.columns_pending and bare.pending_bytes == 0
    want, got = _columns(stored), _columns(bare)
    assert got.keys() == want.keys() and len(got) == bare.n_p_local
    for det, column in want.items():
        assert got[det].keys() == column.keys()
        assert max((abs(got[det][row] - element) for row, element in column.items()), default=0) < 1e-14
    for matrix in (stored, bare):
        matrix.grow(_determinants(200, comm))
    assert bare.nnz == stored.nnz, "from then on it stores what it grows by"
    for rows in ("all", "P"):
        _same_rows(stored, bare, lambda m, x, rows=rows: m.matvec(x, rows=rows))


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("words, limits", [(1, None), (2, LIMITS)], ids=["free", "limited"])
def test_the_end_of_the_growth_builds_the_columns_within_the_basis(comm, words, limits, monkeypatch):
    stored, bare = _pair(comm, (40, 150), monkeypatch, words, limits)
    order = list(bare.p_keys())
    looked_up = []
    real = DistributedSparseMatrix._gather_tables
    monkeypatch.setattr(
        DistributedSparseMatrix, "_gather_tables", lambda m, rows: looked_up.append(m is bare) or real(m, rows)
    )
    assert stored.drop_frontier() and bare.drop_frontier()
    assert not any(looked_up), "no table as long as all of K on every rank"
    assert not bare.columns_pending and bare._buffers.nbytes == 0
    assert list(bare.p_keys()) == order and bare.n_k_local == bare.n_p_local
    assert bare.nnz == stored.nnz > 0 or bare.n_p_local == 0
    for rows in ("P", "all"):
        _same_rows(stored, bare, lambda m, x, rows=rows: m.matvec(x, rows=rows))
    kept = dict(zip(map(tuple, stored.p_keys()), stored.diagonal(), strict=True))
    np.testing.assert_allclose(bare.diagonal(), [kept[tuple(det)] for det in bare.p_keys()], atol=1e-13)


@pytest.mark.parametrize("comm", COMMS)
def test_a_matrix_without_columns_follows_every_change_of_the_basis(comm, monkeypatch):
    stored, bare = _pair(comm, (40, 120), monkeypatch)
    mine = _determinants(200, comm)
    changes = {
        "columns dropped": lambda m: m.drop_columns(m.k_to_p_slot()[m.key_slots(sorted(m.p_keys())[::3])]),
        "readmitted": lambda m: m.grow(mine[::2]),
        "compacted": lambda m: m.compact_p_slots(),
        "sorted": lambda m: m.sort_p_slots(),
        "another basis": lambda m: m.set_p_keys(sorted(mine[1::2])),
    }
    for name, change in changes.items():
        for matrix in (stored, bare):
            change(matrix)
        assert bare.columns_pending and _k(bare) == _k(stored), name
        if name not in ("columns dropped", "readmitted"):  # a dead slot has no row to compare
            _same_rows(stored, bare, lambda m, x: m.matvec(x, rows="all"))
    _same_rows(stored, bare, lambda m, x: m.matvec(x, rows="P"))


@pytest.mark.parametrize("comm", COMMS)
def test_an_operator_without_plans_grows_with_columns(comm, monkeypatch):
    real = split_product.SplitPlan

    def refusing(*args):
        if comm is None or comm.rank == comm.size - 1:
            raise ValueError("too many different impurity parts")
        return real(*args)

    monkeypatch.setattr(split_product, "SplitPlan", refusing)
    stored, bare = _pair(comm, (40, 150), monkeypatch)
    assert not bare.columns_pending and bare.nnz == stored.nnz and _k(bare) == _k(stored)
    _same_rows(stored, bare, lambda m, x: m.matvec(x, rows="all"))


@pytest.mark.mpi
@needs_two_ranks
@pytest.mark.parametrize("without", ["first", "last", "all but one"])
def test_a_rank_without_determinants_grows_without_columns(without, monkeypatch):
    comm = MPI.COMM_WORLD
    empty = {"first": [0], "last": [comm.size - 1], "all but one": list(range(1, comm.size))}[without]
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")
    stored, bare = (DistributedSparseMatrix(_operator(), 1, comm, plan_width=w, window=None) for w in (0, 3))
    for n in (40, 200):
        for matrix in (stored, bare):
            matrix.grow([] if comm.rank in empty else _determinants(n, comm))
    assert (bare.n_p_local == 0) == (comm.rank in empty) and _k(bare) == _k(stored) and bare.columns_pending
    _same_rows(stored, bare, lambda m, x: m.matvec(x, rows="all"))
    for matrix in (stored, bare):
        assert matrix.drop_frontier()
    _same_rows(stored, bare, lambda m, x: m.matvec(x, rows="P"))


@pytest.mark.parametrize("comm", COMMS)
def test_a_matrix_stores_its_columns_without_the_switch(comm, monkeypatch):
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "0")
    matrix = DistributedSparseMatrix(_operator(), 1, comm, plan_width=3, window=None)
    matrix.grow(_determinants(60, comm))
    assert not matrix.columns_pending and (matrix.nnz > 0 or matrix.n_p_local == 0)
    assert not DistributedSparseMatrix(
        _operator(), 1, comm, keep_frontier=False, plan_width=3, window=None
    ).columns_pending
