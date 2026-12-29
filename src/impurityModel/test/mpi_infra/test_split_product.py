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
from impurityModel.ed import split_product
from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.ManyBodyUtils import SlaterDeterminant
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
    op = _operator()
    op.set_restrictions(limits)
    matrix = DistributedSparseMatrix(op, words, comm)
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
    for first, indptr, packed, values in matrix._segments:
        owner, slot = matrix._decode(packed)
        rows = [everywhere[r][s] for r, s in zip(owner.tolist(), slot.tolist(), strict=True)]
        for i, (a, b) in enumerate(pairwise(indptr.tolist())):
            column = dict(zip(rows[a:b], values[a:b].tolist(), strict=True))
            assert len(column) == b - a, "a row comes twice"
            columns[own[matrix.p_to_k_slot()[first + i]]] = column
    assert len(columns) == matrix.n_p_local
    return columns


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("batch", [1 << 19, 300])
@pytest.mark.parametrize("words, limits", [(1, None), (2, LIMITS)], ids=["free", "limited"])
@pytest.mark.parametrize("refused", [False, True], ids=["planned", "one rank refused"])
def test_columns_from_plans_hold_the_same_elements(comm, batch, words, limits, refused, monkeypatch):
    def built(plan):
        monkeypatch.setenv("MATVEC_APPLY_PLAN", plan)
        op = _operator()
        op.set_restrictions(limits)
        matrix = DistributedSparseMatrix(op, words, comm, batch=batch)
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
    matrix = DistributedSparseMatrix(_operator(), 1, comm)
    matrix.grow([] if comm.rank in empty else _determinants(200, comm))
    assert (matrix.n_p_local == 0) == (comm.rank in empty)
    for width in (1, 4):
        _agree(_both(matrix, width, monkeypatch))
    nothing = DistributedSparseMatrix(_operator(), 1, comm)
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


@pytest.mark.parametrize("comm", COMMS)
def test_an_operator_that_no_longer_fits_the_columns_is_not_used(comm, monkeypatch):
    """The stored columns are what the operator did when they were made. If it now reaches a determinant they do not,
    on any rank, they decide."""
    matrix = _matrix(comm, 150, limits=LIMITS)
    matrix.hop.set_restrictions(None)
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
