r"""``basis_transcription.build_sparse_matrix``: the matrix, its layout, and its memory.

The build assembles the column blocks directly (images arrive one ket at a time, so the entries are
already grouped by column). These tests pin that against an oracle that shares no code with it -- the full
operator applied to every determinant in Python and indexed by position -- and pin the memory
the frozen-basis fit check (``gf_solvers._CSR_BYTES_PER_ELEMENT``) relies on:

* every rank's stored columns equal the oracle's, whatever the rank count, including ranks that own
  no determinant;
* the matrix is ``(N, N_local)``, and ``toarray()`` places those columns in an ``(N, N)`` array;
* the result is duplicate-free;
* the build's peak stays below what the fit check budgets.
"""

import itertools
import tracemalloc

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import DistributedSparseMatrix as sparse_matrix_module
from impurityModel.ed import basis_transcription, gf_solvers
from impurityModel.ed.basis_transcription import basis_filter, build_sparse_matrix
from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import KeyFilter, ManyBodyOperator, ManyBodyState, SlaterDeterminant, applyOp

N_ORB = 12
_N_BYTES = 2


def _det(occupied):
    """MSB-first: orbital i is bit 7 - i%8 of byte i//8."""
    raw = bytearray(_N_BYTES)
    for i in occupied:
        raw[i // 8] |= 1 << (7 - i % 8)
    return SlaterDeterminant.from_bytes(bytes(raw))


def _operator(n_orb=N_ORB, seed=1):
    rng = np.random.default_rng(seed)
    terms = {((o, "c"), (o, "a")): float(rng.normal()) for o in range(n_orb)}
    for a in range(n_orb):
        for b in range(a + 1, n_orb):
            if rng.random() < 0.35:
                v = float(rng.normal()) * 0.3 + 0.1j * float(rng.normal())
                terms[((a, "c"), (b, "a"))] = v
                terms[((b, "c"), (a, "a"))] = np.conj(v)
    for a in range(4):
        terms[((a, "c"), (a + 4, "c"), (a + 4, "a"), (a, "a"))] = 3.0
    return ManyBodyOperator(terms)


def _basis(dets, comm, n_orb=N_ORB):
    imp = {0: [list(range(0, 4))]}
    baths = ({0: [list(range(4, 8))]}, {0: [list(range(8, n_orb))]})
    return Basis(imp, baths, initial_basis=sorted(dets), comm=comm, verbose=False)


def _all_dets(n_orb=N_ORB):
    return [_det(c) for c in itertools.combinations(range(n_orb), n_orb // 2)]


def _oracle_columns(basis, op, comm):
    """Dense ``(N, N_local)`` columns of ``op`` by applying it to each local determinant in Python.

    Global indices come from the keys every rank holds (allgathered as bytes), not from the
    build's own routed lookup.
    """
    local_keys = [bytes(d.to_bytearray()[:_N_BYTES]) for d in basis.local_basis]
    keys = [k for rank_keys in (comm.allgather(local_keys) if comm is not None else [local_keys]) for k in rank_keys]
    position = {k: i for i, k in enumerate(keys)}
    dense = np.zeros((len(keys), len(local_keys)), dtype=complex)
    for col, det in enumerate(basis.local_basis):
        image = applyOp(op, ManyBodyState({det: 1.0 + 0j}), cutoff=0)
        for state, amp in zip(image.keys(), np.asarray(image)[:, 0]):
            row = position.get(bytes(state.to_bytearray()[:_N_BYTES]))
            if row is not None:
                dense[row, col] += amp
    return dense


@pytest.mark.mpi
@pytest.mark.parametrize("n_dets", [None, 2])
def test_stored_columns_equal_the_independent_oracle(n_dets):
    """The full basis, and a two-determinant one that leaves ranks empty at -n 3."""
    comm = MPI.COMM_WORLD
    dets = _all_dets() if n_dets is None else _all_dets()[:n_dets]
    basis = _basis(dets, comm)
    op = _operator()
    oracle = _oracle_columns(basis, op, comm)
    matrix = build_sparse_matrix(basis, op)
    full = matrix.toarray()

    assert matrix.shape == (basis.size, len(basis.local_basis))
    np.testing.assert_allclose(matrix.to_scipy().toarray(), oracle, atol=1e-13)
    np.testing.assert_allclose(full[:, basis.local_indices], oracle, atol=1e-13)
    # No entry outside this rank's columns.
    outside = np.ones(basis.size, dtype=bool)
    outside[basis.local_indices] = False
    assert not full[:, outside].any()


def _dense_columns(basis, op, keep):
    """This rank's dense ``(N, N_local)`` columns of the ``P H P`` matrix built with the row filter ``keep``."""
    comm = basis.comm if basis.is_distributed else None
    matrix = DistributedSparseMatrix(
        op,
        (basis.n_bytes + 7) // 8,
        comm,
        batch=basis_transcription._SPARSE_BUILD_BATCH,
        keep_frontier=False,
        keep=keep,
    )
    matrix.admit_keys(list(basis.local_basis))
    matrix.build_columns()
    return matrix.to_scipy().toarray()


def _sub_basis_matrices(reject_all=False):
    """This rank's columns on a sparse sub-basis (so the filter has rows to drop): unfiltered, filtered."""
    basis = _basis(_all_dets()[::3], MPI.COMM_WORLD)
    op = _operator()
    unfiltered = _dense_columns(basis, op, None)
    return unfiltered, _dense_columns(basis, op, KeyFilter(1) if reject_all else basis_filter(basis))


@pytest.mark.mpi
def test_the_basis_filter_changes_no_stored_element():
    """Filtered and unfiltered builds store the same elements, bit for bit, serial or distributed."""
    unfiltered, filtered = _sub_basis_matrices()
    assert unfiltered.any()
    np.testing.assert_array_equal(filtered, unfiltered)


@pytest.mark.mpi
def test_a_reject_everything_filter_empties_the_build():
    """The build really generates through the filter: an empty one must change the result."""
    unfiltered, filtered = _sub_basis_matrices(reject_all=True)
    assert unfiltered.any()
    assert not filtered.any()


@pytest.mark.mpi
def test_build_sparse_matrix_builds_through_the_basis_filter(monkeypatch):
    """``build_sparse_matrix`` passes the filter: a reject-everything one leaves an empty matrix."""
    monkeypatch.setattr(basis_transcription, "basis_filter", lambda basis: KeyFilter(1))
    basis = _basis(_all_dets()[::3], MPI.COMM_WORLD)
    assert not build_sparse_matrix(basis, _operator()).to_scipy().toarray().any()


@pytest.mark.mpi
def test_the_result_is_canonical():
    comm = MPI.COMM_WORLD
    basis = _basis(_all_dets(), comm)
    m = build_sparse_matrix(basis, _operator()).to_scipy()
    # The images are ordered by the operator, not by row (the matvec does not care: every output row
    # is summed in ascending column order whatever the order within a column). Once sorted the matrix
    # must be duplicate-free.
    m.sort_indices()
    assert m.has_sorted_indices
    assert m.has_canonical_format


@pytest.mark.mpi
def test_the_matrix_build_peak_stays_below_its_budget(monkeypatch):
    """The build of the frozen-basis operator against what the fit check budgets for it.

    ``gf_solvers._CSR_BYTES_PER_ELEMENT`` per stored element plus the column pointers, and
    ``_CSR_BATCH_BYTES_PER_ELEMENT`` per element of one build batch: a build that exceeds them
    makes the check admit a matrix that does not fit. Batches are small, as in production, where
    a batch is a constant next to the matrix. Serial and distributed: the distributed build holds
    the batch's key objects until its collective lookup.
    """
    monkeypatch.setattr(basis_transcription, "_SPARSE_BUILD_BATCH", 5000)
    comm = MPI.COMM_WORLD
    basis = _basis(_all_dets(14), comm if comm.size > 1 else None, n_orb=14)
    op = _operator(14)
    build_sparse_matrix(basis, op)  # lazy lookup structures are built once
    tracemalloc.start()
    try:
        m = build_sparse_matrix(basis, op)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    n_local = len(basis.local_basis)
    budget = (
        m.nnz * gf_solvers._CSR_BYTES_PER_ELEMENT
        + 8 * (n_local + 1)
        + basis_transcription._SPARSE_BUILD_BATCH * gf_solvers._CSR_BATCH_BYTES_PER_ELEMENT
    )
    assert m.nnz > 20_000 / comm.size, "the fixture must be large enough for a per-element figure to mean anything"
    assert peak <= budget, f"{peak / m.nnz:.1f} B/element peak exceeds the {budget / m.nnz:.1f} the fit check budgets"


def test_a_strided_walk_visits_exactly_the_requested_local_states():
    basis = _basis(_all_dets(), None)
    op = _operator()
    full = list(basis_transcription.iter_local_operator_images(basis, op, 0))
    picked = [0, 7, 400, len(full) - 1]
    sampled = list(basis_transcription.iter_local_operator_images(basis, op, 0, indices=picked))
    assert len(sampled) == len(picked)
    for image, i in zip(sampled, picked):
        assert list(image.keys()) == list(full[i].keys())
        np.testing.assert_array_equal(np.asarray(image), np.asarray(full[i]))
    assert list(basis_transcription.iter_local_operator_images(basis, op, 0, indices=())) == []


@pytest.mark.mpi
@pytest.mark.parametrize("serial", [True, False])
@pytest.mark.parametrize("planned", [False, True])
def test_the_build_answers_the_gf_unit_queue_as_it_goes(monkeypatch, serial, planned):
    """The build of a frozen-basis CSR runs for minutes with no Lanczos block in it; on the rank
    hosting the GF unit queue it must still answer the other colors' fetches. With one poke per
    ket every local ket is a poke; built from plans, every plan (a batch of columns) is one."""
    pokes = []
    monkeypatch.setenv("MATVEC_APPLY_PLAN", str(int(planned)))
    monkeypatch.setattr(sparse_matrix_module, "_QUEUE_POKE_KETS", 1)
    monkeypatch.setattr(sparse_matrix_module, "queue_progress", lambda: pokes.append(1))
    comm = MPI.COMM_SELF if serial else MPI.COMM_WORLD
    basis = _basis(_all_dets(), comm)
    if planned:
        monkeypatch.setattr(sparse_matrix_module, "_FIRST_PLAN", 2)
        monkeypatch.setattr(basis_transcription, "_SPARSE_BUILD_BATCH", 100)
    matrix = build_sparse_matrix(basis, _operator())
    if planned:
        assert len(pokes) >= max(1, len(matrix._segments)) and len(matrix._segments) > 5 * (
            len(basis.local_basis) > 100
        )
    else:
        assert len(pokes) == len(basis.local_basis)


@pytest.mark.mpi
@pytest.mark.parametrize("n_dets", [None, 2])
@pytest.mark.parametrize("batch", [None, 100])
def test_columns_from_plans_are_the_same_matrix(monkeypatch, n_dets, batch):
    """``MATVEC_APPLY_PLAN``: ``P H P`` with its columns from plans, whose rows outside the basis are left out."""
    if batch is not None:
        monkeypatch.setattr(basis_transcription, "_SPARSE_BUILD_BATCH", batch)
        monkeypatch.setattr(sparse_matrix_module, "_FIRST_PLAN", 3)
    comm = MPI.COMM_WORLD
    basis = _basis(_all_dets()[:n_dets], comm)
    op = _operator()
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "0")
    one_by_one = build_sparse_matrix(basis, op)
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")
    monkeypatch.setattr(sparse_matrix_module, "applyOp", None)
    monkeypatch.setattr(DistributedSparseMatrix, "_images", None)
    planned = build_sparse_matrix(basis, op)
    assert planned.nnz == one_by_one.nnz and planned.n_applied == len(basis.local_basis)
    np.testing.assert_allclose(planned.to_scipy().toarray(), one_by_one.to_scipy().toarray(), rtol=0, atol=1e-14)


@pytest.mark.mpi
@pytest.mark.parametrize("batch", [None, 7])
@pytest.mark.parametrize("n_dets", [None, 2])
def test_a_small_batch_builds_the_same_matrix(monkeypatch, batch, n_dets):
    """A 7-element batch splits the columns into many segments; two determinants leave ranks empty at -n 3."""
    if batch is not None:
        monkeypatch.setattr(basis_transcription, "_SPARSE_BUILD_BATCH", batch)
    comm = MPI.COMM_WORLD
    dets = _all_dets() if n_dets is None else _all_dets()[:n_dets]
    basis = _basis(dets, comm)
    op = _operator()
    matrix = build_sparse_matrix(basis, op)
    assert matrix.shape == (basis.size, len(basis.local_basis))
    if batch is not None and n_dets is None and len(basis.local_basis) > 1:
        assert len(matrix._segments) > 1, "premise: a small batch splits the columns"
    np.testing.assert_allclose(matrix.to_scipy().toarray(), _oracle_columns(basis, op, comm), atol=1e-13)
