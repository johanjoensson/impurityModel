"""``DenseKrylovStore``: the append-only Krylov basis of the array eigensolver.

Appending a block must not copy the whole basis (``doc/plans/trlm_krylov_store_quadratic_copies.md``), and a restarted
solve must hold the basis once. These tests pin the contract: the stored columns are exactly the appended ones, in
order; the basis is a view (no per-block copy), and products against it are bit-identical to products against a
contiguous copy; the buffer changes its size, and ``rotate`` puts combinations of the columns in their place, without
holding the columns twice; ``project`` is one Gram-Schmidt pass that also yields the pre-projection overlaps; and a
restarted solve stays in the buffer its first sweep has filled, takes the memory it is priced at when its window turns
out wider, and gives the buffer to its result.
"""

import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sps

from impurityModel.ed import trlm as trlm_module
from impurityModel.ed.BlockLanczosCore import DenseKrylovStore, block_lanczos
from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.memory_estimate import gs_krylov_blocks, krylov_bytes
from impurityModel.ed.trlm import Window, trlm
from impurityModel.test.support.memory import leave_a_hole_in_the_heap, resident_peak


def _blocks(rng, n, widths):
    return [rng.standard_normal((n, w)) + 1j * rng.standard_normal((n, w)) for w in widths]


def test_array_basis_is_the_appended_columns_in_order():
    rng = np.random.default_rng(0)
    blocks = _blocks(rng, 50, [5, 3, 3, 2])
    store = DenseKrylovStore(50, capacity=13)
    for b in blocks:
        store.append_block(b)
    np.testing.assert_array_equal(store.columns, np.concatenate(blocks, axis=1))


def test_array_basis_is_a_view_and_its_products_are_bit_identical():
    """The point of the store: no copy per block, and no change in the arithmetic."""
    rng = np.random.default_rng(1)
    blocks = _blocks(rng, 200, [4] * 6)
    store = DenseKrylovStore(200, capacity=40)  # spare capacity: the basis is a strided prefix view
    for b in blocks:
        store.append_block(b)
    Q = store.columns
    assert Q.base is not None and not Q.flags.c_contiguous
    ref = np.concatenate(blocks, axis=1)
    wp = rng.standard_normal((200, 4)) + 1j * rng.standard_normal((200, 4))
    y = rng.standard_normal((24, 3)) + 1j * rng.standard_normal((24, 3))
    np.testing.assert_array_equal(np.conj(Q.T) @ wp, np.conj(ref.T) @ wp)
    np.testing.assert_array_equal(Q @ y, ref @ y)


def test_array_store_grows_past_its_capacity_without_losing_columns():
    rng = np.random.default_rng(3)
    blocks = _blocks(rng, 20, [4, 4, 4, 4])
    store = DenseKrylovStore(20, capacity=6)
    for b in blocks:
        store.append_block(b)
    np.testing.assert_array_equal(store.columns, np.concatenate(blocks, axis=1))


@pytest.mark.parametrize("rows", [0, 3, 1024, 2500])
def test_rotating_puts_combinations_of_the_columns_in_their_place(rows):
    """In the same buffer, whatever the number of rows; the columns that are not combined are dropped, and appending
    goes on after the new ones."""
    rng = np.random.default_rng(2)
    q, rest, more = _blocks(rng, rows, [7, 2, 3])
    store = DenseKrylovStore(rows, capacity=12)
    store.append_block(q)
    store.append_block(rest)
    buf = store.columns.base
    s = np.asfortranarray(rng.standard_normal((7, 4)) + 1j * rng.standard_normal((7, 4)))  # as `eigh` returns it
    store.rotate(s)
    assert len(store) == 4 and store.columns.base is buf
    np.testing.assert_allclose(store.columns, q @ s, atol=1e-14)
    store.append_block(more)
    np.testing.assert_allclose(store.columns, np.hstack([q @ s, more]), atol=1e-14)


def test_rotating_takes_no_second_array_of_the_columns():
    rows, k = 40_000, 6
    store = DenseKrylovStore(rows, capacity=2 * k)
    store.append_block(np.ones((rows, 2 * k), dtype=complex))
    s = np.eye(2 * k, k, dtype=complex)
    tracemalloc.start()
    try:
        store.rotate(s)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 0.1 * rows * k * 16


@pytest.mark.parametrize("shape", [(3, 4), (6, 2)])
def test_rotating_refuses_what_the_stored_columns_cannot_give(shape):
    """More combinations than columns would be written over rows still to be read; six are asked of five columns."""
    store = DenseKrylovStore(10, capacity=8)
    store.append_block(np.ones((10, 5), dtype=complex))
    with pytest.raises(ValueError, match="cannot be replaced"):
        store.rotate(np.ones(shape, dtype=complex))


def test_a_rotation_shows_every_part_to_its_check():
    rng = np.random.default_rng(3)
    (q,) = _blocks(rng, 2500, [5])
    s = rng.standard_normal((5, 2)) + 0j
    store = DenseKrylovStore(2500, capacity=8)
    store.append_block(q)
    seen = []

    def check(rows, combination, product):
        np.testing.assert_allclose(product, rows @ combination, atol=1e-14)
        seen.append(rows.copy())
        return f"part {len(seen)}" if len(seen) > 1 else None

    assert store.rotate(s, check) == "part 2", "the first complaint"
    np.testing.assert_array_equal(np.concatenate(seen[:2]), q[: sum(map(len, seen[:2]))])
    np.testing.assert_allclose(store.columns, q @ s, atol=1e-14)
    assert store.rotate(np.eye(2)) is None


@pytest.mark.parametrize("rows", [0, 1, 1023, 1025, 5000])
@pytest.mark.parametrize("capacity", [3, 7, 40])
def test_the_columns_survive_a_larger_buffer_and_a_smaller_one(rows, capacity):
    rng = np.random.default_rng(4)
    q, more = _blocks(rng, rows, [3, 2])
    store = DenseKrylovStore(rows, capacity=5)
    store.append_block(q)
    buf = store.columns.base
    store.reserve(capacity)
    assert (store.columns.base is buf) == (capacity <= 5), "there was room"
    assert store.columns.base.shape == (rows, max(capacity, 5))
    np.testing.assert_array_equal(store.columns, q)
    del buf
    store.append_block(more)
    out = store.array()
    np.testing.assert_array_equal(out, np.hstack([q, more]))
    assert out.flags.c_contiguous and len(store) == 0


def test_a_view_of_the_columns_outlives_the_buffer_they_were_in():
    """The store takes no memory away that somebody else still refers to."""
    (q,) = _blocks(np.random.default_rng(5), 3000, [4])
    store = DenseKrylovStore(3000, capacity=6)
    store.append_block(q)
    before = store.columns
    store.reserve(9)
    between = store.columns
    out = store.array()
    for view in (before, between, out):
        np.testing.assert_array_equal(view, q)


def test_a_change_of_size_never_holds_the_columns_twice():
    """Also when the process has a hole in its heap where the columns would fit."""
    rows, k = 100_000, 20
    leave_a_hole_in_the_heap()
    column = 16 * rows
    store = DenseKrylovStore(rows, capacity=k)
    store.append_block(np.ones((rows, k), dtype=complex))
    _, more = resident_peak(lambda: store.reserve(k + 10))
    assert more < 1.3 * 10 * column
    out, more = resident_peak(store.array)
    assert more < 0.1 * k * column and out.shape == (rows, k)


def test_appending_does_not_alias_the_caller_block():
    rng = np.random.default_rng(4)
    (b,) = _blocks(rng, 10, [2])
    store = DenseKrylovStore(10, capacity=2)
    store.append_block(b)
    b[:] = 0
    assert np.any(store.columns != 0)


def test_project_is_one_cgs_pass_with_the_pre_projection_overlaps():
    """``O = Q^H wp`` before the pass (its last rows are the Lanczos alpha), ``wp - Q O`` after."""
    rng = np.random.default_rng(5)
    Q = np.linalg.qr(rng.standard_normal((8, 5)) + 1j * rng.standard_normal((8, 5)))[0]
    wp = rng.standard_normal((8, 2)) + 1j * rng.standard_normal((8, 2))
    blocks = [Q[:, :3], Q[:, 3:]]
    store = DenseKrylovStore(8, capacity=5)
    for blk in blocks:
        store.append_block(blk)
    out, overlaps = store.project(wp.copy())
    np.testing.assert_allclose(overlaps, np.conj(Q.T) @ wp, atol=1e-14)
    np.testing.assert_allclose(out, wp - Q @ (np.conj(Q.T) @ wp), atol=1e-14)


def test_a_run_fills_the_store_it_is_given():
    """The store of the caller holds the whole basis afterwards, and the returned basis is a view of it. The numbers are
    those of a run with a store of its own."""
    rng = np.random.default_rng(6)
    n, p, m = 60, 3, 7
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    h = sps.csr_matrix(a + a.conj().T)
    psi0 = np.linalg.qr(rng.standard_normal((n, p)) + 0j)[0]

    def never(alphas, betas, **_kw):
        return False

    alphas, betas, Q = block_lanczos(psi0, h, converged=never, reort=True, max_iter=m)
    store = DenseKrylovStore(n, capacity=(m + 1) * p)
    buf = store.columns.base
    alphas_s, betas_s, Q_s = block_lanczos(psi0, h, converged=never, reort=True, max_iter=m, krylov_store=store)
    assert Q_s.base is buf and store.columns.base is buf, "the basis was copied, or the buffer reallocated"
    assert len(store) == Q_s.shape[1] == (m + 1) * p
    np.testing.assert_array_equal(Q_s, Q)
    np.testing.assert_array_equal(alphas_s, alphas)
    np.testing.assert_array_equal(betas_s, betas)

    # Only an empty store, and only a run that keeps the basis it starts afresh.
    with pytest.raises(ValueError, match="krylov_store"):
        block_lanczos(psi0, h, converged=never, reort=True, max_iter=m, krylov_store=store)
    with pytest.raises(ValueError, match="krylov_store"):
        block_lanczos(
            psi0, h, converged=never, reort=False, store_krylov=False, max_iter=m, krylov_store=DenseKrylovStore(n)
        )


def test_a_restarted_solve_allocates_its_krylov_space_once(monkeypatch):
    """The Krylov space is the largest thing a ground-state solve holds, so a second copy of it costs determinants."""
    made = []

    class Counting:
        """The compiled store, with a record of the buffers it had."""

        def __len__(self):
            return len(self._store)

        def __init__(self, *args, **kwargs):
            self._store = DenseKrylovStore(*args, **kwargs)
            made.append(self._store.columns.base)

        def append_block(self, block):
            self._store.append_block(block)
            if self._store.columns.base is not made[-1]:
                made.append(self._store.columns.base)

        def __getattr__(self, name):
            return getattr(self._store, name)

    monkeypatch.setattr(trlm_module, "DenseKrylovStore", Counting)
    rng = np.random.default_rng(7)
    n, p, m = 400, 4, 8
    diagonal = np.sort(rng.random(n)) * 20
    off = sps.random(n, n, density=0.01, random_state=8)
    h = sps.csr_matrix(sps.diags(diagonal) + off + off.T).astype(complex)

    seen = []
    real_lanczos = block_lanczos

    def sweep(*args, krylov_store, **kwargs):
        out = real_lanczos(*args, krylov_store=krylov_store._store, **kwargs)
        seen.append(out[2].base)
        return out

    monkeypatch.setattr("impurityModel.ed.BlockLanczosCore.block_lanczos", sweep)
    restarts = []
    real_note = trlm_module._trace_note
    monkeypatch.setattr(trlm_module, "_trace_note", lambda what, **kw: restarts.append(what) or real_note(what, **kw))
    psi0 = rng.standard_normal((n, p)) + 0j
    result = trlm(psi0, h, None, num_wanted=p, max_subspace_blocks=m, tol=1e-9)
    assert result.status in ("converged", "continuation_converged")
    assert restarts.count("trlm_restart") >= 2, "the restarts are what would need a second buffer"
    assert len(made) == 1 and seen == made
    assert result.columns == (m + 1) * p
    np.testing.assert_allclose(result.eigvals, np.linalg.eigvalsh(h.toarray())[:p], atol=1e-8)


def test_a_window_wider_than_expected_takes_the_memory_it_is_priced_at():
    """30 states where one was expected: the solve retains more at every restart, and two blocks of depth come with
    every block retained. It ends with one Krylov space of the size it reports, and the blocks it works with."""
    n, p, inside = 60_000, 4, 30
    levels = np.concatenate([np.linspace(0, 0.9, inside), np.linspace(2, 30, n - inside)])
    rng = np.random.default_rng(8)
    psi0 = rng.standard_normal((n, p)) + 1j * rng.standard_normal((n, p))
    h = DistributedSparseMatrix.coerce(sps.diags(levels).tocsr().astype(complex))
    trlm(psi0[:, :1], h, None, num_wanted=1, max_subspace_blocks=3, tol=1.0)  # the first use sets things up
    first = gs_krylov_blocks(n, p, 1)
    window = Window(max_energy=1.0, deg_tol=1e-8)
    result, taken = resident_peak(
        lambda: trlm(psi0, h, None, num_wanted=1, max_subspace_blocks=first, tol=1e-9, window=window)
    )
    assert result.status in trlm_module.STATUS_CONVERGED and result.n_in == inside
    np.testing.assert_allclose(result.eigvals[:inside], levels[:inside], atol=1e-9)
    retained = int(np.ceil((inside + 1 + p) / p))
    assert result.columns == (2 * retained + first - 2) * p > (first + 1) * p
    assert 0.85 < taken / krylov_bytes(n, result.columns, p) < 1.15
