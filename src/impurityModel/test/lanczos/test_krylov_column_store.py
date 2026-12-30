"""``DenseKrylovStore``: the append-only Krylov basis of the array eigensolver.

Appending a block must not copy the whole basis (``doc/plans/trlm_krylov_store_quadratic_copies.md``), and a restarted
solve must hold the basis once. These tests pin the contract: the stored columns are exactly the appended ones, in
order; the basis is a view (no per-block copy), and products against it are bit-identical to products against a
contiguous copy; the buffer survives a same-size restart and grows correctly past its capacity; ``project`` is one
Gram-Schmidt pass that also yields the pre-projection overlaps; and the first sweep of a restarted solve fills the
buffer its restarts use.
"""

import numpy as np
import pytest
import scipy.sparse as sps

from impurityModel.ed import trlm as trlm_module
from impurityModel.ed.BlockLanczosCore import DenseKrylovStore, block_lanczos
from impurityModel.ed.trlm import trlm


def _blocks(rng, n, widths):
    return [rng.standard_normal((n, w)) + 1j * rng.standard_normal((n, w)) for w in widths]


def test_array_basis_is_the_appended_columns_in_order():
    rng = np.random.default_rng(0)
    blocks = _blocks(rng, 50, [5, 3, 3, 2])
    store = DenseKrylovStore()
    store.reset(blocks[0].shape[0], 13)
    for b in blocks:
        store.append_block(b)
    np.testing.assert_array_equal(store.columns, np.concatenate(blocks, axis=1))


def test_array_basis_is_a_view_and_its_products_are_bit_identical():
    """The point of the store: no copy per block, and no change in the arithmetic."""
    rng = np.random.default_rng(1)
    blocks = _blocks(rng, 200, [4] * 6)
    store = DenseKrylovStore()
    store.reset(blocks[0].shape[0], 40)  # spare capacity: the basis is a strided prefix view
    for b in blocks:
        store.append_block(b)
    Q = store.columns
    assert Q.base is not None and not Q.flags.c_contiguous
    ref = np.concatenate(blocks, axis=1)
    wp = rng.standard_normal((200, 4)) + 1j * rng.standard_normal((200, 4))
    y = rng.standard_normal((24, 3)) + 1j * rng.standard_normal((24, 3))
    np.testing.assert_array_equal(np.conj(Q.T) @ wp, np.conj(ref.T) @ wp)
    np.testing.assert_array_equal(Q @ y, ref @ y)


def test_array_store_reuses_its_buffer_across_same_size_restarts():
    rng = np.random.default_rng(2)
    store = DenseKrylovStore()
    first = _blocks(rng, 30, [4, 4])
    store.reset(first[0].shape[0], 8)
    for b in first:
        store.append_block(b)
    buf = store.columns.base
    second = _blocks(rng, 30, [3, 4])
    store.reset(second[0].shape[0], 8)
    for b in second:
        store.append_block(b)
    assert store.columns.base is buf
    np.testing.assert_array_equal(store.columns, np.concatenate(second, axis=1))


def test_array_store_grows_past_its_capacity_without_losing_columns():
    rng = np.random.default_rng(3)
    blocks = _blocks(rng, 20, [4, 4, 4, 4])
    store = DenseKrylovStore()
    store.reset(blocks[0].shape[0], 6)
    for b in blocks:
        store.append_block(b)
    np.testing.assert_array_equal(store.columns, np.concatenate(blocks, axis=1))
    # A restart asking for more than the current buffer holds reallocates it.
    store.reset(blocks[0].shape[0], 64)
    store.append_block(blocks[0])
    np.testing.assert_array_equal(store.columns, blocks[0])


def test_appending_does_not_alias_the_caller_block():
    rng = np.random.default_rng(4)
    (b,) = _blocks(rng, 10, [2])
    store = DenseKrylovStore()
    store.reset(b.shape[0], 2)
    store.append_block(b)
    b[:] = 0
    assert np.any(store.columns != 0)


def test_project_is_one_cgs_pass_with_the_pre_projection_overlaps():
    """``O = Q^H wp`` before the pass (its last rows are the Lanczos alpha), ``wp - Q O`` after."""
    rng = np.random.default_rng(5)
    Q = np.linalg.qr(rng.standard_normal((8, 5)) + 1j * rng.standard_normal((8, 5)))[0]
    wp = rng.standard_normal((8, 2)) + 1j * rng.standard_normal((8, 2))
    blocks = [Q[:, :3], Q[:, 3:]]
    store = DenseKrylovStore()
    store.reset(blocks[0].shape[0], 5)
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

        def __init__(self, *args, **kwargs):
            self._store = DenseKrylovStore(*args, **kwargs)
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
    np.testing.assert_allclose(result.eigvals, np.linalg.eigvalsh(h.toarray())[:p], atol=1e-8)
