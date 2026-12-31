"""TRLM refuses Ritz vectors that cannot be an orthonormal block, and says which input was damaged."""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.BlockLanczosCore import DenseKrylovStore
from impurityModel.ed.trlm import CorruptRitzVectors, _damage, _ritz_vectors


def _inputs(n=12, d=6, k=3, seed=0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, d)) + 1j * rng.normal(size=(n, d)))
    y, _ = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    return np.ascontiguousarray(q), np.ascontiguousarray(y[:, :k])


def _store(q):
    store = DenseKrylovStore(q.shape[0], capacity=q.shape[1] + 2)
    store.append_block(q)
    return store


@pytest.mark.parametrize("n", [12, 3000])
def test_sound_vectors_are_the_combined_basis(n):
    q, y = _inputs(n)
    store = _store(q)
    np.testing.assert_allclose(_ritz_vectors(store, y, None), q @ y, atol=1e-14)
    assert len(store) == 0, "the basis is still held beside the vectors"


def test_an_empty_rank_is_sound():
    q, y = _inputs()
    assert _ritz_vectors(_store(q[:0]), y, None).shape == (0, 3)


@pytest.mark.parametrize("value", [np.nan, np.inf, 1e200, 3.0])
def test_a_wrong_product_from_sound_inputs_blames_the_product(value):
    q, y = _inputs()
    out = q @ y
    assert _damage(q, y, out) is None
    out[1, 2] = value
    assert "the matrix product returned wrong values" in _damage(q, y, out)


@pytest.mark.parametrize("row", [4, 2999])
def test_a_damaged_basis_is_named(row):
    q, y = _inputs(3000)
    q[row, 1] = 1e180
    with pytest.raises(CorruptRitzVectors, match="rows of the Lanczos basis were already damaged"):
        _ritz_vectors(_store(q), y, None)


def test_a_damaged_rotation_is_named():
    q, y = _inputs()
    y[2, 0] = np.nan
    with pytest.raises(CorruptRitzVectors, match="copy of the rotation was already damaged"):
        _ritz_vectors(_store(q), y, None)


@pytest.mark.mpi
def test_damage_on_one_rank_raises_on_every_rank():
    comm = MPI.COMM_WORLD
    q, y = _inputs(seed=comm.rank)
    last = comm.rank == comm.size - 1
    if last:
        q[0, 0] = np.inf
    expected = "damaged Ritz vectors on rank" if last else "another rank holds damaged Ritz vectors"
    with pytest.raises(CorruptRitzVectors, match=expected):
        _ritz_vectors(_store(q), y, comm)
