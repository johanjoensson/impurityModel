"""A restarted block Lanczos solve invents no eigenvalues.

Lost orthogonality or a wrongly filled projected matrix shows up as ghosts: a level that comes back more often than
it occurs, or a value that is no eigenvalue at all, such as zero. The start block here has two columns, the restart
subspace is tight, and the spectra have a three-fold level: a solve from ``p`` start vectors finds at most ``p``
copies of an exactly degenerate level (``eigensolvers.solve_window`` widens the block for that), and must find the
other levels in their place.
"""

import numpy as np
import pytest
import scipy.sparse as sps
from mpi4py import MPI

from impurityModel.ed.BlockLanczosCore import DenseKrylovStore, block_normalize, block_tsqr, project_small_columns
from impurityModel.ed.trlm import trlm
from impurityModel.test.support.lanczos_fixtures import _contiguous_counts_with_empty_last, thick_restart_block_lanczos
from impurityModel.test.support.testtol import solver_atol

BLOCK_WIDTH = 2
TAIL = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
#: ``(spectrum, the six lowest values a two-column start block can find)``.
CASES = {
    "exact_degenerate": ([1.0, 1.0, 2.0, 2.0, 2.0, *TAIL], [1.0, 1.0, 2.0, 2.0, 3.0, 4.0]),
    "near_degenerate": (
        [1.0, 1.0 + 1e-9, 2.0, 2.0 + 1e-9, 2.0 + 2e-9, *TAIL],
        [1.0, 1.0 + 1e-9, 2.0, 2.0 + 1e-9, 2.0 + 2e-9, 3.0],
    ),
}


@pytest.mark.mpi
@pytest.mark.parametrize("comm", [MPI.COMM_SELF, MPI.COMM_WORLD], ids=["self", "world"])
@pytest.mark.parametrize("case", list(CASES))
def test_no_ghost_bands(case, comm):
    spectrum, expected = CASES[case]
    n = len(spectrum)
    counts = _contiguous_counts_with_empty_last(n, comm.size)
    begin = sum(counts[: comm.rank])
    mine = slice(begin, begin + counts[comm.rank])
    h = sps.csr_matrix(np.diag(spectrum).astype(complex)[:, mine])
    rng = np.random.default_rng(42)
    start = rng.standard_normal((n, BLOCK_WIDTH)) + 1j * rng.standard_normal((n, BLOCK_WIDTH))
    psi0, _ = block_normalize(np.ascontiguousarray(start[mine]), mpi=True, comm=comm)

    class _Basis:
        pass

    _Basis.comm = comm
    eigvals, eigvecs = thick_restart_block_lanczos(
        psi0, h, _Basis, len(expected), max_subspace_blocks=5, tol=1e-8, max_restarts=50
    )

    np.testing.assert_allclose(np.sort(eigvals), expected, atol=solver_atol(1e-8, c=100))
    overlaps = np.ascontiguousarray(np.conj(eigvecs.T) @ eigvecs)
    comm.Allreduce(MPI.IN_PLACE, overlaps, op=MPI.SUM)
    np.testing.assert_allclose(overlaps, np.eye(len(expected)), atol=np.sqrt(np.finfo(float).eps))


@pytest.mark.mpi
@pytest.mark.parametrize("with_locked", [False, True], ids=["free", "locked"])
@pytest.mark.parametrize("seed", range(6))
def test_a_tiny_residual_column_does_not_cost_orthogonality(seed, with_locked):
    """Levels 1e-9 apart leave residual columns of about 1e-9, in the first sweep and after restarts.

    Normalizing such a column magnifies its rounding a billion times, so without a second projection the returned
    vectors overlap by up to 1e-7.
    """
    comm = MPI.COMM_WORLD
    spectrum = CASES["near_degenerate"][0]
    if with_locked:
        spectrum = [0.5, *spectrum]
    n = len(spectrum)
    counts = _contiguous_counts_with_empty_last(n, comm.size)
    begin = sum(counts[: comm.rank])
    mine = slice(begin, begin + counts[comm.rank])
    h = sps.csr_matrix(np.diag(spectrum).astype(complex)[:, mine])
    rng = np.random.default_rng(seed)
    start = rng.standard_normal((n, BLOCK_WIDTH)) + 1j * rng.standard_normal((n, BLOCK_WIDTH))
    locked = np.ascontiguousarray(np.eye(n, 1, dtype=complex)[mine]) if with_locked else None
    res = trlm(np.ascontiguousarray(start[mine]), h, comm, num_wanted=6, max_subspace_blocks=5, tol=1e-8, locked=locked)
    vecs = res.eigvecs if locked is None else np.hstack([locked, res.eigvecs])
    overlaps = np.ascontiguousarray(np.conj(vecs.T) @ vecs)
    comm.Allreduce(MPI.IN_PLACE, overlaps, op=MPI.SUM)
    np.testing.assert_allclose(overlaps, np.eye(vecs.shape[1]), atol=1e-12)


@pytest.mark.mpi
def test_project_small_columns():
    """The block keeps its product, loses its overlap with the store and, when it lay in the store, its columns."""
    comm = MPI.COMM_WORLD
    n = 30
    rng = np.random.default_rng(3)
    full, _ = np.linalg.qr(rng.standard_normal((n, 8)) + 1j * rng.standard_normal((n, 8)))
    counts = _contiguous_counts_with_empty_last(n, comm.size)
    begin = sum(counts[: comm.rank])
    mine = slice(begin, begin + counts[comm.rank])
    store = DenseKrylovStore(counts[comm.rank], capacity=6)
    store.append_block(np.ascontiguousarray(full[mine, :6]))

    def overlap(q):
        out = np.ascontiguousarray(store.columns.conj().T @ q)
        comm.Allreduce(MPI.IN_PLACE, out, op=MPI.SUM)
        return np.abs(out).max()

    # The second column is 1e-9 long and has 1e-16 of a stored one in it, as rounding leaves it.
    w = np.column_stack([full[:, 6], 1e-9 * full[:, 7] + 1e-16 * full[:, 2]])[mine]
    q, beta, k, sv = block_tsqr(np.ascontiguousarray(w), comm.size > 1, comm)
    assert k == 2 and overlap(q) > 1e-8
    q, beta, k = project_small_columns(q, beta, sv, store, None, comm.size > 1, comm, 1.0)
    assert k == 2 and overlap(q) < 1e-14
    np.testing.assert_allclose(q @ beta, w, atol=3e-16)

    # Nothing small: the block is handed back as it is.
    assert project_small_columns(q, beta, np.ones(2), store, None, comm.size > 1, comm, 1.0)[0] is q
