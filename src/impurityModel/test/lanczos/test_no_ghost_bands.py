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

from impurityModel.ed.BlockLanczosCore import block_normalize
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
