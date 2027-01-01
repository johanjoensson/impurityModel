"""Direct unit test for _shifted_tridiag_solutions (gf_shift_recycling.py:246).

The higher-level KrylovShiftedResolvent is already extensively tested against dense
per-shift solves in the full physical space (test_rixs_tensor.py:
test_krylov_shifted_resolvent_matches_dense_solve/_long_recurrence, plus an MPI-distributed
variant), which can only pass if the reconstruction x = Q @ y is correct -- but that
conflates two things: the small-tridiagonal-system solve itself, and the Lanczos
recurrence/reconstruction around it. This isolates the former: hand-built block-Lanczos
coefficients (varying block widths, so the banded assembly's block bookkeeping is actually
exercised), independently assembled into a dense block-tridiagonal T, solved per shift with
plain np.linalg.solve, and checked against the function's own banded solve -- plus the
claimed exact-residual formula ``res = ||tail @ y[last_block]||``, which the higher-level
tests never check directly (they only check the final reconstructed x, not the internal
residual bookkeeping the resume/convergence loop actually relies on).
"""

from itertools import pairwise

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import node_memory, rixs
from impurityModel.ed.gf_shift_recycling import (
    KrylovShiftedResolvent,
    SectorResolventCache,
    _sector_dense_max,
    _shifted_tridiag_solutions,
)
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant
from impurityModel.ed.node_memory import MemoryLimit

GIB = 2**30


def _hermitian_2x2(diag_a, diag_b, off):
    return np.array([[diag_a, off], [np.conj(off), diag_b]], dtype=complex)


def _dense_reference(widths, a_trim, b_trim, b0, zs):
    """Independently assemble the dense block-tridiagonal T and solve per shift."""
    k = len(widths)
    starts = np.concatenate([[0], np.cumsum(widths)])
    n_t = int(starts[-1])
    T = np.zeros((n_t, n_t), dtype=complex)
    for i in range(k):
        s = slice(starts[i], starts[i + 1])
        T[s, s] = a_trim[i]
        if i + 1 < k:
            s_next = slice(starts[i + 1], starts[i + 2])
            T[s_next, s] = b_trim[i]
            T[s, s_next] = b_trim[i].conj().T
    rhs = np.zeros((n_t, b0.shape[1]), dtype=complex)
    rhs[: widths[0]] = b0
    eye = np.eye(n_t, dtype=complex)
    Y_ref = np.array([np.linalg.solve(z * eye - T, rhs) for z in zs])

    tail = b_trim[-1]
    last = slice(starts[k - 1], n_t)
    res_ref = np.array([np.linalg.norm(tail @ y[last]) for y in Y_ref])
    return Y_ref, res_ref


def test_shifted_tridiag_solutions_matches_dense_per_shift_solve():
    # Three blocks of widths [2, 1, 2]: non-uniform widths exercise the banded assembly's
    # per-block bookkeeping (a uniform width would leave off-by-one row/column slicing bugs
    # undetected).
    widths = [2, 1, 2]
    P = 2  # padded storage width >= max(widths)

    alphas = np.zeros((3, P, P), dtype=complex)
    alphas[0] = _hermitian_2x2(1.0, -0.5, 0.3 + 0.1j)
    alphas[1][0, 0] = 0.7  # only the top-left 1x1 is meaningful (w_1 = 1)
    alphas[2] = _hermitian_2x2(-0.2, 0.9, 0.15 - 0.05j)

    betas = np.zeros((3, P, P), dtype=complex)
    betas[0][:1, :2] = [[0.4, -0.2j]]  # block0 (w=2) -> block1 (w=1)
    betas[1][:2, :1] = [[0.25], [0.1j]]  # block1 (w=1) -> block2 (w=2)
    betas[2] = [[0.1, 0.05], [0.02, 0.3]]  # tail: residual coupling beyond the subspace

    rng = np.random.default_rng(0)
    b0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    zs = np.array([0.3 + 0.2j, -0.5 + 0.15j, 1.1 + 0.3j])

    Y, res = _shifted_tridiag_solutions(alphas, betas, widths, b0, zs)

    a_trim = [alphas[0], alphas[1][:1, :1], alphas[2]]
    b_trim = [betas[0][:1, :2], betas[1][:2, :1], betas[2]]
    Y_ref, res_ref = _dense_reference(widths, a_trim, b_trim, b0, zs)

    assert Y.shape == (len(zs), sum(widths), b0.shape[1])
    np.testing.assert_allclose(Y, Y_ref, atol=1e-10)
    np.testing.assert_allclose(res, res_ref, atol=1e-10)


def test_shifted_tridiag_solutions_would_catch_a_wrong_coupling_bug():
    """Sanity check that the comparison above is actually sensitive to the off-diagonal
    coupling blocks -- guards against a vacuously-passing test (e.g. if betas happened to
    be small enough that T was effectively diagonal). Perturbing betas[1] must change Y."""
    widths = [2, 1, 2]
    P = 2
    alphas = np.zeros((3, P, P), dtype=complex)
    alphas[0] = _hermitian_2x2(1.0, -0.5, 0.3 + 0.1j)
    alphas[1][0, 0] = 0.7
    alphas[2] = _hermitian_2x2(-0.2, 0.9, 0.15 - 0.05j)

    betas = np.zeros((3, P, P), dtype=complex)
    betas[0][:1, :2] = [[0.4, -0.2j]]
    betas[1][:2, :1] = [[0.25], [0.1j]]
    betas[2] = [[0.1, 0.05], [0.02, 0.3]]

    rng = np.random.default_rng(0)
    b0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    zs = np.array([0.3 + 0.2j])

    Y, _ = _shifted_tridiag_solutions(alphas, betas, widths, b0, zs)

    betas_perturbed = betas.copy()
    betas_perturbed[1][:2, :1] = [[2.5], [1.0j]]  # a genuinely different coupling
    Y_perturbed, _ = _shifted_tridiag_solutions(alphas, betas_perturbed, widths, b0, zs)

    assert not np.allclose(Y, Y_perturbed, atol=1e-6)


# --- memory -----------------------------------------------------------------------------------------------------------


def test_the_dense_bound_for_a_single_cache_is_three_matrices_in_a_quarter_of_what_was_free():
    assert _sector_dense_max(8 * GIB) == int(np.sqrt(0.25 * 8 * GIB / (3 * 16)))


def test_the_dense_bound_shrinks_as_more_caches_are_held_live():
    """A RIXS map keeps one `SectorResolventCache` per thermal eigenstate plus the R2
    one, and never evicts. Each retains an (N, N) complex eigenvector matrix, so the memory the
    bound was derived from is taken `n_live` times over -- with 10 eigenstates, ~3.5x."""
    counts = (1, 2, 5, 10, 20)
    caps = [_sector_dense_max(8 * GIB, n) for n in counts]
    assert all(a > b for a, b in pairwise(caps)), caps
    for n, cap in zip(counts, caps):
        assert (n + 2) * cap**2 * 16 <= 0.25 * 8 * GIB < (n + 2) * (cap + 1) ** 2 * 16, (n, cap)


def test_an_explicit_override_still_wins(monkeypatch):
    """`GF_SECTOR_DENSE_MAX` is the user's, and the live-set derivation must not override it."""
    monkeypatch.setenv("GF_SECTOR_DENSE_MAX", "1234")
    assert _sector_dense_max(8 * GIB, 50) == 1234


def test_the_live_cache_count_is_one_per_eigenstate_plus_r2():
    assert rixs._n_live_sector_caches([object()] * 7) == 8


def _chain(comm, memory=None):
    """Four electrons on a chain of eight orbitals, with an interaction at one end: 70 determinants."""
    terms = {((i, "c"), (i, "a")): 0.3 * i - 1.0 for i in range(8)}
    for i in range(7):
        terms[((i, "c"), (i + 1, "a"))] = terms[((i + 1, "c"), (i, "a"))] = 0.7
    terms[((0, "c"), (1, "c"), (1, "a"), (0, "a"))] = 2.0
    seed = SlaterDeterminant.from_bytes(b"\xf0")
    basis = Basis({0: [list(range(8))]}, ({0: [[]]}, {0: [[]]}), initial_basis=[seed], comm=comm, verbose=False)
    basis.memory_limit = memory
    rows = {seed: 1.0} if comm is None or comm.rank == 0 else {}
    return basis, ManyBodyOperator(terms), [ManyBodyState(rows, width=1)]


@pytest.mark.parametrize("n_max, solved", [(70, True), (69, False)])
def test_a_sector_cache_goes_by_the_limit_of_its_basis_and_not_by_the_whole_node(n_max, solved, monkeypatch):
    """A group of one rank has the node to itself as far as its own communicator knows: each rank of a node used to
    size its cache for all of the node's memory."""
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 2**60)
    memory = MemoryLimit(np.inf, free=4 * 3 * 16 * (n_max + 0.5) ** 2)
    basis, op, seeds = _chain(None, memory)
    assert (SectorResolventCache().try_eval(basis, op, seeds, np.array([0.3 + 0.2j])) is not None) == solved


@pytest.mark.mpi
@pytest.mark.parametrize("least, solved", [(2**40, True), (0, False)], ids=["room", "no room"])
def test_a_shifted_solve_without_room_for_its_vectors_is_declined_by_every_rank(least, solved, monkeypatch, capfd):
    """One rank reads that nothing is free, the others see plenty. Deciding each for itself, one rank left and the
    others went on into the next recurrence."""
    comm = MPI.COMM_WORLD
    monkeypatch.delenv("GF_KRYLOV_RECYCLE_MAX_BYTES", raising=False)
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: least if comm.rank == comm.size - 1 else 2**50)
    basis, op, seeds = _chain(comm)
    solutions = KrylovShiftedResolvent().solve(basis, op, seeds, np.array([0.4 + 0.2j]), atol=1e-10)
    assert comm.allgather(solutions is not None) == [solved] * comm.size
    comm.Barrier()
    if comm.rank == 0:
        assert ("there is not memory for that" in capfd.readouterr().out) == (not solved)
