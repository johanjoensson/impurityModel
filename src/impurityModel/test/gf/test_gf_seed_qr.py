"""The start block of a Green's-function recurrence: orthonormal, and with its factor it gives the seeds back."""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.gf_primitives import _distributed_seed_qr
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyState, SlaterDeterminant
from impurityModel.test.support.comms import COMMS

N = 60


def _factor(comm, columns, cutoff=0.0):
    """``(q, r, seeds)`` of the start block for ``columns`` (one array of amplitudes per seed) as whole matrices. The
    amplitudes come from the last rank; the rows go to whichever ranks own them."""
    names = [bytes([i + 1]) for i in range(N)]
    keys = [SlaterDeterminant.from_bytes(name) for name in names]
    number = {key: i for i, key in enumerate(keys)}
    basis = Basis({0: [[0, 1]]}, ({0: [[2, 3, 4, 5, 6, 7]]}, {0: [[]]}), names, comm=comm)
    mine = comm is None or comm.rank == comm.size - 1
    psis = [
        ManyBodyState({k: complex(a) for k, a in zip(keys, column) if a} if mine else {}, width=1) for column in columns
    ]
    q, r = _distributed_seed_qr(basis, psis, cutoff)
    rows = {number[key]: q[i] for i, key in enumerate(basis.local_basis)}
    if comm is not None:
        assert all(np.array_equal(r, other) for other in comm.allgather(r))
        rows = {i: row for part in comm.allgather(rows) for i, row in part.items()}
    return np.array([rows[i] for i in range(N)]).reshape(N, -1), r, np.array(columns).T


def _random(n, seed=3):
    rng = np.random.default_rng(seed)
    return list(rng.standard_normal((n, N)) + 1j * rng.standard_normal((n, N)))


@pytest.mark.parametrize("comm", COMMS)
def test_seeds_of_very_different_strength_all_keep_their_precision(comm):
    columns = [a * scale for a, scale in zip(_random(3), (1.0, 1e-9, 1e-14))]
    q, r, seeds = _factor(comm, columns)
    assert q.shape == (N, 3)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(3), atol=1e-13)
    strength = np.linalg.norm(seeds, axis=0)
    np.testing.assert_allclose(q @ r / strength, seeds / strength, atol=1e-13)


@pytest.mark.parametrize("comm", COMMS)
def test_dependent_and_zero_seeds_do_not_widen_the_block(comm):
    a, b = _random(2)
    q, r, seeds = _factor(comm, [a, 0 * a, b, 1e-6 * (a - 2 * b)])
    assert q.shape == (N, 2) and r.shape == (2, 4)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(q @ r, seeds, atol=1e-12)


@pytest.mark.parametrize("comm", COMMS)
def test_seeds_that_are_all_zero_or_below_the_cutoff_leave_no_block(comm):
    for columns, cutoff in ((np.zeros((2, N)), 0.0), (1e-8 * np.array(_random(2)), 1e-3)):
        q, r, _ = _factor(comm, list(columns), cutoff)
        assert q.shape == (N, 0) and r.shape == (0, 2)


@pytest.mark.mpi
def test_a_seed_that_is_not_finite_raises_on_every_rank():
    comm = MPI.COMM_WORLD
    a = _random(1)[0]
    a[7] = np.nan
    with pytest.raises(FloatingPointError, match="not finite"):
        _factor(comm, [a])
