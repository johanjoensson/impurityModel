"""Local reorthogonalization: the residual of a step without full reort is projected against the previous two blocks.

The scalar three-term recurrence keeps consecutive vectors orthogonal in floating point (Paige); the block recurrence
does not. Once global orthogonality is lost, the overlap of consecutive blocks grows geometrically and the continued
fraction acquires a floor no number of blocks removes (doc/plans/local_reorthogonalization.md). The pass removes the
overlap every step, before it can grow.

Two tests per implementation: a single step fed a deliberately wrong ``beta_prev`` (so the three-term subtraction
leaves an O(1) component along ``x_prev``) checks *what* is projected, block by block; and a diagonal operator with
five isolated levels above a dense bulk -- the shape that loses local orthogonality well before the Krylov space is
exhausted -- checks that it removes the floor on ``G``.
"""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.gf_primitives import calc_G
from impurityModel.ed.gf_recurrence import lanczos_step
from impurityModel.ed.TSQR import DEFLATE_TOL_SEEDS
from impurityModel.test.support.lanczos_fixtures import _contiguous_counts_with_empty_last
from impurityModel.test.support.testtol import inner_atol

N_SMALL, P_SMALL = 40, 3

# The defect reproducer: 5 isolated levels below a bulk of n - 5, width 5, eta 0.01. Off, G stalls at 7.8e-4 to 3.9e-3
# (by seed); on, 2.4e-7 to 2.9e-7 (measured 2026-12-01). Premise thresholds, not tolerances: the run must reproduce the
# loss (OFF_OVERLAP_MIN), and the pass must buy at least GAIN_MIN on G and stay below ON_G_MAX.
N_DIAG, P_DIAG, STEPS, SEED = 20000, 5, 800, 0
ISOLATED = [-8.0, -7.5, -7.0, -6.6, -6.3]
OFF_OVERLAP_MIN = 1e-3
GAIN_MIN = 1e2
ON_G_MAX = 1e-5
# Steps over which the coefficients are rank-count invariant. The isolated levels converge by step ~12; past that a
# block direction is nearly exhausted (beta has a tiny singular value) and its successor is built from rounding, which
# the reduction order decides: measured at -n 3, the alphas agree to 6e-15 through step 11, then 1e-12, 3e-10, ... O(1)
# at 17. G does not see it (that direction carries no weight); the G assertion holds at every rank count.
PREFIX = 10


def _split(n, comm):
    counts = _contiguous_counts_with_empty_last(n, comm.size)
    lo = sum(counts[: comm.rank])
    return slice(lo, lo + counts[comm.rank])


def _orthonormal(rng, n, p):
    q, _ = np.linalg.qr(rng.standard_normal((n, p)) + 1j * rng.standard_normal((n, p)))
    return q


def _global_overlap(a, b, comm):
    c = np.ascontiguousarray(a.conj().T @ b)
    if comm is not None:
        comm.Allreduce(MPI.IN_PLACE, c)
    return float(np.linalg.norm(c, 2))


def _one_step(comm, local_reort):
    """One step at the second block, fed ``beta_prev = 0``: the three-term subtraction leaves ``x_prev``'s part."""
    rng = np.random.default_rng(11)
    m = rng.standard_normal((N_SMALL, N_SMALL)) + 1j * rng.standard_normal((N_SMALL, N_SMALL))
    H = m + m.conj().T
    q = _orthonormal(rng, N_SMALL, 2 * P_SMALL)
    rows = _split(N_SMALL, comm) if comm is not None else slice(0, N_SMALL)
    x_prev = np.ascontiguousarray(q[rows, :P_SMALL])
    x = np.ascontiguousarray(q[rows, P_SMALL:])

    def apply(v):
        full = v if comm is None else np.vstack(comm.allgather(v))
        return H[rows] @ full

    _alpha, x_next, _beta, k = lanczos_step(
        apply, x, x_prev, np.zeros((P_SMALL, P_SMALL), dtype=complex), comm=comm, local_reort=local_reort
    )
    assert k == P_SMALL
    return _global_overlap(x_prev, x_next, comm), _global_overlap(x, x_next, comm)


def test_a_step_projects_its_residual_against_both_previous_blocks():
    atol = inner_atol(N_SMALL, 1.0)
    off_prev, _ = _one_step(None, False)
    assert off_prev > 0.1, "premise: a zero beta_prev must leave an O(1) component along x_prev"
    on_prev, on_curr = _one_step(None, True)
    assert on_prev <= atol, f"x_prev not projected out: {on_prev:.1e}"
    assert on_curr <= atol, f"x not projected out: {on_curr:.1e}"


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="the partition leaves the last rank empty only at -n 2+")
def test_a_step_projects_against_both_blocks_on_ranks_one_of_which_is_empty():
    atol = inner_atol(N_SMALL, 1.0)
    on_prev, on_curr = _one_step(MPI.COMM_WORLD, True)
    assert on_prev <= atol and on_curr <= atol, (on_prev, on_curr)


def _diag_recurrence(comm, local_reort):
    """``STEPS`` blocks on the diagonal reproducer; returns the coefficients and the largest consecutive overlap."""
    ev = np.r_[ISOLATED, np.linspace(-1.0, 1.0, N_DIAG - len(ISOLATED))]
    q0 = _orthonormal(np.random.default_rng(SEED), N_DIAG, P_DIAG)
    rows = _split(N_DIAG, comm) if comm is not None else slice(0, N_DIAG)
    ev_local = ev[rows][:, None]
    x = np.ascontiguousarray(q0[rows])
    x_prev = beta_prev = None
    alphas, betas, worst = [], [], 0.0
    scale = 0.0
    for _ in range(STEPS):
        alpha, x_next, beta, k = lanczos_step(
            lambda v: ev_local * v,
            x,
            x_prev,
            beta_prev,
            comm=comm,
            scale=scale,
            deflate_tol=DEFLATE_TOL_SEEDS,
            local_reort=local_reort,
        )
        assert k == P_DIAG
        scale = max(scale, float(np.linalg.norm(alpha, 2)))
        alphas.append(alpha)
        betas.append(beta)
        worst = max(worst, _global_overlap(x, x_next, comm))
        x_prev, beta_prev, x = x, beta, x_next
    return ev, q0, alphas, betas, worst


def _g_error(ev, q0, alphas, betas):
    z = np.linspace(ev.min() - 0.2, ev.max() + 0.2, 64) + 0.01j
    exact = np.einsum("ki,kz,kj->zij", q0.conj(), 1.0 / (z[None, :] - ev[:, None]), q0)
    return float(abs(calc_G(alphas, betas, np.eye(P_DIAG), z, 0, 0) - exact).max() / abs(exact).max())


def test_the_pass_removes_the_block_recurrence_floor_on_g():
    ev, q0, a_off, b_off, overlap_off = _diag_recurrence(None, False)
    assert overlap_off > OFF_OVERLAP_MIN, f"premise: the block recurrence must lose local orthogonality ({overlap_off})"
    _, _, a_on, b_on, overlap_on = _diag_recurrence(None, True)
    assert overlap_on <= inner_atol(N_DIAG, 1.0), f"consecutive blocks not orthogonal: {overlap_on:.1e}"
    err_off, err_on = _g_error(ev, q0, a_off, b_off), _g_error(ev, q0, a_on, b_on)
    assert err_on <= ON_G_MAX, f"G error with the pass {err_on:.1e}"
    assert err_off >= GAIN_MIN * err_on, f"no gain: {err_off:.1e} off vs {err_on:.1e} on"


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="the partition leaves the last rank empty only at -n 2+")
def test_the_pass_removes_the_floor_on_ranks_one_of_which_is_empty():
    comm = MPI.COMM_WORLD
    ev, q0, alphas, betas, overlap = _diag_recurrence(comm, True)
    assert overlap <= inner_atol(N_DIAG, 1.0), overlap
    assert _g_error(ev, q0, alphas, betas) <= ON_G_MAX
    # Rank-count invariant only before global orthogonality is lost; after it the reduction order steers the ghosts.
    _, _, serial, _, _ = _diag_recurrence(None, True) if comm.rank == 0 else (None, None, None, None, None)
    serial = comm.bcast(None if serial is None else np.array(serial[:PREFIX]), root=0)
    np.testing.assert_allclose(np.array(alphas[:PREFIX]), serial, rtol=0, atol=inner_atol(N_DIAG, 8.0))


# --- The Cython step (_lanczos_step.pxi): array and ManyBodyState blocks, and the array kernel --------------------


def _cython_one_step(representation, local_reort):
    """The Cython step at ``it = 1`` fed ``betas[0] = 0``, on the 70-determinant tight-binding fixture."""
    from impurityModel.ed.BlockLanczosCore import apply_and_redistribute
    from impurityModel.ed.BlockLanczosCore import lanczos_step as cy_step
    from impurityModel.ed.ManyBodyUtils import ManyBodyState
    from impurityModel.test.support.lanczos_fixtures import (
        MockBasis,
        build_dense_matrix_from_manybody,
        get_test_system,
    )

    h_op, n, _ev, basis_states = get_test_system()
    h_dense = build_dense_matrix_from_manybody(h_op, basis_states)
    q = _orthonormal(np.random.default_rng(11), n, 2 * P_SMALL)
    alphas = np.zeros((2, P_SMALL, P_SMALL), dtype=complex)
    betas = np.zeros((2, P_SMALL, P_SMALL), dtype=complex)
    if representation == "array":
        x_prev, x = np.ascontiguousarray(q[:, :P_SMALL]), np.ascontiguousarray(q[:, P_SMALL:])
        q_next, *_rest = cy_step(
            lambda v: h_dense @ v, x_prev, x, None, alphas, betas, 1, False, False, None, local_reort=local_reort
        )
        return np.linalg.norm(x_prev.conj().T @ q_next, 2), np.linalg.norm(x.conj().T @ q_next, 2)

    def states(cols):
        out = []
        for col in cols:
            st = ManyBodyState()
            for i, b in enumerate(basis_states):
                st += b * q[i, col]
            out.append(st)
        return ManyBodyState.from_states(out)

    basis = MockBasis(n)
    x_prev, x = states(range(P_SMALL)), states(range(P_SMALL, 2 * P_SMALL))
    q_next, *_rest = cy_step(
        lambda v: apply_and_redistribute(h_op, v, basis, 0.0, False, None),
        x_prev,
        x,
        None,
        alphas,
        betas,
        1,
        False,
        False,
        None,
        local_reort=local_reort,
    )
    from impurityModel.ed.BlockLanczosCore import block_inner

    return np.linalg.norm(block_inner(x_prev, q_next), 2), np.linalg.norm(block_inner(x, q_next), 2)


@pytest.mark.parametrize("representation", ["array", "manybody"])
def test_the_cython_step_projects_against_both_previous_blocks(representation):
    atol = inner_atol(70, 1.0)
    off_prev, _ = _cython_one_step(representation, False)
    assert off_prev > 0.1, "premise: a zero beta_prev must leave an O(1) component along q_prev"
    on_prev, on_curr = _cython_one_step(representation, True)
    assert on_prev <= atol, f"q_prev not projected out: {on_prev:.1e}"
    assert on_curr <= atol, f"q_curr not projected out: {on_curr:.1e}"


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="the partition leaves the last rank empty only at -n 2+")
def test_the_cython_manybodystate_step_projects_on_ranks_one_of_which_is_empty():
    """Every determinant on rank 0, the other ranks empty: the overlaps' Allreduce must still be joined by all."""
    from impurityModel.ed.BlockLanczosCore import apply_and_redistribute, block_inner
    from impurityModel.ed.BlockLanczosCore import lanczos_step as cy_step
    from impurityModel.ed.ManyBodyUtils import ManyBodyState
    from impurityModel.test.support.lanczos_fixtures import MockBasis, get_test_system

    comm = MPI.COMM_WORLD
    h_op, n, _ev, basis_states = get_test_system()
    q = _orthonormal(np.random.default_rng(11), n, 2 * P_SMALL)

    def states(cols):
        if comm.rank != 0:
            return ManyBodyState(width=len(cols))
        out = []
        for col in cols:
            st = ManyBodyState()
            for i, b in enumerate(basis_states):
                st += b * q[i, col]
            out.append(st)
        return ManyBodyState.from_states(out)

    basis = MockBasis(n)
    x_prev, x = states(range(P_SMALL)), states(range(P_SMALL, 2 * P_SMALL))
    alphas = np.zeros((2, P_SMALL, P_SMALL), dtype=complex)
    betas = np.zeros((2, P_SMALL, P_SMALL), dtype=complex)
    q_next, *_rest = cy_step(
        lambda v: apply_and_redistribute(h_op, v, basis, 0.0, False, None),
        x_prev,
        x,
        None,
        alphas,
        betas,
        1,
        False,
        True,
        comm,
        local_reort=True,
    )
    atol = inner_atol(n, 1.0)
    assert np.linalg.norm(block_inner(x_prev, q_next, True, comm), 2) <= atol
    assert np.linalg.norm(block_inner(x, q_next, True, comm), 2) <= atol


def _diag_kernel(comm, local_reort):
    """The reproducer through the array kernel (``block_lanczos``), ``STEPS`` blocks."""
    import scipy.sparse as sps

    from impurityModel.ed.BlockLanczosCore import block_lanczos

    ev = np.r_[ISOLATED, np.linspace(-1.0, 1.0, N_DIAG - len(ISOLATED))]
    q0 = _orthonormal(np.random.default_rng(SEED), N_DIAG, P_DIAG)
    rows = _split(N_DIAG, comm) if comm is not None else slice(0, N_DIAG)
    idx = np.arange(rows.start, rows.stop)
    h_local = sps.csr_matrix((ev[idx], (idx, idx - rows.start)), shape=(N_DIAG, len(idx)))
    alphas, betas, *_ = block_lanczos(
        psi0=np.ascontiguousarray(q0[rows]),
        h_op=h_local,
        converged=lambda a, b, **_: False,
        max_iter=STEPS,
        reort=False,
        deflate_tol=DEFLATE_TOL_SEEDS,
        comm=comm,
        local_reort=local_reort,
    )
    return ev, q0, list(alphas), list(betas[: len(alphas)])


def test_the_array_kernel_pass_removes_the_floor_on_g():
    ev, q0, a_off, b_off = _diag_kernel(None, False)
    _, _, a_on, b_on = _diag_kernel(None, True)
    err_off, err_on = _g_error(ev, q0, a_off, b_off), _g_error(ev, q0, a_on, b_on)
    assert err_on <= ON_G_MAX, f"G error with the pass {err_on:.1e}"
    assert err_off >= GAIN_MIN * err_on, f"no gain: {err_off:.1e} off vs {err_on:.1e} on"


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="the partition leaves the last rank empty only at -n 2+")
def test_the_array_kernel_pass_removes_the_floor_on_ranks_one_of_which_is_empty():
    ev, q0, alphas, betas = _diag_kernel(MPI.COMM_WORLD, True)
    assert _g_error(ev, q0, alphas, betas) <= ON_G_MAX


@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("reort", [False, True])
def test_a_resumed_run_with_the_pass_is_the_uninterrupted_run(k, reort):
    """The pass's ``q_prev`` gate is the step's absolute index: a resume continues exactly (a gate on the steps taken
    by this call would drop ``q_prev`` on the first resumed step)."""
    from impurityModel.ed.BlockLanczosCore import block_lanczos
    from impurityModel.ed.ManyBodyUtils import ManyBodyState
    from impurityModel.test.support.lanczos_fixtures import MockBasis, get_test_system

    h_op, n, _ev, basis_states = get_test_system()
    q = _orthonormal(np.random.default_rng(11), n, P_SMALL)
    columns = [sum((b * q[i, c] for i, b in enumerate(basis_states)), ManyBodyState()) for c in range(P_SMALL)]
    steps = 6
    kw = dict(h_op=h_op, basis=MockBasis(n), converged=lambda a, b, **_: False, reort=reort, return_widths=True)
    whole = block_lanczos(ManyBodyState.from_states(columns), max_iter=steps, local_reort=True, **kw)
    assert len(whole[0]) == steps, "premise: the space does not close before the last step"
    alphas, betas, store, widths = block_lanczos(ManyBodyState.from_states(columns), max_iter=k, local_reort=True, **kw)
    resumed = block_lanczos(
        None,
        alphas_init=alphas,
        betas_init=betas,
        Q_init=store,
        block_widths_init=widths,
        max_iter=steps - k,
        local_reort=True,
        **kw,
    )
    np.testing.assert_allclose(resumed[0], whole[0], rtol=0, atol=1e-13)
    np.testing.assert_allclose(resumed[1], whole[1], rtol=0, atol=1e-13)
