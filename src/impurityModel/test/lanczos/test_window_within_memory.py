"""A solve for a thermal window takes no more Krylov vectors than there is memory for.

It then builds fewer blocks between two restarts than it would like to. When the window holds more states than it can
retain that way, it says so, and the expansion drops determinants until the window fits
(:meth:`cipsi_solver.CIPSISolver.expand`).
"""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sps
from mpi4py import MPI

from impurityModel.ed import cipsi_budget, cipsi_solver, trlm
from impurityModel.ed.BlockLanczosCore import block_inner
from impurityModel.ed.cipsi_budget import MemoryGuard, StepPrices
from impurityModel.ed.cipsi_solver import CIPSISolver, _manifold_request
from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.eigensolvers import Lowest, Within, solve_window
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import SlaterDeterminant
from impurityModel.ed.memory_estimate import (
    fewest_krylov_blocks,
    gs_krylov_blocks,
    gs_krylov_bytes,
    krylov_bytes,
    krylov_columns_within,
)
from impurityModel.ed.node_memory import MemoryLimit, Room
from impurityModel.ed.utils import Reporter
from impurityModel.test.restrictions.test_cipsi_memory_lookahead import _FakeMemory
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.cubic_d_shell import cubic_d_shell

N = 3000
P = 4
FLOOR = 100 * 2**20
#: By the blocks that the memory is short of: a few more than it takes to see that the states do not fit.
MOST_RESTARTS = {3: 14, 5: 25, 100: 30}


def _solve(levels, **kwargs):
    """The window of width 1 above the lowest of ``levels``, the diagonal of an operator spread over the ranks."""
    comm = MPI.COMM_WORLD
    levels = np.concatenate([levels, np.linspace(2, 30, N - len(levels))])
    mine = (
        np.arange(N)[comm.rank :: comm.size] if comm.size == 1 else np.array_split(np.arange(N), comm.size)[comm.rank]
    )
    dist = comm if comm.size > 1 else None
    h = DistributedSparseMatrix.from_scipy(sps.diags(levels).tocsc()[:, mine].astype(complex), dist, int(mine[0]))
    hashes = np.random.default_rng(3).integers(0, 2**63, N).astype(np.uint64)[mine]
    kwargs = {"num_wanted": 1, "n_random": P, "tol": 1e-9, "deg_tol": 1e-8, **kwargs}
    eig = solve_window(h, dist, hashes, max_energy=1.0, n_global=N, **kwargs)
    residual = levels[mine][:, None] * eig.vecs - eig.vecs * eig.e
    return eig, np.sqrt(np.real(np.diag(block_inner(residual, residual, dist is not None, dist)))), levels


def _retained(states):
    """Blocks a solve retains for ``states`` states in the window: they, the bracket and a block more."""
    return -(-(states + 1 + P) // P)


@pytest.mark.parametrize("n_local,p", [(1, 1), (100, 4), (100_000, 13)])
def test_the_columns_for_some_bytes_are_the_most_that_fit(n_local, p):
    for columns in (0, 1, 40, 777):
        need = krylov_bytes(n_local, columns, p)
        assert krylov_columns_within(need + 1, n_local, p) == columns
        assert krylov_columns_within(need - 1, n_local, p) == max(0, columns - 1)
    assert krylov_columns_within(0, n_local, p) == krylov_columns_within(-1e9, n_local, p) == 0


def test_the_price_of_the_smallest_solve():
    n = 10**6
    for wanted in (1, 30, 122):
        blocks = fewest_krylov_blocks(_retained(wanted - 1 - P) if wanted > 1 + P else 1)
        assert gs_krylov_bytes(n, n, P, wanted, fewest=True) == krylov_bytes(n, (blocks + 1) * P, P)
        assert blocks < gs_krylov_blocks(n, P, wanted)
    # A space that has no room for it: the depth is what it can hold, limit or not.
    assert gs_krylov_bytes(24, 24, P, 8, fewest=True) == gs_krylov_bytes(24, 24, P, 8)


@pytest.mark.mpi
@pytest.mark.parametrize("num_wanted", [1, 30, 150])
def test_a_solve_with_little_room_retains_more_states_and_keeps_within_it(num_wanted):
    """However many states it was told to expect."""
    inside, free = np.linspace(0, 0.9, 30), _solve(np.linspace(0, 0.9, 30), num_wanted=num_wanted)[0]
    limit = (fewest_krylov_blocks(_retained(30)) + 1) * P
    assert free.certified and free.krylov_columns > 1.3 * limit
    eig, residuals, levels = _solve(inside, num_wanted=num_wanted, max_columns=limit + P - 1)
    assert eig.certified and eig.n_in == 30 and eig.krylov_columns <= limit
    np.testing.assert_allclose(eig.e[:30], levels[:30], atol=1e-9)
    assert eig.e[30] > 1.0
    assert residuals[:30].max() < 1e-8


@pytest.mark.mpi
@pytest.mark.parametrize("blocks_short", [3, 5, 100])
def test_a_window_that_needs_more_than_there_is_is_not_certified(blocks_short, monkeypatch):
    """The solve ends with what it has found, however little room there is, as soon as it is certain."""
    restarts, note = [], trlm._trace_note
    monkeypatch.setattr(trlm, "_trace_note", lambda what, **kw: restarts.append(what) or note(what, **kw))
    limit = (fewest_krylov_blocks(_retained(30)) + 1 - blocks_short) * P
    eig, residuals, levels = _solve(np.linspace(0, 0.9, 30), max_columns=limit)
    assert eig.status == "ceiling" and not eig.certified
    assert eig.krylov_columns <= max(limit, 5 * P)
    assert 0 < len(eig.e) == eig.vecs.shape[1] <= 31
    assert abs(eig.e[0] - levels[0]) < 0.01 and residuals[0] < 0.1, "a state to judge the determinants by"
    assert restarts.count("trlm_restart") <= MOST_RESTARTS[blocks_short]


@pytest.mark.mpi
def test_the_search_for_missing_copies_has_to_fit_beside_the_states_found():
    """Ten copies of a level, four columns to start from: the rest is looked for in the complement of what is there."""
    level = np.concatenate([np.zeros(10), [0.5]])
    free, _r, _l = _solve(level)
    assert free.certified and free.n_in == 11
    fits, _r, _l = _solve(level, max_columns=free.krylov_columns)
    assert fits.certified and fits.n_in == 11 and fits.krylov_columns <= free.krylov_columns
    short, _r, _l = _solve(level, max_columns=36)
    assert short.status == "ceiling" and not short.certified and 0 < short.n_in < 11
    assert short.krylov_columns <= 36


def _guard(monkeypatch, n, room, solve_price=0, held=0, comm=None):
    """A guard about to let a solve on ``n`` determinants begin, with ``held`` bytes of matrix beside it."""
    prices, now = StepPrices(), [0]
    prices.note("solve", n, solve_price * n)
    monkeypatch.setattr(cipsi_budget, "reset_peak_rss", lambda: 1)
    monkeypatch.setattr(cipsi_budget, "release_freed_heap", lambda: True)
    monkeypatch.setattr(MemoryLimit, "held", lambda memory: now[0])
    monkeypatch.setattr(MemoryLimit, "peak", lambda memory, since=None: now[0])
    monkeypatch.setattr(MemoryLimit, "room", lambda memory, comm=None, to_come=0: Room(room, 0))
    basis = SimpleNamespace(
        size=n, comm=comm, is_distributed=comm is not None, truncation_threshold=np.inf, say=Reporter(0)
    )
    guard = MemoryGuard(basis, MemoryLimit(room), prices=prices, dense_cutoff=1000)
    guard.start_cycle()
    now[0] = held
    guard.matrix_built()
    return guard


def test_the_vectors_get_what_the_rest_of_the_solve_leaves(monkeypatch):
    n, room = 10_000, krylov_bytes(10_000, 60, P)
    assert _guard(monkeypatch, n, room).columns_for_solve(n, P) == 60
    # The matrix is there; or, on the determinants before, what a solve took beside its vectors was more than that.
    for given in ({"held": 160 * n}, {"solve_price": 160}, {"held": 80 * n, "solve_price": 160}):
        assert _guard(monkeypatch, n, room + 160 * n, **given).columns_for_solve(n, P) == 60
    assert _guard(monkeypatch, 999, room).columns_for_solve(999, P) is None, "it is solved densely"


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs two ranks")
def test_the_node_that_holds_the_most_decides_how_many_vectors_there_are(monkeypatch):
    comm, n = MPI.COMM_WORLD, 10_000
    monkeypatch.setattr(cipsi_budget, "heaviest_node", lambda comm, taken: comm.allreduce(taken, op=MPI.MAX))
    guard = _guard(monkeypatch, n, krylov_bytes(n, 60, P) + 160 * n, held=160 * n * (comm.rank == 1), comm=comm)
    assert guard.columns_for_solve(n, P) == 60


def test_a_basis_is_cut_to_where_twice_the_states_fit(monkeypatch):
    """What a window holds grows a little with the basis, and what is cut is made up for by better determinants."""
    n, states = 100_000, 40
    vectors = gs_krylov_bytes(n, n, P, 2 * states, fewest=True)
    guard = _guard(monkeypatch, n, vectors // 2 + 100 * n, held=100 * n)
    cap = guard.cut_for_window(n, P, states)
    assert cap == pytest.approx(n * (vectors / 2 + 100 * n) / (vectors + 100 * n), abs=1) and cap < 0.8 * n
    assert guard.tightened and guard.basis.truncation_threshold == guard.threshold == cap
    # A fifth goes at least, and a basis of the size where solves become dense needs no vectors.
    assert _guard(monkeypatch, n, 10 * vectors).cut_for_window(n, P, states) == int(0.8 * n)
    assert _guard(monkeypatch, 1100, 1).cut_for_window(1100, P, states) == 999
    assert _guard(monkeypatch, 1000, 10 * vectors).cut_for_window(1000, P, states) == 999


def _det(occupied):
    return SlaterDeterminant((sum(1 << (63 - orb) for orb in occupied),))


def _expand(comm, monkeypatch, room, cap=np.inf, enforced=True, window=0.02, expected=(1, 3)):
    """An expansion for a thermal window whose solves take nothing but their vectors, and the size, the limit and the
    result of every solve."""
    _h, h_op, impurity, baths = cubic_d_shell(n_bath_sets=1)
    basis = Basis.from_occupation(
        impurity, baths, nominal_impurity_occ={0: 7}, comm=comm, verbose=False, truncation_threshold=cap
    )
    basis.add_states([_det(set(range(20)) - set(empty)) for empty in itertools.combinations(range(20), 3)])
    solver, real, solves = CIPSISolver(basis), cipsi_solver.solve_window, []
    solver.expect_window(*expected)
    _FakeMemory(monkeypatch, solver, 0)

    def solve(*args, **kwargs):
        eig = real(*args, **kwargs)
        solves.append((basis.size, kwargs["max_columns"], eig))
        requests.append(kwargs["num_wanted"])
        return eig

    monkeypatch.setattr(cipsi_solver, "solve_window", solve)
    solver.requests = requests = []
    ranks = 1 if comm is None else comm.size
    memory = MemoryLimit(FLOOR + room // ranks, enforced=enforced)
    solver.expand(h_op, Within(window), dense_cutoff=100, memory=memory, max_cap_cycles=3)
    es, psis = solver.get_eigenvectors(h_op, Within(window), dense_cutoff=100, reuse_last=True)
    return solver, solves, es, psis


@pytest.mark.parametrize("comm", COMMS)
def test_an_expansion_drops_determinants_until_the_window_fits(comm, monkeypatch):
    free, solves, _es, _psis = _expand(comm, monkeypatch, 2**40)
    n, states, p = solves[0][0], solves[-1][2].n_in, free.n_random
    assert free.truncation_report is None and all(eig.certified for _n, _limit, eig in solves)
    # Room for the window's states on half the determinants the expansion starts with.
    room = gs_krylov_bytes(n // 2, n // 2, p, states + 1 + p, fewest=True)
    solver, solves, es, psis = _expand(comm, monkeypatch, room)
    assert solves[0][2].status == "ceiling" and solves[0][0] == n
    assert solver.basis.size < n and solver.basis.size <= solver.basis.truncation_threshold <= 0.8 * n
    assert solver.truncation_report["memory_bound"] and solver.truncation_report["cap_bound"]
    assert solves[-1][2].certified and len(es) == psis.width > 0
    for _size, limit, eig in solves:
        assert eig.krylov_columns <= max(limit, 5 * P + 5 * p)
    sizes = [size for size, _limit, _eig in solves]
    if comm is not None:
        assert len(set(comm.allgather(tuple(sizes)))) == 1


@pytest.mark.parametrize("comm", COMMS)
def test_a_cap_of_the_user_is_kept_whatever_the_window_needs(comm, monkeypatch):
    solver, solves, _es, _psis = _expand(comm, monkeypatch, 1000, cap=1140, enforced=False)
    assert all(limit is None and eig.certified for _n, limit, eig in solves)
    assert solver.basis.size == 1140 == solver.basis.truncation_threshold


def test_the_solve_on_the_smaller_basis_starts_from_what_the_first_has_found(monkeypatch):
    """Not from what the window was expected to hold; and the matrix of the larger one is gone by then."""
    matrices, real = [], CIPSISolver.truncate
    monkeypatch.setattr(CIPSISolver, "truncate", lambda s, *a, **k: matrices.append(s._h_matrix) or real(s, *a, **k))
    monkeypatch.setattr(CIPSISolver, "_may_keep", lambda *args: True)
    room = gs_krylov_bytes(500, 500, P, 10, fewest=True)
    solver, solves, _es, _psis = _expand(None, monkeypatch, room, expected=(300, 3))
    assert solves[0][2].status == "ceiling"
    assert solver.requests[:2] == [_manifold_request(300, None), _manifold_request(len(solves[0][2].e), None)]
    assert matrices and matrices[0] is None


def test_a_round_leaves_room_for_the_smallest_solve_of_the_window(monkeypatch):
    """The deeper one it would like takes room that more determinants can have."""
    asked, real = [], MemoryGuard.limit_admission

    def spy(guard, states, vectors_to_come, *args):
        asked.append((guard.basis.size, vectors_to_come))
        return real(guard, states, vectors_to_come, *args)

    monkeypatch.setattr(MemoryGuard, "limit_admission", spy)
    monkeypatch.setattr(CIPSISolver, "_window_request", lambda self: 40)
    _expand(None, monkeypatch, 2**40)
    assert all(vectors in [gs_krylov_bytes(n, n, p, 40, fewest=True) for p in range(4, 12)] for n, vectors in asked)
    assert asked


@pytest.mark.parametrize("comm", COMMS)
def test_a_window_solve_after_the_expansion_is_limited_as_well(comm, monkeypatch):
    """The levels of a class are solved for on a basis that was grown for its lowest state. A 1 GiB run of SrMnO3 was
    killed there. The basis stays as it is: the states there is room for are returned, not certified."""
    solver, solves, _es, _psis = _expand(comm, monkeypatch, 2**40)
    assert all(limit > 0 for _n, limit, _eig in solves)
    _h, h_op, _impurity, _baths = cubic_d_shell(n_bath_sets=1)
    n, n_local = solver.basis.size, solver.basis.size // (1 if comm is None else comm.size)

    def again():
        solver.eig = None
        es, psis = solver.get_eigenvectors(h_op, Within(0.02), dense_cutoff=100)
        assert len(es) == psis.width and solver.basis.size == n
        return solves[-1][1], solves[-1][2]

    limit, free = again()
    assert limit > 0 and free.certified
    room = krylov_bytes(n_local, 5 * P, solver.n_random)
    monkeypatch.setattr(solver, "_memory", MemoryLimit(FLOOR + room))
    limit, eig = again()
    assert 0 <= limit <= 5 * P and eig.status == "ceiling" and not eig.certified
    assert eig.krylov_columns < free.krylov_columns
    monkeypatch.setattr(solver, "_memory", MemoryLimit(FLOOR + room, enforced=False))
    assert again()[0] is None
    monkeypatch.setattr(solver, "_memory", None)
    assert again()[0] is None
    solver.get_eigenvectors(h_op, Lowest(), dense_cutoff=100)
