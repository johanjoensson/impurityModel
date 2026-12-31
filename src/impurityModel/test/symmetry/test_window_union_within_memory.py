"""The basis a thermal window is solved on is no larger than the memory allows.

The classes inside the window have been expanded for one state each, as far as the memory for that went. Their union may
have many times as many determinants, and its solve needs room for all states of the window at once. So it is cut before
it is made: the memory guard of its expansion would come too late.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import cipsi_budget, memory_estimate, sector_solver
from impurityModel.ed.cipsi_budget import StepPrices, window_cap
from impurityModel.ed.eigensolvers import Lowest, Within
from impurityModel.ed.groundstate import solve_sector
from impurityModel.ed.memory_estimate import gs_krylov_bytes
from impurityModel.ed.node_memory import MemoryLimit, Room
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.cubic_d_shell import cubic_d_shell

UNION = 240  # the seed's 120 determinants and the partner rows of the 8-fold level


def _prices(**per_determinant):
    prices = StepPrices()
    for step, price in per_determinant.items():
        prices.note(step, 1000, 1000 * price)
    return prices


@pytest.fixture
def room(monkeypatch):
    """Sets what every rank may still take."""
    monkeypatch.setattr(cipsi_budget, "release_freed_heap", lambda: True)
    left = [0]
    monkeypatch.setattr(MemoryLimit, "room", lambda memory, comm=None, to_come=0: Room(left[0], 0))
    return lambda n_bytes: left.__setitem__(0, n_bytes)


def test_a_window_is_priced_by_its_dearest_step(room):
    """With its own vectors and states, not with those of the classes, whose solves were for one state."""
    basis, memory = SimpleNamespace(comm=None, is_distributed=False, chunks_per_state=2), MemoryLimit(2**40)
    n, states, copies = 10**8, 40, 5
    vectors = gs_krylov_bytes(n, n, copies + 1, states, fewest=True) / n
    held = 16 * states

    def cap(blocks=0, **prices):
        return window_cap(basis, memory, _prices(**prices), states, copies, blocks)

    for prices, price in (
        ({"matrix": 9000, "solve": 100, "selection": 100}, 9000),
        ({"matrix": 100, "solve": 400, "selection": 100}, 400 + vectors),
        ({"matrix": 100, "solve": 10, "selection": 2000}, 2000 + held),
    ):
        room(1.25 * price * n)
        assert cap(**prices) == pytest.approx(n, rel=1e-4)
        # The bases (two words a determinant) and the states of three blocks are there until the last is done.
        room(1.25 * (price + held + 3 * 16) * n)
        assert cap(blocks=3, **prices) == pytest.approx(n, rel=1e-4)
    room(-5)
    assert cap(solve=400) == 0


def test_memory_has_no_say_without_a_limit_or_a_measurement(room):
    basis = SimpleNamespace(comm=None, is_distributed=False, chunks_per_state=1)
    room(0)
    assert window_cap(basis, None, _prices(solve=1), 5, 1) == np.inf
    assert window_cap(basis, MemoryLimit(1, enforced=False), _prices(solve=1), 5, 1) == np.inf, "the user's cap"
    assert window_cap(basis, MemoryLimit(1), None, 5, 1) == window_cap(basis, MemoryLimit(1), _prices(), 5, 1) == np.inf


@pytest.mark.mpi
def test_a_rank_pays_for_its_share_of_the_determinants(room):
    comm, n = MPI.COMM_WORLD, 1_200_000
    basis = SimpleNamespace(comm=comm, is_distributed=comm.size > 1, chunks_per_state=1)
    room(1.25 * (400 * n + gs_krylov_bytes(n, n // comm.size, 6, 40, fewest=True)))
    assert window_cap(basis, MemoryLimit(1), _prices(solve=400), 40, 5) == pytest.approx(n, rel=0.01)


def _solve(monkeypatch, comm, memory_cap, window=1e-6, one_block=False, later=None, cap=10**6, **more):
    """The window of the cubic d shell when memory allows ``memory_cap`` determinants for it (``later``: for one part of
    it). ``(result, [(start, what memory allows, end) of every window expansion], what was asked)``."""
    expansions, asked, real = [], [], sector_solver.CIPSISolver

    class Spy(real):
        def expand(self, h_op, manifold, memory_cap=None, **kwargs):
            start = self.basis.size
            super().expand(h_op, manifold, memory_cap=memory_cap, **kwargs)
            expansions.append((start, memory_cap, self.basis.size))

        def cap_for_window(self, memory, prices, blocks=0):
            asked.append((self._window_request(), self.n_random, blocks, prices.dearest()))
            return memory_cap if not blocks or later is None else later

    monkeypatch.setattr(sector_solver, "CIPSISolver", Spy)
    if one_block:
        monkeypatch.setattr(sector_solver, "_label_blocks", lambda *args: None)
    _h, h_op, impurity, baths = cubic_d_shell(n_bath_sets=1)
    options = {"tau": 0, "chain_restrict": False, "dense_cutoff": 50, "comm": comm, "verbose": False}
    options |= {"slaterWeightMin": 0, "de2_min": 0, "e_pt2_tol": 1e-8, "truncation_threshold": cap}
    if "handoff" in more:
        solve_sector(h_op, impurity, baths, {0: 7}, manifold=Lowest(), **options, **more)
        assert len(more["handoff"]) == 1 and not asked
    result = solve_sector(h_op, impurity, baths, {0: 7}, manifold=Within(window), **options, **more)
    return result, expansions, asked


@pytest.mark.parametrize("comm", COMMS)
def test_a_union_that_fits_is_the_whole_one_and_may_grow(comm, monkeypatch):
    result, expansions, asked = _solve(monkeypatch, comm, UNION, cap=np.inf)
    assert expansions[-1][:2] == (UNION, None)
    assert result.solver.manifold_check["window_complete"]
    assert "union_cut" not in (result.solver.truncation_report or {})
    ((_wanted, columns, blocks, price),) = asked
    assert columns >= 5 and blocks == 0 and price is not None, "it is asked with the prices of the classes"


def test_the_prices_of_an_earlier_certification_are_handed_on_with_it(monkeypatch):
    """The search for the ground state's charge has expanded the classes; the solve for the window does not again."""
    handoff = sector_solver.GsHandoff(1e-6)
    _result, _expansions, asked = _solve(monkeypatch, None, UNION, cap=np.inf, handoff=handoff)
    assert len(handoff) == 0 and asked[-1][-1] is not None


@pytest.mark.parametrize("comm", COMMS)
def test_a_union_that_does_not_fit_is_solved_block_by_block(comm, monkeypatch, capfd):
    """Every block gets the same room, priced with the results of all."""
    memory_estimate.reset_memory_warnings()
    caps, real = [], sector_solver.add_classes
    monkeypatch.setattr(sector_solver, "add_classes", lambda *args: caps.append(args[-1]) or real(*args))
    result, expansions, asked = _solve(monkeypatch, comm, 200, later=180)
    assert caps == [200, 180, 180]
    memory_estimate.reset_memory_warnings()
    blocks = expansions[-2:]
    assert [cap for _start, cap, _end in blocks] == [180, 180]
    assert all(start <= 180 and end <= 180 for start, _cap, end in blocks)
    assert [blocks for *_rest, blocks, _price in asked] == [0, 2]
    check = result.solver.manifold_check
    assert check["found"] == check["expected"] == 8 and check["window_complete"]
    out = capfd.readouterr().out
    if comm is None or comm.rank == 0:
        assert "does not fit the memory there is" in out and "Use more nodes" in out and "Raise trunc" not in out


def test_a_block_is_not_larger_than_where_memory_stopped_the_one_before(monkeypatch):
    real, seen = sector_solver.CIPSISolver.expand, []

    def expand(self, h_op, manifold, memory_cap=None, **kwargs):
        real(self, h_op, manifold, memory_cap=memory_cap, **kwargs)
        if isinstance(manifold, Within):
            seen.append(memory_cap)
            self.basis.truncation_threshold = 170  # as the guard leaves it

    monkeypatch.setattr(sector_solver.CIPSISolver, "expand", expand)
    _solve(monkeypatch, None, 200)
    assert seen == [200, 170]


@pytest.mark.parametrize("comm", COMMS)
def test_a_window_in_one_block_starts_where_the_memory_allows_and_grows(comm, monkeypatch):
    """The room was guessed from the solves of other bases. Held to it, a run ended its ground state at 225,000
    determinants with a fifth of its memory unused."""
    whole, _expansions, _asked = _solve(monkeypatch, comm, UNION, one_block=True, cap=np.inf)
    result, expansions, _asked = _solve(monkeypatch, comm, 200, one_block=True)
    start, cap, end = expansions[-1]
    assert start <= 200 and cap is None and end > 200
    assert "union_cut" not in (result.solver.truncation_report or {}), "nothing is left out in the end"
    assert result.solver.convergence_report["converged"] and result.solver.manifold_check["window_complete"]
    np.testing.assert_allclose(result.es, whole.es, atol=1e-7)


@pytest.mark.parametrize("comm", COMMS)
def test_a_window_in_one_block_stays_below_the_cap(comm, monkeypatch):
    result, expansions, _asked = _solve(monkeypatch, comm, 10_000, one_block=True, cap=180)
    assert expansions[-1][0] <= 180 and expansions[-1][1] is None and expansions[-1][2] <= 180
    report = result.solver.truncation_report
    assert report["union_cut"] and report["cap_bound"] and not report["memory_bound"]
    # Memory has room for less to begin with: the cap is what stops it all the same.
    result, expansions, _asked = _solve(monkeypatch, comm, 150, one_block=True, cap=180)
    assert expansions[-1][0] <= 150 < expansions[-1][2] <= 180
    report = result.solver.truncation_report
    assert report["cap_hit"] and not report["memory_bound"] and report["threshold"] == 180


def test_the_seed_stays_and_the_solves_stay_sparse(monkeypatch):
    """However little memory there is."""
    _result, expansions, _asked = _solve(monkeypatch, None, 0, one_block=True)
    assert expansions[-1][0] == 120


def test_a_cut_union_is_reported():
    """Also when the expansion that followed had nothing to report."""
    solver = SimpleNamespace(convergence_report=None, truncation_report=None)
    sector_solver._record_union_cut(solver, {"classes": 3}, 200, 190)
    report = solver.truncation_report
    assert report["cap_bound"] and not report["memory_bound"]
    assert report["threshold"] == 200 and report["retained"] == 190
