"""The memory that is there decides how large an expansion's basis gets (:class:`cipsi_budget.MemoryGuard`).

An expansion that admits everything grows its basis 5-10x per cycle, and what a cycle takes grows with it: the SrMnO3
double-counting search read 2.4 GiB against a limit of 2.5 GiB, then 5.8 GiB, then was killed
(``doc/plans/dc_smo_memory.md``, round 6). So every step of a cycle is measured on its own, and a round admits only what
the *next* cycle is expected to have room for.

These tests fake what a rank holds (``MemoryLimit.held`` and ``.peak``), on a toy system whose real memory is far too
small to matter.
"""

import itertools
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import cipsi_budget, cipsi_solver, mpi_comm, node_memory, paged_array
from impurityModel.ed.basis_transcription import build_state
from impurityModel.ed.cipsi_budget import CapRefiner, MemoryGuard, StepPrices
from impurityModel.ed.cipsi_solver import CIPSISolver, _manifold_request
from impurityModel.ed.eigensolvers import EigenResult, Lowest, Within
from impurityModel.ed.groundstate import GS_DE2_MIN
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, SlaterDeterminant
from impurityModel.ed.memory_estimate import LOWEST_KRYLOV_BLOCKS, gs_krylov_bytes, krylov_bytes
from impurityModel.ed.node_memory import MemoryLimit, Room, current_rss_bytes, release_freed_heap
from impurityModel.ed.utils import Reporter
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.cubic_d_shell import cubic_d_shell
from impurityModel.test.support.memory import resident_peak, skip_under_a_sanitizer

IMPURITY_ORBITALS = {0: [[0, 1]]}
BATH_STATES = ({0: [[2, 3]]}, {0: [[4, 5]]})
N_SPIN_ORBITALS = 6
N_ELECTRONS = 3
MiB = 2**20


def _det(occupied):
    chunk = 0
    for orb in occupied:
        chunk |= 1 << (63 - orb)
    return SlaterDeterminant((chunk,))


def _make_solver(comm, truncation_threshold=None):
    basis = Basis.from_occupation(
        IMPURITY_ORBITALS,
        BATH_STATES,
        nominal_impurity_occ={0: 1},
        comm=comm,
        verbose=True,
        truncation_threshold=truncation_threshold,
    )
    basis.add_states([_det(range(N_ELECTRONS))])
    return CIPSISolver(basis)


def _hamiltonian():
    terms = {((i, "c"), (i, "a")): 0.3 * (i + 1) for i in range(N_SPIN_ORBITALS)}
    for a, b in ((0, 2), (1, 3), (2, 4), (3, 5), (0, 4), (1, 5)):
        terms[((a, "c"), (b, "a"))] = 0.15 + 0.05j
        terms[((b, "c"), (a, "a"))] = 0.15 - 0.05j
    return ManyBodyOperator(terms)


class _FakeMemory:
    """What a rank holds: every step of a cycle takes ``bytes_per_det`` for each determinant of the basis it runs on,
    above a flat ``floor``. ``freed`` more is held although nobody uses it, until it is handed back to the system."""

    def __init__(self, monkeypatch, solver, bytes_per_det, floor=100 * MiB):
        self.solver = solver
        self.bytes_per_det = bytes_per_det
        self.floor = floor
        self.freed = 0
        self.peak = floor
        self.resets = 0
        for module in (cipsi_budget, node_memory):
            monkeypatch.setattr(module, "release_freed_heap", lambda: setattr(self, "freed", 0))
        monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 2**62)
        monkeypatch.setattr(cipsi_budget, "reset_peak_rss", self._reset)
        monkeypatch.setattr(MemoryLimit, "held", lambda memory: self.floor + self.freed)
        monkeypatch.setattr(MemoryLimit, "peak", lambda memory, since=None: self.peak)

    def _reset(self):
        self.resets += 1
        self.peak = self.floor + self.freed + self.bytes_per_det * self.solver.basis.size
        return self.resets


# ---------------------------------------------------------------------------------------
# The decisions, in isolation
# ---------------------------------------------------------------------------------------


def test_the_dearest_step_sets_the_price():
    prices = StepPrices()
    assert prices.dearest(100.0, 100.0) is None, "nothing has been measured"
    prices.note("matrix", 1000, 600_000)
    prices.note("solve", 1000, 200_000)
    prices.note("selection", 1000, 300_000)
    assert prices.dearest() == 600
    assert prices.dearest(vectors=500.0) == 700 and prices.dearest(states=400.0) == 700
    prices.note("matrix", 2000, -5.0)  # a step that seems to have taken nothing
    assert prices.dearest() == 300


def test_the_latest_price_counts_unless_the_basis_has_become_much_smaller():
    """On a small basis, what does not grow with it counts as well."""
    prices = StepPrices()
    prices.note("solve", 3000, 3000 * 200)
    prices.note("solve", 1000, 1000 * 500)
    assert prices.dearest() == 500
    prices.note("solve", 3000, 3000 * 300)
    assert prices.dearest() == 300
    prices.note("solve", 999, 999 * 9000)
    assert prices.dearest() == 300
    # Nor in small steps: every class of a sector may be a little smaller than the one before.
    prices.note("solve", 1000, 1000 * 400)
    prices.note("solve", 334, 334 * 9000)
    assert prices.dearest() == 400


class _Cycle:
    """One cycle on a basis of ``n`` determinants, with ``room`` bytes to take and the bytes that its steps take. A step
    not given takes nothing."""

    def __init__(self, monkeypatch, n, room, cap=np.inf, **kwargs):
        self.now = 0
        self.basis = SimpleNamespace(size=n, comm=None, is_distributed=False, truncation_threshold=cap, say=Reporter(0))
        monkeypatch.setattr(cipsi_budget, "reset_peak_rss", lambda: 1)
        monkeypatch.setattr(cipsi_budget, "release_freed_heap", lambda: True)
        memory = SimpleNamespace(
            enforced=kwargs.pop("enforced", True),
            held=lambda: 0,
            peak=lambda since=None: self.now,
            room=lambda comm: Room(room, 0),
        )
        self.guard = MemoryGuard(self.basis, memory, dense_cutoff=kwargs.pop("dense_cutoff", 10), **kwargs)

    def run(self, matrix=0, solve=0, vectors=0, selection=0, states=0, to_come=None, widening=1.0):
        """What the round may admit. ``to_come``: vectors and states of the next cycle, if not as many as now."""
        guard = self.guard
        guard.start_cycle()
        self.now = matrix
        guard.matrix_built()
        self.now = solve
        guard.solved(vectors)
        guard.start_round()
        self.now = selection
        return guard.limit_admission(states, *(to_come or (vectors, states)), widening)


@pytest.mark.parametrize("step", ["matrix", "solve", "selection"])
def test_a_round_admits_what_the_next_cycle_has_room_for(monkeypatch, step):
    """1000 determinants take 1 MB, there are 5 MB. A quarter of the growth is left out in case they get dearer."""
    cycle = _Cycle(monkeypatch, 1000, 5e6)
    assert cycle.run(**{step: 1e6}) == int((5000 + 0.25 * 1000) / 1.25) - 1000
    assert not cycle.guard.capped and not cycle.guard.limited


def test_vectors_and_states_are_priced_by_what_the_next_cycle_needs(monkeypatch):
    cycle = _Cycle(monkeypatch, 1000, 5e6)
    assert cycle.run(solve=1e6, vectors=6e5, to_come=(2.1e6, 0)) == int((5000 / 2.5 + 250) / 1.25) - 1000
    cycle = _Cycle(monkeypatch, 1000, 5e6)
    assert cycle.run(selection=1e6, states=6e5, to_come=(0, 2.1e6)) == int((5000 / 2.5 + 250) / 1.25) - 1000
    # A round that works on all states at once takes more for more of them.
    cycle = _Cycle(monkeypatch, 1000, 5e6)
    assert cycle.run(selection=1e6, widening=2.5) == int((5000 / 2.5 + 250) / 1.25) - 1000


def test_what_the_matrix_leaves_behind_counts_under_the_vectors(monkeypatch):
    """A solve that did without part of its vectors peaks lower than they are priced at. The next may need them."""
    cycle = _Cycle(monkeypatch, 1000, 5e6)
    held = iter([0, 7e5])
    cycle.guard.memory.held = lambda: next(held)
    cycle.guard = MemoryGuard(cycle.basis, cycle.guard.memory, dense_cutoff=10)
    assert cycle.run(solve=9e5, vectors=1.3e6) == int((2500 + 250) / 1.25) - 1000


def test_what_the_matrix_has_freed_is_handed_back_before_the_solve(monkeypatch):
    """It would count as held, and the price of the solve with it."""
    cycle = _Cycle(monkeypatch, 1000, 5e6)
    freed = [0]
    cycle.guard.memory.held = lambda: freed[0]
    real = cycle.guard.memory.peak

    def peak(since=None):
        freed[0] = 9e5  # what the building of the matrix needed only for itself
        return real(since)

    cycle.guard.memory.peak = peak
    monkeypatch.setattr(cipsi_budget, "release_freed_heap", lambda: freed.__setitem__(0, 0))
    assert cycle.run(matrix=1e6, solve=8e5, vectors=6e5, to_come=(1.8e6, 0)) == int((2500 + 250) / 1.25) - 1000


def test_a_basis_that_can_hardly_grow_has_its_final_size(monkeypatch):
    cycle = _Cycle(monkeypatch, 1000, 1.1e6)
    assert cycle.run(solve=1e6) == 108  # a tenth of the cap, to swap
    assert cycle.guard.threshold == cycle.basis.truncation_threshold == 1080
    assert not cycle.guard.limited, "nothing has been left out yet"
    # The next solve wants more vectors than there is room for, but this basis has been solved: it stays.
    cycle = _Cycle(monkeypatch, 1000, 1.1e6)
    cycle.run(solve=1e6, vectors=5e5, to_come=(1e6, 0))
    assert cycle.guard.threshold == 1000
    # A class that is only ranked stops where it is.
    cycle = _Cycle(monkeypatch, 1000, 1.1e6, swaps=False)
    assert cycle.run(solve=1e6) == 80


def test_a_cycle_that_went_over_makes_the_basis_smaller(monkeypatch):
    for step in ("matrix", "solve", "selection"):
        for peak, cap in ((1.25e6, 800), (4e6, 500)):  # never less than half at once
            cycle = _Cycle(monkeypatch, 1000, 1e6)
            cycle.run(**{step: peak})
            assert cycle.guard.threshold == cap
    cycle = _Cycle(monkeypatch, 1000, 1e6, dense_cutoff=900)
    cycle.run(selection=4e6)
    assert cycle.guard.threshold == 900
    # The vectors were the reason, and fewer will do from now on: the basis can stay, and does not grow.
    cycle = _Cycle(monkeypatch, 1000, 1e6)
    cycle.run(solve=1.5e6, vectors=1.4e6, to_come=(2e5, 0))
    assert cycle.guard.threshold == 1000


def test_the_refinement_starts_anew_at_a_lower_cap():
    basis = SimpleNamespace(size=100, packed_keys=lambda: None, truncation_threshold=50)
    refiner = CapRefiner(1e-6, max_cycles=9, patience=1)
    assert not refiner.observe(basis, -2.0, None, None, 1)
    refiner.forget()
    assert not refiner.observe(basis, -1.0, None, None, 2) and refiner.best_e0 == -1.0
    assert refiner.observe(basis, -1.0, None, None, 3)


def test_a_basis_solved_densely_stops_where_it_is_and_only_once(monkeypatch):
    """What takes the memory there does not grow with it. The basis is a little smaller after a swap."""
    for room, taken in ((1e6, 4e6), (0, 1), (-5, 0)):
        cycle = _Cycle(monkeypatch, 1000, room, dense_cutoff=2000)
        assert cycle.run(selection=taken) == 100 and cycle.guard.threshold == 1000
        cycle.basis.size = 990
        cycle.run(selection=taken)
        assert cycle.guard.threshold == 1000


def test_matrix_and_solve_are_measured_only_where_the_solve_is_sparse(monkeypatch):
    cycle = _Cycle(monkeypatch, 1000, 5e6, dense_cutoff=1001)
    assert cycle.run(matrix=4e6, solve=4e6) is None


def test_a_cap_is_never_raised_and_the_users_not_touched(monkeypatch):
    cycle = _Cycle(monkeypatch, 1000, 1e6, cap=600)
    cycle.run(solve=1.25e6)
    assert cycle.guard.threshold == 600 and not cycle.guard.tightened
    cycle = _Cycle(monkeypatch, 1000, 1e6, cap=2000, enforced=False)
    assert cycle.run(solve=9e6) is None and cycle.guard.threshold == 2000


def test_only_a_round_that_admits_nothing_has_withheld_something(monkeypatch):
    """The next one may admit the rest."""
    guard = _Cycle(monkeypatch, 1000, 1e6).guard
    guard.after_selection({"memory_admit_cap": 200, "n_candidates": 5000, "n_admitted": 200}, None)
    guard.after_selection({"memory_admit_cap": 200, "n_candidates": 5000, "n_admitted": 0}, 100)
    guard.after_selection({"memory_admit_cap": None, "n_candidates": 5000, "n_admitted": 0}, None)
    assert not guard.limited
    # No symmetry orbit is as small as that: the expansion ends there, and memory is why.
    guard.after_selection({"memory_admit_cap": 3, "n_candidates": 5000, "n_admitted": 0}, None)
    assert guard.limited


def test_a_window_solve_takes_the_krylov_bytes_it_is_priced_at(monkeypatch):
    """What a solve has held is known from the columns it reports. The next one, with as many states, takes as much."""
    _h, h_op, impurity, baths = cubic_d_shell(n_bath_sets=1)
    basis = Basis.from_occupation(impurity, baths, nominal_impurity_occ={0: 7}, comm=None, verbose=False)
    basis.add_states([_det(set(range(20)) - set(empty)) for empty in itertools.combinations(range(20), 3)])
    solver, real, peaks = CIPSISolver(basis), cipsi_solver.solve_window, []

    def measured(*args, **kwargs):
        tracemalloc.start()
        try:
            result = real(*args, **kwargs)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        return result

    monkeypatch.setattr(cipsi_solver, "solve_window", measured)
    monkeypatch.setattr(paged_array, "_SMALLEST", 2**60)  # `tracemalloc` sees numpy's memory, not a mapping
    states, held = None, []
    for _ in range(2):
        _es, states = solver.get_eigenvectors(h_op, Within(0.02), dense_cutoff=1, psi_refs=states)
        held.append(solver._krylov_held)
    wanted = _manifold_request(states.width, states.width)
    assert held[1] == gs_krylov_bytes(len(basis), len(basis), solver.n_random, wanted)
    assert 0.8 < peaks[1] / held[1] < 1.25  # with so few determinants the pieces a rotation works on count
    solver.get_eigenvectors(h_op, Lowest(), dense_cutoff=1, psi_refs=states)
    columns = 2 * (LOWEST_KRYLOV_BLOCKS + 1)  # the state it starts from and a generic one
    assert solver._krylov_held == krylov_bytes(len(basis), columns, 2)


def test_a_round_is_asked_about_the_solve_that_comes_next(monkeypatch):
    """With the vectors of the window that it will be asked for, which may be many more than the last one had."""
    solver, asked, real = _make_solver(None), [], MemoryGuard.limit_admission

    def spy(guard, states, vectors_to_come, states_to_come, widening=1.0):
        n, request = solver.basis.size, solver._window_request()
        assert vectors_to_come == gs_krylov_bytes(n, n, solver.n_random, request, fewest=True)
        assert states_to_come == 16 * n * request
        asked.append((states / (16 * n), request))
        return real(guard, states, vectors_to_come, states_to_come, widening)

    monkeypatch.setattr(MemoryGuard, "limit_admission", spy)
    solver.expand(_hamiltonian(), Within(1.0), dense_cutoff=1, memory=MemoryLimit(2**60))
    assert len(asked) > 1 and all(request >= now + 10 for now, request in asked)


@pytest.mark.parametrize("capped", [False, True], ids=["growing", "at the cap"])
def test_a_window_solve_starts_without_the_states_of_the_one_before(monkeypatch, capped):
    """With hundreds of states in the window they take as much memory as the vectors of the solve."""
    skip_under_a_sanitizer()
    layout = {0: [list(range(4))]}, ({0: [list(range(4, 11))]}, {0: [list(range(11, 18))]})
    basis = Basis.from_occupation(*layout, nominal_impurity_occ={0: 2}, comm=None, verbose=False)
    basis.add_states([_det(occ) for occ in itertools.combinations(range(18), 8)])
    n, width = basis.size, 24
    others = [_det(occ) for occ in itertools.islice(itertools.combinations(range(18), 9), 8)]
    more = [others.pop() for _ in range(4)]
    basis.truncation_threshold = n if capped else np.inf
    solver, held, selecting = CIPSISolver(basis), [], []

    def solve(h_mat, comm, hashes, **kwargs):
        release_freed_heap()
        held.append(current_rss_bytes())
        energies = np.arange(width) - 0.1 * len(held)  # every cycle at the cap is the best one so far
        return EigenResult(energies, np.full((len(hashes), width), 1e-3 + 0j), width, True, 1, "converged", 84)

    def select(e_ref, psi_refs, *args, **kwargs):
        assert psi_refs.width == width and len(psi_refs) == basis.size
        release_freed_heap()
        selecting.append(current_rss_bytes())
        solver.last_selection = {"residual_pt2": 0.0}
        return [more.pop()] if more else []

    monkeypatch.setattr(cipsi_solver, "solve_window", solve)
    monkeypatch.setattr(solver, "_build_h_matrix", lambda H: None)
    monkeypatch.setattr(solver, "determine_new_Dj", select)
    block = 16 * n * width  # 16 MiB
    solver.expand(_hamiltonian(), Within(1.0), max_cap_cycles=3)
    more.extend(others)
    solver.expand(_hamiltonian(), Within(1.0), max_cap_cycles=3)  # does not hold the states of the first either
    assert len(held) >= 4 and basis.size == (n if capped else n + 8)
    assert max(held) - held[0] < 0.6 * block
    assert max(selecting) - held[0] < 1.4 * block  # the states once, not also as the solver's own array


def test_a_truncation_makes_no_copy_of_the_states():
    """It runs where the basis is largest, and with many states a copy takes more than the solve did."""
    basis = Basis.from_occupation(
        {0: [list(range(4))]},
        ({0: [list(range(4, 11))]}, {0: [list(range(11, 18))]}),
        nominal_impurity_occ={0: 2},
        comm=None,
        verbose=False,
    )
    basis.add_states([_det(occ) for occ in itertools.combinations(range(18), 8)])
    amplitudes = np.random.default_rng(1).normal(size=(24, basis.size)) + 0j
    n, solver = basis.size, CIPSISolver(basis)
    weights = dict(zip(basis.local_basis, (np.abs(amplitudes) ** 2).max(axis=0)))
    psis = build_state(basis, amplitudes)
    release_freed_heap()
    _none, taken = resident_peak(lambda: solver.truncate(psis, target=n // 2))
    assert taken < 0.5 * amplitudes.nbytes
    assert len(psis) == n and basis.size == n // 2  # the states are as they were
    kept = set(basis.local_basis)
    assert min(weights[det] for det in kept) > max(w for det, w in weights.items() if det not in kept)

    assert solver.truncate(psis, target=n // 4) is None
    assert len(solver.truncate(psis, target=n // 8, return_states=True)) == n // 8 and len(psis) == n


# ---------------------------------------------------------------------------------------
# Through expand
# ---------------------------------------------------------------------------------------


def _run(comm, monkeypatch, limit, bytes_per_det):
    H = _hamiltonian()
    solver = _make_solver(comm)
    fake = _FakeMemory(monkeypatch, solver, bytes_per_det)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(limit))
    return solver, fake


def test_without_a_limit_nothing_is_measured_and_the_run_is_the_unguarded_one(monkeypatch):
    H = _hamiltonian()
    ref = _make_solver(None)
    ref.expand(H, Within.thermal(ref.basis.tau), de2_min=GS_DE2_MIN)

    solver = _make_solver(None)
    fake = _FakeMemory(monkeypatch, solver, bytes_per_det=1)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=None)

    assert fake.resets == 0, "without a limit the guard must not even sample"
    assert set(solver.basis.local_basis) == set(ref.basis.local_basis)
    assert solver.truncation_report is None
    assert "memory_admit_cap" not in (solver.last_selection or {})


def test_a_generous_limit_measures_but_never_binds(monkeypatch):
    H = _hamiltonian()
    ref = _make_solver(None)
    ref.expand(H, Within.thermal(ref.basis.tau), de2_min=GS_DE2_MIN)

    # 1 KiB per determinant on a basis of at most 20: the round never comes near 2^60.
    solver, fake = _run(None, monkeypatch, limit=2**60, bytes_per_det=1024)
    assert fake.resets > 0, "with a limit every round is measured"
    assert set(solver.basis.local_basis) == set(ref.basis.local_basis)
    assert solver.truncation_report is None
    assert not np.isfinite(solver.basis.truncation_threshold)
    sel = solver.last_selection
    assert sel["memory_admit_cap"] is not None and sel["memory_admit_cap"] >= sel["n_candidates"]


def test_a_tight_limit_stops_growth_before_the_predicted_overrun(monkeypatch):
    """A round takes 40 MiB for each determinant, and there is room for 8 of the 10 it would find."""
    limit = 420 * MiB
    solver, fake = _run(None, monkeypatch, limit=limit, bytes_per_det=40 * MiB)

    rep = solver.truncation_report
    assert rep is not None and rep["cap_hit"] and rep["memory_bound"]
    assert np.isfinite(solver.basis.truncation_threshold)
    assert solver.basis.size <= solver.basis.truncation_threshold
    assert fake.peak <= limit, "a round ran whose faked peak exceeded the limit"
    assert solver.basis.size == solver.basis.truncation_threshold == 7


def _expand_with_costly_solves(comm, monkeypatch, bytes_per_det, freed=(0, 0), ranking_cap=None, hook=None, **kwargs):
    """An expansion whose matrix and rounds take nothing measurable and whose eigensolves take ``bytes_per_det(size)``
    for each determinant above 100 MiB. Freed memory stays resident, and the next step fills it first: what a solve
    took, and the bytes in ``freed``, those at the start and those that every round leaves behind. Returns the solver
    and the size and peak of every eigensolve."""
    solver = _make_solver(comm, truncation_threshold=ranking_cap)
    solver.stop_at_cap = ranking_cap is not None
    solver.cycle_hook = hook
    fake = _FakeMemory(monkeypatch, solver, 0)
    fake.freed, by_round = freed
    solve, select, solves = cipsi_solver.solve_window, solver.determine_new_Dj, []

    def solve_and_peak(*args, **kw):
        size = solver.basis.size
        fake.freed = max(fake.freed, bytes_per_det(size) * size)
        fake.peak = fake.floor + fake.freed
        solves.append((size, fake.peak))
        return solve(*args, **kw)

    def select_and_free(*args, **kw):
        picked = select(*args, **kw)
        fake.freed += by_round
        return picked

    monkeypatch.setattr(cipsi_solver, "solve_window", solve_and_peak)
    monkeypatch.setattr(solver, "determine_new_Dj", select_and_free)
    solver.expand(
        _hamiltonian(), Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, dense_cutoff=1, max_cap_cycles=1, **kwargs
    )
    return solver, solves


@pytest.mark.parametrize("comm", COMMS)
def test_rounds_that_take_nothing_leave_room_for_the_eigensolves(comm, monkeypatch):
    """Rounds from a plan reuse what the eigensolve before them has freed and measure 0: the solves still count."""
    free, _ = _expand_with_costly_solves(comm, monkeypatch, lambda size: 40 * MiB, memory=MemoryLimit(2**60))
    limit = 380 * MiB  # room for 7 determinants
    solver, solves = _expand_with_costly_solves(comm, monkeypatch, lambda size: 40 * MiB, memory=MemoryLimit(limit))
    assert free.basis.size > 7 and free.truncation_report is None
    # The seventh is left out: it might be dearer than the others.
    assert solver.truncation_report["memory_bound"] and solver.basis.size == 6
    assert max(peak for _size, peak in solves) == limit - 40 * MiB


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("freed", [(200, 0), (300, 0), (0, 200)], ids=["at the start", "over the limit", "by rounds"])
def test_freed_memory_neither_hides_nor_takes_the_room(comm, freed, monkeypatch):
    """A solve that refills what another expansion has left seems to take nothing, and the next basis to be free. If
    that is more than the limit, the expansion would end at its first determinant. What a round has left would count
    as the solve's."""
    solver, solves = _expand_with_costly_solves(
        comm, monkeypatch, lambda size: 40 * MiB, freed=[x * MiB for x in freed], memory=MemoryLimit(380 * MiB)
    )
    assert solver.basis.size == 6 and max(peak for _size, peak in solves) == 340 * MiB


@pytest.mark.parametrize("comm", COMMS)
def test_an_expansion_goes_by_the_prices_of_the_ones_before_it(comm, monkeypatch):
    """Its first solves are on a small basis, and may take much less for a determinant than the later ones. The last
    solve of an earlier one counts as well, although a hook ends that expansion there."""
    limit, sizes = 380 * MiB, []  # room for 7 determinants at 40 MiB each

    def stop_when_it_has_grown(solver, *_):
        sizes.append(solver.basis.size)
        return sizes[-1] == 10

    def dear_when_large(size):
        return (10 if size < 5 else 40) * MiB

    record = StepPrices()
    free = {"memory": MemoryLimit(2**60), "step_prices": record}
    _expand_with_costly_solves(comm, monkeypatch, dear_when_large, hook=stop_when_it_has_grown, **free)
    assert sizes[-1] == 10 and record.dearest() == pytest.approx(40 * MiB)
    for prices, over in ((None, True), (record, False)):
        monkeypatch.undo()
        _, solves = _expand_with_costly_solves(
            comm, monkeypatch, dear_when_large, step_prices=prices, memory=MemoryLimit(limit)
        )
        assert solves[0][0] == 3 and (max(peak for _size, peak in solves) > limit) == over


@pytest.mark.parametrize("comm", COMMS)
def test_an_expansion_can_start_under_the_cap_that_memory_set_in_an_earlier_one(comm, monkeypatch):
    """Whatever it has free now. It improves the basis at that size and says that memory limited it."""
    solver, _ = _expand_with_costly_solves(comm, monkeypatch, lambda size: 0, memory=MemoryLimit(2**60), memory_cap=7)
    assert solver.basis.size == solver.basis.truncation_threshold == 7
    assert solver.truncation_report["memory_bound"] and solver.truncation_report["cap_bound"]


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs a rank that differs from another")
@pytest.mark.parametrize("nodes", [1, 2])
def test_the_node_whose_eigensolves_take_the_most_decides_for_all(nodes, monkeypatch):
    """By the mean of its ranks: the last rank does all the work here. Of two nodes the first has only rank 0."""
    comm = MPI.COMM_WORLD.Dup()
    try:
        if nodes == 2:
            monkeypatch.setattr(mpi_comm, "_split_by_node", lambda c: c.Split(min(c.rank, 1)))
        ranks = mpi_comm.node_group(comm).ranks_here
        assert ranks == comm.size or nodes == 2
        cost = 40 * ranks * MiB if comm.rank == comm.size - 1 else 0
        memory = MemoryLimit(100 * MiB + 280 * MiB, node_ranks=ranks)
        solver, _ = _expand_with_costly_solves(comm, monkeypatch, lambda size: cost, memory=memory)
        assert comm.allgather(int(solver.basis.size)) == [6] * comm.size
    finally:
        mpi_comm.forget_comm(comm)
        comm.Free()


@pytest.mark.parametrize("comm", COMMS)
def test_a_class_that_is_ranked_ends_where_memory_stops_it(comm, monkeypatch):
    """Nothing is swapped at a cap while a class is ranked. It used to go on by one determinant per round, over the
    limit all along, until its energy hardly moved and it counted as settled."""
    solver, solves = _expand_with_costly_solves(
        comm, monkeypatch, lambda size: (10 if size < 5 else 200) * MiB, ranking_cap=1000, memory=MemoryLimit(600 * MiB)
    )
    over = [size for size, peak in solves if peak >= 600 * MiB]
    assert over == [solver.basis.size] and solver.basis.size < 20, "20 determinants are all there are"
    assert solver.truncation_report["memory_bound"] and solver.truncation_report["cap_bound"]
    # What the last round had picked stays out as well, so the estimate of what is missing counts it.
    last, report = solver.last_selection, solver.convergence_report
    assert last["n_candidates"] > 0 and last["n_admitted"] == 0
    assert report["residual_pt2"] == last["scored_pt2"] == solver.truncation_report["residual_pt2"] > 0
    assert last["discarded_de2_mass"] == pytest.approx(last["scored_pt2"] - last["subthreshold_de2_mass"])
    assert report["residual_is_current"] and report["limited_by"] == "memory"


@pytest.mark.parametrize("comm", COMMS)
def test_a_basis_whose_eigensolve_went_over_the_limit_becomes_smaller(comm, monkeypatch):
    """The solves turn out twenty times as costly from 5 determinants on, which the ones before could not tell. The
    larger basis has the lower energy, but what is reached at the new cap is not measured by it."""
    forgotten, forget = [], CapRefiner.forget
    monkeypatch.setattr(CapRefiner, "forget", lambda refiner: forgotten.append(refiner) or forget(refiner))
    solver, solves = _expand_with_costly_solves(
        comm, monkeypatch, lambda size: (10 if size < 5 else 200) * MiB, memory=MemoryLimit(600 * MiB)
    )
    over = [size for size, peak in solves if peak >= 600 * MiB]
    assert len(over) == 1 and solver.basis.size <= solver.basis.truncation_threshold == over[0] // 2
    assert solver.truncation_report["memory_bound"] and solver.truncation_report["retained"] == solver.basis.size
    assert len(forgotten) == 1


@pytest.mark.parametrize("comm", COMMS)
def test_a_user_cap_is_reached_whatever_the_eigensolves_take(comm, monkeypatch):
    """A limit that is not enforced limits nothing."""
    solver, _ = _expand_with_costly_solves(
        comm, monkeypatch, lambda size: 40 * MiB, memory=MemoryLimit(300 * MiB, enforced=False)
    )
    free, _ = _expand_with_costly_solves(comm, monkeypatch, lambda size: 40 * MiB, memory=MemoryLimit(2**60))
    assert solver.basis.size == free.basis.size and solver.memory_warning is not None


def test_the_look_ahead_never_loosens_a_caller_cap(monkeypatch):
    all_dets = [_det(occ) for occ in itertools.combinations(range(N_SPIN_ORBITALS), N_ELECTRONS)]
    cap = 5
    H = _hamiltonian()
    solver = _make_solver(None, truncation_threshold=cap)
    solver.basis.clear()
    solver.basis.add_states([all_dets[0]])
    _FakeMemory(monkeypatch, solver, bytes_per_det=1024)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(2**60))
    assert solver.basis.truncation_threshold == cap
    assert solver.basis.size <= cap


@pytest.mark.mpi
def test_a_tight_limit_binds_identically_on_every_rank(monkeypatch):
    comm = MPI.COMM_WORLD
    limit = 420 * MiB
    solver, fake = _run(comm, monkeypatch, limit=limit, bytes_per_det=40 * MiB)
    rep = solver.truncation_report
    assert rep is not None and rep["memory_bound"]
    thresholds = comm.allgather(float(solver.basis.truncation_threshold))
    assert len(set(thresholds)) == 1, thresholds
    sizes = comm.allgather(int(solver.basis.size))
    assert len(set(sizes)) == 1, sizes
    assert fake.peak <= limit


def test_an_expansion_that_starts_with_nothing_left_keeps_its_basis(monkeypatch):
    """Here the ranks hold all that they may before the first round. What the round takes is no matter: it may be next
    to nothing, or a multiple of what there is."""
    for bytes_per_det in (1, 400 * MiB):
        with monkeypatch.context() as patch:
            solver = _make_solver(None)
            _FakeMemory(patch, solver, bytes_per_det, floor=500 * MiB)
            memory = MemoryLimit(100 * MiB)
            solver.expand(_hamiltonian(), Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=memory)
            assert solver.basis.size == solver.basis.truncation_threshold == 3
            assert solver.truncation_report["memory_bound"]
