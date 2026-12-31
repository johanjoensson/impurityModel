"""The look-ahead half of ``CIPSISolver.expand``'s memory guard (``doc/plans/dc_smo_memory.md``,
round 6).

The after-the-fact trip-wire compares a high-water mark *after* the selection round that set it.
An expansion that admits everything grows its basis 5-10x per cycle and the selection round's
transient grows with it, so one cycle takes a run from under its limit to OOM-killed: the SrMnO3
double-counting search read 2.4 GiB against a limit of 2.5 GiB, then 5.8 GiB, then died. The
look-ahead bound instead measures each round's own transient (``VmHWM`` reset via
``/proc/self/clear_refs`` before the round) and caps *this* admission so that the *next* round,
on the basis it creates, is predicted to fit.

These tests fake what a rank holds (``MemoryLimit.held`` and ``.peak``) so the guard sees a transient proportional to
the basis it ran on -- the scaling the bound assumes and the crash log confirms -- on a toy system whose real memory
is far too small to trip anything.
"""

import itertools
import tracemalloc

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import cipsi_solver, mpi_comm
from impurityModel.ed.basis_transcription import build_state
from impurityModel.ed.cipsi_budget import MemoryGuard, SolveMemory
from impurityModel.ed.cipsi_solver import CIPSISolver, _manifold_request, _memory_growth_bound
from impurityModel.ed.eigensolvers import EigenResult, Within
from impurityModel.ed.groundstate import GS_DE2_MIN
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, SlaterDeterminant
from impurityModel.ed.memory_estimate import gs_krylov_bytes
from impurityModel.ed.node_memory import MemoryLimit, current_rss_bytes, release_freed_heap
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.cubic_d_shell import cubic_d_shell
from impurityModel.test.support.memory import resident_peak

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
    basis = Basis(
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
    """What a rank holds: a selection-round transient of ``bytes_per_det`` per determinant
    of the basis the round runs on, above a flat ``floor``. ``freed`` more is held although nobody uses it,
    until it is handed back to the system."""

    def __init__(self, monkeypatch, solver, bytes_per_det, floor=100 * MiB):
        self.solver = solver
        self.bytes_per_det = bytes_per_det
        self.floor = floor
        self.freed = 0
        self.peak = floor
        self.resets = 0
        monkeypatch.setattr(MemoryLimit, "held", lambda memory: self.floor + self.freed)
        monkeypatch.setattr(cipsi_solver, "release_freed_heap", lambda: setattr(self, "freed", 0))
        monkeypatch.setattr(cipsi_solver, "reset_peak_rss", self._reset)
        monkeypatch.setattr(MemoryLimit, "peak", lambda memory, since=None: self.peak)

    def _reset(self):
        self.resets += 1
        # The round about to run enumerates the candidates of the *current* basis.
        self.peak = self.floor + self.freed + self.bytes_per_det * self.solver.basis.size
        return True


# ---------------------------------------------------------------------------------------
# The bound's arithmetic, in isolation
# ---------------------------------------------------------------------------------------


def test_bound_scales_the_measured_transient_by_basis_and_width_growth():
    # A round on 1000 determinants with 10 references took 100 MiB, and there was room for 600. The
    # next eigensolve will ask for 20: the transient doubles with the width, so the next basis may be 3x this one:
    # 2000 new determinants.
    affordable = _memory_growth_bound(1000, p_now=10, p_next=20)
    assert affordable(100 * MiB, 600 * MiB) == (2000, "transient")


def test_bound_returns_zero_when_even_the_same_size_does_not_fit():
    affordable = _memory_growth_bound(1000, 10, 10)
    # There was room, but this round's own cost overran it -- a *measured* zero.
    assert affordable(700 * MiB, 600 * MiB) == (0, "transient")
    # No room at all: that is no verdict on this round.
    assert affordable(100 * MiB, 0) == (0, "full")


def test_bound_has_no_opinion_without_a_measurement():
    affordable = _memory_growth_bound(1000, 10, 10)
    assert affordable(-1, 600 * MiB) == (None, "unmeasured")
    assert affordable(0, 600 * MiB) == (None, "unmeasured")


def test_bound_never_shrinks_the_width_ratio_below_one():
    # A shrinking manifold must not predict a *cheaper* next round.
    a = _memory_growth_bound(1000, p_now=20, p_next=10)
    b = _memory_growth_bound(1000, p_now=20, p_next=20)
    assert a(100 * MiB, 600 * MiB) == b(100 * MiB, 600 * MiB)


def test_bound_takes_the_tighter_of_the_round_and_the_next_eigensolve():
    affordable = _memory_growth_bound(1000, 10, 10, largest_solve=1800.5)
    # The round alone would allow 5000 more, or cost nothing measurable: the eigensolve decides.
    assert affordable(100 * MiB, 600 * MiB) == (800, "eigensolve")
    assert affordable(0, 600 * MiB) == (800, "eigensolve")
    # The round is the tighter of the two, and having no room at all outranks both.
    assert affordable(400 * MiB, 600 * MiB) == (500, "transient")
    assert affordable(100 * MiB, 0) == (0, "full")
    # Predicted not to fit even as it is: a tenth, for the next solve to measure.
    assert _memory_growth_bound(1000, 10, 10, largest_solve=900.0)(0, 600 * MiB) == (100, "eigensolve")


def test_the_eigensolves_predict_the_largest_basis():
    solves = SolveMemory()
    solves.start(900 * MiB)
    assert solves.largest_basis(1000, 0) == np.inf, "nothing has been solved"
    # 0.3 MiB for each of 1000 determinants: the 900 MiB of room hold three times as many. Another solve on the same
    # basis took half of that, which says nothing about the next one.
    solves.note(1000, 300 * MiB)
    solves.note(1000, 150 * MiB)
    assert solves.largest_basis(1000, 0) == pytest.approx(3000)
    solves.note(2000, 800 * MiB)
    assert solves.largest_basis(2000, 0) == pytest.approx(2250)
    # The next expansion of the sector starts with less room, and goes by the same solves.
    solves.start(750 * MiB)
    assert solves.largest_basis(1000, 0) == pytest.approx(1875)
    # It does not count for a basis more than three times as large as its own: part of it does not grow with the basis.
    assert solves.largest_basis(6000, 0) == pytest.approx(1875) and solves.largest_basis(6001, 0) == np.inf
    # A solve that seems to have taken nothing tells nothing.
    solves.note(9000, -10 * MiB)
    assert solves.largest_basis(9000, 0) == np.inf


def test_the_krylov_store_of_the_next_solve_is_priced_on_its_own():
    """The states asked for may multiply from one cycle to the next; the matrix does not follow them."""
    solves = SolveMemory()
    solves.start(900 * MiB)
    solves.note(1000, 200 * MiB)
    solves.note(2000, 400 * MiB)
    # 0.2 MiB per determinant and 0.1 more for the store: 3000 with as many states, 1500 with four times the store,
    # which is less than there are now; without any store 4500.
    assert solves.largest_basis(2000, 0.1 * MiB) == pytest.approx(3000)
    assert solves.largest_basis(2000, 0.4 * MiB) == pytest.approx(1500)
    assert solves.largest_basis(2000, 0) == pytest.approx(4500)
    # A solve that did without a part of its store took less than the store is priced at. The next one may need it.
    solves = SolveMemory()
    solves.start(900 * MiB)
    solves.note(1000, -50 * MiB)
    assert solves.largest_basis(1000, 0.1 * MiB) == pytest.approx(9000)


def test_a_window_solve_takes_the_krylov_bytes_it_is_priced_at(monkeypatch):
    """What a solve has held is known from the columns it reports. The next one, with as many states, takes as much."""
    _h, h_op, impurity, baths = cubic_d_shell(n_bath_sets=1)
    basis = Basis(impurity, baths, nominal_impurity_occ={0: 7}, comm=None, verbose=False)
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
    states, held = None, []
    for _ in range(2):
        _es, states = solver.get_eigenvectors(h_op, Within(0.02), dense_cutoff=1, psi_refs=states)
        held.append(solver._krylov_held)
    wanted = _manifold_request(states.width, states.width)
    assert held[1] == gs_krylov_bytes(len(basis), len(basis), solver.n_random, wanted)
    assert 0.8 < peaks[1] / held[1] < 1.25  # with so few determinants the pieces a rotation works on count


@pytest.mark.parametrize("capped", [False, True], ids=["growing", "at the cap"])
def test_a_window_solve_starts_without_the_states_of_the_one_before(monkeypatch, capped):
    """With hundreds of states in the window they take as much memory as the vectors of the solve."""
    layout = {0: [list(range(4))]}, ({0: [list(range(4, 11))]}, {0: [list(range(11, 18))]})
    basis = Basis(*layout, nominal_impurity_occ={0: 2}, comm=None, verbose=False)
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
    basis = Basis(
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


def test_only_a_measured_round_makes_its_bound_the_cap():
    """A round's own cost does when it bounds twice in a row, or leaves nothing. The eigensolves' prediction never does:
    the next solve measures it, and :meth:`MemoryGuard.after_cycle` goes by that."""

    def guard_after(reason, *memory_caps, admitted=None):
        guard = MemoryGuard(_make_solver(None).basis, MemoryLimit(1000 * MiB))
        for cap in memory_caps:
            sel = {"memory_admit_cap": cap, "memory_cap_reason": reason, "n_candidates": 5000}
            guard.after_selection(sel | {"n_admitted": cap if admitted is None else admitted}, 1000, admit_target=None)
        return guard

    assert not guard_after("transient", 200).capped and guard_after("transient", 200).limited
    assert guard_after("transient", 200, 200).threshold == 1200 and guard_after("transient", 0).threshold == 1000
    assert not guard_after("eigensolve", 100, 100).capped and not guard_after("eigensolve", 100, 100).limited
    # No symmetry orbit was as small as that: the expansion ends there, and memory is why.
    assert guard_after("eigensolve", 100, admitted=0).limited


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
    assert sel["round_transient_bytes"] == 1024 * solver.basis.size or sel["n_candidates"] == 0


def test_a_tight_limit_stops_growth_before_the_predicted_overrun(monkeypatch):
    """A transient of 40 MiB per determinant above a 100 MiB floor against a limit of 1 GiB: the
    bound predicts that a basis beyond ~23 determinants cannot run its selection round, so the
    expansion must adopt a cap there -- before any round would have exceeded the limit."""
    limit = 1024 * MiB
    solver, fake = _run(None, monkeypatch, limit=limit, bytes_per_det=40 * MiB)

    rep = solver.truncation_report
    assert rep is not None and rep["cap_hit"] and rep["memory_bound"]
    assert np.isfinite(solver.basis.truncation_threshold)
    assert solver.basis.size <= solver.basis.truncation_threshold
    # The prediction the guard acts on: every round that actually ran fit.
    assert fake.peak <= limit, "a round ran whose faked transient exceeded the limit"
    # And it bound *ahead* of the overrun, not after it: the largest basis any round ran on is
    # within what the bound allowed from the round before.
    assert solver.basis.size < 1024 * MiB / (40 * MiB)


def _expand_with_costly_solves(comm, monkeypatch, bytes_per_det, freed=(0, 0), ranking_cap=None, hook=None, **kwargs):
    """An expansion whose rounds take nothing measurable and whose eigensolves take ``bytes_per_det(size)`` for each
    determinant above 100 MiB. Freed memory stays resident, and the next solve fills it first: what a solve took, and
    the bytes in ``freed``, those at the start and those that every round leaves behind. Returns the solver and the
    size and peak of every eigensolve."""
    solver = _make_solver(comm, truncation_threshold=ranking_cap)
    solver.stop_at_cap = ranking_cap is not None
    solver.cycle_hook = hook
    fake = _FakeMemory(monkeypatch, solver, 0)
    fake.freed, by_round = freed
    solve, select, solves = solver.get_eigenvectors, solver.determine_new_Dj, []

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

    monkeypatch.setattr(solver, "get_eigenvectors", solve_and_peak)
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
    assert solver.truncation_report["memory_bound"] and solver.basis.size == 7
    assert max(peak for _size, peak in solves) == limit


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("freed", [(200, 0), (300, 0), (0, 200)], ids=["at the start", "over the limit", "by rounds"])
def test_freed_memory_neither_hides_nor_takes_the_room(comm, freed, monkeypatch):
    """A solve that refills what another expansion has left seems to take nothing, and the next basis to be free. If
    that is more than the limit, the expansion would end at its first determinant. What a round has left would count
    as the solve's."""
    solver, solves = _expand_with_costly_solves(
        comm, monkeypatch, lambda size: 40 * MiB, freed=[x * MiB for x in freed], memory=MemoryLimit(380 * MiB)
    )
    assert solver.basis.size == 7 and max(peak for _size, peak in solves) == 380 * MiB


@pytest.mark.parametrize("comm", COMMS)
def test_an_expansion_goes_by_the_solves_of_the_ones_before_it(comm, monkeypatch):
    """The first solve of an expansion may take much less than the later ones, and it has no other of its own. The last
    solve of an earlier one counts as well, although a hook ends that expansion there."""
    limit, record, sizes = 380 * MiB, SolveMemory(), []  # room for 7 determinants at 40 MiB each

    def stop_here(solver, *_):
        sizes.append(solver.basis.size)
        return True

    def first_solve_cheap():
        costs = iter([10 * MiB])
        return lambda size: next(costs, 40 * MiB)

    kwargs = {"memory": MemoryLimit(limit)}
    _expand_with_costly_solves(comm, monkeypatch, lambda size: 40 * MiB, hook=stop_here, solve_memory=record, **kwargs)
    assert len(sizes) == 1
    monkeypatch.undo()
    _, alone = _expand_with_costly_solves(comm, monkeypatch, first_solve_cheap(), **kwargs)
    assert max(peak for _size, peak in alone) > limit
    monkeypatch.undo()
    _, informed = _expand_with_costly_solves(comm, monkeypatch, first_solve_cheap(), solve_memory=record, **kwargs)
    assert max(peak for _size, peak in informed) <= limit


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
        assert comm.allgather(int(solver.basis.size)) == [7] * comm.size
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
def test_a_basis_whose_eigensolve_went_over_the_limit_does_not_grow_again(comm, monkeypatch):
    """The solves turn out four times as costly from 5 determinants on, which the ones before could not tell."""
    solver, solves = _expand_with_costly_solves(
        comm, monkeypatch, lambda size: (10 if size < 5 else 200) * MiB, memory=MemoryLimit(600 * MiB)
    )
    over = [size for size, peak in solves if peak >= 600 * MiB]
    assert over and max(over) == over[0] and solver.basis.size <= over[0]
    assert solver.basis.truncation_threshold == over[0]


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
    limit = 1024 * MiB
    solver, fake = _run(comm, monkeypatch, limit=limit, bytes_per_det=40 * MiB)
    rep = solver.truncation_report
    assert rep is not None and rep["memory_bound"]
    thresholds = comm.allgather(float(solver.basis.truncation_threshold))
    assert len(set(thresholds)) == 1, thresholds
    sizes = comm.allgather(int(solver.basis.size))
    assert len(set(sizes)) == 1, sizes
    assert fake.peak <= limit


def test_a_zero_that_is_no_verdict_on_the_round_says_so(monkeypatch):
    """Where the ranks hold too much before the round starts, its own cost never enters into it.

    This is the shape that pinned every SrMnO3 gap-DC sector after the first at its seed basis
    (`doc/plans/dc_smo_memory.md`, round 9) -- there the limit did not count what the process already held,
    so a 4-68 KiB round read as unaffordable. Now the same code path only triggers when the ranks really do hold their
    whole share, and it is labelled as such so a log can tell the two apart.

    It still caps on the first strike, and must: the peak is never below what is held, so the after-the-fact trip-wire
    has already fired by the time this is visible.
    """
    H = _hamiltonian()
    solver = _make_solver(None)
    # Held above the limit already, and a transient of 1 byte per determinant: the round
    # costs nothing, and the bound never gets as far as asking what it cost.
    _FakeMemory(monkeypatch, solver, bytes_per_det=1, floor=500 * MiB)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(100 * MiB))

    assert solver.last_selection["memory_cap_reason"] == "full"
    assert solver.last_selection["memory_admit_cap"] == 0
    assert np.isfinite(solver.basis.truncation_threshold)
    assert solver.truncation_report is not None and solver.truncation_report["memory_bound"]


def test_a_measured_zero_still_caps_immediately(monkeypatch):
    """The counterpart: when the round's own measured cost is what overruns the room, there
    is no second round to wait for -- the expansion admits nothing, the loop terminates, and the
    cap must be adopted on the first strike."""
    H = _hamiltonian()
    solver = _make_solver(None)
    # 400 MiB/determinant above a 100 MiB floor against a limit of 1 GiB: there is room, so
    # the bound consults the transient, and the transient overruns it.
    _FakeMemory(monkeypatch, solver, bytes_per_det=400 * MiB)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(1024 * MiB))

    assert solver.last_selection["memory_cap_reason"] == "transient"
    assert np.isfinite(solver.basis.truncation_threshold)
    assert solver.truncation_report is not None and solver.truncation_report["memory_bound"]
