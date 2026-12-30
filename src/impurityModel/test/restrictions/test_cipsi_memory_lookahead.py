"""The look-ahead half of ``CIPSISolver.expand``'s memory guard (``doc/plans/dc_smo_memory.md``,
round 6).

The after-the-fact trip-wire compares a high-water mark *after* the selection round that set it.
An expansion that admits everything grows its basis 5-10x per cycle and the selection round's
transient grows with it, so one cycle takes a run from under budget to OOM-killed: the SrMnO3
double-counting search read 2.4 GiB against a 2.5 GiB budget, then 5.8 GiB, then died. The
look-ahead bound instead measures each round's own transient (``VmHWM`` reset via
``/proc/self/clear_refs`` before the round) and caps *this* admission so that the *next* round,
on the basis it creates, is predicted to fit.

These tests fake the RSS samplers so the guard sees a transient proportional to the basis it ran
on -- the scaling the bound assumes and the crash log confirms -- on a toy system whose real memory
is far too small to trip anything.
"""

import itertools
import tracemalloc

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import cipsi_solver
from impurityModel.ed.cipsi_budget import MemoryGuard, SolveMemory
from impurityModel.ed.cipsi_solver import CIPSISolver, _memory_growth_bound
from impurityModel.ed.eigensolvers import Within
from impurityModel.ed.groundstate import GS_DE2_MIN
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, SlaterDeterminant
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.cubic_d_shell import cubic_d_shell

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
    """RSS samplers that report a selection-round transient of ``bytes_per_det`` per determinant
    of the basis the round runs on, above a flat ``floor``. ``freed`` more is resident although nobody uses it,
    until it is handed back to the system. Installed into ``cipsi_solver``'s
    namespace so only the guard's own samples are faked."""

    def __init__(self, monkeypatch, solver, bytes_per_det, floor=100 * MiB):
        self.solver = solver
        self.bytes_per_det = bytes_per_det
        self.floor = floor
        self.freed = 0
        self.peak = floor
        self.resets = 0
        monkeypatch.setattr(cipsi_solver, "resident_set_bytes", lambda: self.floor + self.freed)
        monkeypatch.setattr(cipsi_solver, "release_freed_heap", lambda: setattr(self, "freed", 0))
        monkeypatch.setattr(cipsi_solver, "reset_peak_rss", self._reset)
        monkeypatch.setattr(cipsi_solver, "peak_resident_set_bytes", self._peak)

    def _reset(self):
        self.resets += 1
        # The round about to run enumerates the candidates of the *current* basis.
        self.peak = self.floor + self.freed + self.bytes_per_det * self.solver.basis.size
        return True

    def _peak(self):
        return self.peak


# ---------------------------------------------------------------------------------------
# The bound's arithmetic, in isolation
# ---------------------------------------------------------------------------------------


def test_bound_scales_the_measured_transient_by_basis_and_width_growth():
    # A round on 1000 determinants with 10 references peaked 100 MiB above a 400 MiB RSS; the
    # next eigensolve will ask for 20. Budget 1000 MiB leaves 600 MiB of headroom, the transient
    # doubles with the width, so the next basis may be 3x this one: 2000 new determinants.
    affordable = _memory_growth_bound(1000 * MiB, 1000, p_now=10, p_next=20)
    assert affordable(100 * MiB, 400 * MiB) == (2000, "transient")


def test_bound_returns_zero_when_even_the_same_size_does_not_fit():
    affordable = _memory_growth_bound(1000 * MiB, 1000, 10, 10)
    # 400 + 700 > 1000: headroom is positive, but this round's own cost overruns it -- a
    # *measured* zero, which `expand` acts on at the first strike.
    assert affordable(700 * MiB, 400 * MiB) == (0, "transient")
    # No headroom at all: the verdict is the budget's, not this round's, and `expand` must wait
    # out the two-round streak before acting on it.
    assert affordable(100 * MiB, 1000 * MiB) == (0, "budget")


def test_bound_has_no_opinion_without_a_measurement():
    affordable = _memory_growth_bound(1000 * MiB, 1000, 10, 10)
    assert affordable(-1, 400 * MiB) == (None, "unmeasured")
    assert affordable(0, 400 * MiB) == (None, "unmeasured")


def test_bound_never_shrinks_the_width_ratio_below_one():
    # A shrinking manifold must not predict a *cheaper* next round.
    a = _memory_growth_bound(1000 * MiB, 1000, p_now=20, p_next=10)
    b = _memory_growth_bound(1000 * MiB, 1000, p_now=20, p_next=20)
    assert a(100 * MiB, 400 * MiB) == b(100 * MiB, 400 * MiB)


def test_bound_takes_the_tighter_of_the_round_and_the_next_eigensolve():
    affordable = _memory_growth_bound(1000 * MiB, 1000, 10, 10, largest_solve=1800.5)
    # The round alone would allow 5000 more, or cost nothing measurable: the eigensolve decides.
    assert affordable(100 * MiB, 400 * MiB) == (800, "eigensolve")
    assert affordable(0, 400 * MiB) == (800, "eigensolve")
    # The round is the tighter of the two, and a resident set over the budget outranks both.
    assert affordable(400 * MiB, 400 * MiB) == (500, "transient")
    assert affordable(100 * MiB, 1000 * MiB) == (0, "budget")
    # Predicted not to fit even as it is: a tenth, for the next solve to measure.
    assert _memory_growth_bound(1000 * MiB, 1000, 10, 10, largest_solve=900.0)(0, 400 * MiB) == (100, "eigensolve")


def test_the_eigensolves_predict_the_largest_basis():
    solves = SolveMemory()
    solves.start(held_bytes=100 * MiB, budget_bytes=1000 * MiB)
    assert solves.largest_basis(1000, 0) == np.inf, "nothing has been solved"
    # 0.3 MiB for each of 1000 determinants: the 900 MiB of room hold three times as many. Another solve on the same
    # basis took half of that, which says nothing about the next one.
    solves.note(1000, 400 * MiB, 0)
    solves.note(1000, 250 * MiB, 0)
    assert solves.largest_basis(1000, 0) == pytest.approx(3000)
    solves.note(2000, 900 * MiB, 0)
    assert solves.largest_basis(2000, 0) == pytest.approx(2250)
    # The next expansion of the sector starts with more in memory, and goes by the same solves.
    solves.start(held_bytes=250 * MiB, budget_bytes=1000 * MiB)
    assert solves.largest_basis(1000, 0) == pytest.approx(1875)
    # It does not count for a basis more than three times as large as its own: part of it does not grow with the basis.
    assert solves.largest_basis(6000, 0) == pytest.approx(1875) and solves.largest_basis(6001, 0) == np.inf
    # A solve that seems to have taken nothing tells nothing.
    solves.note(9000, 240 * MiB, 0)
    assert solves.largest_basis(9000, 0) == np.inf


def test_the_krylov_store_of_the_next_solve_is_priced_on_its_own():
    """The states asked for may multiply from one cycle to the next; the matrix does not follow them."""
    solves = SolveMemory()
    solves.start(held_bytes=100 * MiB, budget_bytes=1000 * MiB)
    solves.note(1000, 400 * MiB, krylov_bytes=100 * MiB)
    solves.note(2000, 700 * MiB, krylov_bytes=200 * MiB)
    # 0.2 MiB per determinant and 0.1 more for the store: 3000 with as many states, 1500 with four times the store,
    # which is less than there are now; without any store 4500.
    assert solves.largest_basis(2000, 0.1 * MiB) == pytest.approx(3000)
    assert solves.largest_basis(2000, 0.4 * MiB) == pytest.approx(1500)
    assert solves.largest_basis(2000, 0) == pytest.approx(4500)
    # A solve that did without a part of its store took less than the store is priced at. The next one may need it.
    solves = SolveMemory()
    solves.start(held_bytes=100 * MiB, budget_bytes=1000 * MiB)
    solves.note(1000, 150 * MiB, krylov_bytes=100 * MiB)
    assert solves.largest_basis(1000, 0.1 * MiB) == pytest.approx(9000)


def test_a_window_solve_takes_the_krylov_bytes_it_is_priced_at(monkeypatch):
    """Two copies of its store, for one that starts from the states of the last cycle and has to restart. One that does
    not restart takes less."""
    _h, h_op, impurity, baths = cubic_d_shell(n_bath_sets=1)
    basis = Basis(impurity, baths, nominal_impurity_occ={0: 7}, comm=None, verbose=False)
    basis.add_states([_det(set(range(20)) - set(empty)) for empty in itertools.combinations(range(20), 3)])
    solver, real, taken = CIPSISolver(basis), cipsi_solver.solve_window, []

    def measured(*args, **kwargs):
        tracemalloc.start()
        try:
            result = real(*args, **kwargs)
            taken.append(tracemalloc.get_traced_memory()[1] / solver._krylov_held)
        finally:
            tracemalloc.stop()
        return result

    monkeypatch.setattr(cipsi_solver, "solve_window", measured)
    states = None
    for _ in range(2):
        _es, states = solver.get_eigenvectors(h_op, Within(0.02), dense_cutoff=1, psi_refs=states)
    assert 0.4 < taken[1] < 1.25


def test_only_a_measured_round_makes_its_bound_the_cap():
    """A round's own cost does when it bounds twice in a row, or leaves nothing. The eigensolves' prediction never does:
    the next solve measures it, and :meth:`MemoryGuard.after_cycle` goes by that."""

    def guard_after(reason, *memory_caps, admitted=None):
        guard = MemoryGuard(_make_solver(None).basis, 1000 * MiB, tighten=True)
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


def _run(comm, monkeypatch, budget, bytes_per_det):
    H = _hamiltonian()
    solver = _make_solver(comm)
    fake = _FakeMemory(monkeypatch, solver, bytes_per_det)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory_budget_bytes=budget)
    return solver, fake


def test_no_budget_never_measures_and_matches_the_unguarded_run(monkeypatch):
    H = _hamiltonian()
    ref = _make_solver(None)
    ref.expand(H, Within.thermal(ref.basis.tau), de2_min=GS_DE2_MIN)

    solver = _make_solver(None)
    fake = _FakeMemory(monkeypatch, solver, bytes_per_det=1)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory_budget_bytes=None)

    assert fake.resets == 0, "without a budget the guard must not even sample"
    assert set(solver.basis.local_basis) == set(ref.basis.local_basis)
    assert solver.truncation_report is None
    assert "memory_admit_cap" not in (solver.last_selection or {})


def test_generous_budget_measures_but_never_binds(monkeypatch):
    H = _hamiltonian()
    ref = _make_solver(None)
    ref.expand(H, Within.thermal(ref.basis.tau), de2_min=GS_DE2_MIN)

    # 1 KiB per determinant on a basis of at most 20: the round never comes near 2^60.
    solver, fake = _run(None, monkeypatch, budget=2**60, bytes_per_det=1024)
    assert fake.resets > 0, "with a budget every round is measured"
    assert set(solver.basis.local_basis) == set(ref.basis.local_basis)
    assert solver.truncation_report is None
    assert not np.isfinite(solver.basis.truncation_threshold)
    sel = solver.last_selection
    assert sel["memory_admit_cap"] is not None and sel["memory_admit_cap"] >= sel["n_candidates"]
    assert sel["round_transient_bytes"] == 1024 * solver.basis.size or sel["n_candidates"] == 0


def test_tight_budget_stops_growth_before_the_predicted_overrun(monkeypatch):
    """A transient of 40 MiB per determinant above a 100 MiB floor against a 1 GiB budget: the
    bound predicts that a basis beyond ~23 determinants cannot run its selection round, so the
    expansion must adopt a cap there -- before any round would have exceeded the budget."""
    budget = 1024 * MiB
    solver, fake = _run(None, monkeypatch, budget=budget, bytes_per_det=40 * MiB)

    rep = solver.truncation_report
    assert rep is not None and rep["cap_hit"] and rep["memory_bound"]
    assert np.isfinite(solver.basis.truncation_threshold)
    assert solver.basis.size <= solver.basis.truncation_threshold
    # The prediction the guard acts on: every round that actually ran fit the budget.
    assert fake.peak <= budget, "a round ran whose faked transient exceeded the budget"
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
    free, _ = _expand_with_costly_solves(comm, monkeypatch, lambda size: 40 * MiB, memory_budget_bytes=2**60)
    budget = 380 * MiB  # room for 7 determinants
    solver, solves = _expand_with_costly_solves(comm, monkeypatch, lambda size: 40 * MiB, memory_budget_bytes=budget)
    assert free.basis.size > 7 and free.truncation_report is None
    assert solver.truncation_report["memory_bound"] and solver.basis.size == 7
    assert max(peak for _size, peak in solves) == budget


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("freed", [(200, 0), (300, 0), (0, 200)], ids=["at the start", "over the budget", "by rounds"])
def test_freed_memory_neither_hides_nor_takes_the_room(comm, freed, monkeypatch):
    """A solve that refills what another expansion has left seems to take nothing, and the next basis to be free. If
    that is more than the budget, the expansion would end at its first determinant. What a round has left would count
    as the solve's."""
    solver, solves = _expand_with_costly_solves(
        comm, monkeypatch, lambda size: 40 * MiB, freed=[x * MiB for x in freed], memory_budget_bytes=380 * MiB
    )
    assert solver.basis.size == 7 and max(peak for _size, peak in solves) == 380 * MiB


@pytest.mark.parametrize("comm", COMMS)
def test_an_expansion_goes_by_the_solves_of_the_ones_before_it(comm, monkeypatch):
    """The first solve of an expansion may take much less than the later ones, and it has no other of its own. The last
    solve of an earlier one counts as well, although a hook ends that expansion there."""
    budget, record, sizes = 380 * MiB, SolveMemory(), []  # room for 7 determinants at 40 MiB each

    def stop_here(solver, *_):
        sizes.append(solver.basis.size)
        return True

    def first_solve_cheap():
        costs = iter([10 * MiB])
        return lambda size: next(costs, 40 * MiB)

    kwargs = {"memory_budget_bytes": budget}
    _expand_with_costly_solves(comm, monkeypatch, lambda size: 40 * MiB, hook=stop_here, solve_memory=record, **kwargs)
    assert len(sizes) == 1
    monkeypatch.undo()
    _, alone = _expand_with_costly_solves(comm, monkeypatch, first_solve_cheap(), **kwargs)
    assert max(peak for _size, peak in alone) > budget
    monkeypatch.undo()
    _, informed = _expand_with_costly_solves(comm, monkeypatch, first_solve_cheap(), solve_memory=record, **kwargs)
    assert max(peak for _size, peak in informed) <= budget


@pytest.mark.parametrize("comm", COMMS)
def test_an_expansion_can_start_under_the_cap_that_memory_set_in_an_earlier_one(comm, monkeypatch):
    """Whatever it has free now. It improves the basis at that size and says that memory limited it."""
    solver, _ = _expand_with_costly_solves(comm, monkeypatch, lambda size: 0, memory_budget_bytes=2**60, memory_cap=7)
    assert solver.basis.size == solver.basis.truncation_threshold == 7
    assert solver.truncation_report["memory_bound"] and solver.truncation_report["cap_bound"]


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs a rank that differs from another")
def test_the_rank_whose_eigensolves_take_the_most_decides_for_all(monkeypatch):
    comm = MPI.COMM_WORLD
    cost = (40 if comm.rank == comm.size - 1 else 1) * MiB
    solver, _ = _expand_with_costly_solves(comm, monkeypatch, lambda size: cost, memory_budget_bytes=380 * MiB)
    assert comm.allgather(int(solver.basis.size)) == [7] * comm.size


@pytest.mark.parametrize("comm", COMMS)
def test_a_class_that_is_ranked_ends_where_memory_stops_it(comm, monkeypatch):
    """Nothing is swapped at a cap while a class is ranked. It used to go on by one determinant per round, over the
    budget all along, until its energy hardly moved and it counted as settled."""
    solver, solves = _expand_with_costly_solves(
        comm, monkeypatch, lambda size: (10 if size < 5 else 200) * MiB, ranking_cap=1000, memory_budget_bytes=600 * MiB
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
def test_a_basis_whose_eigensolve_went_over_the_budget_does_not_grow_again(comm, monkeypatch):
    """The solves turn out four times as costly from 5 determinants on, which the ones before could not tell."""
    solver, solves = _expand_with_costly_solves(
        comm, monkeypatch, lambda size: (10 if size < 5 else 200) * MiB, memory_budget_bytes=600 * MiB
    )
    over = [size for size, peak in solves if peak >= 600 * MiB]
    assert over and max(over) == over[0] and solver.basis.size <= over[0]
    assert solver.basis.truncation_threshold == over[0]


@pytest.mark.parametrize("comm", COMMS)
def test_a_user_cap_is_reached_whatever_the_eigensolves_take(comm, monkeypatch):
    """Under ``"warn"`` nothing is limited."""
    solver, _ = _expand_with_costly_solves(
        comm, monkeypatch, lambda size: 40 * MiB, memory_budget_bytes=300 * MiB, memory_policy="warn"
    )
    free, _ = _expand_with_costly_solves(comm, monkeypatch, lambda size: 40 * MiB, memory_budget_bytes=2**60)
    assert solver.basis.size == free.basis.size and solver.memory_warning is not None


def test_the_look_ahead_never_loosens_a_caller_cap(monkeypatch):
    all_dets = [_det(occ) for occ in itertools.combinations(range(N_SPIN_ORBITALS), N_ELECTRONS)]
    cap = 5
    H = _hamiltonian()
    solver = _make_solver(None, truncation_threshold=cap)
    solver.basis.clear()
    solver.basis.add_states([all_dets[0]])
    _FakeMemory(monkeypatch, solver, bytes_per_det=1024)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory_budget_bytes=2**60)
    assert solver.basis.truncation_threshold == cap
    assert solver.basis.size <= cap


@pytest.mark.mpi
def test_tight_budget_binds_identically_on_every_rank(monkeypatch):
    comm = MPI.COMM_WORLD
    budget = 1024 * MiB
    solver, fake = _run(comm, monkeypatch, budget=budget, bytes_per_det=40 * MiB)
    rep = solver.truncation_report
    assert rep is not None and rep["memory_bound"]
    thresholds = comm.allgather(float(solver.basis.truncation_threshold))
    assert len(set(thresholds)) == 1, thresholds
    sizes = comm.allgather(int(solver.basis.size))
    assert len(set(sizes)) == 1, sizes
    assert fake.peak <= budget


def test_a_budget_side_zero_is_reported_as_the_budgets_verdict_not_the_rounds(monkeypatch):
    """When the resident set alone is over budget the round's own cost never enters into it.

    This is the shape that pinned every SrMnO3 gap-DC sector after the first at its seed basis
    (`doc/plans/dc_smo_memory.md`, round 9) -- there the budget was the *free*-memory fraction,
    so a 4-68 KiB round read as unaffordable. With an absolute budget the same code path now
    only triggers when the process really does hold its whole share, and it is labelled as such
    so a log can tell the two apart.

    It still caps on the first strike, and must: `rss_base >= budget` implies
    `peak_rss >= budget` (VmHWM was reset to the round's starting RSS), so the after-the-fact
    trip-wire -- the OOM backstop -- has already fired by the time this is visible. A separate
    streak for this branch would be unreachable code.
    """
    H = _hamiltonian()
    solver = _make_solver(None)
    # Resident set already above the budget, and a transient of 1 byte per determinant: the round
    # costs nothing, and the bound never gets as far as asking what it cost.
    _FakeMemory(monkeypatch, solver, bytes_per_det=1, floor=500 * MiB)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory_budget_bytes=100 * MiB)

    assert solver.last_selection["memory_cap_reason"] == "budget"
    assert solver.last_selection["memory_admit_cap"] == 0
    assert np.isfinite(solver.basis.truncation_threshold)
    assert solver.truncation_report is not None and solver.truncation_report["memory_bound"]


def test_a_measured_zero_still_caps_immediately(monkeypatch):
    """The counterpart: when the round's own measured cost is what overruns the headroom, there
    is no second round to wait for -- the expansion admits nothing, the loop terminates, and the
    cap must be adopted on the first strike."""
    H = _hamiltonian()
    solver = _make_solver(None)
    # 400 MiB/determinant above a 100 MiB floor against a 1 GiB budget: headroom is positive, so
    # the bound consults the transient, and the transient overruns it.
    _FakeMemory(monkeypatch, solver, bytes_per_det=400 * MiB)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory_budget_bytes=1024 * MiB)

    assert solver.last_selection["memory_cap_reason"] == "transient"
    assert np.isfinite(solver.basis.truncation_threshold)
    assert solver.truncation_report is not None and solver.truncation_report["memory_bound"]
