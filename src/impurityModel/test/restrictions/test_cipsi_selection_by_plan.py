"""``MATVEC_APPLY_PLAN`` in a CIPSI selection round: ``H`` on the reference states from a plan, not by ``apply_block``.

Pinned here: the two find the same candidates with the same importance, for one state and for many, under a cutoff and
under restrictions, however many states the plan takes at a time; the round admits the same determinants from either,
singly and by whole orbits; when one rank cannot make a plan, all of them apply ``H`` as before; and the couplings of
all reference states are never held together.
"""

import tracemalloc

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import cipsi_solver, split_product
from impurityModel.ed.cipsi_solver import CIPSISolver
from impurityModel.ed.ManyBodyUtils import ManyBodyState, OccupationWindow, SlaterDeterminant
from impurityModel.ed.orbits import Orbits, _bits
from impurityModel.ed.packed_keys import PackedKeys
from impurityModel.test.basis.test_discovered_matrix import _admitted
from impurityModel.test.basis.test_sparse_matrix_build import _basis, _operator
from impurityModel.test.support.comms import COMMS

LIMITS = {frozenset(range(4)): (1, 3), frozenset(range(2, 12)): (4, 5)}


def _solver(comm, n=60):
    return CIPSISolver(_basis(_admitted(n), comm))


def _states(solver, width, seed=3):
    """Reference states over this rank's part of the basis; the last determinant of a rank is in none of them."""
    own = list(solver.basis.local_basis)
    rank = 0 if solver.basis.comm is None else solver.basis.comm.rank
    x = np.random.default_rng((seed, rank)).standard_normal((len(own), 2 * width)).view(complex)
    return ManyBodyState.from_keys_and_amps(ManyBodyState.from_keys(own[:-1]), x[: max(len(own) - 1, 0)])


#: Energies of up to six reference states, and the levels they make.
ENERGIES = np.array([-9.0, -9.0, -8.5, -8.4, -8.4, -8.4])
LEVELS = [[0, 1], [2], [3, 4, 5]]


def _levels(width):
    return [level for level in ([i for i in level if i < width] for level in LEVELS) if level]


def _both(solver, op, states, cutoff):
    e_ref, levels = ENERGIES[: states.width], _levels(states.width)
    return (
        solver._candidates_of(op, solver._apply_block_and_redistribute(op, states, cutoff), e_ref, levels),
        solver._candidates_by_plan(op, states, cutoff, e_ref, levels),
    )


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("n, width, cutoff", [(1, 1, 0.0), (60, 1, 0.0), (60, 6, 0.0), (60, 4, 0.7), (400, 6, 0.1)])
@pytest.mark.parametrize("limits", [None, LIMITS], ids=["free", "limited"])
@pytest.mark.parametrize("at_once", [1, 3, 100])
def test_the_same_candidates_with_the_same_importance(comm, n, width, cutoff, limits, at_once, monkeypatch):
    monkeypatch.setattr(cipsi_solver, "_STATES_AT_ONCE", at_once)
    solver, op = _solver(comm, n), _operator()
    solver.basis.window = OccupationWindow(limits)
    want, got = _both(solver, op, _states(solver, width), cutoff)
    assert got.n_rows == want.n_rows
    assert sorted(got.keys) == list(want.keys)
    assert not any(solver.basis.contains_local(det) for det in got.keys)
    order = sorted(range(len(got.keys)), key=lambda i: got.keys[i])
    np.testing.assert_allclose(got.scores[order], want.scores, rtol=1e-11, atol=1e-14)


@pytest.mark.parametrize("at_once, want", [(1, [2, 1, 3]), (3, [3, 3]), (4, [3, 3]), (6, [6]), (100, [6])])
def test_no_level_is_split_between_two_batches(at_once, want):
    batches = cipsi_solver._batches(LEVELS, at_once)
    assert [level for batch in batches for level in batch] == LEVELS
    assert [sum(map(len, batch)) for batch in batches] == want


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs a rank that could disagree")
def test_the_ranks_agree_on_the_levels(monkeypatch):
    """The levels decide how many products follow, each of them collective. The energies may differ between the ranks in
    the last digits, or, as here, by more than makes two states one level."""
    monkeypatch.setattr(cipsi_solver, "_STATES_AT_ONCE", 1)
    solver, op = _solver(MPI.COMM_WORLD), _operator()
    states = _states(solver, 6)
    want = set(solver.determine_new_Dj(ENERGIES, states, op, 1e-3))
    mine = ENERGIES if MPI.COMM_WORLD.rank == 0 else np.arange(6.0)
    assert set(solver.determine_new_Dj(mine, states, op, 1e-3)) == want


def test_the_couplings_of_all_states_are_never_held_together():
    solver, op = _solver(None, 400), _operator()

    def peak(width):
        states = _states(solver, width)
        e_ref = np.arange(float(width))
        tracemalloc.start()
        try:
            found = solver._candidates_by_plan(op, states, 0.0, e_ref, [[i] for i in range(width)])
            return tracemalloc.get_traced_memory()[1], found.n_rows
        finally:
            tracemalloc.stop()

    few, n_rows = peak(8)
    many, _ = peak(80)
    assert many - few < 0.2 * 72 * 16 * n_rows


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("max_new", [None, 40])
@pytest.mark.parametrize("orbits", [False, True], ids=["singly", "by orbits"])
def test_the_round_admits_the_same_determinants(comm, max_new, orbits, monkeypatch):
    op, energies = _operator(), np.array([-9.0, -9.0, -8.5])
    monkeypatch.setattr(cipsi_solver, "_STATES_AT_ONCE", 2)

    def round_(plan):
        monkeypatch.setenv("MATVEC_APPLY_PLAN", plan)
        solver = _solver(comm)
        if orbits:  # any permutation of the orbitals will do: it need not be a symmetry of this operator
            swap = np.arange(12)
            swap[[1, 2]] = [2, 1]
            solver.orbits = Orbits(12, solver.basis.n_bytes, np.stack((np.arange(12), swap)), None, 0)
        if plan == "1":
            monkeypatch.setattr(CIPSISolver, "_apply_block_and_redistribute", None)
        new = solver.determine_new_Dj(energies, _states(solver, 3), op, 0.0, max_new=max_new, e_pt2_tol=1e-3)
        return new, solver.last_selection

    want, stats = round_("0")
    got, planned = round_("1")
    assert set(got) == set(want) and stats["n_admitted"] > 0
    assert planned.keys() == stats.keys()
    for name, value in stats.items():
        assert planned[name] == pytest.approx(value, rel=1e-10, abs=1e-14), name


@pytest.mark.parametrize("comm", COMMS)
def test_one_rank_without_a_plan(comm, monkeypatch):
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")
    solver, op = _solver(comm), _operator()
    want = set(solver.determine_new_Dj(np.array([-9.0]), _states(solver, 1), op, 1e-3))
    if comm is None or comm.rank == comm.size - 1:

        def no(*args):
            raise ValueError("too many different impurity parts")

        monkeypatch.setattr(split_product, "SplitPlan", no)
    assert solver._candidates_by_plan(op, _states(solver, 1), 0.0, np.array([-9.0]), [[0]]) is None
    assert set(solver.determine_new_Dj(np.array([-9.0]), _states(solver, 1), op, 1e-3)) == want


@pytest.mark.parametrize("words, n_orb", [(1, 12), (2, 100)])
def test_packed_determinants_are_a_sequence_of_them(words, n_orb):
    """The orbits read the occupations from the words, of which there are several for more than 64 orbitals."""
    packed = PackedKeys(np.random.default_rng(5).integers(0, 2**64, (30, words), dtype=np.uint64))
    dets = [SlaterDeterminant(tuple(row)) for row in packed.words.tolist()]
    assert list(packed) == dets and len(packed) == 30 and packed[-1] == dets[-1]
    assert list(packed.take([4, 2])) == [dets[4], dets[2]]
    assert list(packed.take(np.arange(30) % 7 == 0)) == dets[::7]
    np.testing.assert_array_equal(_bits(packed, n_orb), _bits(dets, n_orb))
    assert _bits(packed.take([]), n_orb).shape == (0, n_orb)
