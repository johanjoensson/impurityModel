"""``CIPSISolver.expand`` with a memory limit (``doc/plans/dc_smo_memory.md``): the after-the-fact half of its guard.

An expansion without a cap has no way to stop growing before the kernel ends the job, which cannot be caught and is what
happened to the SrMnO3 double-counting search this guard exists for. ``memory`` is a
:class:`~impurityModel.ed.node_memory.MemoryLimit`: a measured trip-wire, not a formula. The peak of each cycle is
compared with it, and the first cycle that leaves nothing makes the current basis size the cap -- handing off to the
fixed-budget machinery, which has its own tests.

``memory=None`` (the default) must be an exact no-op: every other test in this suite calls ``expand`` without it, so
this is what keeps the guard's existence from being a silent behaviour change.
"""

import itertools

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.cipsi_solver import CIPSISolver
from impurityModel.ed.eigensolvers import Within
from impurityModel.ed.groundstate import GS_DE2_MIN
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, SlaterDeterminant
from impurityModel.ed.node_memory import MemoryLimit, Room

IMPURITY_ORBITALS = {0: [[0, 1]]}
BATH_STATES = ({0: [[2, 3]]}, {0: [[4, 5]]})
N_SPIN_ORBITALS = 6
N_ELECTRONS = 3


@pytest.fixture(autouse=True)
def _fresh_warning_latch():
    """The user-cap memory warning prints once per calculation; each test is one."""
    from impurityModel.ed.memory_estimate import reset_memory_warnings

    reset_memory_warnings()
    yield
    reset_memory_warnings()


def _det(occupied):
    """SlaterDeterminant with the given orbitals occupied (MSB-first bit convention)."""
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
    seed = _det(range(N_ELECTRONS))
    basis.add_states([seed])
    return CIPSISolver(basis)


def _hamiltonian():
    terms = {((i, "c"), (i, "a")): 0.3 * (i + 1) for i in range(N_SPIN_ORBITALS)}
    for a, b in ((0, 2), (1, 3), (2, 4), (3, 5), (0, 4), (1, 5)):
        terms[((a, "c"), (b, "a"))] = 0.15 + 0.05j
        terms[((b, "c"), (a, "a"))] = 0.15 - 0.05j
    return ManyBodyOperator(terms)


def test_no_limit_matches_no_argument_at_all_serial():
    """The explicit `None` default must be bit-for-bit identical to omitting the argument."""
    H = _hamiltonian()
    solver_a = _make_solver(None)
    solver_a.expand(H, Within.thermal(solver_a.basis.tau), de2_min=GS_DE2_MIN)

    solver_b = _make_solver(None)
    solver_b.expand(H, Within.thermal(solver_b.basis.tau), de2_min=GS_DE2_MIN, memory=None)

    assert set(solver_a.basis.local_basis) == set(solver_b.basis.local_basis)
    assert solver_a.truncation_report is None
    assert solver_b.truncation_report is None
    assert not np.isfinite(solver_b.basis.truncation_threshold)


def test_an_impossible_limit_adopts_a_cap_at_the_current_basis_size():
    """More than 1 byte is held at the very first sample, so the guard must fire immediately and the expansion must
    finish capped."""
    H = _hamiltonian()
    solver = _make_solver(None)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(1))

    assert np.isfinite(solver.basis.truncation_threshold), "the guard must have adopted a cap"
    assert solver.truncation_report is not None, "the adopted cap must actually have bound"
    assert solver.basis.size <= solver.basis.truncation_threshold


def test_a_huge_limit_never_fires_and_matches_the_unguarded_run():
    """A limit far above anything this toy system could reach must be a no-op, exactly like `memory=None` -- the
    guard's *presence* must not change behaviour, only its triggering should."""
    H = _hamiltonian()
    solver_a = _make_solver(None)
    solver_a.expand(H, Within.thermal(solver_a.basis.tau), de2_min=GS_DE2_MIN)

    solver_b = _make_solver(None)
    solver_b.expand(H, Within.thermal(solver_b.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(2**60))

    assert set(solver_a.basis.local_basis) == set(solver_b.basis.local_basis)
    assert solver_b.truncation_report is None
    assert not np.isfinite(solver_b.basis.truncation_threshold)


def test_the_guard_never_loosens_a_caller_cap():
    """A caller's finite cap is an instruction, and a limit that is never reached must leave it
    exactly alone -- neither raised nor lowered."""
    H = _hamiltonian()
    all_dets = [_det(occ) for occ in itertools.combinations(range(N_SPIN_ORBITALS), N_ELECTRONS)]

    solver_a = _make_solver(None, truncation_threshold=len(all_dets))
    solver_a.basis.clear()
    solver_a.basis.add_states([all_dets[0]])
    solver_a.expand(H, Within.thermal(solver_a.basis.tau), de2_min=GS_DE2_MIN)

    solver_b = _make_solver(None, truncation_threshold=len(all_dets))
    solver_b.basis.clear()
    solver_b.basis.add_states([all_dets[0]])
    solver_b.expand(H, Within.thermal(solver_b.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(1 << 62))

    assert solver_a.basis.truncation_threshold == solver_b.basis.truncation_threshold == len(all_dets)
    assert set(solver_a.basis.local_basis) == set(solver_b.basis.local_basis)


def test_the_guard_tightens_a_cap_that_memory_cannot_afford():
    """A cap that was derived from memory is a target, and the memory in use is a fact.

    Production ran with a cap of 119,555,328, a number an estimate had produced and not a human, and was OOM-killed at
    949,834 determinants, 0.79% of it. The cap never bound, but the guard of that time was off wherever a finite cap
    existed. It fires whatever the cap, and only ever **tightens** it: the never-loosen invariant is kept by
    ``test_the_guard_never_loosens_a_caller_cap`` above.

    A cap the **user** set is final, and its limit is not ``enforced``: see
    ``test_a_user_cap_is_kept_and_only_warned_about`` below.
    """
    H = _hamiltonian()
    all_dets = [_det(occ) for occ in itertools.combinations(range(N_SPIN_ORBITALS), N_ELECTRONS)]
    absurd_cap = 10**6  # finite, and far beyond anything this basis could reach: production's shape

    solver = _make_solver(None, truncation_threshold=absurd_cap)
    solver.basis.clear()
    solver.basis.add_states([all_dets[0]])
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(1))

    assert solver.basis.truncation_threshold < absurd_cap, "an unaffordable cap must be tightened"
    assert solver.basis.size <= solver.basis.truncation_threshold


def test_the_guard_fires_once_and_does_not_ratchet_the_cap_down(monkeypatch):
    """The peak stays above the limit once it has exceeded it, so without a latch the guard would re-fire every cycle
    and walk the threshold down toward the seed.

    A limit of 1 byte cannot test this -- it fires at cycle 0 while the basis is still the seed, so
    firing once and firing repeatedly are indistinguishable. Instead the measured peak is driven
    directly: below the limit for the first two cycles, far above it from then on.
    """
    from impurityModel.ed import cipsi_solver as _cs

    limit = 1 << 40
    # Keyed on cycles (one eigensolve each), not on calls to `MemoryLimit.peak`: a cycle samples the
    # high-water mark more than once (after the eigensolve, in the selection round, at the
    # trip-wire), so counting calls would move the "first two cycles" boundary.
    cycles = {"n": 0}
    real_eigenvectors = _cs.CIPSISolver.get_eigenvectors

    def counting_eigenvectors(self, *args, **kwargs):
        cycles["n"] += 1
        return real_eigenvectors(self, *args, **kwargs)

    monkeypatch.setattr(_cs.CIPSISolver, "get_eigenvectors", counting_eigenvectors)
    monkeypatch.setattr(MemoryLimit, "peak", lambda self: 0 if cycles["n"] <= 2 else limit * 2)

    H = _hamiltonian()
    all_dets = [_det(occ) for occ in itertools.combinations(range(N_SPIN_ORBITALS), N_ELECTRONS)]
    solver = _make_solver(None, truncation_threshold=10**6)
    solver.basis.clear()
    solver.basis.add_states([all_dets[0]])
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(limit))

    adopted = solver.basis.truncation_threshold
    assert adopted < 10**6, "the unaffordable cap should have been tightened"
    # Re-firing would have dragged the threshold down with the basis on every later cycle.
    assert adopted > 1, f"guard ratcheted the cap down to {adopted}"
    assert solver.basis.size <= adopted


@pytest.mark.mpi
def test_an_impossible_limit_adopts_a_cap_at_the_current_basis_size_mpi():
    """Same guard, distributed -- run at -n 2 and -n 3. `Basis.size` and the room are the same on every rank at the
    point the guard reads them, so every rank must reach the same adopted cap."""
    comm = MPI.COMM_WORLD
    H = _hamiltonian()
    solver = _make_solver(comm)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(1))

    assert np.isfinite(solver.basis.truncation_threshold)
    thresholds = comm.allgather(solver.basis.truncation_threshold)
    assert all(t == thresholds[0] for t in thresholds)


def test_a_user_cap_is_kept_and_only_warned_about(capfd):
    """A cap the user set is final: a limit that is not enforced must leave the cap, the admissions and the truncation
    report exactly as an unguarded run has them, also where every sample exceeds it, and say so -- on stderr as well as
    stdout, at any verbosity."""
    H = _hamiltonian()
    all_dets = [_det(occ) for occ in itertools.combinations(range(N_SPIN_ORBITALS), N_ELECTRONS)]
    user_cap = 10**6

    reference = _make_solver(None, truncation_threshold=user_cap)
    reference.basis.clear()
    reference.basis.add_states([all_dets[0]])
    reference.expand(H, Within.thermal(reference.basis.tau), de2_min=GS_DE2_MIN)

    solver = _make_solver(None, truncation_threshold=user_cap)
    solver.basis.verbose = False
    solver.basis.clear()
    solver.basis.add_states([all_dets[0]])
    capfd.readouterr()
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(1, enforced=False))
    out, err = capfd.readouterr()

    assert solver.basis.truncation_threshold == user_cap
    assert set(solver.basis.local_basis) == set(reference.basis.local_basis)
    assert solver.truncation_report is None, "nothing was limited"
    assert solver.memory_warning["cap"] == user_cap and solver.memory_warning["limit_bytes"] == 1
    assert solver.memory_warning["peak_bytes"] > 1
    assert "WARNING determinant cap" in err
    assert "WARNING determinant cap" in out
    assert err.count("WARNING determinant cap") == 1, "the warning is latched once per expansion"


def test_a_limit_that_is_not_reached_warns_of_nothing():
    H = _hamiltonian()
    solver = _make_solver(None, truncation_threshold=10**6)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(2**60, enforced=False))
    assert solver.memory_warning is None
    assert solver.truncation_report is None


@pytest.mark.mpi
def test_a_user_cap_is_kept_mpi():
    """The warning rides on the same replicated condition as the trip-wire, so every rank must keep the cap and record
    the warning together -- run at -n 2 and -n 3."""
    comm = MPI.COMM_WORLD
    H = _hamiltonian()
    solver = _make_solver(comm, truncation_threshold=10**6)
    solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(1, enforced=False))

    assert solver.basis.truncation_threshold == 10**6
    flags = comm.allgather(solver.memory_warning is not None)
    assert all(flags), flags


def test_the_trip_wire_sees_a_peak_that_happens_during_the_eigensolve(monkeypatch):
    """The selection round resets the high-water mark to measure its own transient; a spike that
    lives only inside the eigensolve (at scale ~95% of an expansion's cost) was wiped by that reset
    before the trip-wire looked. Modelled directly: the fake high-water mark is huge only between an
    eigensolve and the next reset."""
    from impurityModel.ed import cipsi_solver as _cs

    limit = 1 << 40
    state = {"spiked": False}
    real_eigenvectors = _cs.CIPSISolver.get_eigenvectors

    def spiking_eigenvectors(self, *args, **kwargs):
        result = real_eigenvectors(self, *args, **kwargs)
        state["spiked"] = True
        return result

    def fake_reset():
        state["spiked"] = False
        return True

    monkeypatch.setattr(_cs.CIPSISolver, "get_eigenvectors", spiking_eigenvectors)
    monkeypatch.setattr(_cs, "reset_peak_rss", fake_reset)
    monkeypatch.setattr(MemoryLimit, "peak", lambda self: limit * 2 if state["spiked"] else 0)

    solver = _make_solver(None)
    solver.expand(_hamiltonian(), Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(limit))
    assert solver.truncation_report is not None and solver.truncation_report["memory_bound"]


def test_the_user_cap_warning_prints_once_per_calculation(capfd):
    """A double-counting search runs dozens of expansions; one warning per calculation, counted,
    and a new calculation (a driver resolving its cap) warns again."""
    from impurityModel.ed.memory_estimate import reset_memory_warnings, resolve_cap_policy

    H = _hamiltonian()
    for _ in range(3):
        _make_solver(None, truncation_threshold=10**6).expand(
            H, Within(0.0), de2_min=GS_DE2_MIN, memory=MemoryLimit(1, enforced=False)
        )
    _out, err = capfd.readouterr()
    assert err.count("WARNING determinant cap") == 1
    resolve_cap_policy(10**6, N_SPIN_ORBITALS, log="never")  # the next calculation starts
    _make_solver(None, truncation_threshold=10**6).expand(
        H, Within(0.0), de2_min=GS_DE2_MIN, memory=MemoryLimit(1, enforced=False)
    )
    _out, err = capfd.readouterr()
    assert err.count("WARNING determinant cap") == 1
    assert reset_memory_warnings() == 1


def test_an_auto_tightening_is_visible_at_default_verbosity_once_per_calculation(capfd):
    """The guard holding an auto/unlimited basis lower is the answer to 'why did my basis stop
    growing?' -- it used to print only at -vv. Now once per calculation at any verbosity."""
    H = _hamiltonian()
    for _ in range(2):
        solver = _make_solver(None)
        solver.basis.verbose = False
        solver.expand(H, Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(1))
        assert solver.truncation_report["memory_bound"]
    out, err = capfd.readouterr()
    # Each kind of event once: the guard tightening, and the basis stopping short of convergence.
    # Which guard tightens first -- the look-ahead ("... Tightening ...") or the trip-wire ("...
    # mid-expansion; tightening ...") -- depends on the process's own footprint (under ASan the
    # look-ahead wins), and both are the same latched kind, so exactly one of them prints.
    # On stderr as well as stdout: under RSPt rank 0's stdout is a per-cluster file, and round
    # 11's slurm logs carried none of these lines while they were print()-only.
    for stream in (out, err):
        assert stream.lower().count("tightening") == 1, stream
        assert stream.count("WARNING determinant cap: GS basis stopped at") == 1, stream


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs two ranks to disagree")
def test_expand_refuses_a_limit_that_exists_on_only_some_ranks():
    comm = MPI.COMM_WORLD
    solver = _make_solver(comm)
    with pytest.raises(RuntimeError, match="memory limit is set on"):
        solver.expand(
            _hamiltonian(),
            Within.thermal(solver.basis.tau),
            de2_min=GS_DE2_MIN,
            memory=None if comm.rank == 0 else MemoryLimit(2**60),
        )


def _expand_with_peak(monkeypatch, peak_from_cycle, limit=1 << 40, cap=10**6):
    """One expansion whose measured peak is over ``limit`` from cycle ``peak_from_cycle`` on (None: never)."""
    from impurityModel.ed import cipsi_solver as _cs

    cycles = {"n": 0}
    real_eigenvectors = _cs.CIPSISolver.get_eigenvectors

    def counting_eigenvectors(self, *args, **kwargs):
        cycles["n"] += 1
        return real_eigenvectors(self, *args, **kwargs)

    def fake_peak(self):
        return 0 if peak_from_cycle is None or cycles["n"] < peak_from_cycle else limit * 2

    monkeypatch.setattr(_cs.CIPSISolver, "get_eigenvectors", counting_eigenvectors)
    monkeypatch.setattr(MemoryLimit, "peak", fake_peak)
    all_dets = [_det(occ) for occ in itertools.combinations(range(N_SPIN_ORBITALS), N_ELECTRONS)]
    solver = _make_solver(None, truncation_threshold=cap)
    solver.basis.clear()
    solver.basis.add_states([all_dets[0]])
    solver.expand(_hamiltonian(), Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(limit))
    return solver, cycles["n"]


def test_a_trip_wire_that_withholds_nothing_is_not_memory_bound(monkeypatch, capfd):
    """The trip-wire lowers the cap to the current basis. Fired in the last cycle, where nothing more
    was to be admitted, memory kept nothing out: the expansion is not ``memory_bound`` (review M4)."""
    reference, n_cycles = _expand_with_peak(monkeypatch, None)
    assert reference.truncation_report is None
    monkeypatch.undo()
    solver, _n = _expand_with_peak(monkeypatch, n_cycles)
    assert solver.basis.truncation_threshold == solver.basis.size, "the trip-wire should have fired"
    assert set(solver.basis.local_basis) == set(reference.basis.local_basis)
    assert solver.truncation_report is None


def test_a_trip_wire_that_stops_growth_is_memory_bound(monkeypatch):
    """Fired mid-expansion with candidates still to admit, the same lowering withholds them."""
    solver, _n = _expand_with_peak(monkeypatch, 2)
    report = solver.truncation_report
    assert report is not None and report["memory_bound"]
    assert report["discarded_de2_mass_total"] >= report["discarded_de2_mass"]


def test_a_cap_already_at_the_basis_size_is_not_tightened_again(monkeypatch, capfd):
    from impurityModel.ed.cipsi_budget import MemoryGuard

    solver, _n = _expand_with_peak(monkeypatch, None)
    solver.basis.truncation_threshold = solver.basis.size
    guard = MemoryGuard(solver.basis, MemoryLimit(1))
    capfd.readouterr()
    guard.after_cycle(Room(-9, 10))
    out, err = capfd.readouterr()
    assert "tightening" not in out + err
    assert not guard.withheld
    guard.note_truncation()  # at the cap this expansion started with: the user's
    assert not guard.withheld


def test_a_clamped_round_withholds(monkeypatch):
    from impurityModel.ed.cipsi_budget import MemoryGuard

    solver, _n = _expand_with_peak(monkeypatch, None)
    guard = MemoryGuard(solver.basis, MemoryLimit(1 << 30))
    guard.after_selection({"memory_admit_cap": 3, "n_candidates": 10}, solver.basis.size, None)
    assert guard.withheld and guard.limited


def test_a_trip_wire_that_cuts_deeper_than_the_starting_cap_withholds():
    """The lowered cap is below the starting one: a truncation to it withheld memory's share, even when the
    basis is also over the starting cap (the lowering was within ~10% of it)."""
    from impurityModel.ed.cipsi_budget import MemoryGuard

    basis, _ = _make_solver(None, truncation_threshold=1000).basis, None
    guard = MemoryGuard(basis, MemoryLimit(1))
    guard.note_truncation()  # at the starting cap: the user's cap would have cut here too
    assert not guard.withheld
    guard._lower(990)
    guard.note_truncation()
    assert guard.withheld


def test_a_shared_pool_is_no_reason_to_stop(monkeypatch):
    """Every rank's ``VmRSS`` holds the whole pool of shared memory the node's ranks talk through, three times the limit
    here, as on SMO where it was 3.1 GiB on each of 128 ranks under a limit of 3.4: its N_imp=2 classes were expanded at
    2-176 determinants. The pool counts once on a node. The fakes sit below the measure the guard uses, so that measure
    is what is tested."""
    from impurityModel.ed import node_memory

    limit = 1 << 30
    own, pool = limit // 10, 3 * limit
    unguarded = _make_solver(None)
    unguarded.expand(_hamiltonian(), Within.thermal(unguarded.basis.tau), de2_min=GS_DE2_MIN)
    assert unguarded.basis.size > 1, "the toy must grow, or a pinned seed proves nothing"

    monkeypatch.setattr(node_memory, "peak_rss_bytes", lambda: own + pool)
    monkeypatch.setattr(node_memory, "current_rss_bytes", lambda: own + pool)
    monkeypatch.setattr(node_memory, "rss_breakdown", lambda: {"anon": own, "file": 0, "shmem": pool})
    monkeypatch.setattr(node_memory, "node_shmem_bytes", lambda: pool)
    alone, shared = _make_solver(None), _make_solver(None)
    alone.expand(_hamiltonian(), Within.thermal(alone.basis.tau), de2_min=GS_DE2_MIN, memory=MemoryLimit(limit))
    assert alone.truncation_report["memory_bound"], "the only rank of a node has the pool to itself"
    memory = MemoryLimit(limit, node_ranks=128)
    shared.expand(_hamiltonian(), Within.thermal(shared.basis.tau), de2_min=GS_DE2_MIN, memory=memory)
    assert shared.truncation_report is None
    assert set(shared.basis.local_basis) == set(unguarded.basis.local_basis)


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs a rank that differs from another")
def test_a_rank_that_holds_more_than_the_others_does_not_stop_them(monkeypatch):
    """The determinants are spread unevenly. What the ranks of a node hold together is what runs out."""
    comm = MPI.COMM_WORLD
    limit = 1 << 30
    free = _make_solver(comm)
    free.expand(_hamiltonian(), Within.thermal(free.basis.tau), de2_min=GS_DE2_MIN)
    for held, stops in (([1.8] + [0.1] * (comm.size - 1), False), ([1.8] + [1.1] * (comm.size - 1), True)):
        mine = int(held[comm.rank] * limit)
        monkeypatch.setattr(MemoryLimit, "held", lambda self, mine=mine: mine)
        monkeypatch.setattr(MemoryLimit, "peak", lambda self, mine=mine: mine)
        solver = _make_solver(comm)
        memory = MemoryLimit(limit, node_ranks=comm.size)
        solver.expand(_hamiltonian(), Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN, memory=memory)
        assert (solver.truncation_report is not None) == stops
        assert (solver.basis.size == free.basis.size) != stops
