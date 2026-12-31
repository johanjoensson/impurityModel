"""One memory limit sizes the ground state's cap, and every expansion of every sector goes by the same one.

What ``expand`` does when the limit is reached is covered by ``test_cipsi_memory_budget_guard.py`` and
``test_cipsi_memory_lookahead.py``. Tested here is what comes before that, and has failed in production:

* the limit reaches the expansions at all. The guard once shipped implemented, tested and unwired, so an uncapped
  production expansion grew until the kernel killed the rank (``doc/plans/dc_smo_memory.md``).
* the cap and the guard agree. On UO2 the cap was sized to about twice the growth that the guard then allowed: every
  class ended at the guard, at unequal sizes.
"""

from types import SimpleNamespace

import pytest
from mpi4py import MPI

from impurityModel.ed import cap_policy, gs_ensemble, node_memory, sector_search
from impurityModel.ed import memory_estimate as me
from impurityModel.ed.cipsi_budget import MemoryGuard, StepPrices
from impurityModel.ed.cipsi_solver import CIPSISolver
from impurityModel.ed.eigensolvers import Within
from impurityModel.ed.node_memory import MemoryLimit, settle_memory_limit
from impurityModel.ed.utils import Reporter
from impurityModel.test.support import sectors
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.cubic_d_shell import cubic_d_shell

GIB = 2**30
MIB = 2**20
N_SPIN_ORBITALS = 44  # UO2: 14 f + 30 bath


def _pretend_node(monkeypatch, free, held):
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: int(free))
    monkeypatch.setattr(MemoryLimit, "held", lambda self: int(held))


@pytest.fixture
def settled(monkeypatch):
    """Counts how often a limit is settled."""
    calls, real = [], cap_policy.settle_memory_limit
    monkeypatch.setattr(cap_policy, "settle_memory_limit", lambda *args: calls.append(args) or real(*args))
    return calls


# --- the cap and the limit --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("held_gib", [0.0, 0.75, 3.0])
@pytest.mark.parametrize("fraction", ["0.3", "0.5", "0.8"])
def test_a_basis_at_the_cap_is_expected_to_stay_inside_the_limit(monkeypatch, fraction, held_gib):
    """Whatever the process holds already: that is no part of what a basis takes."""
    monkeypatch.setenv("MEMORY_FRACTION", fraction)
    _pretend_node(monkeypatch, 1.3 * GIB, held_gib * GIB)
    policy, _ = cap_policy.resolve_cap_policy(None, N_SPIN_ORBITALS, log="never")
    memory = policy.watch(None)
    assert memory.held() + me.estimate_gs_peak_bytes(policy.gs, N_SPIN_ORBITALS) <= memory.limit
    assert memory.held() + me.estimate_gs_peak_bytes(policy.gs + 1, N_SPIN_ORBITALS) > memory.limit
    assert memory.limit < (held_gib + 1.3) * GIB, "the kernel's limit"


def test_the_cap_and_the_solves_go_by_one_limit(settled):
    policy, _ = cap_policy.resolve_cap_policy(None, N_SPIN_ORBITALS, log="never")
    assert len(settled) == 1
    assert policy.gs == cap_policy.suggest_gs_truncation_threshold(N_SPIN_ORBITALS, room=policy.memory.growth)
    assert policy.watch(None) == policy.memory and policy.watch(None).enforced
    # Passed down resolved, it keeps its limit.
    again, _ = cap_policy.resolve_cap_policy(policy, N_SPIN_ORBITALS, log="never")
    assert len(settled) == 1 and again.memory is policy.memory and again == policy


def test_a_limit_is_settled_for_a_cap_that_never_was_resolved(settled):
    """A plain number handed to a solve. A cap the user has set is final: too much memory in use is worth a warning."""
    assert cap_policy.CapPolicy.coerce(float("inf")).watch(None).enforced
    assert not cap_policy.CapPolicy.coerce(5000).watch(None).enforced
    assert len(settled) == 2


def test_nothing_is_watched_when_the_checks_are_off(monkeypatch):
    monkeypatch.setenv("MEMORY_FRACTION", "0")
    policy, _ = cap_policy.resolve_cap_policy(None, N_SPIN_ORBITALS, log="never")
    assert policy.watch(None) is None and policy.gs > 1


def test_a_double_counting_search_hands_its_limit_to_every_sector_solve():
    from impurityModel.ed.dc_sector_context import _ctx_cap_policy

    memory = MemoryLimit(3 * GIB, growth=GIB)
    ctx = SimpleNamespace(truncation_threshold=5000, cap_from_memory=True, memory=memory)
    assert _ctx_cap_policy(ctx).memory is memory


# --- what a process holds is no part of what it may take --------------------------------------------------------------


def _admitted(memory, monkeypatch):
    """What a round of 8 KiB may admit to a basis of 120 determinants."""
    basis = SimpleNamespace(
        size=120, comm=None, is_distributed=False, truncation_threshold=float("inf"), say=Reporter(0)
    )
    held = memory.held()
    monkeypatch.setattr(MemoryLimit, "peak", lambda self, since=None: held + 8 * 1024)
    guard = MemoryGuard(basis, memory)
    guard.start_cycle()
    guard.start_round()
    return guard.limit_admission(0, 0, 0)


def test_a_kilobyte_selection_round_can_still_grow_a_seed_basis(monkeypatch):
    """The SrMnO3 cubic gap double counting, as its log shows it (``impurityModel-Mn-dc.out:509``, 4.9 GiB per rank free
    and 2.5 GiB held): a 120-determinant basis with 86 references, whose selection round took 8 KiB, was told it could
    afford none of 4,032 candidates. The limit was half of what was *free*, and was compared with all that was *held*:
    every sector after the first was pinned at its seed basis."""
    _pretend_node(monkeypatch, 4900 * MIB, 2500 * MIB)
    memory = settle_memory_limit()
    assert _admitted(memory, monkeypatch) > 4032
    # The next sector, with nothing free any more. Little was left when the limit was settled for this one.
    _pretend_node(monkeypatch, 0, 8192 * MIB)
    memory = settle_memory_limit()
    assert _admitted(memory, monkeypatch) == 12  # a tenth, to swap


# --- the expansions ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("cap", [None, 400], ids=["auto", "user"])
def test_the_expansions_of_a_sector_share_one_limit_and_one_record_of_their_prices(comm, cap, monkeypatch):
    """Each has few cycles of its own to go by. Another sector is another operator, and gets a record of its own."""
    records, real = [], CIPSISolver.expand

    def spy(self, *args, **kwargs):
        records[-1].append((kwargs.get("step_prices"), kwargs.get("memory")))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(CIPSISolver, "expand", spy)
    _h, h_op, impurity, baths = cubic_d_shell(n_bath_sets=1)
    policy, _ = cap_policy.resolve_cap_policy(cap, 20, comm, log="never")
    for _ in range(2):
        records.append([])
        sectors.solve_sector(
            h_op, impurity, baths, {0: 8}, tau=0, chain_restrict=False, dense_cutoff=1000, manifold=Within(1e-3),
            comm=comm, verbose=False, truncation_threshold=policy,
        )  # fmt: skip
    assert min(map(len, records)) > 2, "the classes and the thermal window"
    first, second = ({id(prices) for prices, _memory in of_sector} for of_sector in records)
    assert isinstance(records[0][0][0], StepPrices) and len(first) == len(second) == 1 and first != second
    limits = [memory for of_sector in records for _prices, memory in of_sector]
    assert all(memory.limit == policy.memory.limit for memory in limits)
    assert all(memory.enforced == (cap is None) for memory in limits)


@pytest.mark.mpi
@pytest.mark.parametrize("cap, enforced", [(float("inf"), True), (10**6, False)], ids=["no cap", "the user's cap"])
def test_a_sector_solve_given_a_plain_number_settles_a_limit_of_its_own(cap, enforced, monkeypatch, settled):
    seen, real = [], CIPSISolver.expand

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("memory"))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(CIPSISolver, "expand", spy)
    _h, h_op, impurity, baths = cubic_d_shell(n_bath_sets=1)
    sectors.solve_sector(
        h_op, impurity, baths, {0: 9}, tau=0, chain_restrict=False, dense_cutoff=1000, manifold=Within(1e-3),
        comm=MPI.COMM_WORLD, verbose=False, truncation_threshold=cap,
    )  # fmt: skip
    assert len(settled) == 1 and seen and all(memory is seen[0] for memory in seen)
    assert seen[0].enforced == enforced and seen[0].watched


# --- the ensemble -----------------------------------------------------------------------------------------------------


class _StopAtRefine(Exception):
    pass


def test_the_production_solve_starts_from_the_resolved_cap_policy(monkeypatch):
    """The walk keeps no basis, so there is no lowered cap to inherit: the thermal solve is handed the
    resolved policy the walk announced, and builds its own basis (and its own guard) from it."""
    policy = cap_policy.CapPolicy(gs=50_000, gf=50_000, from_memory=True)
    winner = sector_search.SectorRecord({0: 1}, -1.0, 0.0, True, False, None)
    search = sector_search.SectorSearch({0: 1}, -1.0, None, policy, solved=(winner,))
    monkeypatch.setattr(gs_ensemble, "find_ground_state_sector", lambda *a, **k: search)
    seen = {}

    def fake_solve_sector(model, N0, manifold, **kwargs):
        seen.update(truncation_threshold=model.truncation_threshold, manifold=manifold)
        raise _StopAtRefine

    monkeypatch.setattr(gs_ensemble, "solve_sector", fake_solve_sector)
    with pytest.raises(_StopAtRefine):
        sectors.solve_charge_sector_ensemble(
            None,
            {0: [[0, 1]]},
            ({0: [[2, 3]]}, {0: [[]]}),
            {0: 1},
            mixed_valence=False,
            visitor=None,
            tau=0.01,
            slaterWeightMin=0,
        )
    assert seen["truncation_threshold"] is policy
    assert seen["manifold"] == Within.thermal(0.01)


def test_a_walk_that_memory_held_is_not_reported_memory_bound_after_the_refinement():
    """The refinement restarts from the resolved cap, so the walk's memory verdict no longer
    describes the ground state: carrying it would raise a false gs_memory warning and a spurious
    double-counting refusal. The cap verdict and the walk's own flag are kept."""
    walk = {"cap_hit": True, "memory_bound": True, "retained": 120}
    report = gs_ensemble.refined_truncation_report(SimpleNamespace(truncation_report=None), walk)
    assert report["memory_bound"] is False and report["walk_memory_bound"] is True
    assert report["cap_hit"] is True
    refined = {"cap_hit": True, "memory_bound": True}
    assert gs_ensemble.refined_truncation_report(SimpleNamespace(truncation_report=refined), walk) is refined
