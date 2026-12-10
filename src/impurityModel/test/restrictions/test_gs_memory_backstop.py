"""D1: the ground state's cap and its RSS guard price one memory sample, and the guard sits above the cap.

UO2 (2026-12): the auto cap was sized so the model's growth fits ``safety * available`` on top of what is
resident, while the guard compared the whole RSS against ``safety * (available + resident)`` -- about half the
growth room. Every class tripped it, and the selection guard rewrote the auto cap from 258k to 170k, so the
degenerate members ended at unequal sizes. The guard is now the sample's backstop, ``resident + (1 + safety)/2 *
available``: above every basis the cap model sized as fitting.
"""

from types import SimpleNamespace

import pytest

from impurityModel.ed import groundstate
from impurityModel.ed import memory_estimate as me

GIB = 2**30
N_SPIN_ORBITALS = 44  # UO2: 14 f + 30 bath


@pytest.fixture(autouse=True)
def _no_inherited_knob(monkeypatch):
    monkeypatch.delenv("GS_MEMORY_BUDGET_SAFETY", raising=False)


def _forbid(monkeypatch, *names):
    def forbidden(*a, **k):
        raise AssertionError("re-sampled memory although the policy carries a sample")

    for name in names:
        monkeypatch.setattr(me, name, forbidden)
        if hasattr(groundstate, name):
            monkeypatch.setattr(groundstate, name, forbidden)


@pytest.mark.parametrize("resident_gib", [0.0, 0.75, 3.0])
@pytest.mark.parametrize("safety", [0.3, 0.5, 0.8])
def test_the_guard_sits_above_every_basis_the_cap_model_sized_as_fitting(safety, resident_gib):
    budget = me.MemoryBudget(available=1.3 * GIB, resident=resident_gib * GIB, safety=safety)
    cap = me.suggest_gs_truncation_threshold(N_SPIN_ORBITALS, safety=safety, available=budget.available)
    # What the model lets the ground state grow to at its own cap, on top of what is resident.
    peak = budget.resident + me.estimate_gs_peak_bytes(cap, N_SPIN_ORBITALS, block_width=me.resolve_gs_block_width())
    assert peak <= budget.resident + budget.growth * (1 + 1e-9)
    policy = me.CapPolicy(gs=cap, budget=budget)
    backstop = groundstate.expand_memory_budget(None, policy)
    assert backstop >= peak
    # ... and below everything there is: the kernel's limit.
    assert backstop < budget.resident + budget.available


def test_the_old_ceiling_cuts_into_the_models_growth_room():
    """The defect this replaces, pinned: with anything resident, the old ceiling is below the model's peak."""
    budget = me.MemoryBudget(available=1.3 * GIB, resident=0.75 * GIB, safety=0.5)
    old = me.absolute_rss_budget(0.5, budget.available, budget.resident)
    assert old < budget.resident + budget.growth <= budget.backstop()


def test_the_guard_reads_the_policys_sample_and_does_not_sample_again(monkeypatch):
    budget = me.MemoryBudget(available=2.0 * GIB, resident=1.0 * GIB)
    _forbid(monkeypatch, "available_bytes_per_rank", "resident_bytes_per_rank")
    assert groundstate.expand_memory_budget(None, me.CapPolicy(gs=1000, budget=budget)) == int(budget.backstop())


def test_a_zero_safety_still_disables_the_guard(monkeypatch):
    monkeypatch.setenv("GS_MEMORY_BUDGET_SAFETY", "0")
    budget = me.MemoryBudget(available=2.0 * GIB, resident=1.0 * GIB)
    assert groundstate.expand_memory_budget(None, me.CapPolicy(gs=1000, budget=budget)) is None


def test_an_unset_knob_keeps_the_backstop_at_the_caps_own_safety(monkeypatch):
    monkeypatch.delenv("GS_MEMORY_BUDGET_SAFETY", raising=False)
    budget = me.MemoryBudget(available=2.0 * GIB, resident=1.0 * GIB, safety=0.8)
    assert groundstate.expand_memory_budget(None, me.CapPolicy(gs=1000, budget=budget)) == int(budget.backstop())


def test_a_set_knob_gives_its_documented_share_from_the_same_sample(monkeypatch):
    """Set, the knob is the guard a user (or the DC tests, at 1e-9) asked for: ``knob * (available + resident)``."""
    budget = me.MemoryBudget(available=2.0 * GIB, resident=1.0 * GIB, safety=0.8)
    _forbid(monkeypatch, "available_bytes_per_rank", "resident_bytes_per_rank")
    for knob in ("0.2", "1e-9", "0.9"):
        monkeypatch.setenv("GS_MEMORY_BUDGET_SAFETY", knob)
        assert groundstate.expand_memory_budget(None, me.CapPolicy(gs=1000, budget=budget)) == int(
            me.absolute_rss_budget(float(knob), budget.available, budget.resident)
        )


def test_the_cap_is_sized_from_the_sample_it_carries(monkeypatch):
    sampled = []
    real = me.sample_memory_budget

    def counted(comm, safety=me.DEFAULT_MEMORY_SAFETY):
        sampled.append(1)
        return real(comm, safety)

    monkeypatch.setattr(me, "sample_memory_budget", counted)
    policy, _ = me.resolve_cap_policy(None, N_SPIN_ORBITALS, log="never")
    assert sampled == [1] and policy.budget is not None
    assert policy.gs == me.suggest_gs_truncation_threshold(N_SPIN_ORBITALS, available=policy.budget.available)
    # Passed down resolved, it keeps its sample.
    again, _ = me.resolve_cap_policy(policy, N_SPIN_ORBITALS, log="never")
    assert sampled == [1] and again.budget is policy.budget and again == policy


def test_a_double_counting_context_carries_its_sample_into_every_sector_solve():
    from impurityModel.ed.dc_sector_context import _ctx_cap_policy

    budget = me.MemoryBudget(available=2.0 * GIB, resident=1.0 * GIB)
    ctx = SimpleNamespace(truncation_threshold=5000, cap_from_memory=True, memory_budget=budget)
    assert _ctx_cap_policy(ctx).budget is budget
