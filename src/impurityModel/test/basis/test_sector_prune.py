"""Sector pruning (``GS_SECTOR_PRUNE``): the occupation walk stops a trial sector after its ranking pass when no class
of it can come within the thermal window of the lowest energy found so far."""

from types import SimpleNamespace

import numpy as np
import pytest

from impurityModel.ed import groundstate, sector_certify
from impurityModel.ed.groundstate import SectorRecord, find_ground_state_sector, sector_key
from impurityModel.ed.sector_certify import (
    CertificationJob,
    CertificationPlan,
    ClassVerdict,
    certify_sector,
    sector_lower_bound,
)
from impurityModel.ed.sector_ensemble import plan_ensemble
from impurityModel.test.basis.test_walk_returns_its_winner import _model
from impurityModel.test.support.comms import COMMS


def _capped(job, energy, tail):
    return ClassVerdict(job, energy, 100, tail, False, False, ranked=True, lower=energy - tail, ranking_cap=100)


def _fake_sector(monkeypatch):
    """Three classes: two ranked at the cap (bounds -1.02 and -0.95), one converged at -0.9."""
    jobs = [CertificationJob(None, (k,), None, 1) for k in range(3)]
    plan = CertificationPlan(jobs, {}, [], False, {})
    calls = []

    def fake_expand_job(h_op, basis, plan, job, finished, *args, rank=False, keys=None, window=None, **_):
        k = jobs.index(job)
        calls.append((k, rank))
        if rank:
            verdict = [_capped(job, -1.0, 0.02), _capped(job, -0.94, 0.01), ClassVerdict(job, -0.9, 30, 0.0, 0, 0)][k]
        else:
            verdict = ClassVerdict(job, -1.01, 200, 0.0, False, False)
        solver = SimpleNamespace(convergence_report={"residual_pt2": 0.0, "converged": True})
        basis_k = SimpleNamespace(packed_keys=lambda: [], weighted_restrictions=None)
        return verdict, np.array([verdict.energy]), None, basis_k, solver

    monkeypatch.setattr(sector_certify, "_expand_job", fake_expand_job)
    basis = SimpleNamespace(is_distributed=False, comm=None, weighted_restrictions=None, truncation_threshold=1000)
    h_op = SimpleNamespace(set_weighted_restrictions=lambda w: None)

    def run(prune_above):
        calls.clear()
        out = certify_sector(
            h_op, basis, plan, expand_kwargs={}, dense_cutoff=1000, slater_weight_min=0, ranking_cap=100,
            prune_above=prune_above,
        )  # fmt: skip
        return out, list(calls)

    return run


def test_a_sector_whose_lowest_class_bound_is_above_the_line_skips_pass_2_and_reports_the_bound(monkeypatch):
    run = _fake_sector(monkeypatch)
    (es, _psis, _basis, solver, verdicts), calls = run(prune_above=-1.1)
    assert all(ranking for _k, ranking in calls), calls  # no pass 2
    bound = sector_lower_bound(verdicts)
    assert bound == pytest.approx(-1.02 - sector_certify.EXPANSION_ENERGY_FLOOR)
    report = solver.convergence_report
    assert report["pruned"] and report["converged"] is False
    assert float(np.min(es)) - report["residual_pt2"] == pytest.approx(bound)


def test_a_sector_that_can_reach_the_line_is_solved_as_without_pruning(monkeypatch):
    run = _fake_sector(monkeypatch)
    (_es, _p, _b, solver, verdicts), calls = run(prune_above=-1.0)
    (_es0, _p0, _b0, _solver0, verdicts0), calls0 = run(prune_above=None)
    assert calls == calls0 and any(not ranking for _k, ranking in calls)
    assert repr(verdicts) == repr(verdicts0)  # n_imp is nan, which no == holds
    assert not (solver.convergence_report or {}).get("pruned")


def _walk(comm, prune_window, monkeypatch=None):
    h_op, impurity_orbitals, bath_states = _model()
    return find_ground_state_sector(
        h_op, impurity_orbitals, bath_states, {0: 1, 1: 1}, dense_cutoff=1, comm=comm, verbose=False,
        truncation_threshold=np.inf, slaterWeightMin=1e-12, prune_window=prune_window,
    )  # fmt: skip


@pytest.mark.parametrize("comm", COMMS)
def test_the_walk_prunes_the_far_sectors_and_keeps_its_winner(comm, monkeypatch):
    seen = {}
    real = groundstate.calc_energy

    def recording(h_op, impurity_orbitals, bath_states, N0, *args, **kwargs):
        out = real(h_op, impurity_orbitals, bath_states, N0, *args, **kwargs)
        seen[sector_key(N0)] = (kwargs.get("prune_above"), out)
        return out

    monkeypatch.setattr(groundstate, "calc_energy", recording)
    full = _walk(comm, None)
    assert all(prune is None and not out.pruned for prune, out in seen.values())
    seen.clear()
    pruned = _walk(comm, 1e-3)
    assert pruned.occupation == full.occupation and pruned.energy == pytest.approx(full.energy, abs=1e-10)
    losers = [out for key, (_prune, out) in seen.items() if key != sector_key(pruned.occupation)]
    assert losers and any(out.pruned for out in losers), seen
    for out in losers:
        # A pruned sector's bound is above the winner plus the window: it can neither win nor be a member.
        if out.pruned:
            assert out.energy - out.residual_pt2 > pruned.energy + 1e-3
    assert not seen[sector_key(pruned.occupation)][1].pruned


@pytest.mark.parametrize("comm", COMMS)
def test_a_neighbour_inside_the_window_is_never_pruned(comm):
    """A window wider than every gap: the walk solves every sector in full, as without pruning."""
    full = _walk(comm, None)
    wide = _walk(comm, 100.0)
    assert not any(r.pruned for r in wide.solved)
    assert [r.total for r in wide.solved] == [r.total for r in full.solved]
    assert [r.energy for r in wide.solved] == pytest.approx([r.energy for r in full.solved], abs=1e-10)


def test_the_ensemble_plan_refuses_a_pruned_sector_inside_its_window():
    winner = SectorRecord({0: 2}, -1.0, 0.0, True, False, None)
    pruned = SectorRecord({0: 3}, -0.99, 0.0, False, False, None, pruned=True)
    with pytest.raises(RuntimeError, match="pruned"):
        plan_ensemble([winner, pruned], tau=0.01)
    far = SectorRecord({0: 3}, -0.5, 0.01, False, False, None, pruned=True)
    assert [m.total for m in plan_ensemble([winner, far], tau=0.01).members] == [2]


def test_a_pruned_bound_on_the_window_edge_is_roundoff_not_a_disagreement():
    """``E - (E - bound)`` re-derives the bound only to roundoff; one ulp inside the line must not kill the run."""
    from impurityModel.ed.average import energy_cut

    winner = SectorRecord({0: 2}, -1.0, 0.0, True, False, None)
    bound = -1.0 + float(energy_cut(0.01))
    energy = bound + 0.37
    residual = energy - np.nextafter(bound, -np.inf)
    edge = SectorRecord({0: 3}, energy, residual, False, False, None, pruned=True)
    plan_ensemble([winner, edge], tau=0.01)


def test_the_sector_bound_of_a_capped_class_is_its_pt2_not_its_trajectory_tail():
    """UO2 N=1, 2026-12: pass 1 reached the cap in four cycles, the last drops did not decay, and the class tail
    was 0.37 Ry -- the sector, 127 mRy above the winner, was never pruned. Its PT2 at the cap was 1.1e-2."""
    job = CertificationJob(None, (0,), None, 1)
    v = ClassVerdict(
        job, -11.978, 32241, 0.37 + 1.1e-2, False, False, ranked=True, lower=-11.978 - 0.37, ranking_cap=32241,
        bound_source="ranking cap", cap_pt2=1.1e-2,
    )  # fmt: skip
    error = 1.1e-2 + sector_certify.EXPANSION_ENERGY_FLOOR  # the residual the class's error bar keeps
    assert sector_lower_bound([v]) == pytest.approx(-11.978 - 2 * 1.1e-2 - error)
    assert sector_lower_bound([v]) > -12.1057 + 1.4e-3  # pruned against the N=2 winner and the thermal window
