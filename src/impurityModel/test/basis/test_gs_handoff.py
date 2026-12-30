"""B2: the occupation walk certifies a sector once, for the thermal window, and the thermal solve takes it.

UO2 (2026-12) certified its winning sector twice -- once in the walk, once more from the seed for the thermal
window -- bit-identically, 208 s each time. The walk now certifies every sector for the window and files the
certificate in a per-call :class:`GsHandoff`; the thermal solve of the same sector, shift and operator takes it.
"""

import numpy as np
import pytest

from impurityModel.ed import sector_solver, solver_trace
from impurityModel.ed.sector_solver import GsHandoff, WindowCertificate
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.ground_state import solve_ground_state
from impurityModel.test.symmetry.test_sector_certify import BATH_STATES, IMPURITY_ORBITALS, _hamiltonian


def _ground_state(comm):
    """A sector of several symmetry classes, certified in the walk and solved for a window that holds two."""
    return solve_ground_state(
        _hamiltonian(), IMPURITY_ORBITALS, BATH_STATES, {0: 2}, tau=1e-3, slaterWeightMin=0, comm=comm,
        verbose=0, de2_min=0, e_pt2_tol=1e-12, use_hf_seed=False,
    )  # fmt: skip


def _without_handoff(monkeypatch):
    # Every rank refuses alike, so the collective agreement in `take` is not needed.
    monkeypatch.setattr(GsHandoff, "take", lambda self, *a, **k: None)


@pytest.mark.parametrize("comm", COMMS)
def test_the_winner_is_certified_once_and_its_thermal_states_are_unchanged(comm, monkeypatch):
    with solver_trace.tracing() as trace:
        gs = _ground_state(comm)
    assert trace.count("certificate_reused") == 1
    expanded = trace.count("class_expand")
    assert expanded > 0
    with monkeypatch.context() as m:
        _without_handoff(m)
        with solver_trace.tracing() as fresh:
            again = _ground_state(comm)
    assert fresh.count("certificate_reused") == 0
    # The fresh path certifies the winner a second time; the handoff saves exactly those expansions.
    assert fresh.count("class_expand") > expanded
    np.testing.assert_allclose(np.sort(np.real(gs.es)), np.sort(np.real(again.es)), atol=1e-10)
    assert gs.psis.width == again.psis.width


@pytest.mark.parametrize("comm", COMMS)
def test_nothing_outlives_the_call(comm, monkeypatch):
    made = []
    real = GsHandoff.__init__

    def recording(self, window):
        real(self, window)
        made.append(self)

    monkeypatch.setattr(GsHandoff, "__init__", recording)
    _ground_state(comm)
    assert made and all(len(h) == 0 for h in made)


class _Kept(list):
    pass


class _NoRows:
    def keys(self):
        return []


def test_a_certificate_is_handed_only_to_the_same_operator_shift_and_window():
    h, other = object(), object()
    cert = WindowCertificate(psis=None, verdicts=[], kept=_Kept(), window=0.5)
    for shift, op, window, expected in (
        (0.0, h, 0.5, cert),
        (0.1, h, 0.5, None),  # another double-counting shift
        (0.0, other, 0.5, None),  # another operator (the next DMFT iteration)
        (0.0, h, 0.6, None),  # another window
    ):
        handoff = GsHandoff(0.5)
        handoff.put(("key",), 0.0, h, cert)
        assert handoff.take(("key",), shift, op, window, None) is expected


def test_only_the_sectors_inside_the_window_keep_their_certificates():
    handoff = GsHandoff(0.5)
    for total in (1, 2, 3):
        handoff.put((total, 99), 0.0, None, WindowCertificate(None, [], _Kept(), 0.5))
    handoff.keep_only({2})
    assert len(handoff) == 1 and handoff.take((2, 99), 0.0, None, 0.5, None) is not None


def test_the_window_solve_skips_the_class_expansions_with_a_certificate(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("certify_sector ran although a certificate was given")

    monkeypatch.setattr(sector_solver, "certify_sector", forbidden)
    stop = RuntimeError("past the class expansions")

    def stop_here(*a, **k):
        raise stop

    monkeypatch.setattr(sector_solver, "_thermal_union", stop_here)

    class _Basis:
        comm = None
        truncation_threshold = np.inf
        num_spin_orbitals = 6
        local_basis = ()

        def clone(self, **_):
            return self

    plan = type("P", (), {"labels": {b"\x00": (0, (0,))}})()
    verdict = type("V", (), {"stopped_early": False, "energy": -1.0, "residual_pt2": 0.0})()
    cert = WindowCertificate(psis=_NoRows(), verdicts=[verdict], kept=_Kept(), window=1.0)
    from impurityModel.ed.eigensolvers import Within

    with pytest.raises(RuntimeError, match="past the class expansions"):
        sector_solver.solve_certified(
            None, _Basis(), plan, Within(1.0), expand_kwargs={}, dense_cutoff=1, slater_weight_min=0,
            certificate=cert,
        )  # fmt: skip


@pytest.mark.mpi
@pytest.mark.parametrize("comm", COMMS)
def test_every_mixed_valence_member_takes_the_walks_certificate(comm, monkeypatch):
    """Each member of a charge-sector ensemble is solved from the certificate the walk filed for its sector."""
    from impurityModel.ed import gs_ensemble
    from impurityModel.test.support.gs_oracle import pinned_model

    h_op, imp, bath, N0, *_ = pinned_model(20261016, 10)  # three members: N_imp = 0, 1, 2

    class Keep:
        def visit(self, member, state):
            return member.total, np.sort(np.real(state.es))

    def run():
        with solver_trace.tracing() as trace:
            result = gs_ensemble.solve_charge_sector_ensemble(
                h_op, imp, bath, N0, mixed_valence=True, visitor=Keep(), slaterWeightMin=1e-12,
                truncation_threshold=np.inf, verbose=False, comm=comm, tau=0.15,
            )  # fmt: skip
        return result.visited, trace

    visited, trace = run()
    assert [t for t, _ in visited] == [0, 1, 2]
    assert trace.count("certificate_reused") == len(visited)
    with monkeypatch.context() as m:
        _without_handoff(m)
        fresh_visited, fresh = run()
    assert fresh.count("certificate_reused") == 0
    assert fresh.count("class_expand") > trace.count("class_expand")
    for (total, es), (fresh_total, fresh_es) in zip(visited, fresh_visited):
        assert total == fresh_total
        np.testing.assert_allclose(es, fresh_es, atol=1e-10)
