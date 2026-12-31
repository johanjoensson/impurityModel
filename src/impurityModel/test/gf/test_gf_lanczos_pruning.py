"""Pruned growth of a Green's-function unit (``pt2_tol``) is exact on what it keeps, and what it records.

The recurrence admits a determinant when its score says so, which may be steps after ``H`` first reached it, so the
growth pass is the Lanczos recurrence of no single operator. The recurrence therefore restarts from the seeds on the
final ``P`` (``gf_recurrence._needs_restart``). The oracle is the one of the freeze at a cap (``test_gf_truncation``):
the returned continued fraction equals the dense resolvent of ``H`` projected onto the retained set, whatever the
tolerance. Pinned too: the seeds' first H-shell is never pruned, the per-step admitted counts (``depth_histogram``) and
the kept first shell (``shell_mask``). What the rule scores is ``test_gf_pt2_growth``'s.
"""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import gf_growth_score, gf_recurrence
from impurityModel.ed.gf_convergence import _gf_eval_meshes
from impurityModel.ed.gf_solvers import block_Green_sparse
from impurityModel.ed.greens_function import calc_G
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.test.gf.test_gf_truncation import _redistribute_as_width1
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.gf_oracles import (
    DELTA,
    OMEGA,
    _dense_G_on,
    _n3_sector_dets,
    _seed_basis,
    _seeds,
    _siam_6,
)
from impurityModel.test.support.gf_switches import set_gf_switches

CLOSURE = 18


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    monkeypatch.setattr(gf_growth_score, "PT2_SCORE_EVERY", 1)


def _run(tau, cap=np.inf, reort=None, comm=None, slater=0.0, **kwargs):
    basis = _seed_basis(cap=cap, comm=comm)
    full = _seeds()
    seeds = _redistribute_as_width1(basis, full if comm is None or comm.rank == 0 else None, len(full))
    info = {}
    alphas, betas, r = block_Green_sparse(
        _siam_6(),
        seeds,
        basis,
        DELTA,
        reort=reort,
        verbose=kwargs.pop("verbose", False),
        cap_info=info,
        slaterWeightMin=slater,
        pt2_tol=tau,
        eval_meshes=_gf_eval_meshes(None, OMEGA, 0, DELTA, [0.0]),
        **kwargs,
    )
    z = OMEGA + 1j * DELTA
    return calc_G(alphas, betas, r, OMEGA, 0.0, DELTA), info, z


def _retained(info, comm=None):
    keys = info["proxy"].retained_keys()
    if comm is not None:
        keys = [k for part in comm.allgather(keys) for k in part]
    return sorted(set(keys))


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("reort", [None, True])
@pytest.mark.parametrize("tau", [0.5, 0.3, 0.1, 0.01])
def test_the_pruned_recurrence_is_the_exact_resolvent_of_PHP_on_what_it_kept(tau, reort, comm):
    G, info, z = _run(tau, reort=reort, comm=comm)
    np.testing.assert_allclose(G, _dense_G_on(_retained(info, comm), z), atol=1e-9)


@pytest.mark.parametrize("cap", [np.inf, 14])
@pytest.mark.parametrize("tau", [0.3, 0.01])
def test_without_the_restart_the_recurrence_is_not_exact_which_is_why_it_exists(monkeypatch, tau, cap):
    """Negative control: a row that the rule let in some steps after ``H`` reached it has ``P_m H q_k != P_{k+1} H
    q_k``. With 14 determinants the cap then freezes the support."""
    # Above GF_FULL_REORT_MAX, where only the restart can make it exact (a small support is solved exactly anyway).
    set_gf_switches(monkeypatch, full_reort_max=0)
    G, info, z = _run(tau, cap=cap)
    assert info["cap_hit"] == (cap == 14 and tau == 0.01)
    np.testing.assert_allclose(G, _dense_G_on(_retained(info), z), atol=1e-9)
    monkeypatch.setattr(gf_recurrence, "_needs_restart", lambda support, n_seed: False)
    G, info, z = _run(tau, cap=cap)
    assert np.max(np.abs(G - _dense_G_on(_retained(info), z))) > 1e-4


@pytest.mark.parametrize("comm", COMMS)
def test_a_vanishing_threshold_reaches_the_closure_and_the_exact_G(comm):
    G, info, z = _run(1e-12, comm=comm)
    assert len(_retained(info, comm)) == CLOSURE
    np.testing.assert_allclose(G, _dense_G_on(_n3_sector_dets(), z), atol=1e-9)


def test_a_large_threshold_really_prunes_and_changes_the_answer():
    """Guards against a vacuous oracle: pruning must drop determinants and move G."""
    G, info, z = _run(0.5)
    retained = _retained(info)
    assert len(retained) < CLOSURE
    assert np.max(np.abs(G - _dense_G_on(_n3_sector_dets(), z))) > 1e-6


def _first_shell():
    """The determinants that ``H`` reaches from the seeds in one step, and the seeds."""
    seeds = _seeds()
    shell = _siam_6().apply_block(ManyBodyState.from_states(seeds), 0.0).keys()
    seeds = {k for s in seeds for k in s.keys()}
    return set(shell) - seeds, seeds


@pytest.mark.parametrize("comm", COMMS)
def test_the_seeds_and_their_first_shell_are_never_pruned(comm):
    """What the first step admits is the first shell; with a tolerance near one it is nearly all there is."""
    _G, info, _z = _run(0.9, comm=comm)
    shell, seeds = _first_shell()
    support = info["proxy"]
    assert seeds | shell <= set(_retained(info, comm))
    kept = list(support.shell_mask.keys())
    assert {k for part in (comm.allgather(kept) if comm is not None else [kept]) for k in part} == shell
    counts = support.depth_histogram()
    assert counts[0] == len(shell) and min(counts) >= 0
    assert len(seeds) + sum(counts) == info["retained_size"] == support.retained_size == len(_retained(info, comm))


@pytest.mark.parametrize("comm", COMMS)
def test_the_k_over_p_ratio_is_reported_under_pruning_only(comm):
    assert _run(0.3, comm=comm)[1]["k_over_p"] > 1.0
    assert np.isnan(_run(None, comm=comm)[1]["k_over_p"])


def test_a_cap_still_binds_under_pruning():
    G, info, z = _run(1e-3, cap=10)
    assert info["cap_hit"] and info["retained_size"] <= 10
    np.testing.assert_allclose(G, _dense_G_on(_retained(info), z), atol=1e-9)


def test_off_by_default_leaves_the_unpruned_path_alone():
    for off in (None, 0.0):
        _G, info, _z = _run(off)
        assert not info["proxy"].prunes and len(_retained(info)) == CLOSURE


def test_the_memory_is_measured_once_per_admission_and_freezes_the_support(monkeypatch):
    """The measurement is collective and warns: the proxy must ask once per admission, not twice (which warned
    twice, and could fall through to plain cap admission if the second answer differed)."""
    from impurityModel.ed.gf_primitives import SupportPolicy

    proxy = SupportPolicy(_seed_basis(), 10**9)
    calls = []

    monkeypatch.setattr(proxy.decisions, "out_of_memory", lambda: calls.append(1) or True)
    block = ManyBodyState.from_states(_seeds())
    out = proxy._admit(block)
    assert len(calls) == 1
    assert proxy.frozen and proxy.memory_frozen
    assert len(out) == len(proxy.retained_mask)


# 0.3 and 0.4 are cutoffs at which this model's products have new rows below the cut.
@pytest.mark.mpi
@pytest.mark.parametrize(
    "tau, slater, cap", [(0.3, 0.0, np.inf), (0.01, 0.0, 14), (0.1, 0.3, np.inf), (0.1, 0.4, np.inf)]
)
def test_the_pruned_set_and_its_depths_do_not_depend_on_the_rank_count(tau, slater, cap):
    """The cuts are decided on allreduced scores: the kept set, the depth histogram and G are the serial run's at every
    rank count, and a second run at this rank count is bit-identical."""
    comm = MPI.COMM_WORLD
    G0, serial, _z = _run(tau, slater=slater, cap=cap)
    G1, info, _z = _run(tau, slater=slater, cap=cap, comm=comm)
    G2, _again, _z = _run(tau, slater=slater, cap=cap, comm=comm)
    assert _retained(info, comm) == _retained(serial)
    assert info["proxy"].depth_histogram() == serial["proxy"].depth_histogram()
    np.testing.assert_allclose(G1, G0, atol=1e-9)
    assert np.array_equal(G1, G2)


def test_a_pruned_growth_is_reported(capfd):
    _run(1e-3, verbose=True)
    assert "GF pruned growth" in capfd.readouterr().out


def test_a_unit_with_peak_shifts_reports_G_at_them_and_one_without_reports_nothing():
    from impurityModel.ed.gf_refinement import RefineSpec

    shifts = ((0.2 + 1j * DELTA, 1.0), (-0.3 + 1j * DELTA, 0.5))
    for refine, expect in ((RefineSpec(shifts=shifts), True), (None, False)):
        _G, info, _z = _run(0.05, refine=refine)
        if expect:
            peak = info["passes"]["peak_shifts"]
            assert peak["n_shifts"] == 2 and "tail_change" in peak  # short model: NaN, not an error
        else:
            assert "peak_shifts" not in info["passes"]


def test_a_freeze_ends_the_growth_at_the_freeze_and_G_is_bitwise_the_one_of_the_frozen_continuation(monkeypatch):
    """The restart on the final ``P`` discards the growth pass's frozen continuation, so growth stops at the freeze.
    The answer is the restart's, so it must not move by one bit against the run that continued to the end."""
    # Above GF_FULL_REORT_MAX (forced): a small frozen support leaves as "frozen_small" for the exact restart first.
    set_gf_switches(monkeypatch, full_reort_max=0)
    G, info, z = _run(0.01, cap=14)
    assert info["cap_hit"] and info["passes"]["growth_stop"] == "frozen"
    np.testing.assert_allclose(G, _dense_G_on(_retained(info), z), atol=1e-9)

    real = gf_recurrence.block_lanczos_discovered
    monkeypatch.setattr(
        gf_recurrence, "block_lanczos_discovered", lambda *a, **kw: real(*a, **{**kw, "stop_at_freeze": None})
    )
    G_ref, ref, _z = _run(0.01, cap=14)
    assert ref["passes"]["growth_stop"] != "frozen"
    assert ref["passes"]["growth_blocks"] > info["passes"]["growth_blocks"]
    assert _retained(ref) == _retained(info)
    np.testing.assert_array_equal(G, G_ref)


def test_a_freeze_stop_needs_the_restart_that_follows_it(monkeypatch):
    """Negative control: when no restart follows (``_needs_restart`` false), the growth must not stop at the freeze,
    since its own recurrence is then the answer."""
    set_gf_switches(monkeypatch, full_reort_max=0)  # else "frozen_small" ends it first, and the control is vacuous
    monkeypatch.setattr(gf_recurrence, "_needs_restart", lambda support, n_seed: False)
    _G, info, _z = _run(0.01, cap=14)
    assert info["cap_hit"] and info["passes"]["growth_stop"] != "frozen"


def test_the_unit_summary_says_the_growth_stopped_at_the_freeze():
    from impurityModel.ed.gf_units import _passes_text

    text = _passes_text({"growth_blocks": 3, "growth_seconds": 1.0, "growth_stop": "frozen", "restart_blocks": 9})
    assert "growth 3 blk/1.0 s (stopped when the basis froze)" in text
    assert "stopped" not in _passes_text({"growth_blocks": 3, "growth_seconds": 1.0, "growth_stop": "converged"})


def test_the_unit_summary_names_the_growth_rule():
    from impurityModel.ed.gf_units import _passes_text

    text = _passes_text(
        {"growth_blocks": 3, "growth_seconds": 1.0, "growth_rule": "second-order rule (gf_pt2_tol 5e-4)"}
    )
    assert text.endswith(", grown by the second-order rule (gf_pt2_tol 5e-4)")
