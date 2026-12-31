"""``gf_recurrence``: the Green's-function recurrence on a discovered-key matrix, against the exact resolvent on the
14-orbital chain of the support-freeze tests, on one rank and on all of them."""

import itertools

import numpy as np
import pytest

from impurityModel.ed.basis_transcription import build_dense_matrix
from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.gf_convergence import EXHAUSTED_VECTORS_OVER_P
from impurityModel.ed.gf_recurrence import block_Green
from impurityModel.ed.greens_function import calc_G
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState
from impurityModel.test.gf.test_gf_support_freeze import _exact_sector_g, _g
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.gf_chain_fixtures import _basis, _det, chain_operator, exact_chain_g, run_chain
from impurityModel.test.support.testtol import ORACLE_GF_TOL, solver_atol

#: Two recurrences that both stop at ``ORACLE_GF_TOL`` (``run_chain``) are each 1e-9 to 6e-9 from the exact resolvent,
#: and rounding decides at which block they stop; so they agree to a few times that tolerance, not to it.
STOPPED_ATOL = solver_atol(ORACLE_GF_TOL)


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("kw", [{}, {"reort": True}, {"cap": 10**9}, {"slater_min": 1e-4}])
def test_uncapped_it_is_the_exact_resolvent(comm, kw):
    np.testing.assert_allclose(_g(run_chain(comm, **kw)), _exact_sector_g(seed=3), atol=1e-6)


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("cap", [2500, 900])
@pytest.mark.parametrize("reort", [None, True])
def test_capped_it_is_the_exact_resolvent_on_what_it_kept(comm, cap, reort):
    run = run_chain(comm, cap=cap, reort=reort)
    keys = run[3]["proxy"].retained_keys()
    keys = keys if comm is None else [k for part in comm.allgather(keys) for k in part]
    assert run[3]["cap_hit"] and len(keys) == cap
    np.testing.assert_allclose(_g(run), exact_chain_g(keys), atol=1e-6)


@pytest.mark.parametrize("comm", COMMS)
def test_two_runs_agree_bit_for_bit(comm):
    one = run_chain(comm, cap=2500)
    two = run_chain(comm, cap=2500)
    assert np.array_equal(one[0], two[0]) and np.array_equal(one[1], two[1])


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("kw", [{"cap": 2500}, {"cap": 10**9, "slater_min": 1e-3}, {"cap": 10**9, "pt2_tol": 1e-3}])
def test_growing_by_the_operator_gives_the_same_green_function(comm, kw, monkeypatch):
    """``MATVEC_APPLY_PLAN``: the products of the growing basis computed from the operator, not the stored columns."""
    from impurityModel.ed import stage_timer

    monkeypatch.setattr(stage_timer, "_PROF", True)
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "0")
    ref = run_chain(comm, **kw)
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")
    stage_timer._STAGES.clear()
    got = run_chain(comm, **kw)
    stages = {name: calls for name, (_sec, calls, _rss) in stage_timer._STAGES.items()}
    assert stages["split_sum"] >= stages["matvec_all"] > 0 and "scatter_all" not in stages
    # One plan for each basis; the last one is final once the cap has cut it, and may see no such product.
    assert 0 < stages["split_plan"] <= stages["matvec_all"] + got[3]["cap_hit"]
    np.testing.assert_allclose(_g(got), _g(ref), atol=STOPPED_ATOL)
    assert got[3]["retained_size"] == ref[3]["retained_size"] and got[3]["cap_hit"] == ref[3]["cap_hit"]


@pytest.mark.parametrize("comm", COMMS)
def test_the_stage_table_names_the_recurrences_stages(comm, monkeypatch):
    """``IMPMOD_MATVEC_PROF`` stage names are read by the measurement harness, so they are pinned."""
    from impurityModel.ed import stage_timer

    monkeypatch.setattr(stage_timer, "_PROF", True)
    stage_timer._STAGES.clear()
    run_chain(comm, cap=2500)
    assert {"apply", "step_dense", "tsqr", "split_sum", "build_columns"} <= set(stage_timer._STAGES)
    assert all(calls > 0 and sec >= 0.0 for sec, calls, _rss in stage_timer._STAGES.values())


@pytest.mark.parametrize("seed", range(8))
def test_a_recurrence_that_fills_the_space_is_exact_not_truncated(seed):
    """A final basis whose block columns span the whole operator has H's own Krylov space: its continued
    fraction is exact. At reort off the last residual is rounding noise that falls either side of the breakdown
    floor, so about a quarter of these runs used to leave on ``"max_iter"`` and warn "did not reach the tolerance"
    (the 7-determinant addition unit of the NiO 5-bath run). Swept over random operators because which side a
    given matrix lands on depends on the build's rounding (release -ffast-math, debug, ASan)."""
    from impurityModel.ed.gf_primitives import SupportDecisions
    from impurityModel.ed.gf_recurrence import DiscoveredSupport, block_lanczos_discovered
    from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, SlaterDeterminant

    rng = np.random.default_rng(seed)
    n = 7
    for _ in range(25):
        h = np.diag(-38.0 + 0.3 * rng.standard_normal(n))
        for i in range(n - 1):
            h[i, i + 1] = h[i + 1, i] = 0.05 * rng.standard_normal()
        h[0, n - 1] = h[n - 1, 0] = 0.03
        # One particle on n sites: the matrix above is the operator itself.
        op = ManyBodyOperator({((i, "c"), (j, "a")): h[i, j] for i in range(n) for j in range(n) if h[i, j]})
        matrix = DistributedSparseMatrix(op, 1, None, keep_frontier=False, window=None)
        matrix.admit_keys([SlaterDeterminant.from_bytes(bytes([1 << (7 - i)])) for i in range(n)])
        matrix.build_columns()
        decisions = SupportDecisions(None, n, n)
        assert decisions.frozen
        x = np.zeros((n, 1), dtype=complex)
        x[0, 0] = 1.0
        alphas, betas, widths, status, _x = block_lanczos_discovered(
            matrix, DiscoveredSupport(matrix, decisions), x, lambda *a, **k: False
        )
        # Not provably exact, so it ends either on the breakdown floor or on the vector backstop; never "max_iter".
        assert status in ("invariant_subspace", "exhausted")
        assert n <= sum(widths) <= EXHAUSTED_VECTORS_OVER_P * n + 2
        t = np.diag(alphas[:n, 0, 0].real)
        t += np.diag(abs(betas[: n - 1, 0, 0]), 1) + np.diag(abs(betas[: n - 1, 0, 0]), -1)
        assert np.allclose(np.linalg.eigvalsh(t), np.linalg.eigvalsh(h), atol=1e-9)


def test_krylov_exhausted_is_the_one_predicate():
    from impurityModel.ed.gf_convergence import krylov_exhausted

    n = 1000
    assert not krylov_exhausted(int(EXHAUSTED_VECTORS_OVER_P * n) - 1, n)
    assert krylov_exhausted(int(EXHAUSTED_VECTORS_OVER_P * n), n)
    assert not krylov_exhausted(10**9, 0), "an unknown or empty P never reports exhaustion"


@pytest.mark.parametrize("comm", COMMS)
def test_a_frozen_unreorthogonalized_run_that_cannot_converge_ends_exhausted(comm, monkeypatch):
    """Frozen P, reort off, a monitor that never says yes: the run stops once its vectors are spent, with the
    ``exhausted`` status -- not relabelled ``invariant_subspace`` (which claims an exact fraction)."""
    from impurityModel.ed import gf_convergence, gf_recurrence

    monkeypatch.setattr(gf_convergence, "EXHAUSTED_VECTORS_OVER_P", 1.5)  # well before the divergence guard

    def never(delta, slater_weight_min, eval_meshes=None):
        return (lambda *a, **k: False), [False], 1e-9, [None]

    monkeypatch.setattr(gf_recurrence, "_make_gf_convergence_monitor", never)
    _alphas, _betas, _r, info = run_chain(comm, cap=2500)
    assert info["cap_hit"], "premise: the support is frozen by the cap"
    assert info["status"] == "exhausted"
    n_p = info["retained_size"]
    # Counted from the freeze, plus the blocks built before it (the support was still growing; ~2% here), the one block
    # of lag and the last block.
    assert 1.5 * n_p <= info["n_vectors"] <= 1.6 * n_p + 4, (info["n_vectors"], n_p)


@pytest.mark.parametrize("closed", (True, False))
@pytest.mark.parametrize("width", (2, 5))
def test_a_recurrence_without_full_reorthogonalization_may_make_more_vectors_than_determinants(
    width, closed, monkeypatch
):
    """A sharp spectrum on a support that is not reorthogonalized: some of the first ``|P|`` vectors are copies, so the
    recurrence needs more of them. Stopped at ``|P|`` it was off by 30-44 % here. Not ``closed``: ``H`` also reaches
    determinants outside the seeds', with amplitudes below the cutoff, so the support neither closes nor grows."""
    from impurityModel.ed import gf_convergence

    monkeypatch.setattr(gf_convergence, "GF_FULL_REORT_MAX", 0)
    delta, w, op, cutoff = 0.01, np.linspace(-12.0, 12.0, 121), chain_operator(10), 0.0
    if not closed:
        op = op + ManyBodyOperator({((9, "c"), (10, "a")): 1e-9, ((10, "c"), (9, "a")): 1e-9})
        cutoff = 1e-7
    basis = _basis([_det(list(c)) for c in itertools.combinations(range(10), 5)], None, n_orb=11)
    dets = list(basis.local_basis)
    v = np.random.default_rng(3).normal(size=(len(dets), width))
    seeds = [ManyBodyState({d: complex(a) for d, a in zip(dets, column)}) for column in v.T]
    e, u = np.linalg.eigh(build_dense_matrix(basis, op).real)
    uv = u.T @ v
    exact = np.einsum("ki,wk,kj->wij", uv, 1.0 / (w[:, None] + 1j * delta - e[None, :]), uv)
    info, cap_info = {}, {}
    alphas, betas, r = block_Green(
        op,
        seeds,
        basis,
        delta,
        verbose=False,
        info=info,
        cap_info=cap_info,
        eval_meshes=[w + 1j * delta],
        slaterWeightMin=cutoff,
    )
    assert cap_info["closed"] == closed and cap_info["retained_size"] == len(dets), cap_info
    assert info["converged"] and cap_info["n_vectors"] > 1.2 * len(dets), (info, cap_info["n_vectors"])
    np.testing.assert_allclose(calc_G(alphas, betas, r, w, 0.0, delta), exact, atol=1e-6 * abs(exact).max())


@pytest.mark.parametrize("comm", COMMS)
def test_a_plateau_verdict_reaches_info_status(comm, monkeypatch):
    """A monitor that ends the run on a plateau (verdict True, ``plateau_hit`` set, flag set) is reported as
    ``status == "plateau"`` with ``converged`` True -- not relabelled ``converged`` on the way through
    ``cap_info`` and ``gf_engine``, and not ``exhausted``."""
    from impurityModel.ed import gf_recurrence

    monkeypatch.setattr(gf_recurrence, "_make_gf_convergence_monitor", _plateau_monitor_factory)
    _alphas, _betas, _r, info = run_chain(comm, cap=2500)
    assert info["status"] == "plateau"


def _plateau_monitor_factory(delta, slater_weight_min, eval_meshes=None):
    hit, flag = [False], [False]

    def conv(alphas, betas, *a, **k):
        if len(alphas) >= 40:
            hit[0] = flag[0] = True
        return hit[0]

    conv.plateau_hit = hit
    conv.arm_plateau = lambda: None
    return conv, flag, 1e-9, [None]
