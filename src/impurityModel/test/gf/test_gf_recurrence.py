"""``gf_recurrence``: the Green's-function recurrence on a discovered-key matrix, against the ManyBodyState
kernel (``block_Green_sparse``) and the exact resolvent on the 14-orbital chain of the support-freeze tests.

Pinned: the continued fraction equals the sparse kernel's at every cap, with a cutoff, and with importance
pruning (where the sparse kernel bans and this loop does not, so only the unpruned-equivalent limit is compared);
the retained count equals the sparse kernel's where the rule is the same; two runs agree bit for bit; the result
is the same at every rank count.
"""

import functools

import numpy as np
import pytest

from impurityModel.ed import config
from impurityModel.ed.gf_recurrence import block_Green_discovered as _block_Green_discovered
from impurityModel.test.gf.test_gf_support_freeze import _exact_sector_g, _g
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.gf_chain_fixtures import run_chain
from impurityModel.test.support.testtol import ORACLE_GF_TOL, solver_atol

#: The recurrence with the discovered-key matrix (``"auto"`` takes the cheaper retained mode without a consumer).
block_Green_discovered = functools.partial(_block_Green_discovered, matrix_mode="discovered")

#: Two recurrences that both stop at ``ORACLE_GF_TOL`` (``run_chain``) are each 1e-9 to 6e-9 from the exact resolvent,
#: and rounding decides at which block they stop; so they agree to a few times that tolerance, not to it.
STOPPED_ATOL = solver_atol(ORACLE_GF_TOL)


@pytest.fixture(autouse=True)
def _hermetic_knobs(monkeypatch):
    for name in (
        "GF_SUPPORT_FREEZE",
        "APPLY_ROW_CHUNKS",
    ):
        monkeypatch.delenv(name, raising=False)


def _both(comm, **kw):
    sparse = run_chain(comm, **kw)
    matrix = run_chain(comm, kernel=block_Green_discovered, **kw)
    return sparse, matrix


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("cap", [10**9, 2500, 900])
def test_the_continued_fraction_equals_the_sparse_kernels(comm, cap):
    (a0, b0, r0, i0), (a1, b1, r1, i1) = _both(comm, cap=cap)
    np.testing.assert_allclose(_g((a1, b1, r1, i1)), _g((a0, b0, r0, i0)), atol=STOPPED_ATOL)
    assert i1["retained_size"] == i0["retained_size"]
    assert i1["cap_hit"] == i0["cap_hit"]
    assert i1["engine"] == "discovered"


@pytest.mark.parametrize("comm", COMMS)
def test_uncapped_it_is_the_exact_resolvent(comm):
    _s, (a1, b1, r1, i1) = _both(comm, cap=10**9)
    np.testing.assert_allclose(_g((a1, b1, r1, i1)), _exact_sector_g(seed=3), atol=1e-6)


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("swm", [1e-3, 1e-4])
def test_a_grown_unit_is_no_farther_from_the_exact_g_than_the_sparse_kernels(comm, swm):
    """At ``slaterWeightMin > 0`` this loop cuts only the frontier rows (the array kernel's semantics), where the
    sparse kernel also cuts the ``P`` rows and the next block, so the two differ by the cut amounts -- measured
    here against the exact resolvent, where this loop is the closer one."""
    sparse, matrix = _both(comm, slater_min=swm)
    exact = _exact_sector_g(seed=3)
    err_sparse = abs(_g(sparse) - exact).max()
    err_matrix = abs(_g(matrix) - exact).max()
    assert err_matrix <= 1.5 * err_sparse + 1e-9


@pytest.mark.parametrize("comm", COMMS)
def test_two_runs_agree_bit_for_bit(comm):
    one = run_chain(comm, kernel=block_Green_discovered, cap=2500)
    two = run_chain(comm, kernel=block_Green_discovered, cap=2500)
    assert np.array_equal(one[0], two[0]) and np.array_equal(one[1], two[1])


@pytest.mark.parametrize("comm", COMMS)
def test_full_reorthogonalization_equals_the_sparse_kernels(comm):
    (a0, b0, r0, i0), (a1, b1, r1, i1) = _both(comm, cap=10**9, reort=True)
    np.testing.assert_allclose(_g((a1, b1, r1, i1)), _g((a0, b0, r0, i0)), atol=1e-8)


@pytest.mark.parametrize("comm", COMMS)
def test_importance_pruning_without_the_ban_admits_at_least_what_the_banned_rule_does(comm, monkeypatch):
    """The sparse kernel bans every row a step did not admit; here a deferred row stays in the frontier and
    re-enters when a stronger path reaches it, so the retained set is a superset in size and G no farther from
    the exact one."""
    sparse, matrix = _both(comm, prune_tol=2e-2)
    exact = _exact_sector_g(seed=3)
    assert matrix[3]["retained_size"] >= sparse[3]["retained_size"]
    # Both errors are ~4e-8 (pruned, approximate); which rank owns which row reorders the sums and moves them by
    # ~10 % (measured under IMPURITYMODEL_ROUTING_HASH=orbital), so "no farther" is checked to 25 %, not 1e-9.
    assert abs(_g(matrix) - exact).max() <= 1.25 * abs(_g(sparse) - exact).max() + 1e-9


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("mode", ["retained", "none"])
@pytest.mark.parametrize("kw", [{"cap": 2500}, {"cap": 10**9}, {"cap": 10**9, "slater_min": 1e-3}])
def test_every_matvec_mode_gives_the_same_green_function(comm, mode, kw):
    """The three modes differ in how ``H q`` is formed, not in what it is: the matrix over every discovered key,
    the operator applied to the block (with the ``P H P`` matrix built at the freeze), or the operator applied
    every block."""
    ref = run_chain(comm, kernel=block_Green_discovered, matrix_mode="discovered", **kw)
    got = run_chain(comm, kernel=block_Green_discovered, matrix_mode=mode, **kw)
    np.testing.assert_allclose(_g(got), _g(ref), atol=1e-7)
    assert got[3]["engine"] == mode and ref[3]["engine"] == "discovered"
    assert got[3]["retained_size"] == ref[3]["retained_size"]
    assert got[3]["cap_hit"] == ref[3]["cap_hit"]
    assert got[3]["matrix"] is None


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("kw", [{"cap": 2500}, {"cap": 10**9, "slater_min": 1e-3}, {"cap": 10**9, "prune_tol": 2e-2}])
def test_growing_by_the_operator_gives_the_same_green_function(comm, kw, monkeypatch):
    """``MATVEC_APPLY_PLAN``: the products of the growing basis computed from the operator, not the stored columns."""
    from impurityModel.ed import stage_timer

    monkeypatch.setattr(stage_timer, "_PROF", True)
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "0")
    ref = run_chain(comm, kernel=block_Green_discovered, matrix_mode="discovered", **kw)
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")
    stage_timer._STAGES.clear()
    got = run_chain(comm, kernel=block_Green_discovered, matrix_mode="discovered", **kw)
    stages = {name: calls for name, (_sec, calls, _rss) in stage_timer._STAGES.items()}
    assert stages["split_sum"] >= stages["matvec_all"] > 0 and "scatter_all" not in stages
    # One plan for each basis; the last one is final once the cap has cut it, and may see no such product.
    assert 0 < stages["split_plan"] <= stages["matvec_all"] + got[3]["cap_hit"]
    np.testing.assert_allclose(_g(got), _g(ref), atol=STOPPED_ATOL)
    assert got[3]["retained_size"] == ref[3]["retained_size"] and got[3]["cap_hit"] == ref[3]["cap_hit"]


@pytest.mark.parametrize("comm", COMMS)
def test_block_green_sparse_runs_the_recurrence_on_a_matrix(comm, monkeypatch):
    """``block_Green_sparse`` is the recurrence: by default it prices the matvec mode (the retained mode without a
    consumer of the frontier rows), and ``set_gf_switches(matrix_mode=...)`` forces one."""
    from impurityModel.test.support.gf_switches import set_gf_switches

    routed = run_chain(comm, cap=2500)
    assert routed[3]["engine"] == "retained"
    direct = run_chain(comm, kernel=functools.partial(_block_Green_discovered, matrix_mode="retained"), cap=2500)
    assert np.array_equal(routed[0], direct[0]) and np.array_equal(routed[1], direct[1])
    set_gf_switches(monkeypatch, matrix_mode="discovered")
    assert run_chain(comm, cap=2500)[3]["engine"] == "discovered"


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("mode", ["discovered", "retained"])
def test_the_stage_table_names_the_recurrences_stages(comm, mode, monkeypatch):
    """``IMPMOD_MATVEC_PROF`` stage names are read by the measurement harness, so they are pinned."""
    from impurityModel.ed import stage_timer

    monkeypatch.setattr(stage_timer, "_PROF", True)
    stage_timer._STAGES.clear()
    run_chain(comm, kernel=block_Green_discovered, matrix_mode=mode, cap=2500)
    names = set(stage_timer._STAGES)
    assert {"apply", "step_dense", "tsqr"} <= names
    if mode == "discovered":
        assert "matvec_all" in names
    else:
        assert {"grow_apply", "grow_keys", "decide", "build_columns", "frozen_kernel"} <= names
    assert all(calls > 0 and sec >= 0.0 for sec, calls, _rss in stage_timer._STAGES.values())


@pytest.fixture
def pinned_rss(monkeypatch):
    """Hold the resident set still. The budget tests below derive a budget from the RSS one ``choose_matrix_mode``
    call reports and assert on a later call, which samples RSS again; the slack between the modes is a few KiB on
    this fixture, so any allocator drift in between flips the answer (it did, under ASan, whose heap only grows).
    ``choose_matrix_mode`` imports ``resident_set_bytes`` inside its body, so the source module is the one patched."""
    from impurityModel.ed import gf_recurrence, memory_estimate

    monkeypatch.setattr(memory_estimate, "resident_set_bytes", lambda: 10**9)
    monkeypatch.setattr(gf_recurrence, "resident_set_bytes", lambda: 10**9)


@pytest.mark.parametrize("comm", COMMS)
def test_the_mode_follows_the_memory_budget(comm, pinned_rss):
    """No budget: the matrix. A budget the matrix does not fit but the ``P H P`` matrix does: retained. Neither:
    the operator on every block. Replicated on every rank."""
    from impurityModel.ed.gf_recurrence import MATRIX_MEMORY_SAFETY, choose_matrix_mode
    from impurityModel.test.basis.test_sparse_matrix_build import _basis
    from impurityModel.test.support.gf_chain_fixtures import N_ORB, chain_operator, chain_seeds

    basis = _basis(sorted({d for s in chain_seeds() for d in s}), comm, n_orb=N_ORB)
    op = chain_operator()
    assert choose_matrix_mode(basis, op, 3000, 2, None) == "discovered"
    report = {}
    assert choose_matrix_mode(basis, op, 3000, 2, 10**12, report) == "discovered"
    scale = MATRIX_MEMORY_SAFETY / config.GF_CSR_MEMORY_SAFETY.get()
    rss = report["rss"]
    assert report["need_discovered"] > report["need_retained"]  # the matrix holds the frontier rows too
    # The retained matrix fits (rss + need_retained <= budget) while the discovered one, held to a smaller share
    # of the same budget, does not.
    budget = rss + report["need_retained"] * 1.01
    assert rss + report["need_discovered"] > budget * scale
    assert choose_matrix_mode(basis, op, 3000, 2, budget) == "retained"
    # Never "none" from the cap-priced estimate: the freeze re-prices against the real P and falls back there.
    assert choose_matrix_mode(basis, op, 3000, 2, 1) == "retained"
    # Without a consumer of the frontier rows the discovered matrix is never chosen: it costs more memory and a
    # slower frozen matvec for nothing.
    assert choose_matrix_mode(basis, op, 3000, 2, None, want_discovered=False) == "retained"
    assert choose_matrix_mode(basis, op, 3000, 2, 10**12, want_discovered=False) == "retained"
    assert choose_matrix_mode(basis, op, 3000, 2, 1, want_discovered=False) == "retained"
    if comm is not None:
        assert len(set(comm.allgather(choose_matrix_mode(basis, op, 3000, 2, budget)))) == 1


@pytest.mark.parametrize("comm", COMMS)
def test_the_scoring_accumulator_is_priced_and_a_unit_that_cannot_hold_it_runs_retained(comm, pinned_rss):
    from impurityModel.ed.gf_recurrence import MATRIX_MEMORY_SAFETY, REFINE_SKEW, choose_matrix_mode
    from impurityModel.test.basis.test_sparse_matrix_build import _basis
    from impurityModel.test.support.gf_chain_fixtures import N_ORB, chain_operator, chain_seeds

    basis = _basis(sorted({d for s in chain_seeds() for d in s}), comm, n_orb=N_ORB)
    op = chain_operator()
    plain, priced = {}, {}
    choose_matrix_mode(basis, op, 3000, 2, 10**12, plain)
    choose_matrix_mode(basis, op, 3000, 2, 10**12, priced, True, 16)
    assert plain["need_accumulator"] == 0
    assert priced["need_accumulator"] == int(REFINE_SKEW * 2 * 16 * plain["n_p_local"] * 2 * 16)  # x and p, complex
    assert priced["need_discovered"] == plain["need_discovered"] + priced["need_accumulator"]
    # A budget that holds the matrix but not the matrix plus the accumulator: retained, with the accumulator priced.
    scale = MATRIX_MEMORY_SAFETY / config.GF_CSR_MEMORY_SAFETY.get()
    budget = (plain["rss"] + plain["need_discovered"] + priced["need_accumulator"] / 2) / scale
    assert choose_matrix_mode(basis, op, 3000, 2, budget) == "discovered"
    assert choose_matrix_mode(basis, op, 3000, 2, budget, None, True, 16) == "retained"


@pytest.mark.parametrize("comm", COMMS)
def test_the_retained_mode_stores_p_rows_only(comm, monkeypatch):
    """``"retained"`` is priced at ``need_CSR`` because its matrix has no frontier rows; one that kept them would
    overrun the budget it was chosen for and still give the same G, so only the matrix itself can show it."""
    from impurityModel.ed import gf_recurrence

    made = []
    real = gf_recurrence.DistributedSparseMatrix

    def spy(*args, **kw):
        made.append(real(*args, **kw))
        return made[-1]

    monkeypatch.setattr(gf_recurrence, "DistributedSparseMatrix", spy)
    run_chain(comm, kernel=block_Green_discovered, matrix_mode="retained", cap=2500)
    assert made and not any(m.keep_frontier for m in made)
    assert all(m.n_p_local in (m.n_k_local, 0) for m in made)
    made.clear()
    run_chain(comm, kernel=block_Green_discovered, matrix_mode="discovered", cap=2500)
    assert made and all(m.keep_frontier for m in made)


def test_a_recurrence_that_fills_the_space_is_exact_not_truncated():
    """A frozen continuation whose block columns span the whole operator has H's own Krylov space: its continued
    fraction is exact. At reort off the last residual is rounding noise that falls either side of the breakdown
    floor, so about a quarter of these runs used to leave on ``"max_iter"`` and warn "did not reach the tolerance"
    (the 7-determinant addition unit of the NiO 5-bath run). Swept over random operators because which side a
    given matrix lands on depends on the build's rounding (release -ffast-math, debug, ASan)."""
    from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
    from impurityModel.ed.gf_recurrence import DEFLATE_TOL_SEEDS, _continue_on_array_kernel

    rng = np.random.default_rng(0)
    n = 7
    statuses = []
    for _ in range(200):
        h = np.diag(-38.0 + 0.3 * rng.standard_normal(n)).astype(complex)
        for i in range(n - 1):
            h[i, i + 1] = h[i + 1, i] = 0.05 * rng.standard_normal()
        h[0, n - 1] = h[n - 1, 0] = 0.03
        x = np.zeros((n, 1), dtype=complex)
        x[0, 0] = 1.0
        alphas, betas, widths, status, _ = _continue_on_array_kernel(
            DistributedSparseMatrix.from_dense(h),
            None,
            lambda *a, **k: False,
            np.zeros((0, 1, 1), dtype=complex),
            np.zeros((0, 1, 1), dtype=complex),
            [],
            [None, x],
            DEFLATE_TOL_SEEDS,
            "test",
        )
        statuses.append(status)
        assert sum(widths) == n
        a = alphas[:n, 0, 0].real
        b = np.abs(betas[: n - 1, 0, 0])
        t = np.diag(a) + np.diag(b, 1) + np.diag(b, -1)
        assert np.allclose(np.linalg.eigvalsh(t), np.linalg.eigvalsh(h), atol=1e-9)
    # At reort off a run that fills the space is not provably exact: it ends either on the breakdown floor
    # ("invariant_subspace") or on the vector backstop ("exhausted"); never "max_iter".
    assert set(statuses) <= {"invariant_subspace", "exhausted"}


@pytest.mark.parametrize("comm", COMMS)
def test_auto_prices_retained_and_the_freeze_falls_back_to_matrix_free_when_p_does_not_fit(comm, monkeypatch):
    """Auto never commits to ``none`` from the cap-priced estimate: a budget that rejects the matrix runs the
    ``retained`` engine, which declines the ``P H P`` build at the freeze (re-priced on the real P) and runs
    matrix-free. The coefficients are those of a forced ``none`` run, and the mode that ran is reported."""
    from impurityModel.ed.gf_recurrence import _ApplyEngine

    monkeypatch.setattr(_ApplyEngine, "_fits_now", lambda self: False)
    auto = run_chain(comm, kernel=_block_Green_discovered, cap=2500)
    forced = run_chain(comm, kernel=functools.partial(_block_Green_discovered, matrix_mode="none"), cap=2500)
    assert auto[3]["engine"] == "none" and forced[3]["engine"] == "none"
    np.testing.assert_allclose(_g(auto), _g(forced), atol=1e-9)
    monkeypatch.undo()
    fits = run_chain(comm, kernel=_block_Green_discovered, cap=2500)
    assert fits[3]["engine"] == "retained"
    np.testing.assert_allclose(_g(fits), _g(forced), atol=1e-7)


def test_krylov_exhausted_is_the_one_predicate():
    from impurityModel.ed.gf_convergence import EXHAUSTED_VECTORS_OVER_P, krylov_exhausted

    n = 1000
    assert not krylov_exhausted(int(EXHAUSTED_VECTORS_OVER_P * n) - 1, n)
    assert krylov_exhausted(int(EXHAUSTED_VECTORS_OVER_P * n), n)
    assert not krylov_exhausted(10**9, 0), "an unknown or empty P never reports exhaustion"


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("mode", ["discovered", "retained", "none"])
def test_a_frozen_unreorthogonalized_run_that_cannot_converge_ends_exhausted(comm, mode, monkeypatch):
    """Frozen P, reort off, a monitor that never says yes: the run stops once ``|P|`` vectors are spent, with the
    ``exhausted`` status, in every matvec mode (the Python loop and the array-kernel continuation) -- not at the
    divergence guard 2.5-5x later, and not relabelled ``invariant_subspace`` (which claims an exact fraction)."""
    from impurityModel.ed import gf_recurrence

    def never(delta, slater_weight_min, eval_meshes=None):
        return (lambda *a, **k: False), [False], 1e-9, [None]

    monkeypatch.setattr(gf_recurrence, "_make_gf_convergence_monitor", never)
    _alphas, _betas, _r, info = run_chain(
        comm, kernel=functools.partial(_block_Green_discovered, matrix_mode=mode), cap=2500
    )
    assert info["cap_hit"], "premise: the support is frozen by the cap"
    assert info["status"] == "exhausted"
    n_p = info["retained_size"]
    # |P| vectors counted from the freeze, plus the blocks built before it (the support was still growing; ~2% here),
    # the one block of lag and the last block. Never the 2.5-5x |P| of the guard, and a predicate off by a factor of
    # two (about 2x |P|) fails the upper bound.
    assert n_p <= info["n_vectors"] <= 1.1 * n_p + 4, (info["n_vectors"], n_p)


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("mode", ["discovered", "retained", "none"])
def test_a_plateau_verdict_reaches_info_status_in_every_matvec_mode(comm, mode, monkeypatch):
    """A monitor that ends the run on a plateau (verdict True, ``plateau_hit`` set, flag set) is reported as
    ``status == "plateau"`` with ``converged`` True -- not relabelled ``converged`` on the way through
    ``cap_info`` and ``gf_engine``, and not ``exhausted``."""
    from impurityModel.ed import gf_recurrence

    monkeypatch.setattr(gf_recurrence, "_make_gf_convergence_monitor", _plateau_monitor_factory)
    _alphas, _betas, _r, info = run_chain(
        comm, kernel=functools.partial(_block_Green_discovered, matrix_mode=mode), cap=2500
    )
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


@pytest.mark.parametrize("comm", COMMS)
def test_a_cap_far_above_the_unit_does_not_price_the_matrix_out(comm):
    """The harness's 1e9 cap priced the discovered matrix at 4.7e12 B, so a pruned unit with room silently ran
    ``retained`` and never refined. The price is the cap or ``GROWTH_PRICE_FACTOR`` times the starting basis."""
    from impurityModel.ed.gf_recurrence import GROWTH_PRICE_FACTOR, choose_matrix_mode
    from impurityModel.test.basis.test_sparse_matrix_build import _basis
    from impurityModel.test.support.gf_chain_fixtures import N_ORB, chain_operator, chain_seeds

    basis = _basis(sorted({d for s in chain_seeds() for d in s}), comm, n_orb=N_ORB)
    op = chain_operator()
    report = {}
    assert choose_matrix_mode(basis, op, 3000, 2, 10**12, report) == "discovered"
    huge = {}
    budget = 10**12
    assert choose_matrix_mode(basis, op, 10**9, 2, budget, huge) == "discovered"
    assert huge["need_discovered"] < 1e-3 * budget
    # The price is the starting basis times the factor when that is below the cap, and the cap when it is lower.
    n_ranks = comm.size if comm is not None else 1
    assert huge["n_p_local"] == max(len(basis.local_basis), int(GROWTH_PRICE_FACTOR * basis.size / n_ranks))
    assert report["n_p_local"] == max(
        len(basis.local_basis), int(min(3000, GROWTH_PRICE_FACTOR * basis.size) / n_ranks)
    )
