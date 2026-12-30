"""Tests for the truncation_threshold memory sizing helpers."""

import math
from itertools import pairwise

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import memory_estimate as me
from impurityModel.ed import node_memory
from impurityModel.ed.groundstate import find_ground_state_sector
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant
from impurityModel.ed.node_memory import MemoryLimit
from impurityModel.test.support.memory import PretendProcess


def _make_state(n_spin_orbitals, n_dets):
    """A ManyBodyState with n_dets single-bit determinants of the right chunk width."""
    n_chunks = math.ceil(n_spin_orbitals / 64)
    dets = {}
    for i in range(n_dets):
        chunks = [0] * n_chunks
        chunks[i // 64] = 1 << (63 - (i % 64))
        dets[SlaterDeterminant(tuple(chunks))] = 1.0 + 0.5j
    return ManyBodyState(dets)


@pytest.mark.parametrize("n_spin_orbitals", [16, 60, 100, 160, 250])
def test_bytes_per_determinant_matches_cython(n_spin_orbitals):
    """The Python formula must mirror ManyBodyState.memory_bytes exactly."""
    n_dets = min(8, n_spin_orbitals)
    ms = _make_state(n_spin_orbitals, n_dets)
    assert ms.memory_bytes() == n_dets * me.bytes_per_determinant(n_spin_orbitals)


def test_estimates_scale_linearly_at_reort_none():
    a = me.estimate_gf_peak_bytes(10_000, 100, block_width=10, reort=False)
    b = me.estimate_gf_peak_bytes(20_000, 100, block_width=10, reort=False)
    assert b == 2 * a


def test_gf_reort_retention_costs_more():
    none = me.estimate_gf_peak_bytes(10_000, 100, block_width=10, reort=False)
    full = me.estimate_gf_peak_bytes(10_000, 100, block_width=10, reort=True)
    assert full > none


def test_gf_reort_none_per_det_matches_measured_slope(monkeypatch):
    """reort=none per-det stays near the VmHWM-calibrated slope (width 1), once the
    round-8 matvec-fanout term (:data:`me._GF_MATVEC_ROW_FANOUT_DEFAULT`, divided by the
    chunking credit) is subtracted back out.

    Guards the ``s_live`` constant against a wild miscalibration: a prior recalibration put it
    at ~1.4 kB/det (3x the measured slope). See doc/plans/truncation_reliability.md. The fanout
    term is a real, separately-derived addition (doc/plans/dc_smo_memory.md, round 8) and is
    subtracted here rather than folded into a wider bound, so a future miscalibration of
    *this* constant still trips this test.

    **The anchor moved once, for a representation change, not a recalibration.** It was
    ~550 B/det = basis ~330 + the recurrence's ~3 live blocks ~216 at width 1. The basis
    determinant store then moved into a C++ key block, and its VmHWM slope was re-measured at
    233 B/det (from 250.5 before; one cold process per point, marginal over N = 200k -> 400k,
    see ``memory_estimate._PY_BASIS_OVERHEAD_BYTES``). So the expected value is now
    233 + 216 = ~449 and the window is re-centred on that, keeping the same relative width it
    had before -- this is not a bound widened to admit a failure: the model's own arithmetic
    predicts the new centre to within a byte, and a 3x miscalibration of ``s_live`` still lands
    far outside.
    """
    monkeypatch.setenv("APPLY_ROW_CHUNKS", "4")
    row_bytes = 16 * 1 + me._key_heap_bytes(124) + me._SD_STRUCT_BYTES
    fanout_per_det = me._GF_MATVEC_ROW_FANOUT_DEFAULT / me._gf_chunk_divisor(4) * row_bytes
    total = me.estimate_gf_peak_bytes(100_000, 124, block_width=1, reort=False)
    per_det = total / 100_000 - fanout_per_det
    assert 370 <= per_det <= 570, per_det


def test_gf_ranks_reduce_per_rank_cost():
    one = me.estimate_gf_peak_bytes(10_000, 100, block_width=10, reort=False, ranks=1)
    four = me.estimate_gf_peak_bytes(10_000, 100, block_width=10, reort=False, ranks=4)
    assert four < one
    assert four >= one // 4


def test_gs_array_kernel_replication_shrinks_with_ranks(monkeypatch):
    """Post-Phase-1 (row-chunked reduce-scatter, doc/plans/dc_smo_performance.md), the array
    kernel's matvec transient is bounded by ``max(counts) ~ local``, not ``global_N`` -- the
    inverse of this test's pre-fix name and assertion, which locked in the very replication bug
    the fix removes. A few ranks should already beat the un-chunked whole-basis bound; many
    ranks should shrink further still, not merely fail to grow.

    Pinned to the nibble hash: its graph degree saturates at 37, which is what lets the exchange term shrink.
    The orbital hash reaches every peer (degree ranks - 1), so there the exchange buffers are the whole
    basis x block width up to ``GS_MATVEC_EXCHANGE_BYTES`` and the estimate is rightly not below that bound.
    """
    monkeypatch.delenv("IMPURITYMODEL_ROUTING_HASH", raising=False)
    few_ranks = me.estimate_gs_peak_bytes(100_000, 100, block_width=4, ranks=4)
    more_ranks = me.estimate_gs_peak_bytes(100_000, 100, block_width=4, ranks=64)
    many_ranks = me.estimate_gs_peak_bytes(100_000, 100, block_width=4, ranks=1024)
    assert many_ranks < more_ranks < few_ranks
    # At 1024 ranks (local ~ 98 determinants) the whole estimate -- not just the replicated
    # term -- should be far below the pre-Phase-1 un-chunked bound on the replicated term alone.
    assert many_ranks < 100_000 * 4 * 16


def test_gs_graph_exchange_term_is_bounded_by_the_byte_budget(monkeypatch):
    """The exchange buffers are sized by the neighbour count and capped by ``GS_MATVEC_EXCHANGE_BYTES``
    (both alive at once, so 2x)."""
    monkeypatch.delenv("GS_MATVEC_EXCHANGE_BYTES", raising=False)
    big = me.estimate_gs_peak_bytes(1_000_000, 100, block_width=110, ranks=256)
    monkeypatch.setenv("GS_MATVEC_EXCHANGE_BYTES", "16")
    # 37 neighbours x local x 110 x 16 B ~ 254 MiB per buffer, well over the 64 MiB default cap: a
    # tiny budget removes the whole exchange term but the 16-byte floor.
    capped = me.estimate_gs_peak_bytes(1_000_000, 100, block_width=110, ranks=256)
    assert big - capped == 2 * me.config.GS_MATVEC_EXCHANGE_BYTES.default - 2 * 16
    # Below the cap the term is degree-proportional: two ranks have one neighbour each.
    monkeypatch.delenv("GS_MATVEC_EXCHANGE_BYTES", raising=False)
    monkeypatch.setenv("GS_MATVEC_EXCHANGE_BYTES", "16")
    tiny = me.estimate_gs_peak_bytes(1000, 100, block_width=4, ranks=2)
    monkeypatch.delenv("GS_MATVEC_EXCHANGE_BYTES", raising=False)
    assert me.estimate_gs_peak_bytes(1000, 100, block_width=4, ranks=2) - tiny == 2 * (500 * 4 * 16 - 16)


def test_the_suggested_cap_is_the_largest_that_fits_in_the_room(monkeypatch):
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)
    caps = []
    for room in (2**29, 2**30, 2**31):
        n = me.suggest_gs_truncation_threshold(100, block_width=4, room=room)
        assert me.estimate_gs_peak_bytes(n, 100, 4, 1) <= room < me.estimate_gs_peak_bytes(n + 1, 100, 4, 1)
        caps.append(n)
    assert caps == sorted(caps) and caps[0] > 1


def test_without_a_room_the_cap_is_sized_to_what_is_free_now(monkeypatch):
    monkeypatch.setattr(me, "settle_memory_limit", lambda comm: MemoryLimit(1, free=2**31, growth=2**30))
    assert me.suggest_gs_truncation_threshold(100) == me.suggest_gs_truncation_threshold(100, room=2**30)


def test_log_memory_budget_serial(capsys):
    report = me.log_memory_budget(100_000, 100, comm=None, block_width=4, verbose=True, label="test")
    out = capsys.readouterr().out
    assert "ground-state cap 100,000" in out
    assert report["available_per_rank"] > 0
    assert report["gs_peak"] > 0 and "gf_peak" not in report


def test_log_memory_budget_uncapped(capsys):
    for uncapped in (None, np.inf, float("inf")):
        report = me.log_memory_budget(uncapped, 100, comm=None, verbose=True)
        assert report["gs_peak"] is None
    assert "unlimited" in capsys.readouterr().out


def test_log_peak_vs_predicted_serial(capsys):
    budget = me.log_memory_budget(100_000, 100, comm=None, verbose=False)
    measured = me.log_peak_vs_predicted(budget, comm=None, verbose=True, label="test")
    out = capsys.readouterr().out
    assert measured > 0
    assert "measured per-rank peak RSS" in out and "predicted" in out


def test_log_peak_vs_predicted_uncapped(capsys):
    budget = me.log_memory_budget(np.inf, 100, comm=None, verbose=False)
    me.log_peak_vs_predicted(budget, comm=None, verbose=True)
    assert "predicted uncapped" in capsys.readouterr().out


def test_the_steps_inside_do_not_hide_the_peak_of_a_phase_or_of_the_run(monkeypatch):
    """Every expansion cycle resets the high-water mark for itself. A phase used to report the peak of its last one."""
    process = PretendProcess(monkeypatch, held=100)
    process.spike(900)
    with me.measured_phase("a phase") as phase:
        for peak in (300, 700, 200):
            node_memory.reset_peak_rss()
            process.spike(peak)
    assert phase.own_peak and (phase.peak, phase.resident, phase.increment) == (700, 100, 600)
    assert me.log_peak_vs_predicted(None, verbose=False) == 900
    monkeypatch.setattr(me, "reset_peak_rss", lambda: None)
    with me.measured_phase("a phase") as phase:
        process.spike(300)
    assert not phase.own_peak and phase.increment == 0


@pytest.mark.mpi
def test_log_peak_vs_predicted_mpi_rank_local_verbose():
    """Collectives must run unconditionally under per-rank verbose flags."""
    comm = MPI.COMM_WORLD
    budget = me.log_memory_budget(10_000, 100, comm=comm, verbose=False)
    # Sample the reference *before* the call. VmHWM is a high-water mark, so it only ever grows:
    # comparing the MAX-allreduce taken inside log_peak_vs_predicted against a reading taken
    # after it raced the rank-0 print's own allocations and failed by two pages (143147008 vs
    # 143155200) roughly one run in three at -n 3. The property under test is that the collective
    # ran on this rank and returned at least this rank's own peak, which a before-reading pins
    # without racing the process against itself.
    before = me.peak_rss_bytes(0)
    measured = me.log_peak_vs_predicted(budget, comm=comm, verbose=comm.rank == 0)
    assert measured >= before


def test_log_memory_budget_warns_when_too_big(capsys):
    report = me.log_memory_budget(10**12, 60, comm=None, block_width=4, verbose=True)
    assert not report["fits"]
    assert "WARNING" in capsys.readouterr().out


def test_resolve_gs_block_width_uses_default_when_the_knob_is_unset(monkeypatch):
    monkeypatch.delenv("GS_MAX_BLOCK_WIDTH", raising=False)
    assert me.resolve_gs_block_width() == 4
    assert me.resolve_gs_block_width(default=7) == 7


def test_resolve_gs_block_width_uses_the_configured_cap_when_set(monkeypatch):
    monkeypatch.setenv("GS_MAX_BLOCK_WIDTH", "12")
    assert me.resolve_gs_block_width() == 12
    assert me.resolve_gs_block_width(default=7) == 12


def test_log_memory_budget_does_not_nag_when_gs_max_block_width_is_unset(capsys, monkeypatch):
    """J8: the unset default is the normal case; advertising an internal knob on every run was noise."""
    monkeypatch.delenv("GS_MAX_BLOCK_WIDTH", raising=False)
    me.log_memory_budget(100_000, 100, comm=None, block_width=4, verbose=True, label="test")
    out = capsys.readouterr().out
    assert "GS_MAX_BLOCK_WIDTH" not in out and "ground-state cap 100,000" in out


def test_log_memory_budget_warns_when_gs_num_wanted_not_supplied(capsys, monkeypatch):
    """Knob set but no measured num_wanted is the dangerous configuration: the Krylov term
    silently keeps the pre-Phase-4 num_wanted~=2*block_width assumption."""
    monkeypatch.setenv("GS_MAX_BLOCK_WIDTH", "8")
    me.log_memory_budget(100_000, 100, comm=None, block_width=4, verbose=True, label="test")
    out = capsys.readouterr().out
    assert "gs_num_wanted was not supplied" in out
    assert "GS_MAX_BLOCK_WIDTH is unset" not in out


def test_log_memory_budget_is_quiet_when_gs_num_wanted_is_supplied(capsys, monkeypatch):
    monkeypatch.setenv("GS_MAX_BLOCK_WIDTH", "8")
    me.log_memory_budget(100_000, 100, comm=None, block_width=4, verbose=True, label="test", gs_num_wanted=20)
    out = capsys.readouterr().out
    assert "GS_MAX_BLOCK_WIDTH is unset" not in out
    assert "gs_num_wanted was not supplied" not in out


def test_log_memory_budget_does_not_warn_when_uncapped(capsys, monkeypatch):
    """No estimate_gs_peak_bytes call happens on the uncapped path, so there is no "block_width
    used above" to warn about -- neither warning must fire there (review finding)."""
    monkeypatch.delenv("GS_MAX_BLOCK_WIDTH", raising=False)
    me.log_memory_budget(None, 100, comm=None, block_width=4, verbose=True, label="test")
    out = capsys.readouterr().out
    assert "GS_MAX_BLOCK_WIDTH is unset" not in out
    assert "gs_num_wanted" not in out


def test_gs_num_wanted_none_keeps_the_pre_phase4_coupled_default():
    """gs_num_wanted=None (the default, whether or not GS_MAX_BLOCK_WIDTH is set) must be a
    total no-op: byte-identical to bceaef5's pre-this-fix behaviour. A review round found that
    substituting n_dets as a "worst case" for an unmeasured num_wanted makes the Krylov term
    scale like n_dets^2 (gs_krylov_blocks's min(...,n_dets) clamp binds and blocks~n_dets/p),
    inverting the whole point of GS_MAX_BLOCK_WIDTH -- reverted; see
    doc/plans/dc_smo_performance.md. The honest fix is a measured value, like nnz_per_state."""
    n, nso, p = 200_000, 106, 4
    baseline = me.estimate_gs_peak_bytes(n, nso, block_width=p)
    assert me.estimate_gs_peak_bytes(n, nso, block_width=p, num_wanted=None) == baseline


def test_gs_num_wanted_when_supplied_changes_the_krylov_term():
    n, nso, p = 200_000, 106, 4
    coupled = me.estimate_gs_peak_bytes(n, nso, block_width=p)
    measured = me.estimate_gs_peak_bytes(n, nso, block_width=p, num_wanted=250)
    assert measured != coupled


def test_suggest_gs_truncation_threshold_gs_num_wanted_reaches_estimate_gs_peak_bytes(monkeypatch):
    """gs_num_wanted must actually thread through to estimate_gs_peak_bytes, not just sit unused
    on the outer signature."""
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)
    nso, p, room = 106, 4, 5 * 2**29
    with_default = me.suggest_gs_truncation_threshold(nso, block_width=p, gs_num_wanted=None, room=room)
    with_measured = me.suggest_gs_truncation_threshold(nso, block_width=p, gs_num_wanted=400, room=room)
    assert with_measured != with_default


def _siam_6_pieces():
    """Single-impurity Anderson model, 6 spin-orbitals (see test_sectorization)."""
    ed_, u, ev, ec, v = -1.0, 4.0, -3.0, 3.0, 0.5
    terms = {}
    for o in (0, 1):
        terms[((o, "c"), (o, "a"))] = ed_
    for o in (2, 3):
        terms[((o, "c"), (o, "a"))] = ev
    for o in (4, 5):
        terms[((o, "c"), (o, "a"))] = ec
    terms[((0, "c"), (1, "c"), (1, "a"), (0, "a"))] = u
    for a, b in ((0, 2), (1, 3), (0, 4), (1, 5)):
        terms[((a, "c"), (b, "a"))] = v
        terms[((b, "c"), (a, "a"))] = v
    return terms, {0: [[0, 1]]}, ({0: [[2, 3]]}, {0: [[4, 5]]})


def test_basis_normalizes_none_threshold_to_inf():
    _, impurity_orbitals, bath_states = _siam_6_pieces()
    basis = Basis(
        impurity_orbitals,
        bath_states,
        nominal_impurity_occ={0: 2},
        truncation_threshold=None,
        verbose=False,
    )
    assert basis.truncation_threshold == np.inf


def test_find_ground_state_sector_resolves_none_threshold():
    """The default truncation_threshold=None must resolve to a finite RAM-derived cap."""
    terms, impurity_orbitals, bath_states = _siam_6_pieces()
    search = find_ground_state_sector(
        ManyBodyOperator(terms),
        impurity_orbitals,
        bath_states,
        N0={0: 2},
        dense_cutoff=1000,
        comm=None,
        verbose=False,
    )
    assert np.isfinite(search.cap_policy.gs)
    assert search.cap_policy.gs >= 1


@pytest.mark.mpi
def test_log_memory_budget_mpi_verbose_rank_local():
    """Per-rank verbose flags must be safe: collectives run unconditionally."""
    comm = MPI.COMM_WORLD
    # Drivers commonly set verbosity only on rank 0 -- this must not deadlock.
    report = me.log_memory_budget(10_000, 100, comm=comm, verbose=comm.rank == 0)
    assert report["available_per_rank"] > 0


def test_krylov_dtype_halves_the_store_term_and_raises_the_cap():
    """complex64 storage must reach the sizing model, or the 2x never reaches the user.

    The Krylov store is the term that forces ``truncation_threshold`` down when
    reorthogonalization is on, so halving it must raise the suggested cap
    (see ``doc/plans/blocklanczos_reort_memory.md``).
    """
    kw = dict(n_dets=100_000, n_spin_orbitals=106, block_width=2, reort=True, ranks=4, n_blocks=400)
    wide = me.estimate_gf_peak_bytes(**kw)
    narrow = me.estimate_gf_peak_bytes(**kw, krylov_dtype=np.complex64)
    assert narrow < wide
    # Everything but the store is dtype independent, so the saving is exactly half of it.
    store_only = me.estimate_gf_peak_bytes(**{**kw, "reort": False})
    assert wide - narrow == pytest.approx((wide - store_only) * 0.5, rel=0.02)

    assert me.max_unit_dets(8 * 2**30, 106, 2, True, 4, krylov_dtype=np.complex64) > me.max_unit_dets(
        8 * 2**30, 106, 2, True, 4
    )


def test_a_unit_is_priced_at_a_ranks_mean_share(monkeypatch):
    """The exact byte formula, with the matvec-fanout term: removing that term, or changing its constant or its
    chunking credit without updating this, fails here. The share is the mean over the ranks: what they hold is judged
    together (``MemoryLimit.room``), so the uneven spread of the determinants does not enter."""
    monkeypatch.setenv("APPLY_ROW_CHUNKS", "4")
    n, nso, width = 100_000, 100, 4
    row_bytes = 16 * width + me._key_heap_bytes(nso) + me._SD_STRUCT_BYTES
    for ranks in (1, 2, 5, 16, 64):
        rows = math.ceil(n / ranks)
        expected = rows * (me.bytes_per_determinant(nso) + me._PY_BASIS_OVERHEAD_BYTES) + 3 * rows * row_bytes
        expected += math.ceil(rows * me._GF_MATVEC_ROW_FANOUT_DEFAULT / me._gf_chunk_divisor(4)) * row_bytes
        assert me.estimate_gf_peak_bytes(n, nso, width, False, ranks=ranks) == expected, ranks


def test_gf_chunk_divisor_credits_chunking_but_never_the_full_chunk_count(monkeypatch):
    """The chunked apply bounds the fanout transient, but by less than the chunk count.

    Both of this round's earlier positions were wrong and unmeasured: that chunking saves
    nothing here (shipped first), and that it saves the full chunk count. Measured on the real
    SrMnO3 archive it is ~1.9x at the default of 4 chunks. Guards the direction and the bound.
    """
    assert me._gf_chunk_divisor(1) == 1.0
    assert me._gf_chunk_divisor(None) == 1.0
    for n_chunks in (2, 4, 8):
        d = me._gf_chunk_divisor(n_chunks)
        assert 1.0 < d < n_chunks, (n_chunks, d)
    # Monotone in the chunk count, and clamped (not extrapolated) beyond the measured range.
    ds = [me._gf_chunk_divisor(c) for c in (1, 2, 4, 8)]
    assert all(a < b for a, b in pairwise(ds)), ds
    assert me._gf_chunk_divisor(64) == me._gf_chunk_divisor(8)

    # The knob is read, so the one-shot escape hatch is priced without the credit.
    monkeypatch.setenv("APPLY_ROW_CHUNKS", "1")
    one_shot = me.estimate_gf_peak_bytes(100_000, 58, 1, False, ranks=4)
    monkeypatch.setenv("APPLY_ROW_CHUNKS", "4")
    chunked = me.estimate_gf_peak_bytes(100_000, 58, 1, False, ranks=4)
    assert one_shot > chunked, (one_shot, chunked)


def test_a_units_cap_is_the_largest_basis_that_fits_in_the_room():
    nso, width, ranks = 100, 4, 5
    room = me.estimate_gf_peak_bytes(20_000, nso, width, False, ranks=ranks)
    cap = me.max_unit_dets(room, nso, width, False, ranks)
    assert cap == pytest.approx(20_000, rel=0.01)
    assert me.estimate_gf_peak_bytes(cap, nso, width, False, ranks=ranks) <= room
    assert me.estimate_gf_peak_bytes(cap + 1, nso, width, False, ranks=ranks) > room


def test_a_units_cap_grows_with_the_room_and_the_ranks():
    caps = [me.max_unit_dets(room, 100, 4, False, 2) for room in (2**28, 2**29, 2**30)]
    assert caps == sorted(caps) and caps[0] < caps[-1]
    assert me.max_unit_dets(2**30, 100, 4, False, 32) > 10 * caps[-1]
    assert me.max_unit_dets(1, 100, 4, False, 4) == 1, "never less than one determinant"


def test_every_driver_sizes_the_auto_cap_through_the_one_ground_state_function():
    """`GS_NUM_WANTED` (and the rest of the ground-state sizing) must reach every driver's auto
    cap, not just the double-counting search's.

    It was once wired in the double-counting criteria and missing from the self-energy path, so a production job
    exporting the variable saw it honoured during the search and silently ignored when the main
    solver chose its own cap -- the under-count behind the SrMnO3 crash's 20,358,272 cap
    (`doc/plans/dc_smo_memory.md`, round 9). Every driver now resolves through
    `resolve_cap_policy`, which sizes with `suggest_gs_truncation_threshold`, which reads the knob
    itself; so the structural pin is that no driver sizes a cap any other way. The self-energy and
    susceptibility drivers reach it through the valence ground-state stage
    (`gs_problem.solve_valence_ground_state`).
    """
    from pathlib import Path

    from impurityModel.ed import groundstate, gs_problem, selfenergy, susceptibility

    for module in (gs_problem, groundstate):
        src = Path(module.__file__).read_text()
        assert "resolve_cap_policy(" in src, module.__name__
    for module in (selfenergy, susceptibility):
        src = Path(module.__file__).read_text()
        assert "solve_valence_ground_state(" in src, f"{module.__name__} bypasses the ground-state stage"
    for module in (selfenergy, susceptibility, groundstate, gs_problem):
        src = Path(module.__file__).read_text()
        assert "suggest_truncation_threshold(" not in src, f"{module.__name__} sizes a cap on its own"
        assert "resolve_sizing_block_width" not in src, f"{module.__name__} charges the GF width to the GS cap"


def test_the_ground_state_sizing_reads_gs_num_wanted(monkeypatch):
    monkeypatch.setenv("GS_MAX_BLOCK_WIDTH", "5")
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)
    unset = me.suggest_gs_truncation_threshold(58, room=5 * 2**29)
    monkeypatch.setenv("GS_NUM_WANTED", "105")
    assert me.suggest_gs_truncation_threshold(58, room=5 * 2**29) < unset


def test_the_double_counting_search_resolves_its_cap_like_every_other_driver():
    """Parity by construction: both DC contexts size through `resolve_cap_policy`, the one resolver
    `calc_selfenergy` uses, so the dc a search finds is the dc of the ground state the self-energy
    then solves -- not by two sizers happening to agree."""
    from pathlib import Path

    from impurityModel.ed import dc_gap, dc_occupation, dc_peak, dc_sector_context

    src = "".join(Path(m.__file__).read_text() for m in (dc_sector_context, dc_peak, dc_gap, dc_occupation))
    assert src.count("resolve_cap_policy(") == 2
    assert "suggest_gs_truncation_threshold(" not in src and "suggest_truncation_threshold(" not in src


def test_a_wide_gf_block_no_longer_shrinks_the_ground_state_cap(monkeypatch):
    """The old self-energy sizing charged the GF block width to the GS terms (`max(gs, gf)` width):
    at width 14 against a GS width of 5 that cost ~2x of the cap. The GS cap now ignores it."""
    monkeypatch.setattr(me, "settle_memory_limit", lambda comm: MemoryLimit(1, free=5 * 2**30, growth=5 * 2**29))
    monkeypatch.setenv("GS_MAX_BLOCK_WIDTH", "5")
    monkeypatch.setenv("GS_NUM_WANTED", "105")
    # What the removed coupled sizing returned: max(GS, GF) estimates at the GF width.
    coupled = me._largest_fitting(
        lambda n: max(
            me.estimate_gs_peak_bytes(n, 58, 14, 1, 100, num_wanted=105),
            me.estimate_gf_peak_bytes(n, 58, 14, False, 1),
        )
        <= 5 * 2**29
    )
    policy, _ = me.resolve_cap_policy(None, 58, comm=None, log="never")
    assert policy.gs > 1.5 * coupled


def test_the_window_phase_constants_mirror_the_solve_they_price():
    from impurityModel.ed import cipsi_solver

    assert me._WINDOW_EIGENSTATE_PAD == cipsi_solver._EIGENSTATE_PAD
    assert me._WINDOW_RANDOM_COLUMNS == cipsi_solver._MIN_RANDOM_COLUMNS


def test_without_window_states_only_the_class_expansions_are_priced(monkeypatch):
    monkeypatch.delenv("GS_MAX_BLOCK_WIDTH", raising=False)
    alone = me.estimate_gs_peak_bytes(50_000, 102, 4, 2, 16.7, selection_fanout=4.3)
    assert me.estimate_gs_peak_bytes(50_000, 102, 4, 2, 16.7, selection_fanout=4.3, window_states=0) == alone


def test_the_window_phase_is_priced_by_its_states_and_never_below_the_class_phase(monkeypatch):
    monkeypatch.delenv("GS_MAX_BLOCK_WIDTH", raising=False)
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)
    cls = me.estimate_gs_peak_bytes(50_000, 102, 4, 2, 16.7, selection_fanout=4.3)
    sizes = [
        me.estimate_gs_peak_bytes(50_000, 102, 4, 2, 16.7, selection_fanout=4.3, window_states=w) for w in (1, 3, 30)
    ]
    assert all(size >= cls for size in sizes)
    assert sizes == sorted(sizes) and sizes[-1] > sizes[0]
    # A configured block-width cap bounds the warm block the window solve starts from.
    monkeypatch.setenv("GS_MAX_BLOCK_WIDTH", "5")
    capped = me.estimate_gs_peak_bytes(50_000, 102, 4, 2, 16.7, selection_fanout=4.3, window_states=300, num_wanted=20)
    monkeypatch.delenv("GS_MAX_BLOCK_WIDTH")
    wide = me.estimate_gs_peak_bytes(50_000, 102, 4, 2, 16.7, selection_fanout=4.3, window_states=300, num_wanted=20)
    assert capped < wide


def test_the_window_phase_reproduces_the_measured_nio_cost_per_determinant(monkeypatch):
    """The stored workload ``nio_10`` on one rank with a cap of 20,000: the thermal window solve, 13 states on the
    40,045 determinants of the two symmetry classes together, added 12.4 kB per determinant (``gs_phase_memory``).
    The connectivity is what the probe measures there."""
    monkeypatch.delenv("GS_MAX_BLOCK_WIDTH", raising=False)
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)
    n = 40_045
    predicted = me.estimate_gs_peak_bytes(n, 102, 4, 1, 5.1, selection_fanout=1.0, window_states=13) / n / 1024
    assert 0.8 * 12.4 <= predicted <= 1.3 * 12.4, predicted


@pytest.fixture
def fixed_auto_cap(monkeypatch):
    """The memory probe pinned to a constant: the auto cap is otherwise re-derived from live ``MemAvailable``,
    so two calls in one test can differ by whatever else the machine did in between."""
    monkeypatch.setattr(me, "suggest_gs_truncation_threshold", lambda *a, **k: 40_000)
    return 40_000


def test_a_cap_ledger_ceiling_lowers_an_auto_cap_and_records_what_was_resolved(fixed_auto_cap):
    """P10: the auto cap is re-derived from live free memory on every call, so the DC search and the
    self-energy it feeds ran at different caps. A ledger carries the first call's cap to the later ones."""
    auto, _ = me.resolve_cap_policy(None, 58, comm=None, log="never")
    assert auto.gs == fixed_auto_cap
    first = me.CapLedger()
    me.resolve_cap_policy(None, 58, comm=None, log="never", ledger=first)
    assert first.resolved == auto.gs
    lowered = me.CapLedger(ceiling=auto.gs // 2)
    policy, _ = me.resolve_cap_policy(None, 58, comm=None, log="never", ledger=lowered)
    assert policy.gs == auto.gs // 2 and lowered.resolved == auto.gs // 2
    # a ceiling above what memory allows now never raises the cap
    roomy = me.CapLedger(ceiling=auto.gs * 10)
    policy, _ = me.resolve_cap_policy(None, 58, comm=None, log="never", ledger=roomy)
    assert policy.gs == auto.gs


def test_the_determinant_cap_line_names_the_ledger_ceiling_that_held_the_cap_down(fixed_auto_cap, capsys):
    me.resolve_cap_policy(None, 58, comm=None, log="always", ledger=me.CapLedger(ceiling=10_000))
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "determinant cap:" in ln)
    assert "GS 10,000" in line and "held to 10,000" in line and "memory alone allowed 40,000" in line
    # a ceiling that did not bind says nothing about itself
    me.resolve_cap_policy(None, 58, comm=None, log="always", ledger=me.CapLedger(ceiling=90_000))
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "determinant cap:" in ln)
    assert "GS 40,000" in line and "held to" not in line


def test_a_cap_ledger_leaves_a_user_cap_alone():
    ledger = me.CapLedger(ceiling=10)
    policy, _ = me.resolve_cap_policy(5000, 58, comm=None, log="never", ledger=ledger)
    assert policy.gs == 5000 and not policy.from_memory
    assert ledger.resolved is None
