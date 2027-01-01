"""Tests for the truncation_threshold memory sizing helpers."""

import math
import types

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import cap_policy, config, node_memory
from impurityModel.ed import memory_estimate as me
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator
from impurityModel.ed.memory_estimate import GsConnectivity
from impurityModel.ed.node_memory import MemoryLimit
from impurityModel.ed.packed_keys import PackedKeys
from impurityModel.test.support.memory import PretendProcess, in_a_fresh_process, resident_peak
from impurityModel.test.support.sectors import find_ground_state_sector


def _random_keys(n_spin_orbitals, n_dets):
    """Determinants of any occupation, each only once."""
    chunks = math.ceil(n_spin_orbitals / 64)
    words = np.random.default_rng(0).integers(0, 2**64, (n_dets, chunks), dtype=np.uint64)
    words[:, chunks - 1] &= np.uint64(2**64 - 2 ** (64 * chunks - n_spin_orbitals))
    return PackedKeys(np.unique(words, axis=0))


def _bytes_taken_per_determinant(n_spin_orbitals):
    keys = _random_keys(n_spin_orbitals, 300_000)
    one_group = {0: [list(range(n_spin_orbitals))]}
    basis = Basis(one_group, ({0: [[]]}, {0: [[]]}), initial_basis=[], verbose=False)
    _, taken = resident_peak(lambda: basis.add_states(keys))
    assert basis.size == len(keys)
    return taken / len(keys)


@pytest.mark.parametrize("n_spin_orbitals", [44, 120])
def test_a_basis_takes_what_it_is_priced_at(n_spin_orbitals):
    """In a process of its own: after other tests it took up to 1.8 times as much, in holes they left in the heap."""
    taken = in_a_fresh_process(_bytes_taken_per_determinant, n_spin_orbitals)
    price = me.basis_bytes_per_determinant(n_spin_orbitals)
    assert 0.7 * price < taken < 1.2 * price


def test_the_price_of_a_basis_shrinks_with_the_number_of_ranks(monkeypatch):
    """Everything that grows with the basis is spread over the ranks. The buffers of the matrix product are too with the
    nibble hash, where a rank has at most 37 neighbours; with the orbital hash it exchanges with all."""
    monkeypatch.delenv("IMPURITYMODEL_ROUTING_HASH", raising=False)
    few, more, many = (
        me.estimate_gs_peak_bytes(100_000, 100, ranks=ranks, window_states=10) for ranks in (4, 64, 1024)
    )
    assert many < more < few
    # At 1024 ranks (98 determinants each) all of it together is far below one block of the whole basis.
    assert many < 100_000 * 4 * 16


def test_the_buffers_of_the_matrix_product_are_bounded(monkeypatch):
    """One to send and one to receive, both alive at once, each with a block per neighbour up to the bound."""
    monkeypatch.delenv("GS_MATVEC_EXCHANGE_BYTES", raising=False)
    # 37 neighbours x 78,125 determinants x 4 columns x 16 B = 176 MiB per buffer, above the default of 64 MiB.
    big = me.estimate_gs_peak_bytes(20_000_000, 100, 256, 5.0, selection_fanout=1.0, window_states=50)
    monkeypatch.setenv("GS_MATVEC_EXCHANGE_BYTES", "16")
    capped = me.estimate_gs_peak_bytes(20_000_000, 100, 256, 5.0, selection_fanout=1.0, window_states=50)
    assert big - capped == 2 * config.GS_MATVEC_EXCHANGE_BYTES.default - 2 * 16
    # Below the bound: two ranks have one neighbour each, and a class expansion multiplies two columns.
    tiny = me.estimate_gs_peak_bytes(1000, 100, 2, 5.0, selection_fanout=1.0)
    monkeypatch.delenv("GS_MATVEC_EXCHANGE_BYTES", raising=False)
    assert me.estimate_gs_peak_bytes(1000, 100, 2, 5.0, selection_fanout=1.0) - tiny == 2 * (500 * 2 * 16 - 16)


def test_the_suggested_cap_is_the_largest_that_fits_in_the_room(monkeypatch):
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)
    caps = []
    for room in (2**29, 2**30, 2**31):
        n = cap_policy.suggest_gs_truncation_threshold(100, room=room)
        assert me.estimate_gs_peak_bytes(n, 100) <= room < me.estimate_gs_peak_bytes(n + 1, 100)
        caps.append(n)
    assert caps == sorted(caps) and caps[0] > 1


def _connectivity(**seeds):
    return GsConnectivity(nnz_per_state=5.0, selection_fanout=1.0, window_states=3, **seeds)


@pytest.mark.parametrize("ranks", [1, 8])
def test_the_cap_leaves_room_for_the_seeds_of_the_greens_functions(ranks):
    """A block of many orbitals reaches several times the determinants of the ground state, and its seeds cannot be
    cut. A narrow one takes less than the ground state did, and then nothing is held back for it."""
    room, comm = 2**30, types.SimpleNamespace(size=ranks)
    alone, narrow, wide = (
        cap_policy.suggest_gs_truncation_threshold(100, comm=comm, room=room, connectivity=_connectivity(**seeds))
        for seeds in ({}, {"seed_fanout": 0.6, "seed_width": 1}, {"seed_fanout": 7.0, "seed_width": 10})
    )
    assert alone == narrow > wide
    dear = _connectivity(seed_fanout=7.0, seed_width=10)
    assert (
        me.estimate_seeds_bytes(wide, 100, ranks, dear)
        <= room
        < me.estimate_seeds_bytes(wide + ranks, 100, ranks, dear)
    )


def test_the_seeds_are_priced_beside_the_ground_state():
    """The matrix on the seeds alone, without the frontier and its table, and the states with their basis."""
    n, ranks, known = 800_000, 8, _connectivity(seed_fanout=2.0, seed_width=3)
    n_p = 2 * n // ranks
    states = n // ranks * (me.basis_bytes_per_determinant(100) + 3 * 16)
    assert me.estimate_seeds_bytes(n, 100, ranks, known) == states + me.matrix_need_bytes(n_p, n_p, 5.0, n_p * 8, 8, 3)
    assert me.estimate_seeds_bytes(n, 100, ranks, _connectivity()) == 0
    # The table alone is 8 B for each row on any rank.
    with_one_more = me.matrix_need_bytes(n_p, n_p + 1, 5.0, n_p * 8, 8, 3) - me.matrix_need_bytes(
        n_p, n_p, 5.0, n_p * 8, 8, 3
    )
    assert 8 * n_p * 8 <= with_one_more < 8 * n_p * 8 + 5000


@pytest.mark.parametrize("hashing, neighbours", [("nibble", 37), ("orbital", 255)])
def test_a_rank_exchanges_rows_with_its_neighbours_only(monkeypatch, hashing, neighbours):
    monkeypatch.setenv("IMPURITYMODEL_ROUTING_HASH", hashing)
    monkeypatch.setenv("GS_MATVEC_EXCHANGE_BYTES", "16")  # one column at a time
    n, ranks = 1000, 256
    exchanged = me.matrix_need_bytes(n, n, 5.0, n * ranks, ranks, 1) - me.matrix_need_bytes(n, n, 5.0, n, 1, 1)
    assert exchanged == 16 * (2 * neighbours * n + n)


def test_a_ground_state_needs_what_its_dearest_step_needs(monkeypatch):
    """Building the matrix, solving and selecting come one after another, never together."""
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)
    n = 100_000

    def price(nnz, fanout):
        return me.estimate_gs_peak_bytes(n, 100, 1, nnz, selection_fanout=fanout, window_states=3)

    solve, build, select = price(5.0, 1.0), price(500.0, 1.0), price(5.0, 60.0)
    basis = n * me.basis_bytes_per_determinant(100)
    batch = me.MATRIX_BATCH_ELEMENTS * me._GS_BATCH_ELEMENT_BYTES
    assert build == basis + 2 * me.stored_columns_bytes(n, n * 500) + batch
    assert select == basis + n * (60 * 3 * me._SELECTION_BYTES_PER_PAIR + 3 * 16)
    assert solve < min(build, select) and price(500.0, 60.0) == build
    assert price(6.0, 1.0) - solve == n * me.MATRIX_ELEMENT_BYTES, "the matrix is there while the solve runs"


def test_without_a_room_the_cap_is_sized_to_what_is_free_now(monkeypatch):
    monkeypatch.setattr(cap_policy, "settle_memory_limit", lambda comm: MemoryLimit(1, free=2**31, growth=2**30))
    assert cap_policy.suggest_gs_truncation_threshold(100) == cap_policy.suggest_gs_truncation_threshold(
        100, room=2**30
    )


def test_log_memory_budget_serial(capsys):
    report = cap_policy.log_memory_budget(100_000, 100, comm=None, verbose=True, label="test")
    out = capsys.readouterr().out
    assert "ground-state cap 100,000" in out
    assert report["available_per_rank"] > 0
    assert report["gs_peak"] > 0 and "gf_peak" not in report


def test_log_memory_budget_uncapped(capsys):
    for uncapped in (None, np.inf, float("inf")):
        report = cap_policy.log_memory_budget(uncapped, 100, comm=None, verbose=True)
        assert report["gs_peak"] is None
    assert "unlimited" in capsys.readouterr().out


def test_log_peak_vs_predicted_serial(capsys):
    budget = cap_policy.log_memory_budget(100_000, 100, comm=None, verbose=False)
    measured = cap_policy.log_peak_vs_predicted(budget, comm=None, verbose=True, label="test")
    out = capsys.readouterr().out
    assert measured > 0
    assert "measured per-rank peak RSS" in out and "predicted" in out


def test_log_peak_vs_predicted_uncapped(capsys):
    budget = cap_policy.log_memory_budget(np.inf, 100, comm=None, verbose=False)
    cap_policy.log_peak_vs_predicted(budget, comm=None, verbose=True)
    assert "predicted uncapped" in capsys.readouterr().out


def test_the_steps_inside_do_not_hide_the_peak_of_a_phase_or_of_the_run(monkeypatch):
    """Every expansion cycle resets the high-water mark for itself. A phase used to report the peak of its last one."""
    process = PretendProcess(monkeypatch, held=100)
    process.spike(900)
    with node_memory.measured_phase("a phase") as phase:
        for peak in (300, 700, 200):
            node_memory.reset_peak_rss()
            process.spike(peak)
    assert phase.own_peak and (phase.peak, phase.resident, phase.increment) == (700, 100, 600)
    assert cap_policy.log_peak_vs_predicted(None, verbose=False) == 900
    monkeypatch.setattr(node_memory, "reset_peak_rss", lambda: None)
    with node_memory.measured_phase("a phase") as phase:
        process.spike(300)
    assert not phase.own_peak and phase.increment == 0


@pytest.mark.mpi
def test_log_peak_vs_predicted_mpi_rank_local_verbose():
    """Collectives must run unconditionally under per-rank verbose flags."""
    comm = MPI.COMM_WORLD
    budget = cap_policy.log_memory_budget(10_000, 100, comm=comm, verbose=False)
    # Sample the reference *before* the call. VmHWM is a high-water mark, so it only ever grows:
    # comparing the MAX-allreduce taken inside log_peak_vs_predicted against a reading taken
    # after it raced the rank-0 print's own allocations and failed by two pages (143147008 vs
    # 143155200) roughly one run in three at -n 3. The property under test is that the collective
    # ran on this rank and returned at least this rank's own peak, which a before-reading pins
    # without racing the process against itself.
    before = node_memory.peak_rss_bytes(0)
    measured = cap_policy.log_peak_vs_predicted(budget, comm=comm, verbose=comm.rank == 0)
    assert measured >= before


def test_log_memory_budget_warns_when_too_big(capsys):
    report = cap_policy.log_memory_budget(10**12, 60, comm=None, verbose=True)
    assert not report["fits"]
    assert "WARNING" in capsys.readouterr().out


def test_the_states_the_user_expects_are_priced_beside_those_of_the_seed():
    """A window may hold more states on the final basis than the seed's lowest level has, never fewer."""
    price = {
        n: me.estimate_gs_peak_bytes(200_000, 106, 1, 5.0, selection_fanout=1.0, window_states=13, num_wanted=n)
        for n in (None, 5, 13, 250)
    }
    assert price[None] == price[5] == price[13] < price[250]
    # They need depth, and the start block stays one column wider than the widest level known.
    deep, shallow = (me.gs_krylov_bytes(200_000, 200_000, 14, wanted, fewest=True) for wanted in (260, 23))
    deeper = deep - shallow
    assert price[250] - price[13] == deeper


def test_the_expected_states_reach_the_suggested_cap(monkeypatch):
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)
    caps = [cap_policy.suggest_gs_truncation_threshold(106, gs_num_wanted=n, room=5 * 2**29) for n in (None, 50, 400)]
    assert caps == sorted(caps, reverse=True) and len(set(caps)) == 3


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
    basis = Basis.from_occupation(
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
    report = cap_policy.log_memory_budget(10_000, 100, comm=comm, verbose=comm.rank == 0)
    assert report["available_per_rank"] > 0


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

    from impurityModel.ed import groundstate, gs_problem, sector_search, selfenergy, susceptibility

    for module in (gs_problem, sector_search):
        src = Path(module.__file__).read_text()
        assert "resolve_cap_policy(" in src, module.__name__
    for module in (selfenergy, susceptibility):
        src = Path(module.__file__).read_text()
        assert "solve_valence_ground_state(" in src, f"{module.__name__} bypasses the ground-state stage"
    for module in (selfenergy, susceptibility, groundstate, sector_search, gs_problem):
        src = Path(module.__file__).read_text()
        assert "suggest_truncation_threshold(" not in src, f"{module.__name__} sizes a cap on its own"


def test_the_ground_state_sizing_reads_gs_num_wanted(monkeypatch):
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)
    unset = cap_policy.suggest_gs_truncation_threshold(58, room=5 * 2**29)
    monkeypatch.setenv("GS_NUM_WANTED", "105")
    assert cap_policy.suggest_gs_truncation_threshold(58, room=5 * 2**29) < unset


def test_the_double_counting_search_resolves_its_cap_like_every_other_driver():
    """Parity by construction: both DC contexts size through `resolve_cap_policy`, the one resolver
    `calc_selfenergy` uses, so the dc a search finds is the dc of the ground state the self-energy
    then solves -- not by two sizers happening to agree."""
    from pathlib import Path

    from impurityModel.ed import dc_gap, dc_occupation, dc_peak, dc_sector_context

    src = "".join(Path(m.__file__).read_text() for m in (dc_sector_context, dc_peak, dc_gap, dc_occupation))
    assert src.count("resolve_cap_policy(") == 2
    assert "suggest_gs_truncation_threshold(" not in src and "suggest_truncation_threshold(" not in src


def test_the_constants_of_the_price_mirror_the_solve():
    from impurityModel.ed import cipsi_solver, sector_solver

    assert me._WINDOW_EIGENSTATE_PAD == cipsi_solver._EIGENSTATE_PAD
    assert me._WINDOW_RANDOM_COLUMNS == cipsi_solver._MIN_RANDOM_COLUMNS
    assert me._WINDOW_COPIES == sector_solver._MOST_COPIES
    assert me._SELECTION_STATES == cipsi_solver._STATES_AT_ONCE


def test_the_dearer_of_the_class_expansions_and_the_window_is_priced():
    """The more states the window holds, the more copies a level may have, and the wider and deeper is its Krylov space.
    Four states at once is what a selection round scores, however many there are."""
    local, nnz, fanout = 25_000, 16.7, 4.3
    prices = [
        me.estimate_gs_peak_bytes(2 * local, 102, 2, nnz, selection_fanout=fanout, window_states=n)
        for n in (0, 1, 3, 30, 100, 200)
    ]
    assert prices == sorted(prices) and prices[0] < prices[3]
    # From 31 states on the start block has its largest width, and only the depth grows.
    vectors = [me.gs_krylov_bytes(2 * local, local, 32, n + 10, fewest=True) for n in (100, 200)]
    assert prices[5] - prices[4] == vectors[1] - vectors[0] > 0


@pytest.mark.parametrize(
    "orbitals, connectivity, states, n, measured",
    [(110, (5.1, 1.0), 13, 19_997, 39.3), (38, (27.1, 10.1), 4, 19_812, 54.4)],
    ids=["nio_10", "smo_3"],
)
def test_the_price_of_the_window_is_near_the_measured_one(monkeypatch, orbitals, connectivity, states, n, measured):
    """Two stored workloads on one rank with a cap of 20,000 (``gs_phase_memory``, MiB). The connectivity is what the
    probe measures there. The price sets a cap to start from, so it only has to be near."""
    monkeypatch.delenv("GS_NUM_WANTED", raising=False)
    nnz, fanout = connectivity
    predicted = me.estimate_gs_peak_bytes(n, orbitals, 1, nnz, selection_fanout=fanout, window_states=states) / 2**20
    assert measured / 1.6 <= predicted <= 1.6 * measured, predicted


@pytest.fixture
def fixed_auto_cap(monkeypatch):
    """The memory probe pinned to a constant: the auto cap is otherwise re-derived from live ``MemAvailable``,
    so two calls in one test can differ by whatever else the machine did in between."""
    monkeypatch.setattr(cap_policy, "suggest_gs_truncation_threshold", lambda *a, **k: 40_000)
    return 40_000


def test_a_cap_ledger_records_the_automatic_cap_and_limits_nothing(fixed_auto_cap, capsys):
    """Every call may take the memory that is free now, whatever an earlier one had: a ceiling lowered the cap of the
    self-energy to the one the double-counting search before it had run at."""
    for ledger in (cap_policy.CapLedger(), cap_policy.CapLedger(ceiling=10_000), cap_policy.CapLedger(ceiling=90_000)):
        policy, _ = cap_policy.resolve_cap_policy(None, 58, comm=None, log="always", ledger=ledger)
        assert policy.gs == ledger.resolved == fixed_auto_cap
        line = next(ln for ln in capsys.readouterr().out.splitlines() if "determinant cap:" in ln)
        assert "GS 40,000 (auto" in line


def test_a_cap_ledger_leaves_a_user_cap_alone():
    ledger = cap_policy.CapLedger()
    policy, _ = cap_policy.resolve_cap_policy(5000, 58, comm=None, log="never", ledger=ledger)
    assert policy.gs == 5000 and not policy.from_memory
    assert ledger.resolved is None
