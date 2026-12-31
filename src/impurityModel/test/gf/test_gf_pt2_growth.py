"""The second-order growth rule (``pt2_tol``) on the six-orbital SIAM, against the dense resolvent.

Pinned: the pruned recurrence is the exact resolvent of ``H`` on what the rule kept (the restart makes it so); the
error in ``G`` is inside the budget when the frontier is scored every block; a vanishing budget reaches the closure;
the cap is filled by score; the retained set does not depend on the rank count; and a unit with no real-frequency
window falls back to the amplitude rule instead of failing.
"""

import types

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import gf_growth_score
from impurityModel.ed.gf_convergence import _gf_eval_meshes
from impurityModel.ed.gf_growth_score import GrowthScorer, pt2_mesh
from impurityModel.ed.gf_primitives import SupportDecisions
from impurityModel.ed.gf_solvers import block_Green_sparse
from impurityModel.ed.greens_function import calc_G
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant
from impurityModel.ed.node_memory import MemoryLimit
from impurityModel.test.gf.test_gf_truncation import _redistribute_as_width1
from impurityModel.test.support.gf_oracles import DELTA, MATSUBARA, OMEGA, _dense_G_on, _seed_basis, _seeds, _siam_6

CLOSURE = 18


@pytest.fixture(autouse=True)
def _knobs(monkeypatch):
    monkeypatch.setenv("APPLY_ROW_CHUNKS", "1")
    monkeypatch.setattr(gf_growth_score, "PT2_SCORE_EVERY", 1)


def _run(pt2_tol, cap=np.inf, comm=None, meshes="real", memory=None, **kwargs):
    basis = _seed_basis(cap=cap, comm=comm)
    basis.memory_limit = memory
    full = _seeds()
    seeds = _redistribute_as_width1(basis, full if comm is None or comm.rank == 0 else None, len(full))
    info = {}
    em = _gf_eval_meshes(None, OMEGA, 0, DELTA, [0.0]) if meshes == "real" else meshes
    a, b, r = block_Green_sparse(
        _siam_6(),
        seeds,
        basis,
        DELTA,
        verbose=False,
        cap_info=info,
        prune_tol=kwargs.pop("prune_tol", 0.0),
        pt2_tol=pt2_tol,
        eval_meshes=em,
        **kwargs,
    )
    return calc_G(a, b, r, OMEGA, 0.0, DELTA), info


def _keys(info, comm=None):
    keys = info["proxy"].retained_keys()
    if comm is not None:
        keys = [k for part in comm.allgather(keys) for k in part]
    return sorted(set(keys))


@pytest.mark.parametrize("tau", [0.3, 0.1, 0.01, 1e-3])
def test_the_rule_is_the_exact_resolvent_of_what_it_kept_and_the_error_is_inside_the_budget(tau):
    g_ref, _ = _run(1e-12)
    g, info = _run(tau)
    z = OMEGA + 1j * DELTA
    np.testing.assert_allclose(g, _dense_G_on(_keys(info), z), atol=1e-9)
    assert abs(g - g_ref).max() / abs(g_ref).max() <= 2 * tau


def test_a_vanishing_budget_reaches_the_closure_and_a_large_one_prunes():
    _g, tight = _run(1e-12)
    _g, loose = _run(0.3)
    assert len(_keys(tight)) == CLOSURE
    assert len(_keys(loose)) < CLOSURE


def test_the_retained_set_grows_as_the_budget_shrinks():
    sizes = [len(_keys(_run(t)[1])) for t in (0.3, 0.01, 1e-12)]
    assert sizes == sorted(sizes)


def test_a_cap_binds_under_the_rule():
    _g, info = _run(1e-12, cap=14)
    assert len(_keys(info)) <= 14


def test_a_matsubara_only_unit_falls_back_to_the_amplitude_rule():
    mats = [np.asarray(MATSUBARA, dtype=complex)]
    g, info = _run(1e-3, meshes=mats)
    g_amp, info_amp = _run(None, meshes=mats, prune_tol=1e-3)
    assert _keys(info) == _keys(info_amp)
    np.testing.assert_allclose(g, g_amp, atol=1e-12)


def test_the_two_rules_are_exclusive():
    with pytest.raises(ValueError, match="replaces the amplitude rule"):
        _run(1e-3, prune_tol=1e-3)


def test_the_mesh_spans_the_union_of_the_states_windows_and_needs_a_real_axis():
    z1 = np.linspace(-2, 2, 9) + 0.1j
    z2 = np.linspace(-1, 5, 9) + 0.1j
    zs, why = pt2_mesh([np.concatenate([z1, z2])], 7)
    assert why is None and len(zs) == 7
    assert zs.real.min() == -2 and zs.real.max() == 5 and np.allclose(zs.imag, 0.1)
    assert pt2_mesh([np.asarray(MATSUBARA)])[0] is None
    assert pt2_mesh(None)[0] is None
    assert pt2_mesh([np.array([0.1j, 0.2j + 1.0])])[0] is None  # too few points


def test_the_mesh_drop_removes_points_that_never_carry_mass():
    sc = GrowthScorer(np.linspace(-1, 1, 5) + 0.1j, 1e-3, None, every=1, drop=1e-2, drop_blocks=2)
    from impurityModel.ed.gf_shift_recycling import ShiftedGalerkin

    sc.acc = ShiftedGalerkin(sc.zs0, 4)
    sc.note_mass(np.array([1.0, 0.0, 1.0, 0.0, 1.0]))
    assert not sc.dropped
    sc.note_mass(np.array([1.0, 0.0, 1.0, 0.0, 1.0]))
    assert sc.dropped and list(sc.kept) == [0, 2, 4] and sc.acc.n_z == 3


@pytest.mark.mpi
@pytest.mark.parametrize("tau", [0.1, 1e-3])
def test_the_retained_set_does_not_depend_on_the_rank_count(tau):
    comm = MPI.COMM_WORLD
    _g, serial = _run(tau)
    g, info = _run(tau, comm=comm)
    assert _keys(info, comm) == _keys(serial)
    np.testing.assert_allclose(g, _run(tau)[0], atol=1e-9)


def test_a_row_that_the_present_block_does_not_reach_is_scored_by_the_blocks_before_it():
    """On a chain two ranks left out the two rows of highest score: their amplitude in the block that was decided on is
    zero, to the last bit there and to rounding on one rank. They came in a scoring later, G changed by 3e-4."""
    from impurityModel.ed.gf_recurrence import _Admission

    seen = []
    scorer = types.SimpleNamespace(
        acc=object(),
        due=lambda: True,
        scores=lambda slots, diag: (seen.append(list(slots)) or np.array([0.5, 0.0, 0.1]), np.ones(1)),
        cutoff=lambda s: 0.05,
        note_mass=lambda mass: None,
        note_decision=seen.append,
    )
    matrix = types.SimpleNamespace(k_diagonal=lambda: np.zeros(9))
    d = SupportDecisions(None, cap=100, global_count=7)
    support = types.SimpleNamespace(
        decisions=d, scorer=scorer, matrix=matrix, pt2=True, prunes=True, _shell_admitted=True, _shell_pending=False
    )
    wf = np.array([[0.0, 0.0], [1.0, 0.0], [1e-9, 0.0]])
    admitted = _Admission(support, 1e-6)._decide(np.array([4, 5, 8]), wf, None)
    assert list(admitted) == [4, 8] and seen == [[4, 5, 8], 2] and d.global_count == 9


@pytest.mark.parametrize("tau", [1e-3, 1e-12])
def test_the_quiet_stop_ends_growth_early_and_leaves_the_basis_of_the_unstopped_run(tau, monkeypatch):
    g_stop, stopped = _run(tau)
    monkeypatch.setattr(gf_growth_score, "PT2_QUIET_BLOCKS", 10**9)
    g_full, full = _run(tau)
    # Where the growth reaches every determinant H can (tau 1e-12), the support closes and both runs end there, the
    # closure stop coming no later than the quiet one. Without the quiet stop a growth that admits nothing more still
    # ends, ``stalled`` after |P| vectors (tau 1e-3), which may be the same block.
    if full["closed"] or full["pt2"]["stop"] == "stalled":
        assert stopped["passes"]["growth_blocks"] <= full["passes"]["growth_blocks"]
    else:
        assert stopped["passes"]["growth_blocks"] < full["passes"]["growth_blocks"]
    assert _keys(stopped) == _keys(full)
    np.testing.assert_allclose(g_stop, g_full, atol=1e-10)


def test_the_stop_clock_is_twice_the_last_admission_and_at_least_the_quiet_floor():
    sc = GrowthScorer(np.linspace(-1, 1, 3) + 0.1j, 1e-3, None)
    sc.blocks = 15
    assert not sc.quiet()
    sc.blocks = 16
    assert sc.quiet()  # nothing ever admitted: the floor alone
    sc.last_active = 20
    sc.blocks = 39
    assert not sc.quiet()
    sc.blocks = 40
    assert sc.quiet()
    sc.last_active = 4
    sc.blocks = 19
    assert not sc.quiet()
    sc.blocks = 20
    assert sc.quiet()  # the floor (16 quiet blocks) outweighs "twice the last admission" (8)


def _decide(sc, block, mass_over_tau, n_admitted):
    """One scored decision as the growth books it: the cut weighs the frontier, then the decision is noted."""
    sc.blocks = block
    sc.cutoff(np.array([mass_over_tau * sc.tau]))
    sc.note_decision(n_admitted)


def test_a_trickle_of_admissions_at_the_budget_does_not_keep_the_growth_alive():
    """LMO Mn7 (gf_pt2_tol 1e-6): after an early burst the frontier's mass sat at ~tau, and the cut admitted a row
    whenever it crept over (1.0-1.5 tau). Each such row reset the stop clock: 49,843 blocks instead of ~350. An
    admission from a frontier within PT2_ACTIVE_MASS tau is not activity; the burst is."""
    sc = GrowthScorer(np.linspace(-1, 1, 3) + 0.1j, 1e-6, None)
    for block, m in ((8, 4.0), (12, 22.0), (16, 2.04)):
        _decide(sc, block, m, 50)
    assert sc.last_active == 16
    stopped = None
    for block in range(20, 50_000, 4):
        _decide(sc, block, 1.05 + 0.5 * ((block // 4) % 2), 1)  # one row at every decision, the mass at 1.05-1.55 tau
        if sc.quiet():
            stopped = block
            break
    assert stopped == 32, "twice the last admission from a frontier above 2 tau (block 16)"
    assert sc.last_admission == stopped and sc.admitted == 150 + (stopped - 16) // 4


def test_a_frontier_whose_score_mass_is_still_rising_keeps_the_growth_alive():
    """The rule may admit nothing for many blocks while ``rho`` builds up (SMO unit 7: more than 16): a record of the
    frontier's mass is activity, exactly as an admission is."""
    from impurityModel.ed.gf_shift_recycling import ShiftedGalerkin

    sc = GrowthScorer(np.linspace(-1, 1, 3) + 0.1j, 1e-3, None, drop=0.0)
    sc.acc = ShiftedGalerkin(sc.zs0, 4)
    for block, top in ((4, 1e-6), (8, 1e-5), (12, 1e-4), (16, 5e-5), (20, 2e-4)):
        sc.blocks = block
        sc.note_mass(np.array([0.0, top, top / 2]))
        assert not sc.quiet()
    assert sc.last_rise == 20 and sc.peak_mass == 2e-4
    sc.blocks = 39
    assert not sc.quiet()
    sc.blocks = 40
    assert sc.quiet()


def test_the_unit_reports_where_its_rows_came_from(capsys):
    _g, info = _run(1e-12)
    rec = info["pt2"]
    assert rec["mesh_points"] == gf_growth_score.PT2_MESH_POINTS and rec["mesh_points_kept"] <= rec["mesh_points"]
    # The rule admits every determinant H reaches (CLOSURE, below): the support closes, which ends the growth.
    assert rec["rule_rows"] > 0 and rec["stop"] == "closed"
    n_seed = len({k for seed in _seeds() for k in seed.keys()})
    assert rec["first_shell_rows"] + rec["rule_rows"] + n_seed == CLOSURE
    assert "pt2" not in _run(None, prune_tol=1e-3)[1]


def test_a_unit_that_never_grew_is_not_cut_by_the_quiet_stop(monkeypatch):
    """Started on the closure there is no frontier: nothing is admitted and nothing is restarted, so the recurrence
    must run to its own convergence -- the quiet stop would leave a truncated continued fraction."""
    from impurityModel.ed.manybody_basis import Basis
    from impurityModel.test.support import gf_oracles as O

    closure = _keys(_run(1e-12)[1])

    def run(pt2):
        basis = Basis(O._IMP, O._BATHS, initial_basis=closure, truncation_threshold=np.inf, comm=None, verbose=False)
        em = _gf_eval_meshes(None, OMEGA, 0, DELTA, [0.0])
        a, b, r = block_Green_sparse(
            _siam_6(), _seeds(), basis, DELTA, verbose=False, cap_info={}, prune_tol=0.0 if pt2 else 1e-3,
            pt2_tol=pt2, eval_meshes=em,
        )  # fmt: skip
        return calc_G(a, b, r, OMEGA, 0.0, DELTA)

    monkeypatch.setattr(gf_growth_score, "PT2_QUIET_BLOCKS", 2)
    np.testing.assert_allclose(run(1e-3), run(None), atol=1e-9)


def test_the_capped_unit_books_the_rows_the_cap_let_in_not_the_candidates():
    _g, info = _run(1e-12, cap=12)
    rec = info["pt2"]
    n_seed = len({k for seed in _seeds() for k in seed.keys()})
    assert len(_keys(info)) == 12 and rec["first_shell_rows"] == 5 and rec["rule_rows"] == 12 - n_seed - 5


@pytest.mark.parametrize("comm", [None, pytest.param(MPI.COMM_WORLD, marks=pytest.mark.mpi)], ids=["serial", "mpi"])
def test_a_breakdown_off_the_scoring_cadence_is_scored_before_it_ends_the_growth(comm, monkeypatch):
    """With local reorthogonalization the recurrence on the growing support detects that its Krylov space closed on
    ``P`` -- here on 8 of the 18 determinants, on a block off the cadence of 4 that may admit nothing. The step is
    redone with the decision scored, the rows it admits keep the recurrence going, and the growth reaches the closure
    the every-block cadence reaches (without the redo: 8 rows, G 17 % off)."""
    from impurityModel.ed import BlockLanczosCore

    monkeypatch.setattr(BlockLanczosCore, "LOCAL_REORT", True)
    g1, tight = _run(1e-12)
    monkeypatch.setattr(gf_growth_score, "PT2_SCORE_EVERY", 4)
    g4, info = _run(1e-12, comm=comm)
    assert _keys(info, comm) == _keys(tight) and len(_keys(tight)) == CLOSURE
    np.testing.assert_allclose(g4, g1, atol=1e-9)


def test_a_step_that_is_redone_goes_on_with_the_rows_it_has_admitted(monkeypatch):
    """A chain of four orbitals with a weak link, the seed on the first and ``P`` starting as the first two. The second
    step meets the first determinant outside, over the weak link, and admits it as the first shell, though the residual
    there is below what a breakdown is. The step is redone on the larger ``P``."""
    monkeypatch.setattr(gf_growth_score, "PT2_SCORE_EVERY", 4)
    hops = {(0, 0): 1.0, (0, 1): 0.7, (1, 1): -0.5, (1, 2): 1e-12, (2, 2): 0.3, (2, 3): 0.6, (3, 3): 0.2}
    terms = {((i, "c"), (j, "a")): t for (a, b), t in hops.items() for i, j in {(a, b), (b, a)}}
    dets = [SlaterDeterminant.from_bytes(bytes([1 << (7 - orb)]).ljust(8, b"\0")) for orb in range(4)]
    basis = Basis({0: [[0]]}, ({0: [[1, 2, 3]]}, {0: []}), initial_basis=dets[:2], comm=None, verbose=False)
    info = {}
    em = _gf_eval_meshes(None, OMEGA, 0, DELTA, [0.0])
    seed = ManyBodyState({dets[0]: 1.0}, width=1)
    a, b, r = block_Green_sparse(
        ManyBodyOperator(terms), [seed], basis, DELTA, verbose=False, cap_info=info, pt2_tol=1e-3, eval_meshes=em
    )
    assert set(info["proxy"].retained_keys()) > set(dets[:2])
    h = np.array([[hops.get((min(i, j), max(i, j)), 0.0) for j in range(4)] for i in range(4)])
    exact = [np.linalg.inv((w + 1j * DELTA) * np.eye(4) - h)[0, 0] for w in OMEGA]
    np.testing.assert_allclose(calc_G(a, b, r, OMEGA, 0.0, DELTA)[:, 0, 0], exact, atol=1e-9)


def test_a_finished_growth_releases_the_accumulator(monkeypatch):
    made = []
    real = GrowthScorer.__init__

    def spy(self, *a, **k):
        real(self, *a, **k)
        made.append(self)

    monkeypatch.setattr(GrowthScorer, "__init__", spy)
    _run(1e-3)
    assert made and all(sc.acc is None and sc._stash is None and not sc._queue and not sc._alphas for sc in made)


def test_the_accumulators_price_is_what_it_takes():
    """Before the first fold it is priced for blocks as wide as the seeds, afterwards at the width they have."""
    from impurityModel.ed.gf_shift_recycling import ShiftedGalerkin

    sc = GrowthScorer(np.linspace(-1, 1, 31) + 0.1j, 1e-3, None)
    sc.scored = 1  # what a decision needs beside it is the next test's
    assert sc.bytes_for(1000, 3) == 1000 * 31 * (3 + 3) * 8 and sc.held_bytes == 0
    sc.thin()
    assert sc.bytes_for(1000, 3) == 1000 * 16 * (3 + 3) * 8
    sc.acc = ShiftedGalerkin(sc.zs, 100, dtype=gf_growth_score.PT2_ACC_DTYPE)
    rng = np.random.default_rng(0)
    alpha, beta = np.eye(3, dtype=complex), np.eye(3, dtype=complex)[:2]
    sc.acc.step(rng.standard_normal((100, 3)) + 0j, alpha)
    assert (
        sc.held_bytes == sc.acc.nbytes == sc.bytes_for(100, 77)
    ), "the width of a recurrence yet to start is no matter"
    sc.acc.step(rng.standard_normal((100, 2)) + 0j, alpha[:2, :2], beta)
    assert sc.held_bytes == sc.acc.nbytes == 100 * 16 * (3 + 2) * 8, "a column has gone"


def test_the_first_decision_takes_what_it_is_priced_at():
    """Its rows are those of all determinants reached, eight times the seeds of a large SrMnO3 unit, and nothing has
    shown yet what it takes. The products of the blocks since the last decision wait for it; then come its own ones."""
    from impurityModel.ed.manybody_basis import collective_mass_cutoff
    from impurityModel.test.support.memory import resident_peak

    rows, width = 400_000, 2
    sc = GrowthScorer(np.linspace(-1, 1, 16) + 0.1j, 1e-3, None, every=4)
    price = sc.bytes_for(rows, width)
    rng = np.random.default_rng(0)
    products = [rng.standard_normal((rows, 2 * width)) for _ in range(3)]
    alpha, beta = np.eye(width, dtype=complex), 0.5 * np.eye(width, dtype=complex)
    slots = np.arange(rows)

    def decide():
        for block in range(4):
            sc.stash(products[block % 3].view(complex).copy())
            if block < 3:
                sc.fold(alpha, beta)
        diagonal = np.ones(rows, dtype=complex)
        sc.fold(alpha, beta)
        s, _mass = sc.scores(slots, diagonal.real[slots])
        return (s > collective_mass_cutoff(s, 0.5 * s.sum(), None)) & (s > 0.0)

    chosen, taken = resident_peak(decide)
    assert chosen.any() and not chosen.all()
    # The product the decision is about is not in the price: what the growth has taken so far has one like it.
    assert 0.8 * price < taken - 16 * width * rows < price, (taken / rows, price / rows)
    sc.note_decision(0)
    assert sc.bytes_for(rows, width) == sc.held_bytes, "from now on it is measured"


def test_the_diagonal_of_K_takes_little_more_than_itself(monkeypatch):
    from impurityModel.ed import DistributedSparseMatrix as dsm
    from impurityModel.test.support.memory import resident_peak

    matrix = dsm.DistributedSparseMatrix(ManyBodyOperator({((o, "c"), (o, "a")): 0.1 * o for o in range(64)}), 1)
    keys = np.unique(np.random.default_rng(0).integers(0, 2**63, 600_000, dtype=np.uint64))
    matrix._slots_of_packed(keys)
    diagonal, taken = resident_peak(matrix.k_diagonal)
    assert len(diagonal) == len(keys) and np.count_nonzero(diagonal) == len(keys)
    assert taken < 30 * len(keys), taken / len(keys)


@pytest.mark.parametrize("exists", [False, True])
def test_thinning_keeps_every_other_point_and_the_ends(exists, monkeypatch):
    from impurityModel.ed.gf_shift_recycling import ShiftedGalerkin

    handed_back = []
    monkeypatch.setattr(gf_growth_score, "release_freed_heap", lambda: handed_back.append(1))
    sc = gf_growth_score.GrowthScorer(np.linspace(-1, 1, 31) + 0.1j, 1e-3, None)
    if exists:
        sc.acc = ShiftedGalerkin(sc.zs, 4)
    sc._live[[0, 3, 4]] = True
    sc.thin()
    assert sc.thinned and sc.kept.size == 16 and sc.kept[0] == 0 and sc.kept[-1] == 30
    np.testing.assert_array_equal(sc.zs, np.linspace(-1, 1, 31)[::2] + 0.1j)
    assert list(np.flatnonzero(sc._live)) == [0, 2], "what is known of the points that stay"
    assert len(handed_back) == exists
    if exists:
        np.testing.assert_array_equal(sc.acc.zs, sc.zs)


PLENTY = MemoryLimit(2**60)


def _memory_answers(monkeypatch, *answers):
    """A unit under the limit :data:`PLENTY` asks for memory and is told these numbers, then that all it wants fits."""
    left = list(answers)
    monkeypatch.setattr(SupportDecisions, "note_memory", lambda self, apart=0: None)
    monkeypatch.setattr(SupportDecisions, "memory_for", lambda self, n, *more: left.pop(0) if left else n)
    return left


def test_a_halved_mesh_keeps_the_rule_and_says_so(monkeypatch):
    left = _memory_answers(monkeypatch, 0)
    _g, info = _run(1e-3, memory=PLENTY)
    assert not left and "declined" not in info["pt2"] and info["pt2"]["mesh_thinned"]
    assert info["pt2"]["mesh_points_kept"] <= 16
    assert info["passes"]["growth_rule"] == "second-order rule (gf_pt2_tol 0.001, mesh halved to fit the memory)"


@pytest.mark.mpi
def test_an_accumulator_that_does_not_fit_hands_the_unit_to_the_amplitude_rule_in_the_same_mode(monkeypatch):
    """Asked at the first decision, where |K| is known: a refusal drops the scorer and the unit grows by
    the amplitude rule at its default: the rows and G of a unit that asked for it, with the reason on the record."""
    from impurityModel.ed.options import DEFAULT_GF_PRUNE_TOL

    comm = MPI.COMM_WORLD
    comm = comm if comm.size > 1 else None
    g_amp, info_amp = _run(None, comm=comm, prune_tol=DEFAULT_GF_PRUNE_TOL)
    left = _memory_answers(monkeypatch, 0, 0)
    g, info = _run(1e-3, comm=comm, memory=PLENTY)
    assert not left, "asked once more with the halved mesh"
    assert "no memory for its scores" in info["pt2"]["declined"] and "pt2" not in info_amp
    # The unit summary (the one line every unit gets on rank 0's output) says which rule it grew by, and why.
    rule = info["passes"]["growth_rule"]
    assert rule.startswith(f"amplitude rule {DEFAULT_GF_PRUNE_TOL:g}, not gf_pt2_tol 0.001: there is no memory for its")
    assert "growth_rule" not in info_amp["passes"]
    np.testing.assert_allclose(g, g_amp, atol=1e-12)
    assert _keys(info, comm) == _keys(info_amp, comm)


def test_the_diagonal_of_K_is_computed_once_per_determinant_and_equals_the_uncached_one():
    """The rule reads ``H_ff`` of the frontier at every scored decision: only the slots appended since the last call
    are computed, and the cached array is the one a fresh computation over all of ``K`` gives."""
    made = []
    from impurityModel.ed import DistributedSparseMatrix as dsm

    real = dsm.DistributedSparseMatrix.k_diagonal

    def spy(self):
        before = len(self._k_diag)
        out = real(self)
        made.append((before, len(out)))
        fresh = np.zeros(self.n_k_local, dtype=complex)
        keys, kslots = self.sorted_k()
        fresh[kslots] = self.hop.diagonal(keys)
        np.testing.assert_array_equal(out, fresh)
        assert not out.flags.writeable
        return out

    import pytest as _pytest

    with _pytest.MonkeyPatch.context() as mp:
        mp.setattr(dsm.DistributedSparseMatrix, "k_diagonal", spy)
        _run(1e-12)
    assert len(made) > 2 and made[0][0] == 0
    assert any(b == n for b, n in made[1:]), "a call with no new slot computes nothing"
    assert any(0 < b < n for b, n in made[1:]), "a grown K computes only its new slots"


def test_scores_are_current_on_the_cadence_whatever_the_fold_batch(monkeypatch):
    """The accumulator is stepped with the queued blocks in one sweep before a scored decision reads it: the retained
    set and G do not depend on how many blocks a sweep folds."""
    monkeypatch.setattr(gf_growth_score, "PT2_SCORE_EVERY", 4)
    g_batched, batched = _run(1e-6)
    monkeypatch.setattr(gf_growth_score, "PT2_FOLD_BATCH", 1)
    g_single, single = _run(1e-6)
    assert _keys(batched) == _keys(single)
    np.testing.assert_allclose(g_batched, g_single, atol=1e-12)


def _restart_with_and_without_the_drop(monkeypatch, tau, comm):
    """``(drops, G with the drop, G without it, info)`` of one unit: the drop is spied on, then disabled."""
    from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix

    real = DistributedSparseMatrix.drop_frontier
    drops = []

    def spy(self):
        n_k = self.n_k_local
        out = real(self)
        drops.append((out, n_k, self.n_k_local, self.n_p_local))
        return out

    monkeypatch.setattr(DistributedSparseMatrix, "drop_frontier", spy)
    g, info = _run(tau, comm=comm)
    monkeypatch.setattr(DistributedSparseMatrix, "drop_frontier", lambda self: False)
    g_kept, info_kept = _run(tau, comm=comm)
    return drops, g, g_kept, info, info_kept


@pytest.mark.parametrize("tau", [0.1, 1e-3])
def test_the_restart_drops_the_rows_outside_p_and_its_green_function_is_bitwise_unchanged(tau, monkeypatch):
    """No refinement follows a second-order growth, so the restart runs on ``P H P`` alone (``drop_frontier``): the
    continued fraction is bitwise the one on the whole discovered matrix, and the unit still reports the |K|/|P| its
    growth reached."""
    drops, g, g_kept, info, info_kept = _restart_with_and_without_the_drop(monkeypatch, tau, None)
    assert len(drops) == 1 and drops[0][0] is True
    _ok, n_k_before, n_k_after, n_p = drops[0]
    assert n_k_before > n_p == n_k_after, "the fixture must have a frontier to drop"
    np.testing.assert_array_equal(g, g_kept)
    assert info["k_over_p"] == info_kept["k_over_p"] > 1.0
    assert info["passes"]["restart_blocks"] == info_kept["passes"]["restart_blocks"] > 0


@pytest.mark.mpi
@pytest.mark.parametrize("tau", [0.1, 1e-3])
def test_the_dropped_frontier_restart_is_bitwise_unchanged_on_every_rank(tau, monkeypatch):
    comm = MPI.COMM_WORLD
    drops, g, g_kept, info, info_kept = _restart_with_and_without_the_drop(monkeypatch, tau, comm)
    assert len(drops) == 1 and drops[0][0] is True
    np.testing.assert_array_equal(g, g_kept)
    assert info["k_over_p"] == info_kept["k_over_p"]


@pytest.mark.parametrize("comm", [None, pytest.param(MPI.COMM_WORLD, marks=pytest.mark.mpi)], ids=["serial", "mpi"])
@pytest.mark.parametrize("cap", [np.inf, 12, 4], ids=["converged", "capped", "capped at the start"])
@pytest.mark.parametrize("rule", ["second order", "declined", "amplitude"])
def test_a_unit_with_plans_stores_no_columns_while_it_grows(comm, cap, rule, monkeypatch):
    """``MATVEC_APPLY_PLAN``: the matrix stays without columns until the growth is over, whichever rule it grows by, and
    whoever asks for memory is told how much will come. Rows and G are those of a unit that stores them."""
    from impurityModel.ed import gf_recurrence, memory_estimate

    comm = comm if comm is not None and comm.size > 1 else None
    tolerances = dict(pt2_tol=None, prune_tol=1e-3) if rule == "amplitude" else dict(pt2_tol=1e-3)
    monkeypatch.setattr(
        memory_estimate, "MATRIX_ELEMENT_BYTES", 10**4
    )  # columns so small take no more than the plan they replace
    seen, to_come = [], []
    real = gf_recurrence._Admission.decide

    def spy(self, *args):
        matrix, scorer = self.support.matrix, self.support.scorer
        seen.append((matrix.columns_pending, matrix.nnz, scorer is not None))
        to_come.append(matrix.pending_bytes)
        return real(self, *args)

    monkeypatch.setattr(gf_recurrence._Admission, "decide", spy)

    def run():
        with pytest.MonkeyPatch.context() as mp:
            if rule == "declined":
                _memory_answers(mp, 0, 0)
            return _run(cap=cap, comm=comm, memory=PLENTY, **tolerances)

    monkeypatch.setenv("MATVEC_APPLY_PLAN", "0")
    g, info = run()
    assert all(not pending for pending, _nnz, _scorer in seen) and not any(to_come)
    n_steps = len(seen)
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "1")
    g_plans, info_plans = run()
    with_plans = seen[n_steps:]
    assert len(with_plans) == n_steps
    assert all(pending and nnz == 0 for pending, nnz, _scorer in with_plans)
    assert cap == 4 or with_plans
    if cap != 4:
        assert ("declined" in (info["pt2"] if rule != "amplitude" else {})) == (rule == "declined")
        assert (comm.allreduce(sum(to_come)) if comm is not None else sum(to_come)) > 0
    assert _keys(info_plans, comm) == _keys(info, comm)
    np.testing.assert_allclose(g_plans, g, atol=1e-12)
