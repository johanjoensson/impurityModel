"""Tests for CIPSI basis truncation (top-K amplitude selection + capped expansion)."""

import itertools

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.block_structure import BlockStructure
from impurityModel.ed.cipsi_solver import CIPSISolver
from impurityModel.ed.eigensolvers import Within
from impurityModel.ed.manybody_basis import (
    Basis,
    collective_first_keys,
    collective_mass_cutoff,
    collective_top_k_bounds,
)
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant
from impurityModel.ed.ManyBodyUtils import applyOp as applyOp_test
from impurityModel.test.support.ground_state import calc_gs

IMPURITY_ORBITALS = {0: [[0, 1]]}
BATH_STATES = ({0: [[2, 3]]}, {0: [[4, 5]]})
N_SPIN_ORBITALS = 6


def _det(occupied):
    """SlaterDeterminant with the given orbitals occupied (MSB-first bit convention)."""
    chunk = 0
    for orb in occupied:
        chunk |= 1 << (63 - orb)
    return SlaterDeterminant((chunk,))


def _four_electron_dets(n):
    """The first n four-electron determinants in 6 spin-orbitals."""
    dets = [_det(occ) for occ in itertools.combinations(range(N_SPIN_ORBITALS), 4)]
    assert n <= len(dets)
    return dets[:n]


def _redistribute_single_as_width1(basis, psi):
    """Redistribute a single seed (populated on one rank, an empty placeholder on the
    others) through an explicit width-1 block, then unpack back to a flat state.

    A bare ``ManyBodyState({})`` placeholder is the width-0 polymorphic zero once the
    flat and block classes merge (Phase 7 step 3) -- an asymmetric mismatch against the
    populated (eventually width-1) seed on the owning rank that would deadlock
    redistribute_psis' collective. from_states forces an explicit width-1 block on
    every rank instead."""
    (out,) = basis.redistribute_psis(ManyBodyState.from_states([psi]))[0].to_states()
    return out


def _make_basis(comm, truncation_threshold=np.inf):
    return Basis.from_occupation(
        IMPURITY_ORBITALS,
        BATH_STATES,
        nominal_impurity_occ={0: 2},
        truncation_threshold=truncation_threshold,
        comm=comm,
        verbose=False,
    )


def _all_retained(basis):
    """Global sorted list of the basis determinants (identical on every rank)."""
    local = list(basis.local_basis)
    if basis.is_distributed:
        gathered = basis.comm.allgather(local)
        return sorted(det for part in gathered for det in part)
    return sorted(local)


# ---------------------------------------------------------------------------
# collective_top_k_bounds: the cutoff that leaves out a group of near-ties
# ---------------------------------------------------------------------------


def _cutoff(scores, k, comm):
    """The cutoff above which at most ``k`` scores lie: no member of a near-tie group that does not fit whole."""
    return collective_top_k_bounds(scores, k, comm)[0]


def test_collective_cutoff_serial_top_k():
    scores = np.array([0.1, 0.7, 0.3, 0.9, 0.5])
    cutoff = _cutoff(scores, 2, None)
    assert np.count_nonzero(scores > cutoff) == 2
    assert set(scores[scores > cutoff]) == {0.9, 0.7}


def test_collective_cutoff_underfull_keeps_all_nonzero():
    scores = np.array([0.4, 0.2, 0.0])
    cutoff = _cutoff(scores, 10, None)
    assert np.count_nonzero(scores > cutoff) == 2  # exact zeros are never "above"


def test_collective_cutoff_empty_scores():
    assert _cutoff(np.array([]), 3, None) == 0.0


@pytest.mark.mpi
def test_collective_cutoff_mpi_agrees_and_caps():
    comm = MPI.COMM_WORLD
    # Three distinct scores per rank so the global pool always has >= 3 values (the top-3
    # request stays well-defined even at -n 1); interleaved so the top 3 span >= 2 ranks
    # when size > 1. Values are 1 .. 3*size with no duplicates across ranks.
    scores = np.array([float(comm.rank + 1 + comm.size * i) for i in range(3)])
    cutoff = _cutoff(scores, 3, comm)
    assert all(c == cutoff for c in comm.allgather(cutoff))
    n_above = comm.allreduce(int(np.count_nonzero(scores > cutoff)), op=MPI.SUM)
    assert n_above == 3


def test_collective_cutoff_rounding_noise_does_not_pick_members_of_a_near_tie():
    """Scores that differ only by summation-order rounding are admitted or left out together.

    A capped GF unit freezes on the top scores; when rounding chose among near-equal ones, the
    retained set changed with the colour layout (CrI3 at cap 20,000: same size, different
    determinants, G apart by 5e-3). Here three "layouts" carry the same scores perturbed by a few
    ulps: the admitted positions must be the same in every one, and still at most k.
    """
    base = np.array([0.9, 0.5, 0.5, 0.5, 0.25, 0.1])
    rng = np.random.default_rng(1)
    chosen = []
    for _ in range(3):
        noisy = base * (1.0 + rng.integers(-4, 5, size=base.size) * np.finfo(float).eps)
        cutoff = _cutoff(noisy, 2, None)
        admitted = np.flatnonzero(noisy > cutoff)
        assert len(admitted) <= 2
        chosen.append(tuple(admitted))
    assert len(set(chosen)) == 1
    assert chosen[0] == (0,)  # the tied 0.5 group does not fit in the remaining slot: all left out


def test_collective_cutoff_separates_scores_a_bin_apart():
    """The tie bins are far narrower than any real importance difference: 1e-8 apart is not a tie."""
    scores = np.array([1.0, 1.0 - 1e-8, 0.5])
    cutoff = _cutoff(scores, 1, None)
    assert np.flatnonzero(scores > cutoff).tolist() == [0]


@pytest.mark.mpi
def test_collective_cutoff_same_set_whatever_the_rank_split():
    """The admitted *values* do not depend on how the near-tie copies are spread over ranks."""
    comm = MPI.COMM_WORLD
    base = np.array([0.9, 0.5, 0.5 * (1 + 2 * np.finfo(float).eps), 0.5 * (1 - np.finfo(float).eps), 0.3])
    # Every rank holds a strided share; rank 0 holds the whole list on a one-rank run.
    mine = base[comm.rank :: comm.size]
    cutoff = _cutoff(mine, 2, comm)
    admitted = sorted(x for part in comm.allgather(mine[mine > cutoff].tolist()) for x in part)
    assert admitted == [0.9]


def _top_k(scores, keys, k, comm):
    """Admitted keys of collective_top_k_bounds + collective_first_keys, gathered on every rank."""
    above, boundary, n_fill = collective_top_k_bounds(scores, k, comm)
    group = [key for key, s in zip(keys, scores) if boundary < s <= above]
    chosen = collective_first_keys(group, n_fill, comm)
    mine = sorted([key for key, s in zip(keys, scores) if s > above] + sorted(chosen))
    every = comm.allgather(mine) if comm is not None else [mine]
    return sorted(key for part in every for key in part)


def test_top_k_fills_a_near_tie_group_by_key_whatever_the_rounding():
    """The cap is filled exactly, and the members taken from the straddling near-tie group are the
    smallest keys -- not the ones rounding happened to make largest (the old fallback's choice), and
    not none of them (the binned cutoff alone under-filled a 2-determinant cap on the toy SIAM)."""
    keys = [bytes([i]) for i in range(6)]
    base = np.array([0.9, 0.5, 0.5, 0.5, 0.25, 0.0])
    rng = np.random.default_rng(3)
    for _ in range(6):
        noisy = base * (1.0 + rng.integers(-4, 5, size=base.size) * np.finfo(float).eps)
        assert _top_k(noisy, keys, 2, None) == [keys[0], keys[1]]
        assert _top_k(noisy, keys, 3, None) == [keys[0], keys[1], keys[2]]
    assert _top_k(base, keys, 10, None) == keys[:5]  # every positive score, never a zero


@pytest.mark.mpi
def test_top_k_admits_the_same_keys_whatever_the_rank_split():
    comm = MPI.COMM_WORLD
    eps = np.finfo(float).eps
    base = np.array([0.9, 0.5, 0.5 * (1 + 2 * eps), 0.5 * (1 - eps), 0.5 * (1 + eps), 0.3])
    keys = [bytes([i]) for i in range(base.size)]
    mine = slice(comm.rank, None, comm.size)
    got = _top_k(base[mine], keys[mine], 3, comm)
    assert got == [keys[0], keys[1], keys[2]]


# ---------------------------------------------------------------------------
# collective_mass_cutoff
# ---------------------------------------------------------------------------


def test_mass_cutoff_leaves_the_largest_tail_within_budget():
    scores = np.array([1e-3, 4e-9, 3e-9, 2e-9, 1e-9, 5e-2])
    cutoff = collective_mass_cutoff(scores, 6.5e-9, None)
    # 1+2+3 = 6e-9 fits, adding 4e-9 does not: exactly the three smallest are left out.
    assert set(scores[scores <= cutoff]) == {1e-9, 2e-9, 3e-9}


def test_mass_cutoff_is_not_a_per_entry_floor():
    """Many entries each far below the budget still add up past it -- the defect it replaces."""
    scores = np.full(1000, 1e-9)
    cutoff = collective_mass_cutoff(scores, 1e-8, None)
    assert scores[scores <= cutoff].sum() <= 1e-8
    assert np.count_nonzero(scores > cutoff) > 0


def test_mass_cutoff_total_within_budget_retains_nothing():
    scores = np.array([3e-9, 1e-9, 0.0])
    assert np.count_nonzero(scores > collective_mass_cutoff(scores, 1e-8, None)) == 0


def test_mass_cutoff_zero_budget_retains_every_nonzero_score():
    scores = np.array([3e-9, 1e-300, 0.0, 0.5])
    assert np.count_nonzero(scores > collective_mass_cutoff(scores, 0.0, None)) == 3


def test_mass_cutoff_empty_scores():
    assert collective_mass_cutoff(np.array([]), 1e-8, None) == 0.0


@pytest.mark.mpi
@pytest.mark.parametrize("noise", [1e-13, 1e-9, 1e-5])
def test_mass_cutoff_keeps_equal_scores_together(noise):
    """Determinants that a symmetry maps onto each other score the same up to noise: all of them are kept or none, and
    which it is does not depend on the noise or on the ranks they are on."""
    comm = MPI.COMM_WORLD
    groups = np.repeat([3.0e-4, 1.5e-6, 5.6e-7, 2.0e-9], [3, 4, 8, 5])
    budget = 1.1 * groups[7:].sum() + 0.5e-6  # room for the two last groups, not for one more score
    rng = np.random.default_rng(0)
    for _ in range(20):
        scores = groups * (1.0 + noise * rng.uniform(-1.0, 1.0, len(groups)))
        cutoff = collective_mass_cutoff(scores[comm.rank :: comm.size], budget, comm)
        assert np.array_equal(scores > cutoff, groups > 1.0e-6)
    # Room for two of the four: the group stays whole, above the cutoff.
    scores = groups * (1.0 + noise * rng.uniform(-1.0, 1.0, len(groups)))
    cutoff = collective_mass_cutoff(scores[comm.rank :: comm.size], groups[5:].sum() * 1.001, comm)
    assert np.array_equal(scores > cutoff, groups > 1.0e-6)


@pytest.mark.mpi
def test_mass_cutoff_mpi_agrees_with_serial_including_an_empty_rank():
    comm = MPI.COMM_WORLD
    pool = np.array([10.0 ** -(k % 7 + 3) * (1 + k) for k in range(40)])
    owners = np.arange(len(pool)) % comm.size
    # The last rank owns nothing when there are several: its partial sums are all zero.
    if comm.size > 1:
        owners[owners == comm.size - 1] = 0
    local = pool[owners == comm.rank]
    budget = 1e-4
    cutoff = collective_mass_cutoff(local, budget, comm)
    assert all(c == cutoff for c in comm.allgather(cutoff))
    assert np.array_equal(pool > cutoff, pool > collective_mass_cutoff(pool, budget, None))
    assert pool[pool <= cutoff].sum() <= budget


# ---------------------------------------------------------------------------
# CIPSISolver.truncate
# ---------------------------------------------------------------------------


def test_truncate_keeps_top_k_amplitudes():
    basis = _make_basis(comm=None)
    dets = _four_electron_dets(8)
    amps = np.arange(1.0, 9.0)  # importance |amp|^2 strictly increasing
    basis.clear()
    basis.add_states(dets)
    solver = CIPSISolver(basis)

    psi = ManyBodyState(dict(zip(dets, amps)))
    psis = solver.truncate([psi], target=3, return_states=True)

    assert basis.size == 3
    assert _all_retained(basis) == sorted(dets[-3:])
    # The returned psis are filtered to the retained set with amplitudes intact.
    # `truncate` returns a block: iterating it yields determinant KEYS, so the columns come
    # out through `to_states()`.
    kept = {det: amp for p in psis.to_states() for det, amp in p.items()}
    assert kept == dict(zip(dets[-3:], amps[-3:]))


def test_truncate_importance_is_max_over_psis():
    """A determinant large in *any* eigenvector must be retained."""
    basis = _make_basis(comm=None)
    dets = _four_electron_dets(4)
    basis.clear()
    basis.add_states(dets)
    solver = CIPSISolver(basis)

    psi0 = ManyBodyState({dets[0]: 1.0, dets[1]: 0.01, dets[2]: 0.02, dets[3]: 0.03})
    psi1 = ManyBodyState({dets[0]: 0.01, dets[1]: 0.9, dets[2]: 0.02, dets[3]: 0.03})
    solver.truncate([psi0, psi1], target=2)

    assert _all_retained(basis) == sorted(dets[:2])


@pytest.mark.parametrize("angle", [0.0, 0.3, np.pi / 4])
def test_truncate_ranks_by_the_level_and_not_by_the_states_chosen_in_it(angle):
    """The states of a degenerate level come in any rotation, and the cut may not depend on it: a determinant weighs
    what the whole level has on it."""
    basis = _make_basis(comm=None)
    dets = _four_electron_dets(4)
    basis.clear()
    basis.add_states(dets)
    solver = CIPSISolver(basis)
    # On the first two determinants the level weighs 0.5 altogether, on the third 0.4, wholly in one of the states.
    level = np.array([[0.5, 0.5], [0.5, -0.5], [np.sqrt(0.4), 0.0], [0.1, 0.1]])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    columns = (level @ rotation).T
    psis = [ManyBodyState(dict(zip(dets, column))) for column in columns]
    solver.truncate(psis, e_ref=np.array([-1.0, -1.0]), target=2)
    assert _all_retained(basis) == sorted(dets[:2])


def test_truncate_default_target_is_threshold():
    basis = _make_basis(comm=None, truncation_threshold=5)
    dets = _four_electron_dets(9)
    basis.clear()
    basis.add_states(dets)
    solver = CIPSISolver(basis)

    psi = ManyBodyState({det: float(i + 1) for i, det in enumerate(dets)})
    solver.truncate([psi])

    assert basis.size == 5
    assert _all_retained(basis) == sorted(dets[-5:])


def test_truncate_fills_budget_not_decades_below():
    """Amplitudes spanning many decades: the ladder would overshoot, top-K must not."""
    basis = _make_basis(comm=None)
    dets = _four_electron_dets(10)
    basis.clear()
    basis.add_states(dets)
    solver = CIPSISolver(basis)

    # One dominant amplitude and nine tiny ones spread over decades: a x10 cutoff
    # ladder starting at eps would jump straight past most of them.
    amps = [1.0] + [10.0**-k for k in range(3, 12)]
    psi = ManyBodyState(dict(zip(dets, amps)))
    solver.truncate([psi], target=7)

    assert basis.size == 7
    assert _all_retained(basis) == sorted(dets[:7])


def test_truncate_drops_unsupported_determinants():
    """Basis states with zero amplitude in every psi are never retained."""
    basis = _make_basis(comm=None)
    dets = _four_electron_dets(6)
    basis.clear()
    basis.add_states(dets)
    solver = CIPSISolver(basis)

    psi = ManyBodyState({dets[0]: 0.5, dets[1]: 0.4})  # dets[2:] unsupported
    solver.truncate([psi], target=4)

    assert _all_retained(basis) == sorted(dets[:2])


@pytest.mark.mpi
def test_truncate_top_k_mpi():
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("needs >= 2 ranks")
    basis = _make_basis(comm=comm)
    dets = _four_electron_dets(12)
    basis.clear()
    basis.add_states(dets if comm.rank == 0 else [])
    solver = CIPSISolver(basis)

    # Amplitudes seeded on rank 0 only; redistribute puts each det on its owner rank.
    psi = ManyBodyState({det: float(i + 1) for i, det in enumerate(dets)} if comm.rank == 0 else {}, width=1)
    psis = [_redistribute_single_as_width1(basis, psi)]
    psis = solver.truncate(psis, target=4, return_states=True)

    assert basis.size == 4
    assert _all_retained(basis) == sorted(dets[-4:])
    # Each retained det lives on exactly one rank with its original amplitude.
    # `to_states()`, not `psis`: iterating the block yields determinant keys, and `.items()`
    # on a key raises -- but ONLY on a rank that owns rows. A rank owning none iterates nothing,
    # raises nothing, and walks into the `allgather` below alone, hanging the whole -n 3 leg.
    kept_local = {det: amp[0] for p in psis.to_states() for det, amp in p.items()}
    gathered = comm.allgather(kept_local)
    kept = {}
    for part in gathered:
        assert not (kept.keys() & part.keys())
        kept.update(part)
    assert kept == {det: float(i + 1) for i, det in enumerate(dets) if i >= 8}


@pytest.mark.mpi
def test_truncate_rank_may_retain_zero_rows_mpi():
    """target=1 at >=2 ranks: most ranks own nothing retained; collectives must not hang."""
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("needs >= 2 ranks")
    basis = _make_basis(comm=comm)
    dets = _four_electron_dets(6)
    basis.clear()
    basis.add_states(dets if comm.rank == 0 else [])
    solver = CIPSISolver(basis)

    psi = ManyBodyState({det: float(i + 1) for i, det in enumerate(dets)} if comm.rank == 0 else {}, width=1)
    psis = [_redistribute_single_as_width1(basis, psi)]
    solver.truncate(psis, target=1)

    assert basis.size == 1
    assert _all_retained(basis) == [dets[-1]]


# ---------------------------------------------------------------------------
# Fixed-budget capped expansion
# ---------------------------------------------------------------------------


def _siam_operator():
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
    return ManyBodyOperator(terms)


def _expanded_e0(threshold, comm=None):
    """(E0, basis size, truncation_report) of a capped CIPSI expansion on the SIAM."""
    basis = Basis.from_occupation(
        IMPURITY_ORBITALS,
        BATH_STATES,
        nominal_impurity_occ={0: 2},
        truncation_threshold=threshold,
        tau=0.01,
        comm=comm,
        verbose=False,
    )
    solver = CIPSISolver(basis)
    solver.expand(_siam_operator(), Within.thermal(solver.basis.tau), de2_min=1e-8, dense_cutoff=1000)
    es, _ = solver.get_eigenvectors(_siam_operator(), Within(1.0), dense_cutoff=1000)
    return float(np.min(es)), basis.size, solver.truncation_report


def test_capped_expand_monotone_and_variational():
    e0_ref, natural_size, report_ref = _expanded_e0(np.inf)
    assert report_ref is None
    prev_e0 = np.inf
    for threshold in range(2, natural_size):
        e0, size, report = _expanded_e0(threshold)
        # The capped solve is variational and the cap is a hard bound that is filled (a near-tie
        # group straddling it is filled in determinant-key order, collective_top_k_bounds).
        assert e0 >= e0_ref - 1e-9
        assert size == threshold
        # Growing the budget never hurts (fixed-budget refinement keeps the best basis).
        assert e0 <= prev_e0 + 1e-9
        assert report is not None and report["cap_hit"]
        assert report["cycles"] <= 10
        prev_e0 = e0
    # A cap at (or above) the natural size is exactly free.
    e0_full, size_full, _ = _expanded_e0(natural_size)
    assert size_full == natural_size
    assert abs(e0_full - e0_ref) < 1e-9


def test_capped_expand_no_report_when_cap_never_binds():
    _, size, report = _expanded_e0(10**6)
    assert report is None
    assert size < 10**6


@pytest.mark.mpi
def test_capped_expand_mpi_matches_serial():
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("needs >= 2 ranks")
    e0_capped, size, report = _expanded_e0(6, comm=comm)
    assert size == 6 and report["cap_hit"]
    # Same physics as the serial capped run (near-ties may differ, energies must not).
    e0_serial = -4.7813537278
    assert abs(e0_capped - e0_serial) < 1e-6
    # Every rank eigensolves the same Allreduced data, but potentially through a
    # different LAPACK build -- cross-rank agreement, not last-ulp identity.
    cross_rank_tol = 1e-10 * max(1.0, abs(e0_capped))
    assert all(abs(v - e0_capped) < cross_rank_tol for v in comm.allgather(e0_capped))


# ---------------------------------------------------------------------------
# de2 (Epstein-Nesbet PT2) selection score
# ---------------------------------------------------------------------------


def test_de2_denominator_uses_energy_gap_for_candidates_above_ref():
    """de2 = |<Dj|H|psi>|^2 / |E_ref - E_Dj|, finite and gap-weighted for E_Dj > E_ref.

    The historical bug clamped ``de = max(E_ref - E_Dj, 1e-12)``; since ground-state
    candidates sit above E_ref the denominator collapsed to the clamp, making every de2
    an identical ~1e12*|coupling|^2 -- a bare coupling filter blind to the energy gap.
    """
    d0, d1, d2 = _det([0]), _det([1]), _det([2])
    e0, e1, e2, v = 0.0, 1.0, 2.0, 0.3
    # Diagonal energies via number operators; the reference is the only basis state, so
    # d1 and d2 are the "new" candidates. No d1<->d2 coupling => e_Dj is exact.
    H = ManyBodyOperator(
        {
            ((0, "c"), (0, "a")): e0,
            ((1, "c"), (1, "a")): e1,
            ((2, "c"), (2, "a")): e2,
        }
    )
    basis = _make_basis(comm=None)
    basis.clear()
    basis.add_states([d0])
    solver = CIPSISolver(basis)

    hpsi = ManyBodyState({d1: v, d2: v})  # H|psi_ref> projected onto the candidates
    found = solver._candidates_of(H, [hpsi], np.array([e0]), [[0]])
    score = {det: float(found.scores[j]) for j, det in enumerate(found.keys)}

    # Finite and set by the gap: closer candidate (|dE|=1) scores twice the farther (|dE|=2).
    assert score[d1] == pytest.approx(v**2 / abs(e0 - e1), rel=1e-9)
    assert score[d2] == pytest.approx(v**2 / abs(e0 - e2), rel=1e-9)
    assert score[d1] == pytest.approx(2.0 * score[d2], rel=1e-9)
    # The broken clamp would have made both ~1e12 * v^2 and equal.
    assert score[d1] < 1.0


def _oracle_candidates(solver, H, hpsi_states, e_ref):
    """The candidates and their importance, read determinant by determinant from the width-1 states ``H|psi_i>``. Every
    ``psi_i`` is a level of its own, at ``e_ref[i]``."""
    _contains = solver.basis.contains_local
    local_Djs = sorted({state for hp in hpsi_states for state in hp if not _contains(state)})
    scores = np.zeros(len(local_Djs))
    for j, D in enumerate(local_Djs):
        e_D = np.real(applyOp_test(H, ManyBodyState({D: 1.0})).get(D, [0.0])[0])
        for e, hpsi in zip(e_ref, hpsi_states):
            scores[j] = max(scores[j], abs(hpsi.get(D, [0.0])[0]) ** 2 / abs(e - e_D))
    return local_Djs, scores


def test_candidate_overlaps_block_matches_oracle_serial():
    """The block-native ``_candidates_of`` reproduces the old
    per-state algorithm bit-for-bit on a serial (non-distributed) round."""
    d0, d1 = _det([0]), _det([1])
    H = ManyBodyOperator(
        {
            ((0, "c"), (0, "a")): 0.0,
            ((1, "c"), (1, "a")): 1.0,
            ((2, "c"), (2, "a")): 2.0,
            ((3, "c"), (3, "a")): 3.0,
            ((0, "c"), (1, "a")): 0.3,
            ((1, "c"), (0, "a")): 0.3,
            ((0, "c"), (2, "a")): 0.2,
            ((2, "c"), (0, "a")): 0.2,
            ((1, "c"), (3, "a")): 0.1,
            ((3, "c"), (1, "a")): 0.1,
        }
    )
    basis = _make_basis(comm=None)
    basis.clear()
    basis.add_states([d0, d1])
    solver = CIPSISolver(basis)

    psi_ref = [ManyBodyState({d0: 1.0}), ManyBodyState({d1: 1.0})]
    Hpsi_blk = solver._apply_block_and_redistribute(H, psi_ref, 0.0)
    assert isinstance(Hpsi_blk, ManyBodyState)

    e_ref = np.array([-0.3, 0.4])
    found = solver._candidates_of(H, Hpsi_blk, e_ref, [[0], [1]])

    # `_apply_block_and_redistribute` applies H first, so the oracle input is H|psi_i>
    # per reference column, not the raw psi_ref.
    hpsi_states_oracle = [applyOp_test(H, p, cutoff=0.0) for p in psi_ref]
    oracle_Djs, oracle_scores = _oracle_candidates(solver, H, hpsi_states_oracle, e_ref)

    assert list(found.keys) == oracle_Djs and len(oracle_Djs) == 2
    np.testing.assert_allclose(found.scores, oracle_scores, rtol=1e-13)


@pytest.mark.mpi
def test_candidate_overlaps_block_matches_oracle_mpi():
    """The distributed counterpart: block-native path vs. the per-state oracle on a
    real multi-rank round, after a real ``redistribute_block`` (not the non-distributed
    identity branch) -- exercises the row ordering / zero-row-drop equivalence that only
    shows up once determinants actually move across ranks."""
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("needs >= 2 ranks")

    d0, d1 = _det([0]), _det([1])
    H = ManyBodyOperator(
        {
            ((0, "c"), (0, "a")): 0.0,
            ((1, "c"), (1, "a")): 1.0,
            ((2, "c"), (2, "a")): 2.0,
            ((3, "c"), (3, "a")): 3.0,
            ((4, "c"), (4, "a")): 4.0,
            ((0, "c"), (1, "a")): 0.3,
            ((1, "c"), (0, "a")): 0.3,
            ((0, "c"), (2, "a")): 0.2,
            ((2, "c"), (0, "a")): 0.2,
            ((1, "c"), (3, "a")): 0.1,
            ((3, "c"), (1, "a")): 0.1,
            ((1, "c"), (4, "a")): 0.15,
            ((4, "c"), (1, "a")): 0.15,
        }
    )
    basis = _make_basis(comm=comm)
    basis.clear()
    basis.add_states([d0, d1] if comm.rank == 0 else [])
    solver = CIPSISolver(basis)

    psi0 = ManyBodyState({d0: 1.0} if comm.rank == 0 else {}, width=1)
    psi1 = ManyBodyState({d1: 1.0} if comm.rank == 0 else {}, width=1)
    psi_ref = list(basis.redistribute_psis(psi0, psi1))

    Hpsi_blk = solver._apply_block_and_redistribute(H, psi_ref, 0.0)
    assert isinstance(Hpsi_blk, ManyBodyState)
    e_ref = np.array([-0.3, 0.4])
    found = solver._candidates_of(H, Hpsi_blk, e_ref, [[0], [1]])

    # Oracle: apply H to each reference column locally, redistribute exactly as
    # _apply_block_and_redistribute does, then run the old per-state algorithm.
    hpsi_states_oracle = [applyOp_test(H, p, cutoff=0.0) for p in psi_ref]
    for s in hpsi_states_oracle:
        s.prune(0.0)
    hpsi_states_oracle = basis.redistribute_psis(*hpsi_states_oracle)
    oracle_Djs, oracle_scores = _oracle_candidates(solver, H, hpsi_states_oracle, e_ref)

    assert list(found.keys) == oracle_Djs and comm.allreduce(len(oracle_Djs)) == 3
    np.testing.assert_allclose(found.scores, oracle_scores, rtol=1e-13)


def test_de2_min_selects_by_pt2_contribution():
    """determine_new_Dj admits candidates whose PT2 score reaches de2_min, rejects below."""
    d0, d1, d2 = _det([0]), _det([1]), _det([2])
    # d1 strongly coupled / small gap (large de2); d2 weakly coupled / large gap (tiny de2).
    H = ManyBodyOperator(
        {
            ((0, "c"), (0, "a")): 0.0,
            ((1, "c"), (1, "a")): 1.0,
            ((2, "c"), (2, "a")): 100.0,
            ((0, "c"), (1, "a")): 0.5,
            ((1, "c"), (0, "a")): 0.5,
            ((0, "c"), (2, "a")): 1e-4,
            ((2, "c"), (0, "a")): 1e-4,
        }
    )
    basis = _make_basis(comm=None)
    basis.clear()
    basis.add_states([d0])
    solver = CIPSISolver(basis)

    psi_ref = [ManyBodyState({d0: 1.0})]
    new = solver.determine_new_Dj(np.array([0.0]), psi_ref, H, de2_min=1e-3)
    assert d1 in new  # score ~ 0.5^2 / 1 = 0.25 >= 1e-3
    assert d2 not in new  # score ~ (1e-4)^2 / 100 = 1e-12 < 1e-3


# ---------------------------------------------------------------------------
# Diagnostics plumbing (calc_gs -> gs_info -> statistics)
# ---------------------------------------------------------------------------


def _calc_gs_kwargs(truncation_threshold):
    """A minimal calc_gs configuration for the 6-orbital SIAM (see test_sectorization)."""
    Hop = _siam_operator()
    basis_setup = {
        "impurity_orbitals": IMPURITY_ORBITALS,
        "bath_states": BATH_STATES,
        "N0": {0: 2},
        "tau": 0.01,
        "dense_cutoff": 1000,
        "truncation_threshold": truncation_threshold,
    }
    block_structure = BlockStructure(
        blocks=[[0, 1]],
        identical_blocks=[[0]],
        transposed_blocks=[[]],
        particle_hole_blocks=[[]],
        particle_hole_transposed_blocks=[[]],
        inequivalent_blocks=[0],
    )
    return Hop, basis_setup, block_structure


def test_calc_gs_reports_truncation_in_gs_info():
    Hop, basis_setup, block_structure = _calc_gs_kwargs(truncation_threshold=6)
    _, _, _, _, gs_info = calc_gs(
        Hop,
        basis_setup,
        block_structure,
        rot_to_spherical=np.eye(6),
        verbose=False,
        report_files=None,
    )
    report = gs_info["truncation"]
    assert report is not None and report["cap_hit"]
    assert report["retained"] <= 6
    assert gs_info["statistics"]["truncation"] == report


def test_calc_gs_no_truncation_report_when_uncapped():
    Hop, basis_setup, block_structure = _calc_gs_kwargs(truncation_threshold=np.inf)
    _, _, _, _, gs_info = calc_gs(
        Hop,
        basis_setup,
        block_structure,
        rot_to_spherical=np.eye(6),
        verbose=False,
        report_files=None,
    )
    assert gs_info["truncation"] is None
    assert gs_info["statistics"]["truncation"] is None


# ---------------------------------------------------------------------------
# The slater_weight_min cut of the selection round acts on summed amplitudes
# ---------------------------------------------------------------------------


def test_selection_cuts_the_summed_amplitude_not_each_chunks_partial(monkeypatch):
    """A candidate fed by reference rows in different chunks keeps the amplitude they add up to.

    Rows a and b each send 0.6 x cutoff to D. Cut per chunk, D vanishes
    from both partials; how rows split into chunks (and over ranks) then decides which candidates exist,
    which made the CIPSI basis differ at 1, 2 and 3 ranks on CrI3. Cut after the sum, D survives at 1.2 x
    cutoff whatever the split.
    """
    cutoff = 1e-3
    a, b, d = _det([0]), _det([1]), _det([2])
    hop = ManyBodyOperator({((2, "c"), (0, "a")): 0.6 * cutoff, ((2, "c"), (1, "a")): 0.6 * cutoff})
    psi = ManyBodyState.from_states([ManyBodyState({a: 1.0 + 0j, b: 1.0 + 0j})])

    class _Serial:
        window = None

        def redistribute_block(self, block):
            return block

    solver = CIPSISolver.__new__(CIPSISolver)
    solver.basis = _Serial()
    monkeypatch.setenv("APPLY_ROW_CHUNKS", "2")  # one reference row per chunk
    out = solver._apply_block_and_redistribute(hop, psi, cutoff)
    state = out.to_states()[0]
    assert d in state
    assert abs(complex(state[d][0]) - 1.2 * cutoff) < 1e-15


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs reference rows on two different ranks")
def test_selection_candidates_do_not_depend_on_which_rank_owns_the_reference_rows(monkeypatch):
    """Two reference rows owned by different ranks each send 0.6 x cutoff to the same candidate.

    Summed, the candidate carries 1.2 x cutoff and must be selected, as it is on one rank. Cut per
    rank before the sum it vanished: the selected basis then changed with the rank
    count (CrI3 at a binding cap: a different basis at 1, 2, 3 and 4 ranks, E0 up to 3.7e-5 apart).
    """
    comm = MPI.COMM_WORLD
    basis = _make_basis(comm)
    cutoff = 1e-3
    # Two 4-electron rows on different owners, both one hop from the same candidate.
    pair = None
    for base in itertools.combinations(range(N_SPIN_ORBITALS), 3):
        free = [o for o in range(N_SPIN_ORBITALS) if o not in base]
        for i, j, k in itertools.permutations(free, 3):
            a, b = _det(base + (i,)), _det(base + (j,))
            if a.routing_hash() % comm.size != b.routing_hash() % comm.size:
                pair = (a, b, _det(base + (k,)), i, j, k)
                break
        if pair:
            break
    assert pair is not None
    a, b, d, i, j, k = pair
    hop = ManyBodyOperator({((k, "c"), (i, "a")): 0.6 * cutoff, ((k, "c"), (j, "a")): 0.6 * cutoff})
    seed = ManyBodyState({a: 1.0 + 0j, b: 1.0 + 0j}) if comm.rank == 0 else ManyBodyState({}, width=1)
    (psi,) = basis.redistribute_psis(ManyBodyState.from_states([seed]))
    solver = CIPSISolver.__new__(CIPSISolver)
    solver.basis = basis
    monkeypatch.setenv("APPLY_ROW_CHUNKS", "1")
    out = solver._apply_block_and_redistribute(hop, psi, cutoff)
    local = {key: complex(row[0]) for key, row in out.to_states()[0].items()} if len(out) else {}
    merged = {}
    for part in comm.allgather(local):
        merged.update(part)
    assert abs(abs(merged[d]) - 1.2 * cutoff) < 1e-15
