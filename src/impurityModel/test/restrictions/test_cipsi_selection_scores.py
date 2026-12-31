"""The importance a CIPSI selection round gives a candidate determinant (``cipsi_solver._score_candidates``).

Pinned here: it is the largest, over the levels of the reference states, of the second-order energies summed over the
states of the level; and raising the scores a few candidates and a few states at a time (``_raise_scores``) gives the
same numbers as all at once.
"""

import numpy as np
import pytest

from impurityModel.ed import cipsi_solver
from impurityModel.ed.cipsi_solver import _raise_scores, _score_candidates
from impurityModel.ed.degeneracy import degenerate_groups


def _one_at_a_time(overlaps, e_ref, e_Dj, groups):
    """The definition, candidate by candidate."""
    scores = np.zeros(overlaps.shape[1])
    for j, e in enumerate(e_Dj):
        for level in groups:
            total = sum(abs(overlaps[i, j]) ** 2 / abs(e_ref[i] - e) for i in level)
            scores[j] = max(scores[j], total)
    return scores


def _problem(seed, p=11, n=37):
    rng = np.random.default_rng(seed)
    e_ref = rng.normal(size=p)
    # degenerate levels, at different places for each seed
    e_ref[(seed + 1) % p] = e_ref[seed % p]
    e_ref[(seed + 4) % p] = e_ref[(seed + 3) % p] = e_ref[(seed + 2) % p]
    e_ref = np.sort(e_ref)
    overlaps = rng.normal(size=(p, 2 * n)).view(complex)
    return overlaps, e_ref, rng.normal(size=n) * 5, degenerate_groups(e_ref, tol=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_the_sum_over_a_level_and_the_largest_of_the_levels(seed):
    overlaps, e_ref, e_Dj, levels = _problem(seed)
    assert sorted(map(len, levels))[-2:] == [2, 3], "premise: a level of two states and one of three"
    got = _score_candidates(overlaps, e_ref, e_Dj, levels)
    np.testing.assert_allclose(got, _one_at_a_time(overlaps, e_ref, e_Dj, levels), rtol=1e-13)


def test_a_state_that_meets_a_candidate_of_its_own_energy():
    """No division by zero, and no importance without a coupling."""
    scores = _score_candidates(np.array([[1e-3, 0.0]], dtype=complex), np.array([1.0]), np.array([1.0, 1.0]), [[0]])
    assert scores[0] == pytest.approx(1e-6 / 1e-12) and scores[1] == 0.0


def test_rounding_gives_no_importance():
    """A candidate is admitted for any importance above zero when there is room, so a coupling that is only rounding (a
    symmetry forbids it) must give none at all."""
    couplings = np.array([[1e-13 + 1e-13j, 1e-11]])
    scores = _score_candidates(couplings, np.array([1.0]), np.array([2.0, 2.0]), [[0]])
    assert scores[0] == 0.0 and scores[1] == pytest.approx(1e-22)


@pytest.mark.parametrize("at_once", [1, 24, 60, 1 << 17])
@pytest.mark.parametrize("n_states", [1, 4, 11])
def test_scores_are_raised_a_few_candidates_and_a_few_levels_at_a_time(at_once, n_states, monkeypatch):
    """The couplings are rows of a larger block, in any order."""
    monkeypatch.setattr(cipsi_solver, "_SCORED_AT_ONCE", at_once)
    overlaps, e_ref, e_Dj, levels = _problem(2)
    rows = np.random.default_rng(1).permutation(50)[: len(e_Dj)]
    couplings = np.full((50, len(e_ref)), np.nan, dtype=complex)
    couplings[rows] = overlaps.T
    scores = np.zeros(len(e_Dj))
    for batch in cipsi_solver._batches(levels, n_states):
        states = np.concatenate(batch)
        columns = [list(range(np.flatnonzero(states == level[0])[0], len(states)))[: len(level)] for level in batch]
        _raise_scores(scores, couplings[:, states], rows, e_ref[states], e_Dj, columns)
    np.testing.assert_array_equal(scores, _score_candidates(overlaps, e_ref, e_Dj, levels))


def test_no_candidates():
    overlaps, e_ref, _, levels = _problem(0, n=0)
    assert _score_candidates(overlaps, e_ref, np.zeros(0), levels).shape == (0,)
    scores = np.zeros(0)
    _raise_scores(scores, np.zeros((5, 11), dtype=complex), np.zeros(0, dtype=int), e_ref, np.zeros(0), levels)
    assert scores.shape == (0,)
