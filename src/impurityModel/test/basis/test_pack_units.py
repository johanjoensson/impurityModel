"""Pure (MPI-free) tests for the unit-packing math behind basis splitting."""

import numpy as np
import pytest

from impurityModel.ed.basis_split import _pack_units


def _check_valid_packing(subgroups, procs_per_color, n_units, comm_size):
    assert sum(len(g) for g in subgroups) == n_units
    assert sorted(u for g in subgroups for u in g) == list(range(n_units))
    assert all(len(g) > 0 for g in subgroups)
    assert np.sum(procs_per_color) == comm_size
    assert np.all(procs_per_color >= 1)


def test_uniform_weights_max_split():
    weights = [1.0] * 8
    subgroups, procs = _pack_units(weights, 8, 1.0)
    _check_valid_packing(subgroups, procs, 8, 8)
    assert len(subgroups) == 8
    assert all(p == 1 for p in procs)


def test_single_unit_no_split():
    subgroups, procs = _pack_units([5.0], 4, 1.0)
    assert subgroups is None and procs is None


def test_zero_threshold_forces_unified():
    subgroups, procs = _pack_units([1.0, 2.0, 3.0], 4, 0.0)
    assert subgroups is None and procs is None


def test_dominant_unit_caps_colors():
    # One unit carries almost all the mass: participation ~ 1, but ceil() grants a
    # second color for the residual mass. The dominant unit's bin gets nearly all
    # ranks; the split must stay valid.
    weights = [1000.0, 1e-3, 1e-3, 1e-3]
    subgroups, procs = _pack_units(weights, 4, 1.0)
    _check_valid_packing(subgroups, procs, 4, 4)
    assert len(subgroups) == 2
    heavy_color = next(c for c, g in enumerate(subgroups) if 0 in g)
    assert procs[heavy_color] == 3


def test_remainder_reclaim_terminates():
    # Regression for the fancy-index write-back bug: skewed weights where the
    # max(1, floor) floors over-allocate (sum > comm_size) used to spin forever in
    # the remainder loop. With split_threshold > 1 the participation cap no longer
    # masks the over-allocation.
    weights = [0.7, 0.1, 0.1, 0.1]
    subgroups, procs = _pack_units(weights, 4, 3.0)
    _check_valid_packing(subgroups, procs, 4, 4)


def test_remainder_reclaim_many_small_units():
    # Many near-zero weights next to a dominant one force floors of 0 -> max(1, .)
    # bumps -> over-allocation that must be reclaimed from the light bins.
    weights = [100.0] + [1e-6] * 7
    subgroups, procs = _pack_units(weights, 8, 8.0)
    _check_valid_packing(subgroups, procs, 8, 8)
    # The dominant unit's bin keeps the lion's share of the ranks.
    heavy_color = next(c for c, g in enumerate(subgroups) if 0 in g)
    assert procs[heavy_color] == max(procs)


def test_max_colors_clamps_split():
    weights = [1.0] * 8
    subgroups, procs = _pack_units(weights, 8, 1.0, max_colors=3)
    _check_valid_packing(subgroups, procs, 8, 8)
    assert len(subgroups) == 3


def test_max_colors_one_forces_unified():
    subgroups, procs = _pack_units([1.0] * 4, 4, 1.0, max_colors=1)
    assert subgroups is None and procs is None


def test_max_colors_looser_than_participation_is_inert():
    weights = [1.0] * 8
    capped = _pack_units(weights, 8, 1.0, max_colors=100)
    uncapped = _pack_units(weights, 8, 1.0)
    assert capped[0] == uncapped[0]
    assert np.array_equal(capped[1], uncapped[1])


@pytest.mark.parametrize("comm_size", [1, 2, 3, 4, 7, 16, 64])
@pytest.mark.parametrize("seed", range(5))
def test_randomized_packings_valid(comm_size, seed):
    rng = np.random.default_rng(seed)
    n_units = rng.integers(1, 40)
    weights = rng.pareto(1.0, size=n_units) + 1e-12
    for threshold in (0.5, 1.0, 2.0):
        packed = _pack_units(weights, comm_size, threshold)
        if packed[0] is None:
            continue
        _check_valid_packing(*packed, n_units, comm_size)


@pytest.mark.parametrize("bad", [[1.0, np.nan, 1.0], [1.0, np.inf, 1.0], [0.0, 0.0], []])
def test_non_finite_or_zero_weights_raise(bad):
    # A NaN/inf weight silently reorders the argsort and a zero (or empty) sum makes the
    # normalization NaN -- either way ranks would compute different packings and deadlock.
    # _pack_units must reject such weight vectors loudly and identically on every rank.
    with pytest.raises(ValueError):
        _pack_units(bad, 4, 1.0)


def test_deterministic():
    rng = np.random.default_rng(1)
    weights = rng.random(17)
    first = _pack_units(weights, 6, 1.0)
    second = _pack_units(weights.copy(), 6, 1.0)
    assert first[0] == second[0]
    assert np.array_equal(first[1], second[1])


def test_lpt_no_worse_than_round_robin():
    # LPT's heaviest bin must not exceed round-robin dealing's on random weights.
    rng = np.random.default_rng(2)
    for _ in range(50):
        n_units = int(rng.integers(2, 30))
        weights = rng.pareto(1.0, size=n_units) + 1e-12
        packed = _pack_units(weights, 8, 1.0)
        if packed[0] is None:
            continue
        subgroups, _ = packed
        n_colors = len(subgroups)
        normalized = weights / np.sum(weights)
        lpt_max = max(np.sum(normalized[list(g)]) for g in subgroups)
        # Round-robin dealing of descending-sorted units.
        order = np.argsort(normalized, kind="stable")[::-1]
        rr_mass = np.zeros(n_colors)
        for i, u in enumerate(order):
            rr_mass[i % n_colors] += normalized[u]
        assert lpt_max <= np.max(rr_mass) + 1e-12


@pytest.mark.parametrize("comm_size", [7, 10, 16])
def test_equal_widths_ignore_bin_mass(comm_size, monkeypatch):
    # A dominant unit would take most ranks under mass apportionment; a pull queue's colors
    # must not carry the predicted cost, so every color gets the same width (+1 for the first
    # comm_size % n_colors).  Margin 1 and a 4-colour cap on the mass call make the colour-count bound the
    # same on both sides: sum/max = 28/10 -> 2.
    monkeypatch.setattr("impurityModel.ed.basis_split._QUEUE_COLOR_MARGIN", 1.0)
    weights = [10.0, 9.0, 8.0, 1.0]
    mass_groups, mass_procs = _pack_units(weights, comm_size, 5.0, 2)
    groups, procs = _pack_units(weights, comm_size, 5.0, equal_widths=True)
    _check_valid_packing(groups, procs, len(weights), comm_size)
    assert groups == mass_groups, "the color count and LPT subgroups must not depend on the width rule"
    n_colors = len(groups)
    assert n_colors == 2
    expected = [comm_size // n_colors + (1 if c < comm_size % n_colors else 0) for c in range(n_colors)]
    assert procs.tolist() == expected
    assert mass_procs.tolist() != procs.tolist(), "premise: mass apportionment differs from equal widths"


# Shaped like the LMO Mn5 GF split (job 5090340): 24 units, sum/max ~ 12.6 on the predicted weights, a few
# heavy removal units and many light addition units.  The queue colour count used to be the participation ratio
# (18); at 240 ranks that is 18 colours of 13 ranks and the heaviest unit sets the makespan.


def _lmo_weights():
    heavy = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65]
    return np.array(heavy + [(12.6 - sum(heavy)) / 16] * 16)


def test_the_queue_colour_count_is_bounded_by_sum_over_max_with_margin(monkeypatch):
    w = _lmo_weights()
    assert 12.5 < w.sum() / w.max() < 12.7
    groups, procs = _pack_units(w, 240, 1.0, equal_widths=True)
    assert len(groups) == 6 and procs.tolist() == [40] * 6  # floor(12.6 / (2 * 1))
    # Static packing is untouched by the queue's margin.
    static_groups, _ = _pack_units(w, 240, 1.0)
    assert len(static_groups) > 6
    monkeypatch.setattr("impurityModel.ed.basis_split._QUEUE_COLOR_MARGIN", 1.0)
    assert len(_pack_units(w, 240, 1.0, equal_widths=True)[0]) == 12


def test_a_queue_of_the_bounded_colour_count_beats_the_participation_count(monkeypatch):
    from impurityModel.ed.work_queue import queue_order
    from impurityModel.test.mpi_infra.test_work_queue import queue_makespan

    w = _lmo_weights()
    # Cost in rank-seconds is the weight (scaled); linear rank scaling: a colour of r ranks takes cost / r.
    # Margin 1 is the loosest the knob allows (it clamps there): sum/max colours, no allowance for weight error.
    monkeypatch.setattr("impurityModel.ed.basis_split._QUEUE_COLOR_MARGIN", 1.0)
    old_groups, old_procs = _pack_units(w, 240, 1.0, equal_widths=True)
    monkeypatch.setattr("impurityModel.ed.basis_split._QUEUE_COLOR_MARGIN", 2.0)
    new_groups, new_procs = _pack_units(w, 240, 1.0, equal_widths=True)
    order = queue_order(w)
    old = queue_makespan(w / old_procs[0], order, len(old_groups))
    new = queue_makespan(w / new_procs[0], order, len(new_groups))
    assert len(old_groups) >= 2 * len(new_groups)
    ideal = w.sum() / 240
    assert new < old and new <= 1.1 * ideal


def test_equal_widths_keep_the_unified_collapse():
    assert _pack_units([1.0, 2.0], 4, 0.0, equal_widths=True) == (None, None)
    assert _pack_units([5.0], 4, 1.0, equal_widths=True) == (None, None)
