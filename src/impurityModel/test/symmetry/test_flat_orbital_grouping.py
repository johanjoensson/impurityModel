"""Which bath orbitals start filled, and how the impurity electrons are shared between the orbital groups."""

from impurityModel.ed.ManyBodyUtils import ManyBodyOperator
from impurityModel.ed.selfenergy import _per_group_occupation
from impurityModel.ed.symmetries import classify_bath_occupation


def test_classify_bath_occupation_splits_by_onsite_energy():
    """Baths below the Fermi level (h[o,o] < 0) are valence (occupied); the rest conduction."""
    terms = {
        ((0, "c"), (0, "a")): -1.0,  # impurity
        ((1, "c"), (1, "a")): -2.5,  # bath below Fermi -> valence (occupied)
        ((2, "c"), (2, "a")): 0.0,  # bath at Fermi -> conduction (empty)
        ((3, "c"), (3, "a")): 1.5,  # bath above Fermi -> conduction (empty)
        ((0, "c"), (1, "a")): 0.3,  # some hybridization
        ((1, "c"), (0, "a")): 0.3,
    }
    op = ManyBodyOperator(terms)
    valence, conduction = classify_bath_occupation(op, [0], n_orb=4)
    assert valence == [1]
    assert conduction == [2, 3]


def test_per_group_occupation_distributes_total():
    imp = {0: [[0, 1, 2, 3, 4]], 1: [[5, 6, 7, 8, 9]]}
    assert _per_group_occupation(8, imp) == {0: 4, 1: 4}  # scalar total split evenly
    assert _per_group_occupation({0: 3, 1: 5}, imp) == {0: 3, 1: 5}  # matching dict passes through
    assert _per_group_occupation({2: 8}, imp) == {0: 4, 1: 4}  # non-matching dict -> sum, redistribute


def test_per_group_occupation_uneven_sizes_remainder_to_largest():
    imp = {0: [[0, 1, 2]], 1: [[3]]}  # sizes 3 and 1
    assert _per_group_occupation(3, imp) == {0: 3, 1: 0}  # 3*3//4=2, 3*1//4=0, remainder 1 -> largest
