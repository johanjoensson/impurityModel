"""``KeyIndex``: determinants numbered in the order in which they are added, against a dictionary.

Pinned here: one number per determinant, given in order of appearance, also within one call and across the table's
growth; that a number stays; that a determinant never added is not found; that ``take`` gives back what was added; and
that every length of determinant has the same table.
"""

import numpy as np
import pytest

from impurityModel.ed.ManyBodyUtils import KeyIndex


@pytest.mark.parametrize("words", [1, 2, 3, 4, 5, 32])
def test_numbers_are_given_in_the_order_of_appearance(words):
    rng = np.random.default_rng(words)
    # Few different values per word, so that keys differ in any one word only, and all of them in the high bits.
    pool = rng.integers(0, 60 if words == 1 else 4, (3000, words), dtype=np.uint64) << np.uint64(58)
    pool[:, 0] |= rng.integers(0, 2000, 3000, dtype=np.uint64) << np.uint64(44)
    index, known = KeyIndex(words), {}
    for n in (0, 1, 50, 5, 3000):  # the last one makes the table grow several times
        keys = pool[rng.integers(0, len(pool), n)]
        expected = [known.setdefault(key, len(known)) for key in map(tuple, keys.tolist())]
        np.testing.assert_array_equal(index.add(keys.reshape(-1)), expected)
        assert len(index) == len(known)
    assert len(known) > 1000
    asked = rng.permutation(np.concatenate((pool, pool + np.uint64(1))))
    expected = [known.get(key, -1) for key in map(tuple, asked.tolist())]
    np.testing.assert_array_equal(index.find(asked.reshape(-1)), expected)
    assert expected.count(-1) >= len(pool)
    numbers = rng.integers(0, len(index), 100)
    by_number = np.array(list(known), dtype=np.uint64)
    np.testing.assert_array_equal(index.take(numbers).reshape(-1, words), by_number[numbers])
    assert index.nbytes >= by_number.nbytes


def _last_word(first, wanted):
    """The word that gives a determinant which begins with ``first`` the hash ``wanted`` (``Key::hash`` backwards)."""

    def fold(h):  # its own inverse
        return h ^ (h >> 32)

    a, b, full = 0x9E3779B97F4A7C15, 0xD6E8FEB86659FD93, 1 << 64
    h = 0
    for word in first:
        h = fold((h ^ word) * a % full)
    return fold(fold(wanted) * pow(b, -1, full) % full) * pow(a, -1, full) % full ^ h


@pytest.mark.parametrize("words", [1, 2, 3, 4])
def test_determinants_whose_hashes_look_alike_are_told_apart(words):
    """The table keeps 32 bits of a hash beside each number. These agree in all of them and in where the search begins,
    so only the comparison of the determinants is left, and they differ in the last word only."""
    first = [7] * (words - 1)
    keys = np.array([[*first, _last_word(first, 0x12345678 << 32 | n << 20 | 5)] for n in range(20)], dtype=np.uint64)
    assert len(set(keys[:, words - 1].tolist())) == 20
    index = KeyIndex(words)
    np.testing.assert_array_equal(index.add(keys[:15].reshape(-1)), np.arange(15))
    np.testing.assert_array_equal(index.find(keys.reshape(-1)), [*range(15), *[-1] * 5])


def test_what_is_not_a_determinant_is_an_error():
    index = KeyIndex(2)
    index.add(np.zeros(2, dtype=np.uint64))
    for method in (index.add, index.find):
        with pytest.raises(ValueError, match="not whole determinants"):
            method(np.zeros(3, dtype=np.uint64))
    for number in (-1, 1):
        with pytest.raises(IndexError):
            index.take(np.array([0, number]))
    for words in (0, 33):
        with pytest.raises(ValueError, match="1 to 32 words"):
            KeyIndex(words)
