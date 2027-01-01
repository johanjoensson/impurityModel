"""Large arrays that give memory back while they are in use (``paged_array``)."""

import mmap

import numpy as np
import pytest

from impurityModel.ed.node_memory import current_rss_bytes
from impurityModel.ed.paged_array import give_back, paged_zeros
from impurityModel.test.support.memory import leave_a_hole_in_the_heap, resident_peak

LARGE = (1000, 3000)  # 48 MB of complex numbers


@pytest.mark.parametrize("shape", [(0, 4), (3, 0), (7, 5), (70, 1000), (100, 30, 50)])
@pytest.mark.parametrize("dtype", [complex, np.complex64, float])
def test_it_is_an_array_of_zeros_like_any_other(shape, dtype):
    a = paged_zeros(shape, dtype)
    assert a.shape == shape and a.dtype == dtype and a.flags.c_contiguous and a.flags.writeable
    assert not a.any()
    a[...] = 1
    assert a.sum() == a.size


def test_its_memory_is_taken_when_it_is_written_to():
    leave_a_hole_in_the_heap()
    a, peak = resident_peak(lambda: paged_zeros(LARGE))
    assert peak < 0.05 * a.nbytes
    _, peak = resident_peak(lambda: a[:500].fill(1))
    assert 0.45 * a.nbytes < peak < 0.6 * a.nbytes


def test_what_is_given_back_is_no_longer_held_and_the_rest_is_untouched():
    leave_a_hole_in_the_heap()  # where ``ndarray.resize`` gives nothing back
    a = paged_zeros(LARGE)
    a[...] = 1
    view, held = a[:1], current_rss_bytes()
    give_back(a, 300 * 3000 + 17)
    assert held - current_rss_bytes() > 0.6 * a.nbytes
    flat = a.reshape(-1)
    assert (flat[: 300 * 3000 + 17] == 1).all(), "the page on which the unwanted part begins stays"
    assert not flat[300 * 3000 + 17 + 2 * mmap.PAGESIZE :].any()
    del a, flat
    held = current_rss_bytes()
    assert (view == 1).all(), "a view keeps the memory"
    del view
    assert held - current_rss_bytes() > 0.2 * 48e6


@pytest.mark.parametrize("start", [0, 5, 10**9])
def test_other_arrays_and_ends_past_the_array_are_left_alone(start):
    for a in (np.ones(100_000), paged_zeros((4, 4)) + 1, np.ones((500, 500))[:, :400]):
        give_back(a, start)
        assert (a == 1).all()
    a = paged_zeros(LARGE)
    a[...] = 1
    give_back(a, a.size)
    assert (a == 1).all()
