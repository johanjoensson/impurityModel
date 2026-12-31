"""Large arrays that hand memory back to the operating system while they are still in use.

``ndarray.resize`` cannot be relied on for that. The C library places an array of any size in a hole of its heap when it
has one that is large enough, and a process that has freed many small objects has such holes. What a smaller array then
leaves over stays with the process. An array that grew into a larger one, giving back its rows as they were copied, was
in memory twice after all.

:func:`paged_zeros` gives every large array a memory mapping of its own. Its pages are taken when they are first written
to, go back one by one (:func:`give_back`), and all of them do when the array and its views are gone.
"""

import math
import mmap

import numpy as np

#: Arrays below this many bytes come from numpy: what they could give back is not worth a mapping.
_SMALLEST = 1 << 20


def paged_zeros(shape, dtype=complex):
    """An array of zeros in C order, like ``np.zeros``, that :func:`give_back` works on if it is large."""
    dtype = np.dtype(dtype)
    n_bytes = math.prod(shape) * dtype.itemsize
    if n_bytes < _SMALLEST or not hasattr(mmap, "MAP_PRIVATE"):
        return np.zeros(shape, dtype=dtype)
    # Private: the pages of a shared mapping, which is the default, would stay when they are given back.
    pages = mmap.mmap(-1, n_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    if hasattr(mmap, "MADV_HUGEPAGE"):
        try:
            pages.madvise(mmap.MADV_HUGEPAGE)  # as numpy does for its own large arrays
        except OSError:
            pass  # a kernel without huge pages
    return np.ndarray(shape, dtype=dtype, buffer=pages)


def give_back(array, start):
    """Give back the memory of ``array`` from its flat element ``start`` on. Nobody may need these elements any more.

    ``array`` is a whole array of :func:`paged_zeros`; for any other one, and for a small one, nothing happens."""
    pages = array.base
    if not isinstance(pages, mmap.mmap) or not hasattr(mmap, "MADV_DONTNEED"):
        return
    first = -(-start * array.itemsize // mmap.PAGESIZE) * mmap.PAGESIZE  # the page `start` is on may be in use
    if first < len(pages):
        pages.madvise(mmap.MADV_DONTNEED, first)
