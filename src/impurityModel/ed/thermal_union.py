"""The basis a thermal window is solved on: the seed and the symmetry orbits of the classes inside the window.

Split from :mod:`impurityModel.ed.sector_solver` (see its docstring for the method); it does not import it.
"""

from dataclasses import dataclass

import numpy as np
from mpi4py import MPI

from impurityModel.ed.orbits import no_symmetry
from impurityModel.ed.packed_keys import PackedKeys

#: A class's orbits are ranked by their weight in this many steps over 30 decades (7 % each), and its share of the
#: union is counted in as many.
_STEPS = 1024


@dataclass
class KeptClass:
    """A class inside the thermal window, or its image under a symmetry of ``H``: what the union takes from it."""

    label: tuple  # the hard label (2 S_z, parity) of its determinants
    source: int  # the job that found them; an image has the job of the class it is the image of
    keys: PackedKeys  # this rank's determinants
    weights: np.ndarray  # |amplitude|^2 of the class's lowest state on each


def state_weights(basis, psis):
    """``|amplitude|^2`` of ``psis`` (its largest column) on each of this rank's determinants of ``basis``, float32."""
    words, n = basis.chunks_per_state, len(basis.local_basis)
    rows = basis._keys.find_rows_packed(psis.packed_keys(words), words)
    held = (np.abs(np.asarray(psis).reshape(len(rows), psis.width)) ** 2).max(axis=1, initial=0.0)
    weights = np.zeros(n, dtype=np.float32)
    weights[rows[rows < n]] = held[rows < n]
    return weights


def add_classes(basis, kept, orbits, cap):
    """Grow ``basis`` (a seed) by the orbits of the classes ``kept``; whether all of them fit ``cap``. Collective.

    Orbits go in whole: half of one would split the level it belongs to (``orbits`` is ``None`` for a problem without
    symmetries). When they do not all fit, every class keeps the same share of its orbits, those with the most weight
    in its lowest state first, and the largest share that fits: no class of a degenerate level is starved for another.
    A class and its images are cut as one, so what is left of an image is the image of what is left. The orbits of the
    seed always stay.
    """
    comm = basis.comm if basis.is_distributed else None
    orbits = orbits if orbits is not None else no_symmetry(basis)
    patterns = [orbits.owned_orbits(basis, basis.packed_keys(), [])[1]]
    steps = [np.full(len(patterns[0]), -1, dtype=np.int64)]
    for source in dict.fromkeys(c.source for c in kept):
        found = [c for c in kept if c.source == source]
        dets = PackedKeys(np.concatenate([c.keys.words for c in found]))
        _keys, own, weight = orbits.owned_orbits(basis, dets, [np.concatenate([c.weights for c in found])])
        patterns.append(own)
        steps.append(_step_of(weight[:, 0], comm))
    # An orbit of several classes goes in with the first that takes it.
    patterns, which = np.unique(np.concatenate(patterns), axis=0, return_inverse=True)
    step = np.full(len(patterns), _STEPS, dtype=np.int64)
    np.minimum.at(step, which.reshape(-1), np.concatenate(steps))
    size = orbits.size(patterns, orbits.canonical(patterns)[1])
    taken = _steps_that_fit(step, size, cap, comm)
    basis.add_states(orbits.member_keys(patterns[step < taken]))
    return taken == _STEPS


def _sum(counts, comm):
    """``counts`` (integers) added up over the ranks."""
    counts = np.asarray(counts, dtype=np.int64)
    if comm is None:
        return counts
    total = np.empty_like(counts)
    comm.Allreduce(counts, total, op=MPI.SUM)
    return total


def _step_of(weights, comm):
    """The step of its class's share, ``0`` to ``_STEPS - 1``, that each orbit goes in with. Collective."""
    rank = np.minimum(-np.log10(np.clip(weights, 1e-30, 1.0)) / 30.0 * _STEPS, _STEPS - 1).astype(np.int64)
    count = _sum(np.bincount(rank, minlength=_STEPS), comm)
    heavier = np.cumsum(count) - count
    return heavier[rank] * _STEPS // max(1, int(count.sum()))


def _steps_that_fit(step, size, cap, comm):
    """How many steps of the classes' shares fit ``cap`` with the seed (step ``-1``): ``_STEPS`` is all. Collective."""
    if cap is None or not np.isfinite(cap):
        return _STEPS
    held = np.cumsum(_sum(np.bincount(step + 1, weights=size, minlength=_STEPS + 1), comm))
    return int(np.count_nonzero(held[1:] <= cap))
