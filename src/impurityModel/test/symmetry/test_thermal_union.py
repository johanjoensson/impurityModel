"""The basis a thermal window starts from: the seed and whole symmetry orbits of the classes in the window."""

from itertools import combinations

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.orbits import Orbits, _bits, _group_closure, _keys_of
from impurityModel.ed.thermal_union import KeptClass, add_classes, state_weights

N_ORB = 12
PAIRS = np.arange(N_ORB).reshape(-1, 2)  # (dn, up)
SWAP = (1, 0, 2, 3, 4, 5)  # exchanges the first two pairs


def _all(n_electrons):
    """Every determinant of ``n_electrons`` in :data:`N_ORB` orbitals, as rows of occupations."""
    return np.array([[o in occ for o in range(N_ORB)] for occ in combinations(range(N_ORB), n_electrons)], np.uint8)


def _basis(comm, bits):
    return Basis(
        impurity_orbitals={0: [list(range(N_ORB))]}, bath_states=({0: [[]]}, {0: [[]]}),
        initial_basis=[bytes(np.packbits(row)) for row in bits], verbose=False, comm=comm,
    )  # fmt: skip


def _orbits(two_sz_max=1):
    return Orbits(N_ORB, 2, _group_closure([SWAP], len(PAIRS)), PAIRS, two_sz_max)


def _orbit(row):
    """What :func:`_orbits` calls the orbit of a determinant: its pair occupations, of the two images the first."""
    pattern = tuple(int(n) for n in row.reshape(-1, 2).sum(axis=1))
    return min(pattern, tuple(pattern[i] for i in SWAP))


def _held(basis):
    """The determinants of a basis on all ranks, as a set of rows."""
    mine = [tuple(row) for row in _bits(basis.packed_keys(), N_ORB)]
    return set(mine if basis.comm is None else [row for part in basis.comm.allgather(mine) for row in part])


def _on_some_rank(comm, bits, weights, seed):
    """This rank's part of a class: every determinant is on one rank or another, not on the one that owns it."""
    mine = np.random.default_rng(seed).integers(0, comm.size, len(bits)) == comm.rank
    return _keys_of(bits[mine], 2), weights[mine].astype(np.float32)


@pytest.mark.mpi
@pytest.mark.parametrize("cap", [None, np.inf, 10_000])
def test_classes_that_fit_go_in_with_every_member_of_their_orbits(cap):
    comm = MPI.COMM_WORLD
    every = _all(3)
    every = every[np.abs(every[:, 1::2].sum(axis=1).astype(int) - every[:, ::2].sum(axis=1)) <= 1]
    seed, one, two = every[:2], every[20:24], every[90:99]
    basis = _basis(comm, seed)
    kept = [KeptClass((k,), k, *_on_some_rank(comm, bits, np.ones(len(bits)), k)) for k, bits in enumerate((one, two))]
    assert add_classes(basis, kept, _orbits(), cap)
    touched = {_orbit(row) for part in (seed, one, two) for row in part}
    want = {tuple(row) for row in every if _orbit(row) in touched}
    assert len(want) > len(seed) + len(one) + len(two), "premise: the orbits reach further"
    assert _held(basis) == want and basis.size == len(want)


@pytest.mark.mpi
@pytest.mark.parametrize("cap", [5, 30, 60, 100, 160])
def test_under_a_cap_every_class_keeps_the_same_share_of_its_heaviest_orbits(cap):
    """Against the shares written out with sets: the orbits of a class by the summed weight of their members, and the
    largest common share that fits. The seed stays even where the cap is smaller than that."""
    comm = MPI.COMM_WORLD
    every = _all(3)
    every = every[np.abs(every[:, 1::2].sum(axis=1).astype(int) - every[:, ::2].sum(axis=1)) <= 1]
    orbit = [_orbit(row) for row in every]
    of = {o: [tuple(row) for row, x in zip(every, orbit) if x == o] for o in dict.fromkeys(orbit)}
    seed = every[:1]
    rng = np.random.default_rng(5)
    classes = [every[rng.permutation(len(every))[:n]] for n in (100, 40)]
    # Weights over many decades, so that no two orbits of a class are in the same step of the ranking.
    weights = [10.0 ** -(0.21 * rng.permutation(len(c))) for c in classes]
    ranked = []
    for c, w in zip(classes, weights):
        total = {}
        for row, x in zip(c, w):
            total[_orbit(row)] = total.get(_orbit(row), 0.0) + x
        ranked.append(sorted(total, key=total.get, reverse=True))
    fits = [set(of[_orbit(seed[0])])]
    for taken in range(1, 1025):
        orbits_in = {o for own in ranked for i, o in enumerate(own) if i * 1024 // len(own) < taken}
        held = fits[0].union(*(of[o] for o in orbits_in))
        if len(held) > cap:
            break
        fits.append(held)
    want = fits[len(fits) - 1]
    assert len(fits) < 1025, "premise: they do not all fit"

    basis = _basis(comm, seed)
    kept = [KeptClass((k,), k, *_on_some_rank(comm, c, w, k)) for k, (c, w) in enumerate(zip(classes, weights))]
    assert not add_classes(basis, kept, _orbits(), cap)
    assert _held(basis) == want
    assert len(want) <= cap or want == fits[0]
    if cap >= 60:
        assert all(set(of[own[0]]) <= want for own in ranked), "no class is starved"


@pytest.mark.mpi
@pytest.mark.parametrize("cap, of_the_tied, of_the_others", [(5, 0, 0), (6, 4, 1), (7, 4, 2), (10, 4, 4), (11, 5, 5)])
def test_orbits_of_equal_weight_go_in_together_with_the_first_of_them(cap, of_the_tied, of_the_others):
    """Which of them comes first would be up to rounding. The seed takes one of the places."""
    comm = MPI.COMM_WORLD
    tied, others = np.eye(8, N_ORB, dtype=np.uint8), 1 - np.eye(8, N_ORB, dtype=np.uint8)
    weights = 10.0 ** -np.arange(8.0)
    basis = _basis(comm, [np.zeros(N_ORB, np.uint8)])
    kept = [
        KeptClass((0,), 0, *_on_some_rank(comm, tied, np.where(np.arange(8) < 4, 1.0, weights), 0)),
        KeptClass((1,), 1, *_on_some_rank(comm, others, weights, 1)),
    ]
    assert not add_classes(basis, kept, None, cap)
    zero = {(0,) * N_ORB}
    assert _held(basis) == zero | {tuple(r) for r in tied[:of_the_tied]} | {tuple(r) for r in others[:of_the_others]}


@pytest.mark.mpi
def test_what_is_left_of_an_image_is_the_image_of_what_is_left():
    """Without the symmetry in the orbits (here there are none at all) the image has orbits of its own: they must be cut
    like those of the class it is the image of, not by themselves."""
    comm = MPI.COMM_WORLD
    every = _all(2)
    mirror = np.arange(N_ORB)[::-1]
    lower = every[every[:, : N_ORB // 2].sum(axis=1) == 2]  # both electrons in the first six orbitals
    other = every[every[:, : N_ORB // 2].sum(axis=1) == 1]
    weight = 10.0 ** -np.arange(len(lower), dtype=float)
    a, w = _on_some_rank(comm, lower, weight, 0)
    image = _keys_of(_bits(a, N_ORB)[:, mirror], 2)
    b, v = _on_some_rank(comm, other, np.random.default_rng(1).random(len(other)), 1)
    basis = _basis(comm, [np.zeros(N_ORB, np.uint8)])
    kept = [KeptClass((0,), 0, a, w), KeptClass((1,), 1, b, v), KeptClass((2,), 0, image, w)]
    assert not add_classes(basis, kept, None, 40)
    held = _held(basis)
    left = {row for row in held if sum(row[: N_ORB // 2]) == 2}
    assert {row[::-1] for row in left} == {row for row in held if sum(row[N_ORB // 2 :]) == 2}
    # The heaviest of the class, and as many of the 36 others in proportion.
    assert left == {tuple(row) for row in lower[: len(left)]} and 2 <= len(left) < len(lower)
    assert abs((len(held) - 1 - 2 * len(left)) / len(other) - len(left) / len(lower)) < 0.1
    assert len(held) <= 40


@pytest.mark.mpi
def test_the_weights_of_a_state_are_in_the_order_of_the_basis():
    comm = MPI.COMM_WORLD
    basis = _basis(comm, _all(2))
    mine = basis.packed_keys()
    code = _bits(mine, N_ORB) @ np.arange(N_ORB)
    amps = np.stack((code * 1j, 30.0 - code), axis=1)
    here = code % 3 > 0  # the state has no amplitude on a third of the basis
    block, rows = ManyBodyState.from_packed_keys(mine.take(here).flat, basis.chunks_per_state)
    order = np.empty_like(rows)
    order[rows] = np.arange(len(rows))
    psis = ManyBodyState.from_keys_and_amps(block, amps[here][order])
    got = state_weights(basis, psis)
    assert got.dtype == np.float32 and len(got) == len(mine)
    np.testing.assert_allclose(got, np.where(here, np.maximum(code**2, (30.0 - code) ** 2), 0.0), rtol=1e-6)
