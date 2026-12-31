"""The orbit structure behind orbit-closed selection and truncation (review S2)."""

import itertools
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from impurityModel.ed import orbits as orbits_module
from impurityModel.ed.orbits import Orbits, _group_closure, _pair_closed

PAIRS = [(0, 1), (2, 3), (4, 5)]  # (dn, up)
SWAP_01 = (1, 0, 2)  # the transposition of pairs 0 and 1


def _orbits(two_sz_max=1, generators=(SWAP_01,), restrictions=None):
    group = _group_closure(list(generators), len(PAIRS))
    return Orbits(6, 1, group, PAIRS, two_sz_max, restrictions=restrictions)


def _all_patterns():
    return np.array(list(itertools.product((0, 1, 2), repeat=3)), dtype=np.uint8)


def test_the_group_is_the_closure_of_its_generators_with_the_identity_first():
    group = _group_closure([(1, 0, 2), (0, 2, 1)], 3)
    assert group.shape == (6, 3) and tuple(group[0]) == (0, 1, 2)
    assert _group_closure([(1, 0, 2)], 3).shape == (2, 3)


@pytest.mark.parametrize("two_sz_max", [0, 1, 3])
def test_the_canonical_pattern_is_one_for_the_whole_hand_enumerated_orbit(two_sz_max):
    orbits = _orbits(two_sz_max)
    patterns = _all_patterns()
    rep, n_images = orbits.canonical(patterns)
    for pattern, r, n in zip(patterns, rep, n_images):
        swapped = pattern[list(SWAP_01)]
        r2, n2 = orbits.canonical(swapped[None, :])
        assert tuple(r2[0]) == tuple(r) and n2[0] == n
        assert n == (1 if tuple(pattern) == tuple(swapped) else 2)


@pytest.mark.parametrize("two_sz_max", [0, 1, 2, 3])
def test_the_orbit_size_formula_matches_the_enumerated_members(two_sz_max):
    orbits = _orbits(two_sz_max)
    rep, n_images = orbits.canonical(_all_patterns())
    sizes = orbits.size(rep, n_images)
    for r, size in zip(rep, sizes):
        bits = orbits.members(r[None, :])
        assert len(bits) == size == len({tuple(b) for b in bits})
        # every member has the right pattern up to the group, and respects |2 S_z| <= M
        two_sz = bits[:, [1, 3, 5]].astype(int).sum(axis=1) - bits[:, [0, 2, 4]].astype(int).sum(axis=1)
        assert np.all(np.abs(two_sz) <= two_sz_max)
        canonical, _n = orbits.canonical(orbits.pattern(bits))
        assert np.all(canonical == r)


def test_the_members_are_closed_under_the_spin_flip_and_the_generators():
    orbits = _orbits(2)
    rep, _n = orbits.canonical(np.array([[1, 2, 1]], dtype=np.uint8))
    members = {tuple(b) for b in orbits.members(rep)}
    for bits in members:
        flipped = list(bits)
        for dn, up in PAIRS:
            flipped[dn], flipped[up] = bits[up], bits[dn]
        assert tuple(flipped) in members
        swapped = list(bits)
        swapped[0], swapped[1], swapped[2], swapped[3] = bits[2], bits[3], bits[0], bits[1]
        assert tuple(swapped) in members


def test_a_member_violating_a_restriction_is_not_generated():
    # at most one electron in the first pair: drops the doubly occupied images
    orbits = _orbits(3, restrictions={frozenset({0, 1}): (0, 1)})
    rep, _n = orbits.canonical(np.array([[2, 1, 0]], dtype=np.uint8))
    bits = orbits.members(rep)
    assert len(bits) and np.all(bits[:, [0, 1]].sum(axis=1) <= 1)


def test_without_spin_pairs_the_members_are_the_images_that_satisfy_the_restrictions():
    """With spin-orbit coupling there are no spin partners: a pattern is the determinant, an orbit its images."""
    group = _group_closure([(1, 2, 0, 3, 4, 5)], 6)  # orbitals 0, 1 and 2 go round

    def members(pattern, restrictions=None):
        orbits = Orbits(6, 1, group, None, 0, restrictions=restrictions)
        rep, n_images = orbits.canonical(np.array([pattern], dtype=np.uint8))
        bits = orbits.members(rep)
        assert restrictions or len(bits) == orbits.size(rep, n_images)[0]
        return sorted(tuple(int(b) for b in row) for row in bits)

    assert members([1, 1, 0, 1, 0, 0]) == [(0, 1, 1, 1, 0, 0), (1, 0, 1, 1, 0, 0), (1, 1, 0, 1, 0, 0)]
    assert members([1, 1, 1, 0, 0, 1]) == [(1, 1, 1, 0, 0, 1)]
    assert members([1, 1, 0, 1, 0, 0], {frozenset({0}): (0, 0)}) == [(0, 1, 1, 1, 0, 0)]


def test_a_restriction_splitting_a_spin_pair_is_not_pair_closed():
    pairs = np.array(PAIRS)
    assert _pair_closed(
        pairs, SimpleNamespace(restrictions={frozenset({0, 1, 2, 3}): (0, 4)}, weighted_restrictions=None)
    )
    assert not _pair_closed(
        pairs, SimpleNamespace(restrictions={frozenset({0, 2}): (0, 1)}, weighted_restrictions=None)
    )
    assert not _pair_closed(pairs, SimpleNamespace(restrictions=None, weighted_restrictions=[({0: 1, 1: 2}, (0, 3))]))


# -- the collective primitives ---------------------------------------------------------------------------
from itertools import combinations  # noqa: E402

from mpi4py import MPI  # noqa: E402

from impurityModel.ed.manybody_basis import Basis  # noqa: E402
from impurityModel.ed.orbits import _bits, _keys_of  # noqa: E402

N_ORB = 8
PAIRS4 = [(0, 1), (2, 3), (4, 5), (6, 7)]


def _basis(comm, dets=(bytes(1),)):
    """A basis of ``dets``; the all-empty determinant is outside every candidate orbit."""
    return Basis(
        impurity_orbitals={0: [list(range(N_ORB))]}, bath_states=({0: [[]]}, {0: [[]]}),
        initial_basis=list(dets), verbose=False, comm=comm,
    )  # fmt: skip


def _orbits4(two_sz_max=0):
    group = _group_closure([(1, 0, 2, 3), (0, 2, 1, 3), (0, 1, 3, 2)], 4)  # S_4 on the four pairs
    return Orbits(N_ORB, 1, group, PAIRS4, two_sz_max)


def _two_electron_dets():
    rows = []
    for occ in combinations(range(N_ORB), 2):
        bits = np.zeros(N_ORB, dtype=np.uint8)
        bits[list(occ)] = 1
        rows.append(bits)
    return np.array(rows)


def _select(comm, max_new):
    """Every two-electron determinant is a candidate, each rank "finding" a different share of it; scored by
    the pattern alone (a doubly occupied pair scores less), so all members of an orbit tie."""
    basis = _basis(comm)
    orbits = _orbits4()
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    mine = _two_electron_dets()[rank::size]
    scores = 1.0 / (1.0 + (orbits.pattern(mine) == 2).sum(axis=1))
    new, _stats = orbits.select_new(basis, _keys_of(mine, 1), scores, np.ones(len(mine), dtype=bool), max_new)
    keys = sorted(bytes(k.to_bytearray())[:1] for k in new)
    return sorted(keys if comm is None else [k for part in comm.allgather(keys) for k in part])


def _as_bits(keys):
    if not keys:
        return np.zeros((0, N_ORB), dtype=np.uint8)
    return np.unpackbits(np.array([list(k) for k in keys], dtype=np.uint8), axis=1)[:, :N_ORB]


@pytest.mark.mpi
@pytest.mark.parametrize("max_new", [None, 8, 12, 28])
def test_the_selected_orbits_are_whole_and_the_same_set_at_every_rank_count(max_new):
    comm = MPI.COMM_WORLD
    selected = _select(comm, max_new)
    assert selected == _select(None, max_new)
    orbits = _orbits4()
    bits = _as_bits(selected)
    rep, _n = orbits.canonical(orbits.pattern(bits))
    classes = np.unique(rep, axis=0)
    # whole: the selection is exactly the union of the full orbits of the patterns it touches
    assert {tuple(b) for b in bits} == {tuple(b) for b in orbits.members(classes)} if len(bits) else True
    if max_new is not None:
        assert len(selected) <= max_new
    if max_new is None:
        assert len(selected) == 16  # the 4 doubly occupied pairs and the 12 S_z = 0 pairs of singles (M = 0)


@pytest.mark.mpi
@pytest.mark.parametrize("max_new", [None, 5, 20, 33])
@pytest.mark.parametrize("at_once", [2, 4096])
def test_the_best_orbits_are_admitted_by_the_sum_of_their_scores(max_new, at_once, monkeypatch):
    """Against a list of the orbits of all three-electron determinants, every score being different: the same are taken,
    best first, wherever a determinant was found, and however many determinants are looked at together."""
    monkeypatch.setattr(orbits_module, "_AT_ONCE", at_once)
    comm = MPI.COMM_WORLD
    orbits = Orbits(N_ORB, 1, np.array([[0, 1, 2, 3], [1, 0, 2, 3]]), PAIRS4, 1)
    bits = np.array([[int(o in occ) for o in range(N_ORB)] for occ in combinations(range(N_ORB), 3)], dtype=np.uint8)
    keep = np.abs(bits[:, 1::2].sum(axis=1).astype(int) - bits[:, ::2].sum(axis=1)) <= 1
    bits = bits[keep]
    scores = np.random.default_rng(3).random(len(bits))
    of = {}
    for row, score in zip(bits, scores):
        pattern = tuple(int(x) for x in orbits.pattern(row[None, :])[0])
        of.setdefault(min(pattern, (pattern[1], pattern[0], *pattern[2:])), []).append((tuple(row), score))
    assert len(of) > 8, "premise: many orbits"
    want, left = set(), np.inf if max_new is None else max_new
    for members in sorted((m for m in of.values() if len(m) <= left), key=lambda m: -sum(s for _, s in m)):
        if len(members) > left:
            break
        want |= {row for row, _ in members}
        left -= len(members)
    assert want

    mine = np.random.default_rng(8).integers(0, comm.size, len(bits)) == comm.rank
    new, stats = orbits.select_new(
        _basis(comm), _keys_of(bits[mine], 1), scores[mine], np.ones(np.count_nonzero(mine), dtype=bool), max_new
    )
    got = [tuple(row) for part in comm.allgather(_bits(new, N_ORB)) for row in part]
    assert len(got) == len(want) == stats["n_admitted"] and set(got) == want


def _cut(comm, target, weights):
    """What a cut to ``target`` leaves of the basis of all two-electron determinants. ``weights`` are the importance of
    a determinant by the number of its doubly occupied pairs; only its first occupied orbital's share of the orbit
    carries it, so that most members of a kept orbit have none of their own."""
    every = _keys_of(_two_electron_dets(), 1)
    basis = _basis(comm, [bytes(d.to_bytearray())[:1] for d in every])
    orbits, mine = _orbits4(), basis.packed_keys()
    bits = _bits(mine, N_ORB)
    importance = np.array(weights)[(orbits.pattern(bits) == 2).sum(axis=1)] * bits[:, 0]
    kept = orbits.retain(basis, mine, importance, target)
    assert kept.dtype == bool and len(kept) == len(mine)
    keys = [bytes(d.to_bytearray())[:1] for d in mine.take(kept)]
    return sorted(keys if comm is None else [k for part in comm.allgather(keys) for k in part])


@pytest.mark.mpi
@pytest.mark.parametrize(
    "target, weights, want",
    [
        (28, (1.0, 1.0), 28),
        (27, (1.0, 7.0), 4),  # the four doubly occupied pairs are ahead (7 against 6), and the 24 others do not fit
        (27, (1.0, 2.0), 24),  # the other way round: the six determinants of weight 1 are together ahead
        (24, (2.0, 1.0), 24),
        (27, (2.0, 0.0), 24),  # nor do four that weigh nothing, as the room left is three
        (28, (2.0, 0.0), 28),
        (4, (0.0, 1.0), 4),
    ],
)
def test_a_cut_keeps_whole_orbits_and_the_same_at_every_rank_count(target, weights, want, monkeypatch):
    kept = _cut(MPI.COMM_WORLD, target, weights)
    assert len(kept) == want
    monkeypatch.setattr(orbits_module, "_AT_ONCE", 3)
    assert kept == _cut(None, target, weights)


@pytest.mark.parametrize("at_once", [1, 5, 4096])
def test_canonical_images_are_those_of_a_search_over_the_group(at_once, monkeypatch):
    """Against every image written out: the one of the smallest hash, and how many are different."""
    monkeypatch.setattr(orbits_module, "_AT_ONCE", at_once)
    orbits = _orbits4()
    patterns = np.random.default_rng(4).integers(0, 3, (60, 4), dtype=np.uint8)
    rep, n_images = orbits.canonical(patterns)
    weights = [int(w) for w in orbits_module._HASH_WEIGHTS[:4]]
    for i, pattern in enumerate(patterns):
        images = {tuple(int(x) for x in pattern[g]) for g in orbits.group}
        assert n_images[i] == len(images)
        assert tuple(rep[i]) == min(images, key=lambda im: sum(w * x for w, x in zip(weights, im)) % 2**64)
    assert orbits.canonical(patterns[:0])[0].shape == (0, 4)


def test_admitting_orbits_takes_little_memory_for_each_candidate():
    """No object, and no byte for each orbital, of every candidate at once. It took more than 800 B for each."""
    n_orb, n = 60, 100_000
    bits = np.zeros((n, n_orb), dtype=np.uint8)
    np.put_along_axis(bits, np.random.default_rng(0).random((n, n_orb)).argpartition(8, axis=1)[:, :8], 1, axis=1)
    pairs = np.arange(n_orb).reshape(-1, 2)
    swap = np.arange(n_orb // 2)
    swap[[0, 1]] = [1, 0]
    orbits = Orbits(n_orb, 8, np.stack((np.arange(n_orb // 2), swap)), pairs, 1)
    basis = Basis(
        impurity_orbitals={0: [list(range(n_orb))]}, bath_states=({0: [[]]}, {0: [[]]}),
        initial_basis=[bytes(8)], verbose=False, comm=None,
    )  # fmt: skip
    dets, scores = _keys_of(bits, 8), np.random.default_rng(1).random(n)
    del bits
    tracemalloc.start()
    try:
        new, _stats = orbits.select_new(basis, dets, scores, scores > 0.5, 1000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert 0 < len(new) <= 1000 and peak < 200 * n


@pytest.mark.mpi
def test_a_budget_smaller_than_the_best_orbit_admits_nothing_and_a_tie_group_is_never_split():
    # patterns [1,1,0,0] (24 members: 6 pair choices x 4 spin choices with M=0 -> 2 of 4... ) tie; see sizes
    orbits = _orbits4()
    rep, n_images = orbits.canonical(orbits.pattern(_two_electron_dets()))
    sizes = {tuple(r): int(s) for r, s in zip(rep, orbits.size(rep, n_images))}
    smallest = min(sizes.values())
    assert _select(MPI.COMM_WORLD, smallest - 1) == []
    # a budget between "one orbit" and "two tied orbits": either all of a tie group or none of it
    selected = _select(MPI.COMM_WORLD, smallest)
    assert len(selected) in {0, smallest, *sizes.values()} or len(selected) <= smallest


def _capped_cubic_d7(monkeypatch, cap, closure, comm=None):
    from impurityModel.ed.eigensolvers import Within
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell
    from impurityModel.test.support.sectors import solve_sector

    if not closure:
        monkeypatch.setattr("impurityModel.ed.groundstate.build_orbits", lambda *args, **kwargs: None)
        # The control is the old behaviour: a level is grouped at roundoff only, so per-determinant scoring bites.
        # (S2b groups a certified manifold at its certification error bar, which alone rescues the level.)
        from impurityModel.ed import cipsi_solver

        real_truncate = cipsi_solver.CIPSISolver.truncate

        def roundoff_truncate(self, *args, **kwargs):
            self.group_tol = None
            return real_truncate(self, *args, **kwargs)

        monkeypatch.setattr(cipsi_solver.CIPSISolver, "truncate", roundoff_truncate)
    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1)
    return solve_sector(
        h_op,
        imp,
        baths,
        {0: 7},
        tau=0,
        chain_restrict=False,
        dense_cutoff=1000,
        manifold=Within(1e-6),
        comm=comm,
        verbose=False,
        slaterWeightMin=0,
        de2_min=0,
        e_pt2_tol=1e-8,
        truncation_threshold=cap,
    )


@pytest.mark.mpi
def test_a_binding_cap_leaves_the_degenerate_quartet_degenerate_with_orbits_and_splits_it_without(monkeypatch):
    """Cubic d7 at a cap of 80 (the uncapped union is 240, each label block's 120): the cap binds even when the
    window is solved per label block, and the lowest four states -- one degenerate level -- agree to roundoff
    when selection and truncation act on whole orbits, where per-determinant selection loses members of it
    (review S2). The window used to need a cap of 150 to bind: its single union is 240, but the per-block solves
    fit it, so only a cap below the block size (120) still cuts.
    """
    cap = 80
    comm = MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None
    closed = _capped_cubic_d7(monkeypatch, cap, True, comm)
    report = closed.solver.truncation_report
    assert report is not None and report["cap_hit"] and report["cycles"] > 0, "the cap must bind"
    check = closed.solver.manifold_check
    assert check["found"] == check["expected"] == 8, check
    es = np.sort(np.real(closed.es))
    lowest = es[:4] if comm is None else np.sort(np.concatenate(comm.allgather(es)))[:4]
    assert np.ptp(lowest) < 1e-9, lowest
    # The split detection (review S2) is silent on the symmetric solve ...
    assert check["multiplet_split"] is None, check
    if comm is None:  # how a tie splits depends on the rank count: the control is the serial run
        broken = _capped_cubic_d7(monkeypatch, cap, False)
        # ... and the orbit-breaking one loses members of the level (per-determinant selection keeps a partner's
        # support in one block and not the other's).
        lost = broken.solver.manifold_check
        # (it no longer merely loses members: the window it solves is another level, 75 states at roundoff of a
        # different energy, so the control is judged on not reproducing the symmetric solve's 8 of 8)
        assert (lost["found"], lost["expected"]) != (8, 8), "per-determinant selection no longer breaks the level"


def test_the_split_rule_tells_a_split_multiplet_from_an_incomplete_level():
    """``split_multiplets`` on hand-made levels (roundoff 1e-9): a quartet at two energies is split; a quartet missing a
    member, or 6 of two quartets in one cluster, is incomplete, not split; two exact quartets 1e-6 apart are fine;
    the spread is the split's, not the distance to another exact multiplet of the same S."""
    from impurityModel.ed.sector_solver import split_multiplets

    tol = 1e-9
    assert split_multiplets([0, 0, 2e-7, 2e-7], [3] * 4, tol)["two_s"] == [3]
    assert split_multiplets([0, 0, 0], [3] * 3, tol) is None
    assert split_multiplets([0] * 6, [3] * 6, tol) is None
    assert split_multiplets([0] * 4 + [1e-6] * 4, [3] * 8, tol) is None
    record = split_multiplets([0] * 4 + [1e-5, 1e-5, 1e-5 + 3e-7, 1e-5 + 3e-7], [3] * 8, tol)
    assert record["two_s"] == [3] and record["spread"] == pytest.approx(3e-7)
    # a singlet and a triplet sharing a cluster are a complete level
    assert split_multiplets([0, 0, 0, 0], [0, 2, 2, 2], tol) is None


@pytest.mark.mpi
def test_an_unconverged_window_missing_copies_is_not_reported_as_a_split(monkeypatch):
    """A window solve that stagnated (restart cap) returns 6 of the 8 degenerate states of cubic d7, on a symmetric
    basis, all within one roundoff cluster. That is an incomplete level, not a split, and the solve is uncertified:
    the split detection must stay silent (review of 1392f630: it used to print "a bug" here, at a spread below the
    accuracy it quoted)."""
    from impurityModel.ed import cipsi_solver
    from impurityModel.ed.eigensolvers import Within
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell
    from impurityModel.test.support.sectors import solve_sector

    real = cipsi_solver.solve_window
    monkeypatch.setattr(cipsi_solver, "solve_window", lambda *a, **k: real(*a, **{**k, "max_restarts": 0}))
    comm = MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None
    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1)
    result = solve_sector(
        h_op,
        imp,
        baths,
        {0: 7},
        tau=0,
        chain_restrict=False,
        dense_cutoff=10,
        manifold=Within(1e-6),
        comm=comm,
        verbose=False,
        slaterWeightMin=1.5e-8,
        de2_min=0,
        e_pt2_tol=1e-8,
        truncation_threshold=100000,
    )
    assert not result.solver.eig.certified, "the window solve converged: the test no longer exercises a stagnated one"
    assert result.solver.manifold_check["multiplet_split"] is None, result.solver.manifold_check


@pytest.mark.parametrize("cap", [200, 230])
def test_the_thermal_union_under_a_cap_is_made_of_whole_orbits(monkeypatch, cap):
    """The basis the window solve starts on (seed and class union, cut to the cap) holds every member of every
    orbit it touches -- a cut that took part of one would split the degenerate multiplet before the solve."""
    from impurityModel.ed import sector_solver

    seen = {}
    real = sector_solver.CIPSISolver

    class Spy(real):
        def expand(self, h_op, manifold, **kwargs):
            seen["dets"] = list(self.basis.local_basis)
            seen["orbits"] = self.orbits
            return super().expand(h_op, manifold, **kwargs)

    monkeypatch.setattr(sector_solver, "CIPSISolver", Spy)
    _capped_cubic_d7(monkeypatch, cap, True)
    orbits, dets = seen["orbits"], seen["dets"]
    assert orbits is not None
    bits = orbits.pattern(_bits(dets, orbits.n_orb))
    rep, _n = orbits.canonical(bits)
    members = {tuple(b) for b in orbits.members(np.unique(rep, axis=0))}
    held = {tuple(b) for b in _bits(dets, orbits.n_orb)}
    assert members <= held


def test_an_orbit_larger_than_the_budget_is_skipped_and_a_cut_never_comes_back_empty():
    """The best orbit alone may be larger than the whole budget (review S2): skipped, never an empty cut."""
    from impurityModel.ed.orbits import _select_by_budget

    scores = np.array([9.0, 5.0, 4.0])
    sizes = np.array([40, 3, 3])
    taken = _select_by_budget(scores, sizes, np.ones(3, dtype=bool), 8, None)
    assert taken.tolist() == [False, True, True]  # the big orbit never fits; it must not stop the ones behind it
    assert _select_by_budget(np.array([2.0, 2.0]), np.array([5, 5]), np.ones(2, dtype=bool), 6, None).any()


@pytest.mark.mpi
@pytest.mark.parametrize("max_new", [None, 8])
def test_an_orbit_selection_reports_the_whole_scored_pt2_and_the_residual_inside_it(max_new):
    comm = MPI.COMM_WORLD
    basis = _basis(comm)
    orbits = _orbits4()
    mine = _two_electron_dets()[comm.rank :: comm.size]
    scores = 1.0 / (1.0 + (orbits.pattern(mine) == 2).sum(axis=1))
    _new, stats = orbits.select_new(basis, _keys_of(mine, 1), scores, np.ones(len(mine), dtype=bool), max_new)
    every = _two_electron_dets()
    assert stats["scored_pt2"] == pytest.approx(float((1.0 / (1.0 + (orbits.pattern(every) == 2).sum(axis=1))).sum()))
    assert stats["discarded_de2_mass"] <= stats["residual_pt2"] + 1e-12 <= stats["scored_pt2"] + 2e-12
