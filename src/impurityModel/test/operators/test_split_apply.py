"""``SplitPlan``: ``H x`` by a plan that is made once, against the pure-Python reference (``apply_reference``).

Pinned here: values and signs for one to four words per determinant, with the impurity part anywhere from no orbital to
a whole word; every kind of restriction (on the impurity, on the bath, on both, weighted, impossible); that every row
of the output comes once, on the rank that owns it, wherever the caller puts that rank's rows; that rounds make the
same rows as one product; that a product leaves nothing behind for the next; that a plan sees the operator as it is
when the plan is made; and that what the kernel does not take is refused, not computed.
"""

import random
from itertools import pairwise

import numpy as np
import pytest

from impurityModel.ed.ManyBodyUtils import (
    KeyFilter,
    ManyBodyOperator,
    ManyBodyState,
    OccupationWindow,
    SlaterDeterminant,
    SplitPlan,
    add_rows,
    packed_owners,
    split_diagonal,
)

from .apply_reference import (
    assert_matches,
    block_from_orbital_sets,
    block_to_orbital_sets,
    orbitals_from_chunks,
    reference_apply,
    sd_from_orbitals,
)


def _hamiltonian(rng, n_lead, n_orb, real=False, n_terms=60):
    """Two-body strings on the first ``n_lead`` orbitals, one-body strings on all of them."""

    def value():
        return complex(rng.gauss(0, 1), 0 if real else rng.gauss(0, 1))

    terms = {(): value()}
    for _ in range(n_terms):
        i, j = rng.randrange(n_orb), rng.randrange(n_orb)
        terms[((i, "c"), (j, "a"))] = value()
        terms[((i, "c"), (i, "a"))] = value()
        if n_lead > 1:
            terms[((rng.randrange(n_lead), "c"), (rng.randrange(n_orb), "a"))] = value()
            i, j, k, l = (rng.randrange(n_lead) for _ in range(4))
            terms[((i, "c"), (j, "c"), (k, "a"), (l, "a"))] = value()
    if n_lead:  # the last orbital of the impurity part takes part in the interaction
        terms[((n_lead - 1, "c"), (0, "c"), (0, "a"), (n_lead - 1, "a"))] = value()
    return ManyBodyOperator(terms)


def _determinants(rng, n_orb, n, n_lead=0):
    """``n`` different sets of filled orbitals; many share their orbitals outside the first ``n_lead``."""

    def some(orbitals):
        return frozenset(o for o in orbitals if rng.random() < 0.4)

    rests = [some(range(n_lead, n_orb)) for _ in range(max(1, n // 4))]
    out = set()
    while len(out) < n:
        out.add(some(range(n_lead)) | (rng.choice(rests) if rng.random() < 0.7 else some(range(n_lead, n_orb))))
    out = sorted(out, key=sorted)
    rng.shuffle(out)
    return out


def _words(determinant, n_chunks):
    return tuple(map(int, sd_from_orbitals(determinant, n_chunks)))


def _pack(determinants, n_chunks):
    return np.array([_words(d, n_chunks) for d in determinants], np.uint64).reshape(-1)


def _block(n, width, seed=0):
    return np.random.default_rng((seed, n, width)).standard_normal((n, 2 * width)).view(complex)


def _run(plan, X, n_rounds=1, gap=3):
    """All rows of ``plan`` for ``X`` as ``{words of the determinant: amplitudes}``, computed in rounds, every rank's
    rows ``gap`` rows apart. Checks that no row is written elsewhere, comes twice, or goes to another rank than its
    owner."""
    out = {}
    bounds = plan.cut(n_rounds)
    assert bounds[0] == 0 and bounds[-1] == len(plan) and (np.diff(bounds) >= 0).all()
    for first, last in pairwise(bounds):
        counts = plan.counts(first, last)
        start = np.concatenate(([0], np.cumsum(counts + gap)))[:-1] + gap
        room = int((counts + gap).sum()) + gap
        keys = np.full(room * plan.chunks_per_state, 2**64 - 1, np.uint64)
        amps = np.full((room, X.shape[1]), 7.0 + 7.0j)
        plan.keys(first, last, start, keys)
        plan.product(X, first, last, start, amps)
        inside = np.zeros(room, bool)
        for rank, (s, c) in enumerate(zip(start, counts, strict=True)):
            inside[s : s + c] = True
            mine = keys.reshape(room, -1)[s : s + c]
            assert (packed_owners(mine.reshape(-1).copy(), plan.chunks_per_state, plan.n_ranks) == rank).all()
        assert (amps[~inside] == 7.0 + 7.0j).all()
        assert (keys.reshape(room, -1)[~inside] == 2**64 - 1).all()
        got = list(map(tuple, keys.reshape(room, -1)[inside].tolist()))
        assert len(set(got)) == len(got) and out.keys().isdisjoint(got)
        out.update(zip(got, amps[inside], strict=True))
    return out


def _expected(op, determinants, X, n_chunks, restrictions=None, weighted=None):
    states = dict(zip(determinants, X, strict=True))
    rows = reference_apply(op.to_dict(), states, n_chunks, restrictions, weighted)
    return {_words(d, n_chunks): row for d, row in rows.items()}


SHAPES = [(0, 20, 1), (1, 20, 1), (6, 40, 1), (6, 64, 1), (64, 90, 2), (10, 70, 2), (5, 170, 3), (10, 230, 4)]


@pytest.mark.parametrize("real", [False, True], ids=["complex", "real"])
@pytest.mark.parametrize("n_lead, n_orb, n_chunks", SHAPES)
def test_products_match_the_reference(n_lead, n_orb, n_chunks, real):
    rng = random.Random(n_orb + real)
    op = _hamiltonian(rng, n_lead, n_orb, real)
    determinants = _determinants(rng, n_orb, 60, n_lead)
    plan = SplitPlan(op, _pack(determinants, n_chunks), n_chunks, 5)
    widest = _block(len(determinants), 8)
    expected = _expected(op, determinants, widest, n_chunks)
    assert len(expected) > len(determinants)
    for width, n_rounds in ((8, 1), (1, 1), (2, 3), (3, 1), (4, 3), (5, 2), (1, 2 * len(plan) + 1), (4, 1)):
        got = _run(plan, widest[:, :width].copy(), n_rounds)
        assert_matches(got, {d: row[:width] for d, row in expected.items()})


def test_noise_in_the_imaginary_parts_does_not_make_a_real_operator_complex():
    """A rotated real operator keeps imaginary parts of the size of rounding; larger ones count."""
    rng = random.Random(4)
    op = _hamiltonian(rng, 6, 30, real=True)
    determinants = _determinants(rng, 30, 60, 6)
    X = _block(60, 3)
    for size in (1e-17, 1e-9, 0.3):
        noisy = ManyBodyOperator({key: c + 1j * size * rng.uniform(0.5, 1.0) for key, c in op.to_dict().items()})
        plan = SplitPlan(noisy, _pack(determinants, 1), 1)
        assert_matches(_run(plan, X), _expected(noisy, determinants, X, 1), tol=1e-14 * 60)
        columns, _ = _columns(plan)
        assert any(x.imag.any() for column in columns for x in column.values()) == (size > 1e-16)


def test_strings_that_cancel_make_no_row():
    """What rounding leaves of a sum that is zero is no matrix element: the determinant would count as reached."""
    hop, last = ((0, "c"), (1, "a")), 4
    terms = {hop: 0.1, ((0, "c"), (2, "c"), (2, "a"), (1, "a")): 0.2, ((0, "c"), (3, "c"), (3, "a"), (1, "a")): -0.3}
    terms |= {((last, "c"), (0, "c"), (0, "a"), (last, "a")): 1.0, ((last, "c"), (last, "a")): 0.7}
    assert 0.1 + 0.2 - 0.3 != 0.0
    for others, reached in (({2, 3}, False), ({2}, True)):  # with both filled, the three strings cancel
        det = frozenset({1, last} | others)
        rows = _run(SplitPlan(ManyBodyOperator(terms), _pack([det], 1), 1), np.ones((1, 1), complex))
        assert (_words(det - {1} | {0}, 1) in rows) == reached
        assert _words(det, 1) in rows


def _columns(plan, seed=0, leave_out=0.0):
    """The matrix elements of ``plan``, a list with ``{words of the determinant: element}`` per column, asked for with
    the rows numbered at random and a part of them left out; and the determinants that were."""
    counts = plan.counts(0, len(plan))
    keys = np.zeros(int(counts.sum()) * plan.chunks_per_state, np.uint64)
    plan.keys(0, len(plan), np.cumsum(counts) - counts, keys)
    words = list(map(tuple, keys.reshape(-1, plan.chunks_per_state).tolist()))
    rng = np.random.default_rng(seed)
    numbers = rng.permutation(len(words)) + (5 << 32)
    out = rng.random(len(words)) < leave_out
    names = dict(zip(numbers.tolist(), words, strict=True))
    indptr, rows, values = plan.columns(np.where(out, -1, numbers))
    assert indptr[0] == 0 and len(indptr) == plan.n_rows + 1 and len(rows) == len(values) == indptr[-1]
    assert (values != 0).all()
    columns = [dict(zip((names[r] for r in rows[a:b].tolist()), values[a:b, None])) for a, b in pairwise(indptr)]
    assert sum(map(len, columns)) == len(rows)  # no element comes twice
    return columns, {w for w, o in zip(words, out, strict=True) if o}


@pytest.mark.parametrize("real", [False, True], ids=["complex", "real"])
@pytest.mark.parametrize("n_lead, n_orb, n_chunks", SHAPES)
def test_columns_are_the_images_of_the_determinants(n_lead, n_orb, n_chunks, real):
    rng = random.Random(n_orb + real)
    op = _hamiltonian(rng, n_lead, n_orb, real)
    determinants = _determinants(rng, n_orb, 40, n_lead)
    plan = SplitPlan(op, _pack(determinants, n_chunks), n_chunks, 5)
    images = [_expected(op, [d], np.ones((1, 1), complex), n_chunks) for d in determinants]
    whole, _ = _columns(plan)
    assert sum(map(len, whole)) <= plan.n_elements <= 1.1 * sum(map(len, whole))
    for got, image in zip(whole, images, strict=True):
        assert_matches(got, image)
    some, out = _columns(plan, leave_out=0.3)
    assert out
    for got, image in zip(some, images, strict=True):
        assert_matches(got, {d: x for d, x in image.items() if d not in out})


def test_strings_that_do_the_same_make_one_element():
    """An operator may name a hop twice, with its operators in another order."""
    det = frozenset({1, 7})
    for second, element in ((0.25, 0.75), (1.0, None)):  # c_7 c^+_0 is -c^+_0 c_7
        terms = {((0, "c"), (7, "a")): 1.0, ((7, "a"), (0, "c")): second, ((1, "c"), (0, "c"), (0, "a"), (1, "a")): 1.0}
        op = ManyBodyOperator(terms)
        (column,), _ = _columns(SplitPlan(op, _pack([det], 1), 1))
        assert_matches(column, _expected(op, [det], np.ones((1, 1), complex), 1))
        assert len(column) == (element is not None)
        assert element is None or abs(abs(column[_words({0, 1}, 1)][0]) - element) < 1e-15


def test_columns_of_nothing():
    op = _hamiltonian(random.Random(1), 4, 20)
    indptr, rows, values = SplitPlan(op, np.zeros(0, np.uint64), 1, 3).columns(np.zeros(0, np.int64))
    assert indptr.tolist() == [0] and len(rows) == len(values) == 0
    plan = SplitPlan(op, _pack([{1, 15}], 1), 1, 3)
    with pytest.raises(ValueError, match="numbers for"):
        plan.columns(np.zeros(1, np.int64))


def _diagonals(op, determinants, n_chunks, window=None):
    """``(split, one by one)``, in the order of ``determinants``."""
    packed = _pack(determinants, n_chunks)
    block, rows = ManyBodyState.from_packed_keys(packed, n_chunks)
    return split_diagonal(op, packed, n_chunks, window), op.diagonal(block, window)[rows]


@pytest.mark.parametrize("n_lead, n_orb, n_chunks", SHAPES)
def test_the_split_diagonal(n_lead, n_orb, n_chunks):
    rng = random.Random(n_orb)
    op = _hamiltonian(rng, n_lead, n_orb)
    determinants = [*_determinants(rng, n_orb, 300, n_lead), frozenset(), frozenset(range(n_orb))]
    got, want = _diagonals(op, determinants, n_chunks)
    assert len(set(np.round(want, 6))) > 100
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-13)


def test_the_split_diagonal_counts_empty_orbitals_too():
    """``c_i c^+_i`` is a density of the hole. Normal ordering rewrites it, unless the operator keeps its strings."""
    op = ManyBodyOperator()
    op.set_normal_ordering(False)
    for i, value in ((0, 1.0), (1, 0.5), (5, 0.25), (40, 2.0), (70, 4.0)):
        op[((i, "a"), (i, "c"))] = value
        op[((i, "c"), (i, "a"))] = 0.125 * value
    op[((0, "c"), (1, "c"), (1, "a"), (0, "a"))] = 8.0
    op[((1, "c"), (0, "c"), (1, "a"), (0, "a"))] = 16.0  # with a sign
    determinants = _determinants(random.Random(2), 80, 200)
    got, want = _diagonals(op, determinants, 2)
    assert len(set(want)) > 20
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-13)


def test_the_split_diagonal_of_nothing_and_of_what_it_does_not_take():
    op = _hamiltonian(random.Random(1), 4, 20)
    assert split_diagonal(op, np.zeros(0, np.uint64), 1).shape == (0,)
    with pytest.raises(ValueError, match="not whole determinants"):
        split_diagonal(op, np.zeros(3, np.uint64), 2)
    far = ManyBodyOperator({((70, "c"), (0, "c"), (0, "a"), (70, "a")): 1.0})
    with pytest.raises(ValueError, match="first 64"):
        split_diagonal(far, np.zeros(2, np.uint64), 2)


RESTRICTIONS = {
    "impurity": ({frozenset(range(6)): (2, 3)}, None),
    "bath": ({frozenset(range(6, 40)): (10, 14)}, None),
    "both": ({frozenset(range(3, 30)): (8, 11)}, None),
    "weighted, impurity": (None, [({o: 1 if o % 2 else -1 for o in range(6)}, (-1, 1))]),
    "weighted, bath": (None, [({o: o % 3 - 1 for o in range(6, 40)}, (-1, 2))]),
    "weighted, both": (None, [({o: o % 4 - 1 for o in range(40)}, (3, 9))]),
    "several": (
        {frozenset(range(6)): (1, 4), frozenset(range(6, 40)): (8, 16), frozenset(range(40)): (10, 18)},
        [({o: o % 3 - 1 for o in range(40)}, (-3, 3))],
    ),
    "beyond the last orbital": ({frozenset(range(30, 200)): (0, 4)}, None),
    "impossible": ({frozenset(range(6)): (7, 9)}, None),
}


@pytest.mark.parametrize("name", RESTRICTIONS)
def test_restrictions_hold_for_every_row(name):
    restrictions, weighted = RESTRICTIONS[name]
    rng = random.Random(8)
    op = _hamiltonian(rng, 6, 40)
    determinants = _determinants(rng, 40, 200, 6)
    X = _block(200, 2)
    unrestricted = _expected(op, determinants, X, 1)
    expected = _expected(op, determinants, X, 1, restrictions, weighted)
    assert len(expected) < 0.9 * len(unrestricted) and (name == "impossible") == (not expected)
    window = OccupationWindow(restrictions, weighted)
    plan = SplitPlan(op, _pack(determinants, 1), 1, 3, None, window)
    for n_rounds in (1, 4):
        got = _run(plan, X, n_rounds)
        assert_matches(got, expected)
        assert _within(got, restrictions, weighted)
    summed = {}
    for column, x in zip(_columns(plan)[0], X, strict=True):
        for d, element in column.items():
            summed[d] = summed.get(d, 0.0) + element * x
    assert_matches(summed, expected)
    assert _within(summed, restrictions, weighted)
    split, one_by_one = _diagonals(op, determinants, 1, window)
    assert np.count_nonzero(one_by_one) < 200
    np.testing.assert_allclose(split, one_by_one, rtol=0, atol=1e-13)


def _within(rows, restrictions, weighted):
    rows = [orbitals_from_chunks(words) for words in rows]
    counts = all(lo <= len(d & orbs) <= hi for d in rows for orbs, (lo, hi) in (restrictions or {}).items())
    return counts and all(lo <= sum(w.get(o, 0) for o in d) <= hi for d in rows for w, (lo, hi) in weighted or [])


def test_a_plan_sees_the_operator_as_it_is_when_the_plan_is_made():
    """The operator keeps the form the plans are made from. It is made anew after a change of the terms, of the window,
    or of the length of the determinants, also when ``apply_block`` ran in between, in the same window or another."""
    rng = random.Random(2)
    op = _hamiltonian(rng, 5, 30)
    determinants = _determinants(rng, 30, 60, 5)
    X = _block(60, 2)
    limit, sz = {frozenset(range(5)): (1, 2)}, [({o: 1 if o % 2 else -1 for o in range(30)}, (-1, 2))]
    limited = OccupationWindow(limit)
    one = block_from_orbital_sets({determinants[0]: np.ones(1)}, 1)

    def check(n_chunks=1, restrictions=None, weighted=None):
        window = OccupationWindow(restrictions, weighted)
        for between in (False, window, None, limited):
            if between is not False:
                op.apply_block(one, 0.0, None, between)
            got = _run(SplitPlan(op, _pack(determinants, n_chunks), n_chunks, 1, None, window), X)
            assert_matches(got, _expected(op, determinants, X, n_chunks, restrictions, weighted))

    check()
    check(n_chunks=2)
    check(restrictions=limit)
    check(restrictions=limit, weighted=sz)
    check(weighted=sz)
    check()
    op[((7, "c"), (2, "a"))] = 2.5
    check()
    check(restrictions=limit)
    copy = 1.0 * op
    copy[((8, "c"), (1, "a"))] = -1.5
    check()  # of the original


def test_a_new_term_is_seen_in_the_window_the_operator_was_last_applied_in():
    """What the terms do to the window's sums is kept for the last window: a new term must join it."""
    rng = random.Random(3)
    op = _hamiltonian(rng, 5, 30)
    window = OccupationWindow({frozenset(range(5)): (1, 2)})
    states = {d: np.ones(1, dtype=complex) for d in _determinants(rng, 30, 60, 5)}
    for _ in range(2):
        got = block_to_orbital_sets(op.apply_block(block_from_orbital_sets(states, 1), 0.0, None, window))
        assert_matches(got, reference_apply(op.to_dict(), states, 1, window.restrictions))
        op[((3, "c"), (20, "a"))] = 0.7
        op[((21, "c"), (1, "a"))] = -0.4


def test_rows_a_filter_rules_out_are_left_out():
    rng = random.Random(6)
    op = _hamiltonian(rng, 6, 40)
    determinants = _determinants(rng, 40, 100, 6)
    X = _block(100, 2)
    full = _run(SplitPlan(op, _pack(determinants, 1), 1), X)
    wanted = sorted(full)[::7]
    keep = KeyFilter(len(wanted), bits_per_key=32)
    keep.add(ManyBodyState({SlaterDeterminant(words): 1.0 for words in wanted}))
    some = _run(SplitPlan(op, _pack(determinants, 1), 1, 4, keep), X, 3)
    assert set(wanted) <= set(some) and len(some) < 1.2 * len(wanted)
    for d, row in some.items():
        np.testing.assert_array_equal(row, full[d])


@pytest.mark.parametrize("width", [1, 4])
def test_no_determinants_make_no_rows(width):
    plan = SplitPlan(_hamiltonian(random.Random(1), 6, 40), np.zeros(0, np.uint64), 1, 3)
    assert len(plan) == 0 and plan.counts(0, 0).tolist() == [0, 0, 0] and plan.cut(2).tolist() == [0, 0, 0]
    assert _run(plan, np.zeros((0, width), complex), 2) == {}


def test_what_the_kernel_does_not_take_is_refused():
    one = np.ones(1, np.uint64)
    with pytest.raises(ValueError, match="256 orbitals"):
        SplitPlan(ManyBodyOperator({((0, "c"), (1, "a")): 1.0}), np.ones(5, np.uint64), 5)
    with pytest.raises(ValueError, match="first 64 orbitals"):
        SplitPlan(ManyBodyOperator({((0, "c"), (64, "c"), (1, "a"), (2, "a")): 1.0}), np.ones(2, np.uint64), 2)
    with pytest.raises(ValueError, match="ranks"):
        SplitPlan(ManyBodyOperator({((0, "c"), (1, "a")): 1.0}), one, 1, 70000)
    with pytest.raises(ValueError, match="whole determinants"):
        SplitPlan(ManyBodyOperator({((0, "c"), (1, "a")): 1.0}), np.ones(3, np.uint64), 2)
    # 17 orbitals of an impurity, filled in every way: more leads than a plan can number.
    every = np.arange(1 << 17, dtype=np.uint64) << np.uint64(47)
    wide = ManyBodyOperator({((0, "c"), (16, "c"), (16, "a"), (0, "a")): 1.0})
    with pytest.raises(ValueError, match="impurity parts"):
        SplitPlan(wide, every, 1)
    plan = SplitPlan(wide, every[:1000], 1)
    with pytest.raises(ValueError, match="no parts"):
        plan.counts(0, len(plan) + 1)
    with pytest.raises(ValueError, match="a block of"):
        plan.product(np.zeros((999, 1), complex), 0, len(plan), np.zeros(1, np.int64), np.zeros((1, 1), complex))


@pytest.mark.parametrize("width", [1, 2, 3, 4, 6])
def test_add_rows(width):
    rng = np.random.default_rng(width)
    X, out = _block(200, width), _block(50, width, 1)
    slots = rng.integers(-1, 50, 200).astype(np.int32)
    expected = out.copy()
    np.add.at(expected, slots[slots >= 0], X[slots >= 0])
    add_rows(slots, X, out)
    np.testing.assert_allclose(out, expected, atol=1e-13)
    add_rows(np.zeros(0, np.int32), np.zeros((0, width), complex), out)
    with pytest.raises(ValueError, match="slots"):
        add_rows(slots[:-1], X, out)
