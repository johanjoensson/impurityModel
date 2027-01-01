r"""``DistributedSparseMatrix``: ``H`` over every discovered key, columns for the admitted ones.

The oracle shares no storage with the matrix: the admitted determinants' superposition is pushed
through ``applyOp`` in Python (replicated on every rank) and indexed by determinant bytes. Pinned:

* ``matvec(rows="all")`` is exactly ``H V`` -- every discovered key carries the oracle's amplitude and
  the discovered keys are exactly the admitted ones plus what their images reach;
* ``matvec(rows="P")`` is the same product restricted to the admitted keys;
* one operator application per admitted key, however the keys arrive (stages, repeats);
* a rank with no admitted key but discovered ones (``-n 3``) takes part in every collective;
* ``drop_columns`` then ``compact_p_slots`` leave the product of the remaining columns;
* ``to_scipy`` and ``matvec`` describe the same matrix.
"""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant, applyOp
from impurityModel.test.basis.test_sparse_matrix_build import _N_BYTES, N_ORB, _all_dets, _operator
from impurityModel.test.support.comms import COMMS

WIDTH = 2


def _key(d):
    return bytes(d.to_bytearray()[:_N_BYTES])


def _owned(dets, comm):
    if comm is None or comm.size == 1:
        return list(dets)
    return [d for d in dets if d.routing_hash() % comm.size == comm.rank]


def _gather(comm, obj):
    return [obj] if comm is None else comm.allgather(obj)


def _admitted(n, seed=2):
    dets = _all_dets()
    order = np.random.default_rng(seed).permutation(len(dets))
    return [dets[i] for i in order[:n]]


def _x_of(dets):
    """A reproducible block on ``dets``: the same amplitudes on every rank for the same determinant."""
    out = np.empty((len(dets), WIDTH), dtype=complex)
    for i, d in enumerate(dets):
        rng = np.random.default_rng(int.from_bytes(_key(d), "little"))
        out[i] = rng.standard_normal(WIDTH) + 1j * rng.standard_normal(WIDTH)
    return out


def _oracle(op, dets):
    """``{key: (WIDTH,) amplitudes}`` of ``H sum_d x_d |d>``, applied in Python, per column."""
    x = _x_of(dets)
    total = {}
    for c in range(WIDTH):
        psi = ManyBodyState({d: complex(x[i, c]) for i, d in enumerate(dets)})
        image = applyOp(op, psi, cutoff=0)
        for k, a in zip(image.keys(), np.asarray(image)[:, 0]):
            total.setdefault(_key(k), np.zeros(WIDTH, dtype=complex))[c] = a
    return total


def _matrix(op, comm, owned):
    mat = DistributedSparseMatrix(op, chunks_per_state=1, comm=comm, window=None)
    mat.grow(owned)
    return mat


def _check_matvec(mat, op, admitted, comm, exact_k=True):
    owned = [d for d in admitted if mat.size == 1 or d.routing_hash() % mat.size == mat.rank]
    p_keys = mat.p_keys()
    alive = mat.alive()
    live_dets = [k for k, a in zip(p_keys, alive) if a]
    X = np.zeros((mat.n_p_local, WIDTH), dtype=complex)
    X[alive] = _x_of(live_dets)
    all_live = [d for part in _gather(comm, live_dets) for d in part]
    want = _oracle(op, all_live)

    got_all = mat.matvec(X, rows="all")
    k_keys = mat.keys_of(np.arange(mat.n_k_local))
    all_k = [_key(k) for part in _gather(comm, k_keys) for k in part]
    assert len(set(all_k)) == len(all_k), "a key is in K twice"
    # K = what the images reach (admitted keys with no image row are in K as their own columns)
    assert set(want) <= set(all_k)
    if exact_k:
        assert set(all_k) - set(want) <= {_key(d) for d in all_live} | {_key(d) for d in admitted}
    for i, k in enumerate(k_keys):
        np.testing.assert_allclose(got_all[i], want.get(_key(k), np.zeros(WIDTH)), atol=1e-12)

    got_p = mat.matvec(X, rows="P")
    assert got_p.shape == (mat.n_p_local, WIDTH)
    for slot, (k, a) in enumerate(zip(p_keys, alive)):
        expected = want.get(_key(k), np.zeros(WIDTH)) if a else np.zeros(WIDTH)  # a dead slot is no P row
        np.testing.assert_allclose(got_p[slot], expected, atol=1e-12)
    return owned


@pytest.mark.parametrize("comm", COMMS)
def test_matvec_is_the_operator_applied_to_the_admitted_block(comm):
    op = _operator()
    admitted = _admitted(150)
    mat = _matrix(op, comm, _owned(admitted, comm))
    _check_matvec(mat, op, admitted, comm)


@pytest.mark.parametrize("comm", COMMS)
def test_one_application_per_admitted_key_in_any_arrival_order(comm):
    op = _operator()
    admitted = _admitted(120)
    mine = _owned(admitted, comm)
    mat = DistributedSparseMatrix(op, 1, comm, batch=200, window=None)  # several lookup batches
    half = len(mine) // 2
    mat.grow(mine[:half])
    mat.grow(mine[:half])  # a repeat admits nothing
    assert mat.n_applied == half
    mat.grow(mine)  # the first half is already in
    assert mat.n_applied == len(mine)
    _check_matvec(mat, op, admitted, comm)
    reference = _matrix(op, comm, mine)
    assert reference.n_applied == len(mine)
    assert mat.nnz == reference.nnz


@pytest.mark.parametrize("comm", COMMS)
def test_new_rows_take_the_next_slots_and_no_older_slot_moves(comm):
    """One ``grow`` registers its own new columns first, in key order, and then what their images reach. A stored entry
    names its row by slot, so a slot that moved would silently relabel old columns."""
    op = _operator()
    admitted = _admitted(30)
    mat = DistributedSparseMatrix(op, chunks_per_state=1, comm=comm, window=None)
    known = []
    for part in (admitted[:3], admitted[3:11], admitted[11:]):
        fresh = sorted(set(_owned(part, comm)) - set(known))
        reached = {k for d in part for k in applyOp(op, ManyBodyState({d: 1.0}), cutoff=0).keys()}
        mat.grow(_owned(part, comm))
        now = list(mat.keys_of(np.arange(mat.n_k_local)))
        n = len(known) + len(fresh)
        assert now[:n] == known + fresh
        assert sorted(now[n:]) == sorted(set(_owned(sorted(reached), comm)) - set(now[:n]))
        known = now
        np.testing.assert_array_equal(mat.key_slots(known), np.arange(len(known)))


def test_the_number_of_words_per_determinant_changes_nothing_but_the_keys(monkeypatch):
    """The same operator with its orbitals spread over three words. The spread keeps their order, so key order, signs
    and every slot stay as they are, and all tables must come out identical."""
    monkeypatch.setenv("MATVEC_APPLY_PLAN", "0")  # a plan lists the elements of a column in an order of its own

    def spread(o):
        return o % 4 + 64 * (o // 4)

    narrow = _operator()
    wide = ManyBodyOperator({tuple((spread(o), k) for o, k in t): v for t, v in narrow.to_dict().items()})
    dets = _admitted(40)
    wide_dets = []
    for d in dets:
        words = [0, 0, 0]
        for o in range(N_ORB):
            if d[0] >> (63 - o) & 1:
                words[spread(o) // 64] |= 1 << (63 - spread(o) % 64)
        wide_dets.append(SlaterDeterminant(tuple(words)))
    one = DistributedSparseMatrix(narrow, chunks_per_state=1, batch=50, window=None)
    three = DistributedSparseMatrix(wide, chunks_per_state=3, batch=50, window=None)
    for part in (slice(0, 15), slice(10, 40)):
        one.grow(dets[part])
        three.grow(wide_dets[part])
    assert len(one._segments) > 4, "the fixture must span several batches"
    for a, b in (
        (one.sorted_k()[1], three.sorted_k()[1]),
        (one._k_pslot, three._k_pslot),
        (one._p_kslot, three._p_kslot),
    ):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(one.diagonal(), three.diagonal())
    np.testing.assert_array_equal(one._table.values(), three._table.values())
    for (c0, indptr, packed, numbers), (c1, indptr_3, packed_3, numbers_3) in zip(
        one._segments, three._segments, strict=True
    ):
        assert c0 == c1
        np.testing.assert_array_equal(indptr, indptr_3)
        np.testing.assert_array_equal(packed, packed_3)
        np.testing.assert_array_equal(numbers, numbers_3)


@pytest.mark.mpi
def test_a_rank_without_admitted_keys_still_takes_part():
    comm = MPI.COMM_WORLD
    op = _operator()
    admitted = _admitted(1)
    mat = _matrix(op, comm, _owned(admitted, comm))
    _check_matvec(mat, op, admitted, comm)
    if comm.size >= 3:
        empty = [mat.n_p_local == 0 and mat.n_k_local > 0 for _ in [0]]
        assert any(comm.allgather(empty[0])), "no rank has discovered keys but no column"


@pytest.mark.parametrize("comm", COMMS)
def test_dropped_columns_leave_the_remaining_product_and_compaction_keeps_it(comm):
    op = _operator()
    admitted = _admitted(100, seed=4)
    mat = _matrix(op, comm, _owned(admitted, comm))
    drop = np.arange(0, mat.n_p_local, 3)
    kept_keys = [k for i, k in enumerate(mat.p_keys()) if i % 3 != 0]
    mat.drop_columns(drop)
    assert mat.n_alive_local == len(kept_keys)
    dead_cols = mat.to_scipy("all")[:, drop]
    assert dead_cols.nnz == 0, "a dropped column still has entries in to_scipy"
    _check_matvec(mat, op, admitted, comm, exact_k=False)  # dropped columns' rows stay in K
    keep = mat.compact_p_slots()
    assert mat.n_p_local == len(kept_keys) and len(keep) == len(kept_keys)
    assert [_key(k) for k in mat.p_keys()] == [_key(k) for k in kept_keys]
    _check_matvec(mat, op, admitted, comm, exact_k=False)
    # a dropped key comes back as a new column
    dropped = [d for d in _owned(admitted, comm) if _key(d) not in {_key(k) for k in kept_keys}]
    n_before = mat.n_applied
    mat.grow(dropped)
    assert mat.n_applied == n_before + len(dropped)
    _check_matvec(mat, op, admitted, comm, exact_k=False)


@pytest.mark.parametrize("comm", COMMS)
def test_to_scipy_and_matvec_describe_the_same_matrix(comm):
    op = _operator()
    admitted = _admitted(80, seed=6)
    mat = _matrix(op, comm, _owned(admitted, comm))
    X = _x_of(mat.p_keys())
    for rows in ("all", "P"):
        local = mat.to_scipy(rows) @ X
        total = local if comm is None else comm.allreduce(local)
        got = mat.matvec(X, rows=rows)
        want = np.concatenate(_gather(comm, got), axis=0)
        np.testing.assert_allclose(total, want, atol=1e-12)


@pytest.mark.parametrize("comm", COMMS)
def test_without_the_frontier_the_matrix_is_p_h_p(comm):
    op = _operator()
    admitted = _admitted(150)
    mine = _owned(admitted, comm)
    mat = DistributedSparseMatrix(op, 1, comm, keep_frontier=False, window=None)
    mat.grow(mine)
    assert mat.n_k_local == mat.n_p_local, "K must stay equal to P"
    alive_keys = mat.p_keys()
    X = _x_of(alive_keys)
    want = _oracle(op, [d for part in _gather(comm, alive_keys) for d in part])
    in_p = {_key(d) for part in _gather(comm, alive_keys) for d in part}
    got = mat.matvec(X, rows="all")
    for slot, k in enumerate(alive_keys):
        np.testing.assert_allclose(got[slot], want.get(_key(k), np.zeros(WIDTH)), atol=1e-12)
    assert {_key(k) for k in alive_keys} <= in_p


@pytest.mark.parametrize("comm", COMMS)
def test_columns_built_after_admission_equal_columns_grown_with_it(comm):
    op = _operator()
    mine = _owned(_admitted(120, seed=8), comm)
    grown = DistributedSparseMatrix(op, 1, comm, keep_frontier=False, window=None)
    grown.grow(mine)
    late = DistributedSparseMatrix(op, 1, comm, keep_frontier=False, window=None)
    late.admit_keys(mine)
    assert late.n_applied == 0 and late.nnz == 0
    late.build_columns()
    assert late.n_applied == len(mine)
    assert [_key(k) for k in late.p_keys()] == [_key(k) for k in grown.p_keys()]
    X = _x_of(grown.p_keys())
    np.testing.assert_allclose(late.matvec(X, rows="all"), grown.matvec(X, rows="all"), atol=1e-13)


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("slot_bits", [None, 0])
def test_both_row_widths_give_the_same_matrix(comm, slot_bits):
    """Entries are int32 rows when every slot fits and int64 otherwise (forced here with ``slot_bits = 0``);
    the matvec and ``to_scipy`` are the same either way."""
    op = _operator()
    admitted = _admitted(150)
    mat = DistributedSparseMatrix(op, chunks_per_state=1, comm=comm, window=None)
    if slot_bits is not None:
        mat._slot_bits = slot_bits
    mat.grow(_owned(admitted, comm))
    want = np.int32 if slot_bits is None else np.int64
    assert all(seg[2].dtype == want for seg in mat._segments)
    _check_matvec(mat, op, admitted, comm)
    X = np.ones((mat.n_p_local, WIDTH), dtype=complex)
    contribution = np.ascontiguousarray(mat.to_scipy("all") @ X)  # this rank's columns; decodes the stored rows
    total = np.empty_like(contribution)
    if comm is None or comm.size == 1:
        total[...] = contribution
    else:
        comm.Allreduce(contribution, total, op=MPI.SUM)
    gathered = np.concatenate(_gather(comm, mat.matvec(X, rows="all")))
    np.testing.assert_allclose(total, gathered, atol=1e-12)
    mat.drop_columns(np.arange(0, mat.n_p_local, 3))
    mat.compact_p_slots()
    _check_matvec(mat, op, admitted, comm, exact_k=False)


@pytest.mark.parametrize("comm", COMMS)
def test_sorting_the_p_slots_numbers_them_in_key_order_before_the_columns_are_built(comm):
    """The matrix-free modes admit keys with empty columns and build them at the freeze; sorting the slots before
    that gives the product the matrix admitted in one sorted batch has, with the block carried by ``order``."""
    op = _operator()
    mine = _owned(_admitted(150), comm)
    mat = DistributedSparseMatrix(op, 1, comm, keep_frontier=False, window=None)
    mat.admit_keys(mine[: len(mine) // 3])
    mat.admit_keys(mine[len(mine) // 3 :])  # two batches: the slots are in arrival order
    old_keys = mat.p_keys()
    order = mat.sort_p_slots()
    keys = [_key(k) for k in mat.p_keys()]
    assert keys == sorted(keys)
    assert [_key(old_keys[i]) for i in order] == keys
    mat.build_columns()
    ref = DistributedSparseMatrix(op, 1, comm, keep_frontier=False, window=None)
    ref.admit_keys(mine)
    ref.build_columns()
    assert [_key(k) for k in ref.p_keys()] == keys
    X = _x_of(mat.p_keys())
    np.testing.assert_allclose(mat.matvec(X, rows="P"), ref.matvec(X, rows="P"), atol=1e-12)


@pytest.mark.parametrize("comm", COMMS)
def test_a_block_follows_its_determinants_onto_the_matrix(comm):
    """``p_slots`` and the seed block of a recurrence: rows in any order land on the slot of their determinant, the rows
    of the others are zero, and a determinant that has left the matrix is left out."""
    from impurityModel.ed.gf_recurrence import _seed_block_on_final_slots

    op = _operator()
    mine = _owned(_admitted(120), comm)
    seeds, later = mine[::3], [det for i, det in enumerate(mine) if i % 3]
    block = _x_of(seeds)
    mat = _matrix(op, comm, seeds)
    mat.grow(later)
    placed = _seed_block_on_final_slots(mat, seeds, block)
    want = {_key(det): row for det, row in zip(seeds, block)}
    for slot, det in enumerate(mat.p_keys()):
        np.testing.assert_array_equal(placed[slot], want.get(_key(det), np.zeros(WIDTH)))
    mat.set_p_keys(sorted(later + seeds[2:]))
    slots = mat.p_slots(seeds)
    assert (slots[:2] == -1).all() and (slots[2:] >= 0).all()
    placed = _seed_block_on_final_slots(mat, seeds, block)
    np.testing.assert_array_equal(placed[slots[2:]], block[2:])
    assert np.count_nonzero(np.abs(placed).sum(axis=1)) == len(seeds[2:])


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="one rank owns every determinant")
def test_a_determinant_of_another_rank_is_refused():
    comm = MPI.COMM_WORLD
    mat = _matrix(_operator(), comm, [])
    others = [det for det in _admitted(60) if det.routing_hash() % comm.size != comm.rank]
    with pytest.raises(ValueError, match="the rank owns"):
        mat.admit_keys(others)


def _each_segment_cache_entry_is_its_own_owner_set(mat):
    """Every cached entry belongs to a live segment and holds exactly that segment's owners."""
    live = {id(packed): packed for _, _, packed, _ in mat._segments if len(packed)}
    assert set(mat._segment_owner_cache) == set(live)
    for key, (packed, flags) in mat._segment_owner_cache.items():
        assert packed is live[key]
        want = np.zeros(mat.size, dtype=bool)
        want[np.unique(mat._decode(packed)[0])] = True
        np.testing.assert_array_equal(flags, want)


def _owners_from_scratch(mat):
    present = np.zeros(mat.size, dtype=bool)
    for _, _, packed, _ in mat._segments:
        if len(packed):
            present[np.unique(mat._decode(packed)[0])] = True
    return present


@pytest.mark.parametrize("comm", COMMS)
def test_owner_flags_cached_per_segment_equal_the_flags_recomputed_after_every_grow_and_compaction(comm):
    """The all-rows exchange plan reuses each segment's owner set across epochs; it must never go stale."""
    op = _operator()
    admitted = _admitted(120)
    mine = _owned(admitted, comm)
    mat = DistributedSparseMatrix(op, 1, comm, batch=200, window=None)
    third = max(1, len(mine) // 3)
    for part in (mine[:third], mine[third : 2 * third], mine[2 * third :]):
        mat.grow(part)
        _rc, _cc, goff, ptab, use_ptab = mat._gather_tables("all")
        assert not use_ptab
        np.testing.assert_array_equal(mat._reached_owners(goff, ptab, use_ptab), _owners_from_scratch(mat))
        _each_segment_cache_entry_is_its_own_owner_set(mat)
    mat.drop_columns(np.arange(0, mat.n_p_local, 2))
    mat.compact_p_slots()
    _rc, _cc, goff, ptab, use_ptab = mat._gather_tables("all")
    np.testing.assert_array_equal(mat._reached_owners(goff, ptab, False), _owners_from_scratch(mat))
    _each_segment_cache_entry_is_its_own_owner_set(mat)
    _check_matvec(mat, op, admitted, comm, exact_k=False)


@pytest.mark.parametrize("comm", COMMS)
def test_replaced_segments_are_not_kept_alive_by_the_owner_cache(comm):
    """After the freeze's sort (every segment replaced) and a rows="P" plan, nothing but live segments is held."""
    op = _operator()
    mine = _owned(_admitted(120), comm)
    mat = DistributedSparseMatrix(op, 1, comm, batch=200, keep_frontier=True, window=None)
    third = max(1, len(mine) // 3)
    for part in (mine[:third], mine[third:]):
        mat.grow(part)
        mat.exchange_plan(WIDTH, rows="all")
    mat.sort_p_slots()
    mat.exchange_plan(WIDTH, rows="P")
    live = {id(packed) for _, _, packed, _ in mat._segments}
    assert {id(p) for p, _f in mat._segment_owner_cache.values()} <= live


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("sorted_slots", [False, True])
def test_dropping_the_frontier_keeps_the_p_rows_bitwise_and_needs_no_translation(comm, sorted_slots, monkeypatch):
    """``drop_frontier`` (before a restart that never reads the rows outside P): the ``rows="P"`` product, the P
    keys and their diagonal are unchanged bitwise, ``K`` is ``P`` with K slot = P slot, and the matvec no longer
    translates through the K -> P table. Several grow batches and a tiny rewrite chunk cover the segment and
    chunk boundaries; ``sorted_slots`` the single segment a freeze's sort leaves."""
    from impurityModel.ed import DistributedSparseMatrix as dsm

    monkeypatch.setenv("MATVEC_APPLY_PLAN", "0")  # bitwise: the stored entries on both sides of the drop

    op = _operator()
    admitted = _admitted(150)
    mine = _owned(admitted, comm)
    mat = DistributedSparseMatrix(op, 1, comm, batch=200, window=None)
    third = max(1, len(mine) // 3)
    for part in (mine[:third], mine[third:]):
        mat.grow(part)
    if sorted_slots:
        mat.sort_p_slots()
    assert any(comm.allgather(mat.n_k_local > mat.n_p_local)) if comm is not None else mat.n_k_local > mat.n_p_local
    assert mat._gather_tables("P")[4], "the fixture must need the translation before the drop"
    X = _x_of(mat.p_keys())
    before = mat.matvec(X, rows="P").copy()
    all_before = mat.matvec(X, rows="all")[mat.p_to_k_slot()]
    keys_before = [_key(k) for k in mat.p_keys()]
    diag_before = np.array(mat.k_diagonal()[mat.p_to_k_slot()])
    p_diag_before = mat.diagonal()
    p_nnz = mat.p_nnz()
    epoch = mat.epoch
    monkeypatch.setattr(dsm, "_GROW_BATCH", 7)
    assert mat.drop_frontier() is True
    assert mat.epoch == epoch + 1
    assert mat.n_k_local == mat.n_p_local and not mat.keep_frontier
    np.testing.assert_array_equal(mat.k_to_p_slot(), np.arange(mat.n_p_local))
    np.testing.assert_array_equal(mat.p_to_k_slot(), np.arange(mat.n_p_local))
    assert not mat._gather_tables("P")[4], "the P rows must need no translation after the drop"
    assert [_key(k) for k in mat.p_keys()] == keys_before
    np.testing.assert_array_equal(mat.key_slots(mat.p_keys()), np.arange(mat.n_p_local))
    assert mat.nnz == p_nnz, "only the entries outside P may go"
    np.testing.assert_array_equal(mat.matvec(X, rows="P"), before)
    np.testing.assert_array_equal(mat.matvec(X, rows="all"), all_before)
    np.testing.assert_array_equal(mat.k_diagonal(), diag_before)
    np.testing.assert_array_equal(mat.diagonal(), p_diag_before)


@pytest.mark.parametrize("comm", COMMS)
def test_dropping_the_frontier_with_a_dead_column_on_any_rank_changes_nothing(comm):
    """A dead P slot has no K slot of its own number: the drop declines on every rank alike."""
    op = _operator()
    admitted = _admitted(150)
    mat = _matrix(op, comm, _owned(admitted, comm))
    root_has = mat.n_p_local > 0 if comm is None else comm.bcast(mat.n_p_local > 0 and comm.rank == 0, root=0)
    if comm is None or comm.rank == 0:
        mat.drop_columns(np.arange(min(1, mat.n_p_local)))
    else:
        mat.drop_columns(np.zeros(0, dtype=np.int64))
    n_k, epoch = mat.n_k_local, mat.epoch
    assert mat.drop_frontier() is (not root_has)
    if root_has:
        assert mat.n_k_local == n_k and mat.epoch == epoch and mat.keep_frontier
        _check_matvec(mat, op, admitted, comm, exact_k=False)
