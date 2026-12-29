"""Unit tests for ManyBodyState (Phase 2.1 of the block-state matvec plan,
doc/plans/blocklanczos_partial_perf_memory.md): shared-support block container —
conversion round-trips, union-support semantics, row pruning (any-column-survives),
zero-copy buffer protocol with its export guard."""

import bisect
import pickle

import numpy as np
import pytest

from impurityModel.ed.ManyBodyUtils import (
    KeyFilter,
    ManyBodyOperator,
    ManyBodyState,
    SlaterDeterminant,
    SparseKrylovDense,
    applyOp,
    block_add_scaled_cy,
    block_inner_cy,
    inner,
    inner_multi,
    parallel_apply_build,
)
from impurityModel.test.support.testtol import inner_atol, sum_rtol


def _det(i):
    return SlaterDeterminant.from_bytes(bytes([(i >> 8) & 0xFF, i & 0xFF]))


def _random_states(rng, n_states, n_dets, sparsity=0.7):
    dets = [_det(i + 1) for i in range(n_dets)]
    states = []
    for _ in range(n_states):
        st = ManyBodyState()
        for d in dets:
            if rng.random() < sparsity:
                st[d] = rng.standard_normal() + 1j * rng.standard_normal()
        states.append(st)
    return states


def _dense_combine(states, Y, slater_weight_min=0.0):
    """Dense-matrix ``Q @ Y`` reference built directly from the union support, replacing
    the retired ``block_combine_sparse`` (which was itself only a thin wrapper around
    ``add_scaled_multi`` -- the very kernel these tests exist to validate)."""
    keys = []
    idx = {}
    for st in states:
        for k in st.to_dict():
            if k not in idx:
                idx[k] = len(keys)
                keys.append(k)
    M = np.zeros((len(keys), len(states)), dtype=complex)
    for j, st in enumerate(states):
        for k, v in st.to_dict().items():
            M[idx[k], j] = v[0]
    out = M @ np.asarray(Y, dtype=complex)
    result = [ManyBodyState({keys[i]: out[i, c] for i in range(len(keys))}) for c in range(out.shape[1])]
    if slater_weight_min > 0:
        for st in result:
            st.prune(slater_weight_min)
    return result


def _dense_orthogonalize(wp_states, q_states):
    """Dense-matrix reference for ``block_orthogonalize``'s Gram-Schmidt step, replacing
    the retired ``block_orthogonalize_sparse``: overlaps = <Q, wp>, then wp -= Q @ overlaps."""

    overlaps = inner_multi(q_states, wp_states)
    corrected = _dense_combine(q_states, -overlaps)
    out = []
    for wp, c in zip(wp_states, corrected):
        s = wp.copy()
        s += c
        out.append(s)
    return out, overlaps


def test_roundtrip_bit_exact():
    rng = np.random.default_rng(21)
    states = _random_states(rng, 5, 60)
    blk = ManyBodyState.from_states(states)
    assert blk.width == 5
    back = blk.to_states()
    assert back == states  # flat_map equality: identical keys and coefficients


def test_union_support():
    """Disjoint-support columns share the union; missing entries are exact zeros."""
    a = ManyBodyState({_det(1): 1.0 + 0j, _det(2): 2.0 + 0j})
    b = ManyBodyState({_det(3): 3.0 + 0j})
    blk = ManyBodyState.from_states([a, b])
    assert len(blk) == 3 and blk.width == 2
    arr = np.asarray(blk)
    # keys are sorted; column 0 = a, column 1 = b
    np.testing.assert_array_equal(arr[:, 0], [1.0, 2.0, 0.0])
    np.testing.assert_array_equal(arr[:, 1], [0.0, 0.0, 3.0])
    back = blk.to_states()
    assert back == [a, b]  # zeros dropped on materialization


def test_empty_block():
    blk = ManyBodyState.from_states([])
    assert len(blk) == 0 and blk.width == 0
    assert blk.to_states() == []
    empty_state = ManyBodyState.from_states([ManyBodyState(width=1)])
    assert len(empty_state) == 0 and empty_state.width == 1
    assert empty_state.to_states() == [ManyBodyState(width=1)]


def test_prune_rows_any_column_survives():
    """A row is kept if ANY column passes the ManyBodyState.prune test — the
    deliberate semantic difference vs pruning independent states per column."""
    a = ManyBodyState({_det(1): 1e-9 + 0j, _det(2): 1.0 + 0j})
    b = ManyBodyState({_det(1): 1.0 + 0j, _det(2): 1e-9 + 0j})
    blk = ManyBodyState.from_states([a, b])
    blk.prune_rows(1e-6)
    assert len(blk) == 2  # each row rescued by the other column
    c = ManyBodyState({_det(1): 1e-9 + 0j, _det(3): 1.0 + 0j})
    blk2 = ManyBodyState.from_states([a, c])
    blk2.prune_rows(1e-6)
    # row det(1): both tiny -> dropped; det(2) and det(3) rescued by one column each
    assert len(blk2) == 2
    kept = blk2.to_states()
    assert _det(1) not in kept[0] and _det(1) not in kept[1]
    # boundary: |amp|^2 <= cutoff^2 drops (matches ManyBodyState.prune exactly)
    d = ManyBodyState({_det(1): 0.5 + 0j})
    blk3 = ManyBodyState.from_states([d])
    blk3.prune_rows(0.5)
    assert len(blk3) == 0


def test_prune_rows_returns_the_weight_of_the_dropped_rows():
    """Whole dropped rows count with every column; a kept row counts nothing, even its sub-cutoff column."""
    kept = ManyBodyState({_det(1): 1e-9 + 0j, _det(2): 1e-8 + 0j})
    rescue = ManyBodyState({_det(1): 1.0 + 0j, _det(2): 2e-8 + 3e-8j})
    blk = ManyBodyState.from_states([kept, rescue])
    # det(1) is rescued by column 1; det(2) is below the cut in both columns and dropped.
    dropped = blk.prune_rows(1e-6)
    assert len(blk) == 1
    assert dropped == pytest.approx(1e-16 + 4e-16 + 9e-16, rel=1e-12)
    assert blk.prune_rows(1e-6) == 0.0, "nothing left to drop"


def test_prune_rows_weighs_the_dropped_rows_through_a_gram_matrix():
    """With G = B B^H the dropped weight is the dropped rows' |row @ B|^2 -- against numpy."""
    rng = np.random.default_rng(7)
    states = _random_states(rng, 3, 12)
    blk = ManyBodyState.from_states(states)
    keys, _ = blk.row_max_norms2()
    dense = np.array([[s[k][0] if k in s else 0j for s in states] for k in keys])
    cut = float(np.sqrt(np.median(np.max(np.abs(dense) ** 2, axis=1))))
    gone = np.max(np.abs(dense) ** 2, axis=1) <= cut**2
    assert 0 < gone.sum() < len(keys), "premise: the cut drops some rows and keeps others"
    B = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    want = float(np.sum(np.abs(dense[gone] @ B) ** 2))
    got = blk.copy().prune_rows(cut, B @ B.conj().T)
    assert got == pytest.approx(want, rel=1e-12)
    plain = blk.copy().prune_rows(cut)
    assert plain == pytest.approx(float(np.sum(np.abs(dense[gone]) ** 2)), rel=1e-12)
    with pytest.raises(ValueError):
        blk.copy().prune_rows(cut, np.eye(2))


def test_prune_rows_on_an_empty_block_drops_nothing():
    assert ManyBodyState.from_states([ManyBodyState(width=1)]).prune_rows(1e-3) == 0.0
    assert ManyBodyState(width=2).prune_rows(1e-3, np.eye(2)) == 0.0
    # The width-0 polymorphic zero an empty rank can hold: whatever gram the step built, never a raise there.
    assert ManyBodyState.from_states([]).prune_rows(1e-3, np.eye(2)) == 0.0


def test_new_rows_stats_counts_and_weighs_the_rows_outside_the_mask():
    rng = np.random.default_rng(11)
    states = _random_states(rng, 2, 16)
    blk = ManyBodyState.from_states(states)
    keys, _ = blk.row_max_norms2()
    inside = keys[::2]
    mask = ManyBodyState.from_keys(inside)
    outside = [k for k in keys if k not in set(inside)]
    want = sum(abs(s[k][0]) ** 2 for s in states for k in outside if k in s)
    n, weight = blk.new_rows_stats(mask)
    assert n == len(outside) and n == len(blk) - blk.count_rows_in(mask)
    assert weight == pytest.approx(want, rel=1e-12)
    # Frobenius, not the max column: the two differ on this block.
    assert weight > float(np.sum(blk.new_row_max_norms2(mask)))
    assert ManyBodyState(width=2).new_rows_stats(mask) == (0, 0.0)
    assert blk.new_rows_stats(ManyBodyState.from_keys(keys)) == (0, 0.0)


def test_new_rows_max_norm2_is_the_largest_row_max_outside_the_mask():
    rng = np.random.default_rng(12)
    blk = ManyBodyState.from_states(_random_states(rng, 3, 24))
    keys, _ = blk.row_max_norms2()
    mask = ManyBodyState.from_keys(keys[1::3])
    per_row = blk.new_row_max_norms2(mask)
    assert blk.new_rows_max_norm2(mask) == pytest.approx(float(np.max(per_row)), rel=0, abs=0)
    # a mask holding every row, an empty block and a key-only block all report 0.0
    assert blk.new_rows_max_norm2(ManyBodyState.from_keys(keys)) == 0.0
    assert ManyBodyState(width=3).new_rows_max_norm2(mask) == 0.0
    assert ManyBodyState.from_keys(keys).new_rows_max_norm2(ManyBodyState.from_keys([])) == 0.0
    # the maximum is over rows OUTSIDE the mask: the global maximum row, once masked, no longer counts
    top = keys[int(np.argmax(blk.row_max_norms2()[1]))]
    assert blk.new_rows_max_norm2(ManyBodyState.from_keys([top])) < blk.new_rows_max_norm2(ManyBodyState.from_keys([]))


def test_max_row_norm2_in_is_the_largest_row_max_on_the_mask_rows():
    rng = np.random.default_rng(13)
    blk = ManyBodyState.from_states(_random_states(rng, 3, 24))
    keys, row_max = blk.row_max_norms2()
    pick = [keys[i] for i in (2, 5, 11)]
    want = float(max(row_max[i] for i in (2, 5, 11)))
    assert blk.max_row_norm2_in(ManyBodyState.from_keys(pick)) == want
    assert blk.max_row_norm2_in(ManyBodyState.from_keys(keys)) == float(np.max(row_max))
    # complementary to new_rows_max_norm2: the two maxima over a partition give the block's maximum
    mask = ManyBodyState.from_keys(pick)
    assert max(blk.max_row_norm2_in(mask), blk.new_rows_max_norm2(mask)) == float(np.max(row_max))
    assert blk.max_row_norm2_in(ManyBodyState.from_keys([])) == 0.0
    assert ManyBodyState(width=3).max_row_norm2_in(mask) == 0.0


def test_buffer_view_zero_copy_write_through():
    rng = np.random.default_rng(4)
    states = _random_states(rng, 3, 20, sparsity=1.0)
    blk = ManyBodyState.from_states(states)
    arr = np.asarray(blk)
    assert arr.shape == (len(blk), 3) and arr.dtype == np.complex128
    arr[:, 1] *= 2.0
    doubled = blk.to_states()[1]
    assert doubled == states[1] * 2.0


def test_buffer_export_guard():
    blk = ManyBodyState.from_states(_random_states(np.random.default_rng(5), 2, 10))
    arr = np.asarray(blk)
    with pytest.raises(RuntimeError):
        blk.prune_rows(1e-3)
    del arr
    blk.prune_rows(1e-3)  # fine once the view is released


def test_col_norm2_and_equality():
    rng = np.random.default_rng(6)
    states = _random_states(rng, 4, 30)
    blk = ManyBodyState.from_states(states)
    ref = [st.norm2() for st in states]
    np.testing.assert_allclose(blk.col_norm2(), ref, rtol=sum_rtol(30))
    blk2 = ManyBodyState.from_states(states)
    assert blk == blk2
    np.asarray(blk2)[0, 0] += 1.0
    assert blk != blk2


# --------------------------------------------------------------------------- #
# Phase 2.2: block apply golden — must equal p independent applies
# --------------------------------------------------------------------------- #
def _hopping_operator(n_orb, rng):
    """Small dense-ish test Hamiltonian: hoppings + density + a two-body term."""
    op = {}
    for i in range(n_orb):
        op[((i, "c"), (i, "a"))] = 0.5 + 0.1 * i
        for j in range(i + 1, min(i + 3, n_orb)):
            v = rng.standard_normal() + 1j * rng.standard_normal()
            op[((i, "c"), (j, "a"))] = v
            op[((j, "c"), (i, "a"))] = v.conjugate()
    op[((0, "c"), (1, "c"), (2, "a"), (3, "a"))] = 0.3 + 0.05j
    op[((3, "c"), (2, "c"), (1, "a"), (0, "a"))] = 0.3 - 0.05j
    return op


def _dets_orbital_msb(n_orb, rng, n_dets, n_el):
    """Random n_el-electron determinants (orbital i = bit 7-i within its byte)."""

    n_bytes = (n_orb + 7) // 8
    seen = set()
    while len(seen) < n_dets:
        orbs = tuple(sorted(rng.choice(n_orb, size=n_el, replace=False)))
        seen.add(orbs)
    dets = []
    for orbs in sorted(seen):
        b = bytearray(n_bytes)
        for o in orbs:
            b[o // 8] |= 1 << (7 - (o % 8))
        dets.append(SlaterDeterminant.from_bytes(bytes(b)))
    return dets


@pytest.mark.parametrize("p", [1, 2, 3, 5])
def test_apply_block_matches_independent_applies(p):
    """block apply == p independent scalar applies at cutoff 0.

    Last-ulp tolerance, not bit-for-bit: the block and scalar loops are different
    code, so compilers may contract their multiply-accumulates into FMA differently
    (Intel icx does; the threaded merge additionally reorders duplicate accumulation).
    """

    rng = np.random.default_rng(31 + p)
    op = ManyBodyOperator(_hopping_operator(10, rng))
    dets = _dets_orbital_msb(10, rng, 25, 5)
    states = [ManyBodyState({d: complex(rng.standard_normal(), rng.standard_normal()) for d in dets}) for _ in range(p)]
    ref = op.apply_multi(states, 0.0)
    blk_out = op.apply_block(ManyBodyState.from_states(states), 0.0)
    assert blk_out.width == p
    got = blk_out.to_states()
    for c in range(p):
        diff = got[c] - ref[c]
        assert np.sqrt(diff.norm2()) < 1e-12 * max(
            np.sqrt(ref[c].norm2()), 1.0
        ), f"column {c} differs from independent apply"


def test_apply_block_cutoff_keeps_rows():
    """The block cutoff acts on whole rows: sub-cutoff residuals in one column are
    retained when another column keeps the row (shared-support semantics)."""

    rng = np.random.default_rng(41)
    op = ManyBodyOperator(_hopping_operator(8, rng))
    dets = _dets_orbital_msb(8, rng, 12, 4)
    big = ManyBodyState(dict.fromkeys(dets, 1.0 + 0j))
    tiny = ManyBodyState(dict.fromkeys(dets, 1e-10 + 0j))
    cutoff = 1e-6

    blk_out = op.apply_block(ManyBodyState.from_states([big, tiny]), cutoff)
    ref_big = op.apply_multi([big], cutoff)[0]
    # every row that survives via the big column is present, and the big column matches
    got = blk_out.to_states()
    assert got[0] == ref_big
    # the tiny column keeps its (sub-cutoff) residuals on the shared rows: applying the
    # scalar path with cutoff 0 and restricting to the surviving support must match
    ref_tiny_full = op.apply_multi([tiny], 0.0)[0]
    for sd, _amp in got[1].items():
        assert sd in ref_tiny_full


def test_key_filter_has_no_false_negatives_and_few_false_positives():
    rng = np.random.default_rng(43)
    dets = _dets_orbital_msb(24, rng, 4000, 12)
    inside, outside = dets[::2], dets[1::2]
    keep = KeyFilter(len(inside))
    keep.add(ManyBodyState(dict.fromkeys(inside, 1.0 + 0j)))
    op = ManyBodyOperator({((0, "c"), (0, "a")): 1.0})  # n_0: maps each determinant to itself or to nothing
    probe = ManyBodyState(dict.fromkeys(dets, 1.0 + 0j))
    full = op.apply_block(probe, 0.0)
    filtered = op.apply_block(probe, 0.0, keep)
    full_keys, kept_keys = set(full.keys()), set(filtered.keys())
    assert kept_keys <= full_keys
    assert {d for d in inside if d in full_keys} <= kept_keys  # no false negatives
    false_positives = len([d for d in outside if d in kept_keys]) / max(1, len([d for d in outside if d in full_keys]))
    assert false_positives < 0.1


@pytest.mark.parametrize("p", [1, 3])
def test_apply_block_keep_filter_keeps_rows_bitwise(p):
    """apply_block(keep=...) emits only rows the filter may contain; every kept row equals the
    unfiltered apply's row bit for bit (serial build; the threaded merge reorders duplicate
    accumulation), and every row of the unfiltered output that is in the filter is kept."""
    rng = np.random.default_rng(47 + p)
    op = ManyBodyOperator(_hopping_operator(12, rng))
    dets = _dets_orbital_msb(12, rng, 60, 6)
    blk = ManyBodyState.from_states(
        [ManyBodyState({d: complex(*rng.standard_normal(2)) for d in dets}) for _ in range(p)]
    )
    full = op.apply_block(blk, 0.0)
    wanted = [d for i, d in enumerate(full.keys()) if i % 3 == 0]
    keep = KeyFilter(len(wanted))
    keep.add(ManyBodyState(dict.fromkeys(wanted, 1.0 + 0j)))
    got = op.apply_block(blk, 0.0, keep)
    assert set(wanted) <= set(got.keys()) <= set(full.keys())
    assert len(got) < len(full)
    rows = full.find_rows(list(got.keys()))
    ref = np.asarray(full)[np.asarray(rows)]
    if parallel_apply_build():
        np.testing.assert_allclose(np.asarray(got), ref, rtol=1e-13, atol=1e-15)
    else:
        assert np.array_equal(np.asarray(got), ref)


# --------------------------------------------------------------------------- #
# Phase 2.3: block redistribute
# --------------------------------------------------------------------------- #
def _reference_redistribute(states, comm):
    """Python-level reference for hash-owner redistribution: gather every rank's
    entries, sum contributions to the same determinant, keep only this rank's own
    (``routing_hash() % comm.size``) determinants -- replaces the retired
    ``graph_alltoall_psis``, which computed exactly this."""
    size = comm.size
    rank = comm.rank
    local_dicts = [st.to_dict() for st in states]
    all_dicts = comm.allgather(local_dicts)
    result = [{} for _ in states]
    for rank_dicts in all_dicts:
        for i, d in enumerate(rank_dicts):
            for det, amp in d.items():
                if det.routing_hash() % size != rank:
                    continue
                result[i][det] = result[i].get(det, 0j) + amp
    return [ManyBodyState(d, width=1) for d in result]


def test_graph_alltoall_block_serial_copy():
    """Serial (comm=None): an independent copy comes back."""
    from impurityModel.ed.mpi_comm import graph_alltoall_block

    rng = np.random.default_rng(51)
    states = _random_states(rng, 3, 20)
    blk = ManyBodyState.from_states(states)
    out = graph_alltoall_block(blk, 2, None)
    assert out == blk
    np.asarray(out)[0, 0] += 1.0
    assert out != blk  # independent storage


@pytest.mark.mpi
def test_graph_alltoall_block_matches_scalar_path():
    """Distributed: block redistribute must equal the scalar redistribute of the same
    columns bit-for-bit, including cross-rank duplicate summation."""
    from mpi4py import MPI

    from impurityModel.ed.mpi_comm import graph_alltoall_block

    comm = MPI.COMM_WORLD
    p = 3
    n_bytes = 2
    rng = np.random.default_rng(400 + comm.rank)
    # Every rank holds partial amplitudes for an overlapping determinant set, so the
    # owners receive contributions from several ranks and must sum them.
    states = _random_states(rng, p, 30, sparsity=0.8)

    ref = _reference_redistribute(states, comm)
    out = graph_alltoall_block(ManyBodyState.from_states(states), n_bytes, comm)

    assert out.width == p
    got = out.to_states()
    for c in range(p):
        assert got[c] == ref[c], f"rank {comm.rank}: column {c} differs from scalar redistribute"


@pytest.mark.mpi
def test_graph_alltoall_block_empty_contributor():
    """A rank contributing zero rows (empty block of width p) must not deadlock or
    corrupt the result — collectives are unconditional, dtypes fixed."""
    from mpi4py import MPI

    from impurityModel.ed.mpi_comm import graph_alltoall_block

    comm = MPI.COMM_WORLD
    p = 2
    n_bytes = 2
    if comm.rank == comm.size - 1:
        states = [ManyBodyState(width=1) for _ in range(p)]
    else:
        rng = np.random.default_rng(500 + comm.rank)
        states = _random_states(rng, p, 15, sparsity=0.9)

    ref = _reference_redistribute(states, comm)
    out = graph_alltoall_block(ManyBodyState.from_states(states), n_bytes, comm)
    got = out.to_states()
    for c in range(p):
        assert got[c] == ref[c]


# --------------------------------------------------------------------------- #
# Phase 2.4a: block linear-algebra primitives — bit-for-bit vs the list ops
# --------------------------------------------------------------------------- #
def test_block_inner_matches_inner_multi():

    rng = np.random.default_rng(61)
    A_states = _random_states(rng, 3, 25)
    # different (overlapping) support for B
    B_states = [
        ManyBodyState({_det(i + 10): rng.standard_normal() + 1j for i in range(20) if rng.random() < 0.7})
        for _ in range(2)
    ]
    A = ManyBodyState.from_states(A_states)
    B = ManyBodyState.from_states(B_states)
    # Same accumulation order, but FMA contraction of conj(a)*b sums differs across
    # compilers (Intel icx) between the block and list code paths -- tolerance derived
    # from the union support size (<= 45 rows) and the reference magnitude rather than a
    # last-ulp literal, so it isn't pinned to what this compiler/BLAS happens to deliver.
    ref_ab = inner_multi(A_states, B_states)
    ref_aa = inner_multi(A_states, A_states)
    np.testing.assert_allclose(block_inner_cy(A, B), ref_ab, atol=inner_atol(45, np.max(np.abs(ref_ab))))
    np.testing.assert_allclose(block_inner_cy(A, A), ref_aa, atol=inner_atol(45, np.max(np.abs(ref_aa))))


def test_block_add_scaled_matches_dense_reference():

    rng = np.random.default_rng(62)
    A_states = _random_states(rng, 3, 25)
    B_states = [
        ManyBodyState(
            {_det(i + 15): rng.standard_normal() + 1j * rng.standard_normal() for i in range(20) if rng.random() < 0.7}
        )
        for _ in range(2)
    ]
    C = rng.standard_normal((2, 3)) + 1j * rng.standard_normal((2, 3))
    contrib = _dense_combine(B_states, C)
    ref = [a.copy() for a in A_states]
    for j, c in enumerate(contrib):
        ref[j] += c
    out = block_add_scaled_cy(ManyBodyState.from_states(A_states), ManyBodyState.from_states(B_states), C)
    for j, col in enumerate(out.to_states()):
        # same accumulation order; last-ulp tolerance for compiler FMA differences
        diff = col - ref[j]
        assert np.sqrt(diff.norm2()) < 1e-13 * max(np.sqrt(ref[j].norm2()), 1.0)
    with pytest.raises(ValueError):
        block_add_scaled_cy(ManyBodyState.from_states(A_states), ManyBodyState.from_states(B_states), np.ones((3, 2)))


def test_block_inner_dispatcher_accepts_blocks():
    """``BlockLanczosArray.block_inner`` must dispatch a ``ManyBodyState`` to
    ``block_inner_cy`` rather than falling through to the list-only ``inner_multi``
    (which would silently iterate determinant keys instead of rows)."""
    from impurityModel.ed.BlockLanczosCore import block_inner

    rng = np.random.default_rng(65)
    A_states = _random_states(rng, 3, 25)
    B_states = _random_states(rng, 2, 25)
    A = ManyBodyState.from_states(A_states)
    B = ManyBodyState.from_states(B_states)
    np.testing.assert_array_equal(block_inner(A, B), block_inner_cy(A, B))


def test_block_add_scaled_dispatcher_accepts_blocks():
    """``BlockLanczosArray.block_add_scaled`` must rebind (not mutate in place) when fed
    a ``ManyBodyState`` -- the union support can outgrow the target's own storage,
    so the caller must use the returned block, exactly as every current caller does."""
    from impurityModel.ed.BlockLanczosCore import block_add_scaled

    rng = np.random.default_rng(66)
    A_states = _random_states(rng, 3, 25)
    B_states = [
        ManyBodyState(
            {_det(i + 15): rng.standard_normal() + 1j * rng.standard_normal() for i in range(20) if rng.random() < 0.7}
        )
        for _ in range(3)
    ]
    A = ManyBodyState.from_states(A_states)
    B = ManyBodyState.from_states(B_states)
    C = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))

    ref = block_add_scaled_cy(A, B, C)
    out = block_add_scaled(A, B, C)
    assert out.to_states() == ref.to_states()
    # A itself is untouched -- the block was rebound, not mutated.
    assert A.to_states() == A_states

    # slaterWeightMin pruning is applied to the rebound result.
    pruned = block_add_scaled(A, B, C, slaterWeightMin=1e6)
    assert all(len(s) == 0 for s in pruned.to_states())


def test_combine_columns_matches_dense_reference():
    rng = np.random.default_rng(63)
    states = _random_states(rng, 4, 30)
    blk = ManyBodyState.from_states(states)
    Y = rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))
    ref = _dense_combine(states, Y)
    for j, col in enumerate(blk.combine_columns(Y).to_states()):
        # same accumulation order; last-ulp tolerance for compiler FMA differences
        diff = col - ref[j]
        assert np.sqrt(diff.norm2()) < 1e-13 * max(np.sqrt(ref[j].norm2()), 1.0)
    # width can shrink (deflation) and grow
    assert blk.combine_columns(np.eye(4)[:, :1]).width == 1


def _select_oracle(blk, cols):
    """The pre-select_cols implementation: a 0/1 selection matrix through
    combine_columns -- used as the bit-for-bit reference for the direct-gather select()."""
    w = blk.width
    cols = list(cols)
    Y = np.zeros((w, len(cols)), dtype=complex)
    for k, col in enumerate(cols):
        c = col + w if col < 0 else col
        Y[c, k] = 1.0
    return blk.combine_columns(Y)


@pytest.mark.parametrize(
    "cols",
    [
        [0, 1, 2],  # contiguous range
        [3, 0, 2],  # arbitrary order
        [1, 1, 4],  # repeats
        [-1, -5],  # negative indices
        [],  # width-0 selection
    ],
)
def test_select_matches_selection_matrix_oracle(cols):
    rng = np.random.default_rng(70)
    states = _random_states(rng, 5, 40)
    blk = ManyBodyState.from_states(states)
    ref = _select_oracle(blk, cols)
    out = blk.select(cols)
    assert out.width == len(cols)
    assert out.to_states() == ref.to_states()


def test_select_preserves_support_including_zero_rows():
    """A row that is zero in every selected column keeps its key (same support as the
    parent block), not just the rows with nonzero selected amplitudes."""
    a = ManyBodyState({_det(1): 1.0 + 0j, _det(2): 2.0 + 0j})
    b = ManyBodyState({_det(1): 0.0 + 0j, _det(3): 3.0 + 0j})
    blk = ManyBodyState.from_states([a, b])
    # column 1 (b) is exactly zero at det(1); selecting only column 1 must still
    # carry det(1)'s row (as an exact zero), matching the parent's shared support.
    out = blk.select([1])
    assert out.keys() == blk.keys()
    # Checked directly on the block, not through to_states() (which drops exact-zero
    # rows by design -- the round-trip guarantee documented on to_states()).
    assert out[_det(1)][0] == 0j


def test_select_out_of_range_raises():
    rng = np.random.default_rng(71)
    states = _random_states(rng, 3, 10)
    blk = ManyBodyState.from_states(states)
    with pytest.raises(IndexError):
        blk.select([3])
    with pytest.raises(IndexError):
        blk.select([-4])


def test_column_matches_select_singleton():
    rng = np.random.default_rng(72)
    states = _random_states(rng, 4, 25)
    blk = ManyBodyState.from_states(states)
    for i in range(4):
        assert blk.column(i).to_states() == blk.select([i]).to_states()


def test_store_append_block_matches_append():

    rng = np.random.default_rng(64)
    states = _random_states(rng, 3, 40)
    more = _random_states(rng, 2, 55)
    s1, s2 = SparseKrylovDense(), SparseKrylovDense()
    s1.append(states)
    s1.append(more)
    s2.append_block(ManyBodyState.from_states(states))
    s2.append_block(ManyBodyState.from_states(more))
    assert len(s1) == len(s2) == 5
    assert list(s1) == list(s2)


def test_keep_rows_intersection():
    """keep_rows keeps exactly the rows whose key is in the mask's support (the
    set-intersection complement of prune_rows), preserving row order."""
    a = ManyBodyState({_det(1): 1.0 + 0j, _det(2): 2.0 + 0j, _det(4): 4.0 + 0j})
    b = ManyBodyState({_det(2): -1.0 + 0j, _det(3): 3.0 + 0j})
    blk = ManyBodyState.from_states([a, b])
    assert len(blk) == 4
    # Mask keys need not be a subset of the block's support (det(9) is absent).
    mask_state = ManyBodyState(dict.fromkeys([_det(2), _det(4), _det(9)], 1.0 + 0j))
    blk.keep_rows(ManyBodyState.from_states([mask_state]))
    assert len(blk) == 2
    kept = blk.to_states()
    assert kept[0] == ManyBodyState({_det(2): 2.0 + 0j, _det(4): 4.0 + 0j})
    assert kept[1] == ManyBodyState({_det(2): -1.0 + 0j})


def test_keep_rows_superset_and_empty_mask():
    rng = np.random.default_rng(31)
    states = _random_states(rng, 3, 25)
    blk = ManyBodyState.from_states(states)
    full = blk.copy()
    all_keys = ManyBodyState(dict.fromkeys(blk.support_keys(0.0), 1.0 + 0j))
    blk.keep_rows(ManyBodyState.from_states([all_keys]))
    assert blk == full  # superset mask is the identity
    blk.keep_rows(ManyBodyState.from_states([]))
    assert len(blk) == 0  # empty mask drops everything


def test_keep_rows_export_guard():
    blk = ManyBodyState.from_states(_random_states(np.random.default_rng(32), 2, 10))
    mask = blk.copy()
    arr = np.asarray(blk)
    with pytest.raises(RuntimeError):
        blk.keep_rows(mask)
    del arr
    blk.keep_rows(mask)  # fine once the view is released


def test_row_max_norms2_values_and_alignment():
    """keys[i] is aligned with norms2[i] over the FULL support, including exact-zero
    rows (which support_keys(0.0) drops)."""
    a = ManyBodyState({_det(1): 0.0 + 0j, _det(2): 3.0 + 4.0j})
    b = ManyBodyState({_det(2): 1.0 + 0j, _det(3): -2.0 + 0j})
    blk = ManyBodyState.from_states([a, b])
    keys, norms2 = blk.row_max_norms2()
    assert keys == [_det(1), _det(2), _det(3)]
    np.testing.assert_allclose(norms2, [0.0, 25.0, 4.0])
    # the zero row is invisible to support_keys(0.0) but present here
    assert _det(1) not in blk.support_keys(0.0)
    assert len(keys) == len(blk)


def test_row_max_norms2_empty():
    blk = ManyBodyState.from_states([])
    keys, norms2 = blk.row_max_norms2()
    assert keys == [] and norms2.shape == (0,)


def test_count_rows_in_and_new_row_max_norms2():
    a = ManyBodyState({_det(1): 1.0 + 0j, _det(2): 2.0 + 0j, _det(4): 0.5 + 0j})
    b = ManyBodyState({_det(2): -3.0 + 0j, _det(3): 1.0 + 1.0j})
    blk = ManyBodyState.from_states([a, b])  # rows 1,2,3,4
    mask = ManyBodyState.from_states([ManyBodyState(dict.fromkeys([_det(2), _det(4)], 1.0 + 0j))])
    assert blk.count_rows_in(mask) == 2
    # new rows are det(1) and det(3), in row order
    np.testing.assert_allclose(blk.new_row_max_norms2(mask), [1.0, 2.0])
    assert len(blk.new_row_max_norms2(mask)) == len(blk) - blk.count_rows_in(mask)
    empty_mask = ManyBodyState.from_states([])
    assert blk.count_rows_in(empty_mask) == 0
    np.testing.assert_allclose(blk.new_row_max_norms2(empty_mask), [1.0, 9.0, 2.0, 0.25])


def test_keys_new_above_and_key_union():
    a = ManyBodyState({_det(1): 1.0 + 0j, _det(2): 2.0 + 0j, _det(4): 0.5 + 0j})
    b = ManyBodyState({_det(2): -3.0 + 0j, _det(3): 1.0 + 1.0j})
    blk = ManyBodyState.from_states([a, b])
    mask = ManyBodyState.from_states([ManyBodyState({_det(2): 1.0 + 0j})])
    # candidates 1 (norm2 1.0), 3 (norm2 2.0), 4 (norm2 0.25); cutoff2=0.5 admits 1 and 3
    admitted = blk.keys_new_above(mask, 0.5)
    assert admitted.width == 0
    assert len(admitted) == 2
    grown = mask.key_union(admitted)
    assert len(grown) == 3 and grown.width == 0
    # the union mask keeps exactly rows 1,2,3 of the block
    kept = blk.copy()
    kept.keep_rows(grown)
    assert len(kept) == 3
    keys, _ = kept.row_max_norms2()
    assert keys == [_det(1), _det(2), _det(3)]
    # cutoff above every candidate admits nothing; union with empty is identity
    assert len(blk.keys_new_above(mask, 100.0)) == 0
    assert len(mask.key_union(ManyBodyState.from_states([]))) == 1


def test_merge_keys_inplace_matches_key_union():
    a = ManyBodyState({_det(1): 1.0 + 0j, _det(4): 4.0 + 0j})
    b = ManyBodyState({_det(2): -1.0 + 0j, _det(4): 3.0 + 0j, _det(7): 1.0 + 0j})
    mask = ManyBodyState.from_states([a]).key_union(ManyBodyState())
    assert mask.width == 0 and len(mask) == 2
    other = ManyBodyState.from_states([b])
    expected = mask.key_union(other)
    mask.merge_keys(other)
    keys, _ = mask.row_max_norms2()
    exp_keys, _ = expected.row_max_norms2()
    assert keys == exp_keys == [_det(1), _det(2), _det(4), _det(7)]
    mask.merge_keys(ManyBodyState())  # empty merge is a no-op
    assert len(mask) == 4
    # width-0 requirement is enforced
    with pytest.raises(ValueError):
        other.merge_keys(mask)


def test_keys_matches_support_keys_and_works_at_width_zero():
    """``keys()`` is the accessor for width-0 mask blocks, where ``support_keys`` cannot help.

    ``support_keys`` filters on the row's column amplitudes; a key-only mask has none, so it
    returns nothing there. ``keys()`` returns the support in row order either way, and on a
    block whose rows all carry amplitude it agrees with ``support_keys(0.0)`` elementwise.
    """
    a = ManyBodyState({_det(1): 1.0 + 0j, _det(4): 4.0 + 0j})
    b = ManyBodyState({_det(2): -1.0 + 0j, _det(4): 3.0 + 0j})
    blk = ManyBodyState.from_states([a, b])
    assert blk.keys() == blk.support_keys(0.0) == [_det(1), _det(2), _det(4)]

    mask = ManyBodyState()
    mask.merge_keys(blk)
    assert mask.width == 0
    assert mask.support_keys(0.0) == []  # no amplitudes to filter on
    assert mask.keys() == [_det(1), _det(2), _det(4)]
    assert ManyBodyState().keys() == []


def test_seen_and_offered_masks_track_sub_cutoff_determinants_separately():
    """The invariant behind BiCGSTAB's two-mask bookkeeping.

    A determinant can enter the block support below ``slaterWeightMin`` -- so it is *seen*
    (it counts toward the Krylov-exhaustion bound) but must not yet be *offered* to the
    basis -- and grow above the cutoff on a later iteration, at which point it must be
    offered. A single mask would record it on the first sighting and never offer it.
    """
    cutoff2 = 1e-12**2
    seen, offered = ManyBodyState(), ManyBodyState()

    # Iteration 1: det(2) is present but far below the cutoff.
    step1 = ManyBodyState.from_states([ManyBodyState({_det(1): 1.0 + 0j, _det(2): 1e-20 + 0j})])
    seen.merge_keys(step1.keys_new_above(seen, 0.0))
    new_offered = step1.keys_new_above(offered, cutoff2)
    offered.merge_keys(new_offered)
    assert seen.keys() == [_det(1), _det(2)]
    assert new_offered.keys() == [_det(1)]

    # Iteration 2: det(2) has grown above the cutoff. It is already seen, but not offered,
    # so exactly one new determinant reaches the basis.
    step2 = ManyBodyState.from_states([ManyBodyState({_det(1): 1.0 + 0j, _det(2): 0.5 + 0j})])
    seen.merge_keys(step2.keys_new_above(seen, 0.0))
    new_offered = step2.keys_new_above(offered, cutoff2)
    offered.merge_keys(new_offered)
    assert len(seen) == 2  # unchanged: nothing newly reachable
    assert new_offered.keys() == [_det(2)]
    assert offered.keys() == [_det(1), _det(2)]

    # Idempotent: a third sighting offers nothing.
    assert step2.keys_new_above(offered, cutoff2).keys() == []


def test_block_combine_dispatcher_accepts_blocks():
    """``BlockLanczosArray.block_combine`` must dispatch a ``ManyBodyState`` Q to
    ``combine_columns`` rather than falling through to the list-only
    ``block_combine_sparse`` (prerequisite for Phase 5's TRLM Q_basis conversion:
    once Q_basis stays a block across a restart, every ``block_combine(Q_basis, ...)``
    call in ``ed/trlm.py`` hits this path)."""
    from impurityModel.ed.BlockLanczosCore import block_combine

    rng = np.random.default_rng(70)
    states = _random_states(rng, 4, 30)
    blk = ManyBodyState.from_states(states)
    Y = rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))

    ref = _dense_combine(states, Y)
    out = block_combine(blk, Y)
    assert isinstance(out, ManyBodyState)
    for j, col in enumerate(out.to_states()):
        diff = col - ref[j]
        assert np.sqrt(diff.norm2()) < 1e-13 * max(np.sqrt(ref[j].norm2()), 1.0)


def test_block_combine_dispatcher_pruning_matches_sparse_on_mixed_row():
    """``block_combine``'s slaterWeightMin must match ``block_combine_sparse``'s
    per-column ``prune`` exactly, including on a "mixed" row (above cutoff in one
    output column, below it in another) -- the case that exposed a false pruning-
    semantics claim in ``SparseKrylovDense.combine_block`` (Phase 5 step 4). Unlike
    that store, slaterWeightMin genuinely reaches this dispatcher from live TRLM
    calls, so the block arm takes the round trip through per-state ``prune`` rather
    than reusing the cheaper but differently-scoped ``prune_rows``."""
    from impurityModel.ed.BlockLanczosCore import block_combine

    det0 = _det(1)
    det1 = _det(2)
    col0 = ManyBodyState({det0: 1.0})
    col1 = ManyBodyState({det1: 1.0})
    blk = ManyBodyState.from_states([col0, col1])

    cutoff = 0.1
    # Q = identity (det0, det1), so C = Y itself: row det0 = Y[0] = [0.5, 0.05] (above
    # cutoff in column 0, below it in column 1); row det1 is the mirror image.
    Y = np.array([[0.5, 0.05], [0.05, 0.5]], dtype=complex)

    ref = _dense_combine([col0, col1], Y, cutoff)
    out = block_combine(blk, Y, cutoff)
    assert [s.to_dict() for s in out.to_states()] == [s.to_dict() for s in ref]


def test_block_orthogonalize_dispatcher_accepts_blocks():
    """``BlockLanczosArray.block_orthogonalize`` must dispatch a ``ManyBodyState``
    wp/Q pair to the block-native ``block_inner``/``block_add_scaled`` composition
    rather than the list-only ``block_orthogonalize_sparse``."""
    from impurityModel.ed.BlockLanczosCore import block_orthogonalize

    rng = np.random.default_rng(71)
    Q_states = _random_states(rng, 3, 25)
    wp_states = _random_states(rng, 2, 25)

    ref_wp, ref_overlaps = _dense_orthogonalize([s.copy() for s in wp_states], Q_states)
    out_wp, out_overlaps = block_orthogonalize(
        ManyBodyState.from_states(wp_states), ManyBodyState.from_states(Q_states)
    )
    np.testing.assert_allclose(out_overlaps, ref_overlaps, atol=inner_atol(25, np.max(np.abs(ref_overlaps))))
    for j, col in enumerate(out_wp.to_states()):
        diff = col - ref_wp[j]
        assert np.sqrt(diff.norm2()) < 1e-13 * max(np.sqrt(ref_wp[j].norm2()), 1.0)


def test_block_normalize_accepts_blocks():
    """``block_normalize``'s non-array branch must accept a ``ManyBodyState``
    (``block_normalize_sparse`` was relaxed from a ``list``-typed parameter to a plain
    passthrough, since ``block_tsqr`` beneath it already dispatches on both)."""
    from impurityModel.ed.BlockLanczosCore import block_normalize

    rng = np.random.default_rng(72)
    states = _random_states(rng, 3, 25)

    ref_q, ref_beta = block_normalize([s.copy() for s in states], mpi=False, comm=None)
    out_q, out_beta = block_normalize(ManyBodyState.from_states(states), mpi=False, comm=None)
    assert isinstance(out_q, ManyBodyState)
    np.testing.assert_allclose(out_beta, ref_beta, atol=inner_atol(25, np.max(np.abs(ref_beta))))
    ref_states = ref_q if isinstance(ref_q, list) else ref_q.to_states()
    for j, col in enumerate(out_q.to_states()):
        diff = col - ref_states[j]
        assert np.sqrt(diff.norm2()) < 1e-12 * max(np.sqrt(ref_states[j].norm2()), 1.0)


# --- Phase 7 step 0: surface parity with the flat_map ManyBodyState class -----------


def test_size_matches_len():
    rng = np.random.default_rng(80)
    blk = ManyBodyState.from_states(_random_states(rng, 3, 20))
    assert blk.size() == len(blk)
    assert ManyBodyState().size() == 0


def test_max_size_is_a_large_positive_bound():
    """Container-capacity figure, not a real usable limit -- same spirit as the
    flat_map class's forwarded ``std::map::max_size()``; just check it's sane."""
    rng = np.random.default_rng(81)
    blk = ManyBodyState.from_states(_random_states(rng, 2, 10))
    assert blk.max_size() >= len(blk)


def test_prune_alias_matches_prune_rows():
    rng = np.random.default_rng(82)
    states = _random_states(rng, 3, 30)
    a = ManyBodyState.from_states(states)
    b = a.copy()
    a.prune(1e-1)
    b.prune_rows(1e-1)
    assert a.to_states() == b.to_states()


def test_prune_at_width_one_matches_flat_state_prune():
    """At width 1 a row IS an entry, so the row-max test ``prune``/``prune_rows``
    applies and the flat_map class's per-entry ``prune`` must agree exactly."""
    rng = np.random.default_rng(83)
    (state,) = _random_states(rng, 1, 40)
    flat_ref = state.copy()
    flat_ref.prune(0.5)

    blk = ManyBodyState.from_states([state.copy()])
    blk.prune(0.5)
    (blk_col,) = blk.to_states()
    assert blk_col == flat_ref


def test_repr_contains_keys_and_width():
    a = ManyBodyState({_det(1): 1.0 + 0j, _det(2): 2.0 + 0j})
    r = repr(a)
    assert "ManyBodyState(" in r
    assert "width=1" in r
    assert repr(_det(1)) in r


def test_reduce_roundtrip_normal_block():
    rng = np.random.default_rng(84)
    states = _random_states(rng, 4, 25)
    a = ManyBodyState.from_states(states)
    b = pickle.loads(pickle.dumps(a))
    assert a == b
    assert a.width == b.width


def test_reduce_roundtrip_width_zero_mask_with_rows():
    """A width-0 (key-only) mask block WITH rows: to_dict() gives each row an empty
    array, which the constructor's non-scalar branch must still record as a key (the
    edge case a naive dict-only reduce could silently drop)."""
    a = ManyBodyState.from_states(_random_states(np.random.default_rng(85), 2, 15))
    b = ManyBodyState.from_states(_random_states(np.random.default_rng(86), 2, 15))
    mask = a.key_union(b)
    assert mask.width == 0
    assert len(mask) > 0

    restored = pickle.loads(pickle.dumps(mask))
    assert restored.width == 0
    assert restored.keys() == mask.keys()


def test_reduce_roundtrip_empty_explicit_width():
    """A rows-less block of an explicit nonzero width: to_dict() alone gives ``{}``,
    which without carrying ``width`` through __reduce__ would silently collapse to the
    width-0 polymorphic zero on unpickling."""
    z = ManyBodyState(width=5)
    assert z.width == 5
    assert len(z) == 0

    restored = pickle.loads(pickle.dumps(z))
    assert restored.width == 5
    assert len(restored) == 0


# --- Phase 7 step 1.1: operator boundary accepts width-1 blocks --------------------


def _random_op(rng, n_terms=8, n_orb=20):
    op_dict = {}
    for _ in range(n_terms):
        num_c = int(rng.integers(1, 3))
        num_a = int(rng.integers(1, 3))
        k_c = tuple((int(rng.integers(0, n_orb)), "c") for _ in range(num_c))
        k_a = tuple((int(rng.integers(0, n_orb)), "a") for _ in range(num_a))
        op_dict[k_c + k_a] = rng.standard_normal() + 1j * rng.standard_normal()
    return ManyBodyOperator(op_dict)


def test_call_dispatches_width_one_block_to_apply_block():
    rng = np.random.default_rng(90)
    op = _random_op(rng)
    (state,) = _random_states(rng, 1, 15)
    blk = ManyBodyState.from_states([state])

    ref = op(state, 0)
    out = op(blk, 0)
    assert isinstance(out, ManyBodyState)
    (out_state,) = out.to_states()
    assert out_state == ref


def test_apply_dispatches_width_one_block_to_apply_block():
    rng = np.random.default_rng(91)
    op = _random_op(rng)
    (state,) = _random_states(rng, 1, 15)
    blk = ManyBodyState.from_states([state])

    ref = op.apply(state, 0)
    out = op.apply(blk, 0)
    (out_state,) = out.to_states()
    assert out_state == ref


def test_apply_multi_dispatches_block_list_elementwise():
    rng = np.random.default_rng(92)
    op = _random_op(rng)
    states = _random_states(rng, 3, 15)
    blocks = [ManyBodyState.from_states([s]) for s in states]

    ref = op.apply_multi(states, 0)
    out = op.apply_multi(blocks, 0)
    assert len(out) == len(ref)
    for o, r in zip(out, ref):
        assert isinstance(o, ManyBodyState)
        (o_state,) = o.to_states()
        assert o_state == r


def test_apply_multi_empty_block_list():
    rng = np.random.default_rng(93)
    op = _random_op(rng)
    assert op.apply_multi([], 0) == []


def test_applyop_dispatches_width_one_block():
    rng = np.random.default_rng(94)
    op = _random_op(rng)
    (state,) = _random_states(rng, 1, 15)
    blk = ManyBodyState.from_states([state])

    ref = applyOp(op, state, 0)
    out = applyOp(op, blk, 0)
    (out_state,) = out.to_states()
    assert out_state == ref


def test_call_still_raises_typeerror_on_neither_type():
    op = ManyBodyOperator({((0, "c"),): 1.0})
    with pytest.raises(TypeError):
        op(42, 0)


# --- Phase 7 step 1.2: inner product boundary accepts width-1 blocks ---------------


def test_inner_dispatches_width_one_blocks():

    rng = np.random.default_rng(95)
    a, b = _random_states(rng, 2, 20)
    ref = inner(a, b)
    out = inner(ManyBodyState.from_states([a]), ManyBodyState.from_states([b]))
    assert out == pytest.approx(ref)


def test_inner_rejects_non_width_one_operands():
    rng = np.random.default_rng(96)
    a, b = _random_states(rng, 2, 10)
    wide = ManyBodyState.from_states([a, b])
    with pytest.raises(ValueError):
        inner(a, wide)


def test_inner_multi_matches_pairwise_for_width_one_block_lists():

    rng = np.random.default_rng(97)
    left = _random_states(rng, 4, 20)
    right = _random_states(rng, 3, 20)

    ref = inner_multi(left, right)
    left_blocks = [ManyBodyState.from_states([s]) for s in left]
    right_blocks = [ManyBodyState.from_states([s]) for s in right]
    out = inner_multi(left_blocks, right_blocks)
    np.testing.assert_allclose(out, ref, atol=1e-12)

    # explicit pairwise cross-check too, not just against the flat inner_multi
    for i, li in enumerate(left_blocks):
        for j, rj in enumerate(right_blocks):
            assert out[i, j] == pytest.approx(inner(li, rj))

    # mixed block/flat lists on either side
    mixed = inner_multi(left_blocks, right)
    np.testing.assert_allclose(mixed, ref, atol=1e-12)


def test_inner_multi_is_bitwise_the_union_block_join():
    """inner_multi joins each pair on its own supports instead of building one block over the union;
    every entry must still equal the union join bit for bit -- disjoint, overlapping and empty
    columns alike (the union's extra rows only ever added exact zeros)."""
    rng = np.random.default_rng(99)
    shared = _random_states(rng, 3, 40)
    disjoint = [
        ManyBodyState({_det(1000 + 50 * k + i): complex(*rng.standard_normal(2)) for i in range(30)}) for k in range(4)
    ]
    left = shared + disjoint + [ManyBodyState(width=1)]
    right = disjoint[::-1] + shared[:2] + [ManyBodyState(width=1)]
    union = block_inner_cy(ManyBodyState.from_states(left), ManyBodyState.from_states(right))
    assert np.array_equal(inner_multi(left, right), union)
    assert inner_multi([], right).shape == (0, len(right))
    assert inner_multi(left, []).shape == (len(left), 0)


def test_inner_multi_rejects_non_width_one_blocks():

    rng = np.random.default_rng(98)
    states = _random_states(rng, 2, 10)
    wide = ManyBodyState.from_states(states)
    with pytest.raises(ValueError):
        inner_multi([wide], states)


# ---------------------------------------------------------------------------
# Allocated capacity, not just logical size
# ---------------------------------------------------------------------------


def _block_of(n_rows, width, seed=0):
    rng = np.random.default_rng(seed)
    keys = set()
    while len(keys) < n_rows:
        word = bytearray(8)
        for orb in rng.choice(56, size=14, replace=False):
            word[orb // 8] |= 1 << (7 - orb % 8)
        keys.add(bytes(word))
    dets = [SlaterDeterminant.from_bytes(k) for k in sorted(keys)]
    block = ManyBodyState.from_states(
        [ManyBodyState({d: complex(*rng.standard_normal(2)) for d in dets}, width=1) for _ in range(width)]
    )
    return block, dets


@pytest.mark.parametrize("width", [1, 8, 32])
def test_from_states_does_not_leave_width_times_the_key_capacity(width):
    """A freshly built block must allocate exactly the rows it holds.

    History, because the mechanism changed underneath this test and the property did not.
    ``from_states`` used to build the union support as a ``std::vector<Key>``, pushing every
    column's keys and then ``erase``-ing the duplicates -- and ``erase`` keeps the
    allocation, so the block carried ``width`` times the key capacity it needs for its whole
    life: 12.00 MiB of key slots for 0.92 MiB of keys at width 8, 48.00 MiB at width 32. A
    ``shrink_to_fit`` fixed that. The flat key store then replaced the whole function with
    ``from_columns``, which sizes one buffer from the total row count, so the property now
    holds by construction rather than by remembering to shrink.

    Kept, and kept at three widths, precisely because it outlived the fix it was written
    for: it pins the outcome, not the implementation, and the defect is invisible at width 1
    where the ratio is ordinary geometric growth.
    """
    n_rows = 4000
    block, _ = _block_of(n_rows, width)
    stats = block.capacity_stats()

    assert stats["rows"] == n_rows
    assert stats["row_capacity"] == n_rows, (
        f"width {width}: key capacity is {stats['row_capacity']} rows for {n_rows} rows "
        f"({stats['row_capacity'] / n_rows:.1f}x)"
    )
    # The amplitude vector is sized once, exactly; pinned so a later change cannot start
    # over-allocating it while this test watches only the keys.
    assert stats["amp_capacity_bytes"] == stats["amp_bytes"]


def test_capacity_stats_reports_the_slack_a_projection_leaves():
    """``keep_rows`` shrinks the logical length with ``resize`` and keeps the allocation.

    This is the other half of the same property, and it is deliberately NOT fixed: shrinking
    inside ``keep_rows`` reallocates and copies on the capped Green's-function recurrence's
    hot path, which has not been measured. The test pins the behaviour so the cost is a
    known quantity rather than a surprise -- if a later change adds the shrink, this test is
    the one that has to be updated on purpose.
    """
    block, dets = _block_of(4000, 8)
    block.keep_rows(ManyBodyState.from_keys(dets[:400]))
    stats = block.capacity_stats()

    assert stats["rows"] == 400
    assert stats["row_capacity"] == 4000, "projection is expected to keep the pre-shrink capacity"
    assert stats["amp_capacity_bytes"] == 10 * stats["amp_bytes"]


# The determinant total order, pinned before the key store is reshaped
# ---------------------------------------------------------------------------
#
# `Basis` derives global indices as `offset + position`, with `offset` from an allgather of
# local lengths, so EVERY RANK MUST COMPUTE THE SAME TOTAL ORDER. If two ranks disagree, the
# result is wrong answers with no crash. These tests pin that order against the current
# implementation so a change to the key store has to preserve it rather than rediscover it.


def _key(*chunks):
    return SlaterDeterminant(tuple(chunks))


def test_determinant_order_is_element_wise_over_chunks_not_bytes():
    """The comparison is `std::vector<uint64_t>::operator<` — element-wise over ``uint64``.

    A byte comparison (``memcmp``) is the obvious way to implement this over a flat buffer and
    it is WRONG on a little-endian machine: ``0x0000000000000001`` has leading byte ``01`` and
    ``0x0000000000000100`` has leading byte ``00``, so ``memcmp`` ranks them the opposite way
    round from their numeric order. The pair below is chosen so the two disagree.
    """
    low, high = _key(0, 0x0000000000000001), _key(0, 0x0000000000000100)
    assert low < high, "element-wise uint64 order"

    # The fixture has to actually distinguish the two, or this passes for the wrong reason.
    # `to_bytearray` is NOT the instrument for that: it re-encodes each chunk big-endian, so
    # its byte order agrees with the element order and hides the hazard entirely. What a flat
    # buffer would `memcmp` is the IN-MEMORY image, which is little-endian on this machine.
    low_mem = np.array([0, 0x0000000000000001], dtype=np.uint64).tobytes()
    high_mem = np.array([0, 0x0000000000000100], dtype=np.uint64).tobytes()
    assert low_mem > high_mem, "in-memory bytes must rank these the OPPOSITE way"
    assert (low < high) != (
        low_mem < high_mem
    ), "element order and raw-byte order must disagree on this pair, or the test is vacuous"


def test_determinant_order_is_decided_by_the_high_chunk_first():
    """Multi-chunk keys order lexicographically from chunk 0, which is the HIGH chunk.

    A flat store indexes rows as ``row * n_chunks``; getting the chunk order backwards there
    still produces a total order, still sorts, and still looks correct in any test that checks
    only membership. Only an order assertion on keys differing in their high chunks catches it.
    """
    keys = [_key(0, 5), _key(0, 9), _key(1, 0), _key(1, 3), _key(2, 0)]
    assert keys == sorted(keys)
    # Differing ONLY in the high chunk: the low chunk points the other way.
    assert _key(1, 0) < _key(2, 0)
    assert _key(1, 9999) < _key(2, 0), "the high chunk must dominate the low one"
    # ...and only in the low chunk.
    assert _key(1, 3) < _key(1, 4)


def test_block_row_order_membership_and_lookup_all_agree():
    """Iteration order, `find_row`, `find_rows` and `find_rows_packed` must tell one story.

    The packed form is the one production routes through, and it takes raw chunks rather than
    determinant objects — so it is the one that could silently disagree with the object form
    about which row a determinant is in.
    """
    rng = np.random.default_rng(17)
    raw = np.unique(rng.integers(0, 2**63, size=(500, 2), dtype=np.uint64), axis=0)
    keys = [_key(int(raw[i, 0]), int(raw[i, 1])) for i in range(raw.shape[0])]
    block = ManyBodyState.from_keys(keys)

    stored = block.keys()
    assert stored == sorted(stored), "the block's rows must be in the determinant total order"
    assert len(stored) == len(keys)

    for position, det in enumerate(stored):
        assert block.find_row(det) == position

    np.testing.assert_array_equal(block.find_rows(stored), np.arange(len(stored), dtype=np.int64))

    packed = np.ascontiguousarray(np.array([[d[0], d[1]] for d in stored], dtype=np.uint64).reshape(-1))
    np.testing.assert_array_equal(block.find_rows_packed(packed, 2), np.arange(len(stored), dtype=np.int64))


def test_a_missing_determinant_reports_the_row_count_in_every_lookup_form():
    """The miss sentinel is `rows()`, and all three forms must use the same one.

    `Basis` turns this into the global `size` sentinel; a form that returned -1, or 0, or a
    valid row would become a fabricated global index rather than an error.
    """
    keys = [_key(0, 1), _key(0, 2), _key(3, 0)]
    block = ManyBodyState.from_keys(keys)
    absent = _key(9, 9)

    assert block.find_row(absent) == len(block)
    np.testing.assert_array_equal(block.find_rows([absent]), np.array([len(block)], dtype=np.int64))
    np.testing.assert_array_equal(
        block.find_rows_packed(np.array([9, 9], dtype=np.uint64), 2),
        np.array([len(block)], dtype=np.int64),
    )


@pytest.mark.parametrize("n_words", [1, 2, 3])
@pytest.mark.parametrize("n_rows", [0, 1, 2, 15, 16, 17, 1000])
def test_the_batched_search_finds_what_bisect_finds(n_rows, n_words):
    """``find_rows_packed`` runs sixteen searches in lockstep; the oracle is ``bisect`` on tuples of words.

    The queries hit every row, fall between rows and beyond both ends, and their number is no multiple of sixteen. The
    words come from a small range, so keys share their leading words and a later one has to decide; half of the first
    words have the top bit set, where a signed comparison would put them first.
    """
    rng = np.random.default_rng(100 * n_rows + n_words)
    span = max(4, int(3 * (n_rows + 1) ** (1 / n_words)))

    def draw(n):
        words = rng.integers(1, span, size=(n, n_words))
        return [(int(w[0]) | (int(rng.integers(2)) << 63), *(int(c) for c in w[1:])) for w in words]

    rows = sorted(set(draw(2 * n_rows)))[:n_rows]
    assert len(rows) == n_rows
    queries = [*rows, *draw(n_rows + 5), (0,) * n_words, (2**64 - 1,) * n_words]
    queries += [(0,) * n_words] * (len(queries) % 16 == 0)
    queries = [queries[i] for i in rng.permutation(len(queries))]
    at = [bisect.bisect_left(rows, q) for q in queries]
    expected = [i if i < n_rows and rows[i] == q else n_rows for i, q in zip(at, queries)]

    block = ManyBodyState.from_keys([SlaterDeterminant(r) for r in rows])
    packed = np.array(queries, dtype=np.uint64).ravel()
    np.testing.assert_array_equal(block.find_rows_packed(packed, n_words), expected)


@pytest.mark.parametrize("n_words", [1, 2, 3])
def test_a_block_from_packed_keys_equals_the_one_from_objects_and_gives_every_key_its_row(n_words):
    rng = np.random.default_rng(n_words)
    raw = rng.integers(0, 6, size=(300, n_words), dtype=np.uint64)
    raw[::2, 0] |= np.uint64(1) << np.uint64(63)
    block, rows = ManyBodyState.from_packed_keys(raw.ravel(), n_words)

    assert block == ManyBodyState.from_keys([SlaterDeterminant(tuple(int(w) for w in r)) for r in raw])
    assert block.width == 0 and len(block) < len(raw), "the fixture must hold repeats"
    stored = np.array([list(k) for k in block.keys()], dtype=np.uint64)
    np.testing.assert_array_equal(stored[rows], raw)
    np.testing.assert_array_equal(block.packed_keys(n_words), stored.ravel())


def test_packed_keys_refuse_a_wrong_word_count_and_accept_none():
    empty, rows = ManyBodyState.from_packed_keys(np.zeros(0, dtype=np.uint64), 2)
    assert empty == ManyBodyState.from_keys([]) and len(rows) == 0
    assert len(empty.packed_keys(2)) == 0
    for n_words in (0, 2):
        with pytest.raises(ValueError, match="whole determinants"):
            ManyBodyState.from_packed_keys(np.zeros(3, dtype=np.uint64), n_words)
    with pytest.raises(ValueError, match="2 words, not 1"):
        ManyBodyState.from_keys([_key(1, 2)]).packed_keys(1)


# ---------------------------------------------------------------------------
# The uniform-width invariant is CHECKED, not merely documented
# ---------------------------------------------------------------------------
#
# `SlaterDeterminant.from_bytes` takes its chunk count from the input length with no
# normalization, so two determinants of different width are one call apart. Only `Basis`
# pads its inputs. When the block's key store asserted this invariant in a comment and
# enforced nothing, a differently-sized key was inserted into a buffer striding by the
# store's width: later rows misaligned, the support stopped being sorted (so every binary
# search in the class was unsound), and `from_columns`' amplitude scatter wrote past the
# end of its array -- a segfault from three lines of Python, and on a near-miss variant a
# silently dropped determinant instead.
#
# These cases are NOT "verified to fail against the pre-fix code" in the usual way: on the
# pre-fix build the first one killed the interpreter (exit 139), which pytest reports as a
# crashed worker rather than a failed test. That is the reason they exist.


def _one_chunk():
    return SlaterDeterminant.from_bytes(b"\x80")


def _two_chunk(first=b"\x80"):
    return SlaterDeterminant.from_bytes(first + b"\x00" * 8)


def test_mixed_width_columns_collapse_to_one_determinant():
    """The same occupation at two chunk widths is ONE determinant, with both amplitudes.

    Previously a heap-buffer-overflow write (SIGSEGV). Rejecting mixed widths was the first
    fix and was wrong: `ManyBodyState` has always accepted them -- `get_random_state` in
    `test/operators/test_manybody_utils.py` builds keys from 1-4 random chunks on purpose --
    so a throw is a public contract change. Zero-extending to a common stride is the third
    option, and it is what the design claimed to deliver: the variable-length ambiguity is
    foreclosed rather than merely made safe.
    """
    a, b = _one_chunk(), _two_chunk()
    assert len(a) != len(b), "fixture must actually differ in chunk count"
    block = ManyBodyState.from_states([ManyBodyState({a: 1.0}), ManyBodyState({b: 2.0})])
    assert len(block) == 1, "same occupation, so one row"
    np.testing.assert_array_equal(np.asarray(block).ravel(), np.array([1.0 + 0j, 2.0 + 0j]))


def test_mixed_width_keys_of_different_occupations_stay_distinct_and_ordered():
    """Zero-extension must not merge determinants that differ, nor disturb the total order.

    The order is what every rank's `offset + position` global index depends on, so a
    re-stride that reordered rows would be wrong answers with no crash.
    """
    a, b = _one_chunk(), _two_chunk(b"\x40")
    block = ManyBodyState({a: 1.0, b: 2.0})
    assert len(block) == 2
    stored = block.keys()
    assert stored == sorted(stored)
    assert all(len(k) == 2 for k in stored), "every row padded to the widest stride"
    assert {block.get(k)[0] for k in stored} == {1.0 + 0j, 2.0 + 0j}


def test_combining_blocks_of_different_width_widens_rather_than_corrupting():
    """`key_union`/`merge_keys` used to take `this`'s width and misalign every row from the
    other operand."""
    wide = ManyBodyState.from_keys([_two_chunk(b"\x80"), _two_chunk(b"\x40")])
    narrow = ManyBodyState.from_keys([SlaterDeterminant((0x2000000000000000,))])
    wide.merge_keys(narrow)
    assert len(wide) == 3
    assert wide.keys() == sorted(wide.keys())
    assert all(len(k) == 2 for k in wide.keys())


def test_a_zero_chunk_key_is_rejected():
    """Previously: the push was a no-op while the amplitude was stored, so `rows()` and
    `m_amps.size() / width` disagreed -- the invariant the class docstring states."""
    with pytest.raises(ValueError, match="at least one chunk"):
        ManyBodyState({SlaterDeterminant(()): 1.0})


def test_uniform_width_is_unaffected_by_the_normalization():
    """The common case -- every key already the same width -- must not re-stride or dedup."""
    keys = [_two_chunk(b"\x80"), _two_chunk(b"\x40"), _two_chunk(b"\x20")]
    block = ManyBodyState.from_keys(keys)
    assert len(block) == 3
    assert block.keys() == sorted(block.keys())


# ---------------------------------------------------------------------------
# The block primitives the Lanczos recurrence actually spends its time in
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
def test_block_merge_primitives_do_not_allocate_per_merge_step(capsys):
    """`block_inner` and `count_rows_in` walk the same merge join; only one may allocate.

    This exists because a regression in exactly these two shipped with the benchmark suite
    green. `ManyBodyBlockState::key(r)` returns by value now that keys live in one flat
    buffer, and `block_inner`'s join compared `A.key(ia) < B.key(ib)` -- two heap
    allocations per merge step, in `_lanczos_step.pxi`'s innermost loop -- while four mask
    entry points called `mask.keys()`, rebuilding the whole `vector<vector<uint64_t>>` the
    flat store exists to delete. Measured 4.0x and 7.2x slower than master. Nothing in
    `pytest -m benchmark` covered either, so "green and faster" was reported and was wrong
    for the two functions that matter most.

    **The assertion is a RATIO, not a time.** The perf tests here deliberately assert no
    absolute duration (machine-dependent), and the defect was allocation rather than speed.
    `count_rows_in` is the same linear merge over the same support with no per-row
    allocation and no arithmetic, so it is the natural yardstick: `block_inner` should cost
    a small multiple of it -- the multiple being its `width^2` multiply-accumulate, not
    malloc traffic.

    Measured at 200k rows, width 4: **4.3x** with views, and ~13x when the join
    materialized keys. The bound below sits between them with margin on both sides.

    The bound is calibrated for the **release** build. Without its ``-march=native
    -ffast-math`` the multiply-accumulate gets dearer and the ratio rises with no regression:
    ``IMPURITYMODEL_BUILD=safe`` measured 6.6-7.2x on the same machine (release: 4.1x),
    and a cluster install reported 10.5x. Read a failure outside a release build as
    "re-measure on release", not as a regression.
    """
    import time

    n_rows, width = 200_000, 4
    rng = np.random.default_rng(3)
    raw = np.unique(rng.integers(0, 2**63, size=(n_rows, 2), dtype=np.uint64), axis=0)
    dets = [SlaterDeterminant((int(raw[i, 0]), int(raw[i, 1]))) for i in range(raw.shape[0])]
    cols_a = [ManyBodyState(dict.fromkeys(dets, 1.0 + 0j), width=1) for _ in range(width)]
    cols_b = [ManyBodyState(dict.fromkeys(dets, 2.0 + 0j), width=1) for _ in range(width)]
    a, b = ManyBodyState.from_states(cols_a), ManyBodyState.from_states(cols_b)
    mask = ManyBodyState.from_keys(dets)

    def best(fn, reps=5):
        out = []
        for _ in range(reps):
            start = time.perf_counter()
            fn()
            out.append(time.perf_counter() - start)
        return min(out)

    t_inner = best(lambda: block_inner_cy(a, b))
    t_count = best(lambda: a.count_rows_in(mask))
    ratio = t_inner / t_count

    with capsys.disabled():
        print(
            f"\n[block-merge] rows={len(a)} width={width}  "
            f"block_inner {t_inner / len(a) * 1e9:6.2f} ns/row  "
            f"count_rows_in {t_count / len(a) * 1e9:6.2f} ns/row  ratio {ratio:5.2f}"
        )

    assert ratio < 8.0, (
        f"block_inner costs {ratio:.1f}x an allocation-free merge over the same support; "
        "it is materializing keys in the join again (use key_view + FlatKeyStore::less)"
    )
