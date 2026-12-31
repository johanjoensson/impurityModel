"""Unit tests for the distributed determinant storage of :class:`Basis`.

``Basis`` owns its storage directly (the rank-local sorted determinant list, the
state -> global-index dict, and hash-routed distributed lookups), so the storage
API is exercised through ``Basis``. Serial tests use ``MPI.COMM_SELF`` so they behave identically
no matter how many ranks ``pytest`` is launched with; one MPI-marked check covers
the distributed size/lookup path.
"""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import SlaterDeterminant
from impurityModel.ed.packed_keys import PackedKeys

N_BYTES = 8
N_SPIN_ORBITALS = 8 * N_BYTES


def _sd(byte0):
    """A single-orbital SlaterDeterminant with bit ``byte0`` set in the first byte."""
    return SlaterDeterminant.from_bytes(bytes([byte0]) + b"\x00" * (N_BYTES - 1))


def _make_states():
    # Distinct single-bit determinants; order is decided by SlaterDeterminant's own <.
    return [_sd(0x80), _sd(0x40), _sd(0x20), _sd(0x10)]


def _make_basis(states, comm=MPI.COMM_SELF):
    return Basis(
        impurity_orbitals={0: [list(range(N_SPIN_ORBITALS))]},
        bath_states=({0: []}, {0: []}),
        initial_basis=states,
        comm=comm,
        verbose=False,
    )


# --------------------------------------------------------------------------- #
# construction / len / ordering
# --------------------------------------------------------------------------- #
def test_len_counts_unique_states():
    states = _make_states()
    b = _make_basis(states)
    assert len(b) == len(states)


def test_duplicates_are_deduplicated():
    states = _make_states()
    b = _make_basis(states + states)
    assert len(b) == len(states)


def test_iteration_is_sorted():
    states = _make_states()
    b = _make_basis(states)
    assert list(b) == sorted(set(states))


# --------------------------------------------------------------------------- #
# indexing
# --------------------------------------------------------------------------- #
def test_getitem_int_and_index_roundtrip():
    states = _make_states()
    b = _make_basis(states)
    for i in range(len(b)):
        assert b.index(b[i]) == i


def test_getitem_slice():
    states = _make_states()
    b = _make_basis(states)
    ordered = sorted(set(states))
    assert list(b[1:3]) == ordered[1:3]


def test_index_missing_raises():
    b = _make_basis(_make_states())
    with pytest.raises(ValueError):
        b.index(_sd(0x01))  # never inserted


# --------------------------------------------------------------------------- #
# membership
# --------------------------------------------------------------------------- #
def test_contains_single():
    states = _make_states()
    b = _make_basis(states)
    assert states[0] in b
    assert _sd(0x01) not in b


def test_contains_sequence_returns_bools():
    states = _make_states()
    b = _make_basis(states)
    got = list(b.contains([states[0], _sd(0x01), states[2]]))
    assert got == [True, False, True]


# --------------------------------------------------------------------------- #
# mutation
# --------------------------------------------------------------------------- #
def test_add_states_extends_and_dedups():
    states = _make_states()
    b = _make_basis(states[:2])
    assert len(b) == 2
    b.add_states([states[2], states[0]])  # one new, one already present
    assert len(b) == 3
    assert states[2] in b


def test_clear_empties_basis():
    b = _make_basis(_make_states())
    b.clear()
    assert len(b) == 0
    assert list(b) == []


@pytest.mark.mpi
@pytest.mark.parametrize("n_orb", [10, 70])
@pytest.mark.parametrize("packed", [False, True], ids=["bytes", "packed"])
def test_determinants_may_be_added_from_any_rank_and_in_many_copies(packed, n_orb):
    """``add_states`` and ``missing`` against a set that every rank knows; one rank adds nothing and takes part."""
    comm = MPI.COMM_WORLD
    words = (n_orb + 63) // 64
    top = np.uint64(2**64 - 2 ** (64 - min(n_orb, 64)))  # orbitals are counted from the highest bit
    every = np.random.default_rng(7).integers(0, 2**63, (60, words), dtype=np.uint64) & top
    if words == 2:
        every[:, 1] &= np.uint64(2**64 - 2**58)
    everything = PackedKeys(every)

    def given(rows):
        if packed:
            return everything.take(rows)
        return [bytes(everything[i].to_bytearray()) for i in rows]

    basis = Basis(
        {0: [list(range(n_orb))]}, ({0: []}, {0: []}), initial_basis=given(range(20)), comm=comm, verbose=False
    )  # fmt: skip
    known = set(everything.take(slice(0, 20)))
    last = comm.size > 1 and comm.rank == comm.size - 1
    mine = np.zeros(0, dtype=int) if last else np.random.default_rng(comm.rank).integers(0, 60, 40)
    asked = set().union(*comm.allgather([everything[i] for i in mine]))

    absent = basis.missing(everything.take(mine))
    assert all(det.routing_hash() % comm.size == comm.rank for det in absent)
    found = [det for part in comm.allgather(list(absent)) for det in part]
    assert len(found) == len(set(found)) and set(found) == asked - known

    basis.add_states(given(mine))
    held = [det for part in comm.allgather(list(basis.local_basis)) for det in part]
    assert len(held) == basis.size == len(known | asked) and set(held) == known | asked
    generation = basis.generation
    basis.add_states(given(mine))
    assert basis.generation == generation, "nothing was new: indices and matrices of this basis stay valid"
    assert len(basis.missing(everything.take(mine))) == 0


# --------------------------------------------------------------------------- #
# distributed path
# --------------------------------------------------------------------------- #
@pytest.mark.mpi
def test_distributed_global_size_and_lookup():
    comm = MPI.COMM_WORLD
    # Each rank contributes distinct states; the basis must agree on the global
    # size and be able to look up every state from every rank.
    base = 0x80 >> comm.rank
    states = [SlaterDeterminant.from_bytes(bytes([base]) + bytes([r]) + b"\x00" * (N_BYTES - 2)) for r in range(3)]
    b = _make_basis(states, comm=comm)

    expected_total = 3 * comm.size
    assert len(b) == expected_total
    # Every state this rank created is present in the (possibly distributed) basis.
    for s in states:
        assert s in b


@pytest.mark.mpi
@pytest.mark.parametrize("n_states", [1, 2, 24])
def test_clone_from_keys_matches_a_clone_built_from_determinants(n_states):
    """Adopting an owner-distributed key block equals building the same basis from determinants.

    ``clone_from_keys`` skips the redistribution, so it is only right if the keys already sit
    on their ``routing_hash`` owners -- which is what the GF frozen-basis fallback hands it
    (a ``redistribute_block``-grown mask). 1 and 2 states leave ranks empty at ``-n 3``.
    """
    from impurityModel.ed.ManyBodyUtils import ManyBodyState

    comm = MPI.COMM_WORLD
    states = [
        SlaterDeterminant.from_bytes(bytes([0x80 >> (i % 8), i]) + b"\x00" * (N_BYTES - 2)) for i in range(n_states)
    ]
    reference = _make_basis(states, comm=comm)
    owned = ManyBodyState.from_keys(list(reference.local_basis))
    template = _make_basis(states[:1], comm=comm)

    adopted = template.clone_from_keys(owned)

    assert adopted.size == reference.size == n_states
    assert list(adopted.local_basis) == list(reference.local_basis)
    assert adopted.offset == reference.offset
    assert adopted.local_indices == reference.local_indices
    assert adopted.index_bounds == reference.index_bounds
    assert list(adopted.index(states)) == list(reference.index(states))
    # A copy, not an alias: growing the source mask must not grow the adopted basis.
    owned.merge_keys(ManyBodyState.from_keys([SlaterDeterminant.from_bytes(b"\xff" * N_BYTES)]))
    assert len(adopted.local_basis) == len(reference.local_basis)


def test_chunk_count_is_ceil_of_n_bytes_not_a_floor_division():
    """``n_bytes`` counts BYTES, so the chunk count is ``ceil(n_bytes / 8)``.

    Pins the arithmetic behind the routed index lookup. ``n_bytes // 8`` is 0 for every basis
    under 64 spin-orbitals, which makes a buffer exchange send zero bytes while still counting
    determinants -- the receiving rank then answers nothing for determinants it was told to
    expect. That failure showed up as an MPI hang rather than an error, so it is pinned here
    as a local assertion that fails loudly instead.
    """
    basis = _make_basis(_make_states())
    chunks = (basis.n_bytes + 7) // 8
    assert chunks >= 1
    assert basis.n_bytes // 8 != chunks or basis.n_bytes % 8 == 0
    for state in basis.local_basis:
        assert len(state) == chunks, f"determinant has {len(state)} chunks, basis implies {chunks}"


def test_routed_index_lookup_rejects_a_zero_chunk_width():
    """The guard that turns the hang above into an immediate, local error.

    It has to raise *before* any collective runs: raising afterwards leaves the other ranks
    waiting in an exchange this one has already left.
    """
    from impurityModel.ed.mpi_comm import routed_index_lookup

    with pytest.raises(ValueError, match="chunks_per_state"):
        routed_index_lookup([], 0, lambda buf: None, MPI.COMM_SELF)


@pytest.mark.mpi
def test_routed_index_lookup_answers_packed_keys_and_objects_alike():
    """Every query is answered by the rank that owns it, in the caller's order, repeats included. One rank asks nothing
    and still takes part."""
    from impurityModel.ed.mpi_comm import routed_index_lookup

    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(comm.rank)
    n = 0 if comm.rank == comm.size - 1 and comm.size > 1 else 200
    words = rng.integers(0, 50, size=(n, 2), dtype=np.uint64)

    def resolve(buf):
        mine = buf.reshape(-1, 2)
        for low, high in mine:
            assert SlaterDeterminant((int(low), int(high))).routing_hash() % comm.size == comm.rank
        return (1000 * mine[:, 0] + mine[:, 1]).astype(np.int64)

    expected = (1000 * words[:, 0] + words[:, 1]).astype(np.int64)
    np.testing.assert_array_equal(routed_index_lookup(words.ravel(), 2, resolve, comm), expected)
    objects = [SlaterDeterminant((int(low), int(high))) for low, high in words]
    np.testing.assert_array_equal(routed_index_lookup(objects, 2, resolve, comm), expected)


# --------------------------------------------------------------------------- #
# Iteration streams; it does not rebuild the determinant list
# --------------------------------------------------------------------------- #


class _NoMaterializeKeys:
    """A key block that forwards everything except ``keys()``.

    Pins the mechanism rather than the symptom: a memory assertion on iteration would be a
    threshold that drifts, but "iteration never calls ``keys()``" is exactly the property
    that makes it free, and it fails loudly the moment the view goes back to materializing.
    """

    def __init__(self, keys):
        self._inner = keys

    def __len__(self):
        return len(self._inner)

    def __contains__(self, item):
        return item in self._inner

    def key_at(self, i):
        return self._inner.key_at(i)

    def keys(self):
        raise AssertionError("iterating the local basis materialized the whole determinant list")


def test_iterating_the_local_basis_does_not_materialize_the_determinant_list():
    from impurityModel.ed.manybody_basis import _LocalBasisView

    basis = _make_basis(_make_states())
    expected = [basis.local_basis[i] for i in range(len(basis.local_basis))]

    view = _LocalBasisView(_NoMaterializeKeys(basis._keys))
    assert list(view) == expected


def test_iterating_the_local_basis_yields_sorted_order():
    """The order is the contract: ``local_indices`` is ``range(offset, offset + len)``, so the
    loop position of an iteration *is* the determinant's global index."""
    basis = _make_basis(_make_states())
    walked = list(basis.local_basis)
    assert walked == sorted(walked)
    assert walked == [basis.local_basis[i] for i in range(len(walked))]
    assert len(walked) == len(basis.local_basis)


def test_growing_the_basis_mid_iteration_raises_instead_of_skipping():
    """``add_states`` merges into the key block in place, so a streaming walk would silently
    skip or repeat determinants that move. It must raise, the way a ``dict`` does."""
    basis = _make_basis(_make_states())
    new = _sd(0x08)
    assert new not in basis.local_basis

    it = iter(basis.local_basis)
    next(it)
    basis.add_states([new])
    with pytest.raises(RuntimeError, match="changed size during iteration"):
        next(it)


def test_iteration_is_repeatable():
    """``__iter__`` hands back a fresh walk each time; a one-shot iterator would break every
    caller that reads the basis twice."""
    basis = _make_basis(_make_states())
    assert list(basis.local_basis) == list(basis.local_basis)


# --------------------------------------------------------------------------- #
# The packed basis snapshot CIPSI keeps across refinement cycles
# --------------------------------------------------------------------------- #


def _wide_basis(n_dets=64, n_orb=128, seed=5):
    """A basis whose determinants occupy bits in EVERY chunk.

    Occupation beyond the first 8 bytes is the point: a snapshot that packed too few bytes
    per determinant would round-trip perfectly on a single-chunk basis and silently drop
    orbitals here.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    keys = set()
    while len(keys) < n_dets:
        word = bytearray(n_orb // 8)
        for orb in rng.choice(n_orb, size=12, replace=False):
            word[orb // 8] |= 1 << (7 - orb % 8)
        keys.add(bytes(word))
    # Not `_make_basis`: that one is pinned at 64 spin-orbitals, so an over-wide key is
    # rejected rather than stored.
    basis = Basis(
        impurity_orbitals={0: [list(range(n_orb))]},
        bath_states=({0: []}, {0: []}),
        initial_basis=sorted(keys),
        comm=MPI.COMM_SELF,
        verbose=False,
    )
    assert basis.n_bytes == n_orb // 8
    return basis


def test_a_packed_key_snapshot_restores_the_identical_basis():
    """The refinement at the cap keeps the best basis packed and restores it later: exactly, and in the same order,
    since a rank's global indices are ``offset + position``."""
    basis = _wide_basis()
    assert any(
        bytes(d.to_bytearray())[8:16] != b"\x00" * 8 for d in basis.local_basis
    ), "fixture does not occupy the second chunk, so it cannot catch a short pack"
    before = list(basis.local_basis)
    snapshot = basis.packed_keys()
    basis.clear()
    assert len(basis.local_basis) == 0
    basis.add_states(snapshot)
    after = list(basis.local_basis)
    assert after == before == list(snapshot)
    assert len(basis) == len(before)
    for i, state in enumerate(after):
        assert basis._local_index(state) == i


def test_packed_determinants_have_the_hashes_of_the_objects():
    basis = _wide_basis()
    keys = basis.packed_keys()
    assert keys.hashes().tolist() == [det.get_hash() for det in basis.local_basis]
    assert keys[5:9].hashes().tolist() == [det.get_hash() for det in list(basis.local_basis)[5:9]]
    assert keys[:0].hashes().shape == (0,)
    again = PackedKeys.of(list(keys), basis.chunks_per_state)
    np.testing.assert_array_equal(again.words, keys.words)
    assert PackedKeys.of(keys, basis.chunks_per_state) is keys
    assert PackedKeys.of([], 2).words.shape == (0, 2)


@pytest.mark.mpi
@pytest.mark.parametrize("other_comm", [False, True], ids=["same communicator", "copied communicator"])
def test_a_clone_holds_the_same_determinants_and_is_another_basis(other_comm):
    comm = MPI.COMM_WORLD
    basis = _make_basis([_sd(i) for i in range(1, 60)], comm=comm)
    twin_comm = comm.Clone() if other_comm else None
    twin = basis.clone(comm=twin_comm)
    assert list(twin.local_basis) == list(basis.local_basis)
    assert (twin.size, twin.offset, twin.local_indices) == (basis.size, basis.offset, basis.local_indices)
    twin.add_states([_sd(200)])
    assert twin.size == basis.size + 1 and _sd(200) not in basis.local_basis
    if other_comm:
        twin.free_comm()


def test_a_short_key_snapshot_loses_orbitals():
    """The failure the test above exists to catch, made explicit.

    Packing only the first chunk is not a crash and not an exception -- ``_as_determinant``
    zero-pads a short key back to the basis width -- it is a different determinant. Pinning
    it here means the round-trip test above cannot pass for the wrong reason.
    """
    import numpy as np

    basis = _wide_basis()
    before = list(basis.local_basis)
    short = np.empty((len(before), 8), dtype=np.uint8)
    for row, state in enumerate(before):
        short[row] = np.frombuffer(bytes(state.to_bytearray()[:8]), dtype=np.uint8)

    basis.clear()
    basis.add_states(short[row].tobytes() for row in range(short.shape[0]))
    assert list(basis.local_basis) != before
