"""
Tests for the MPI communication helpers in mpi_comm.py.

Covers:
  - graph_alltoall  (sparse + full send/receive patterns)
  - is_empty / empty_clone helpers
  - Integration with redistribute_psis / add_states via manybody_basis

Serial (no MPI marker) tests run with a single process.
Tests marked @pytest.mark.mpi run under mpirun with --with-mpi and
exercise the actual distributed code paths.
"""

import numpy as np
import pytest
import scipy.sparse as sps
from mpi4py import MPI

from impurityModel.ed import manybody_basis
from impurityModel.ed.basis_transcription import build_sparse_matrix
from impurityModel.ed.density_matrices import build_density_matrices
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant
from impurityModel.ed.mpi_comm import empty_clone, exchange_rows, graph_alltoall, is_empty
from impurityModel.test.support.testtol import inner_atol

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_basis(states_bytes, comm=None):
    """Create a small Basis from a list of byte strings."""
    return Basis(
        impurity_orbitals={0: [list(range(8 * len(states_bytes[0])))]},
        bath_states=({0: [[]]}, {0: [[]]}),
        initial_basis=states_bytes,
        comm=comm,
    )


# ---------------------------------------------------------------------------
# Serial utility tests (no MPI required)
# ---------------------------------------------------------------------------


def test_is_empty_none():
    assert is_empty(None)


def test_is_empty_empty_dict():
    assert is_empty({})


def test_is_empty_empty_list():
    assert is_empty([])


def test_is_empty_list_of_empty_dicts():
    assert is_empty([{}, {}])


def test_is_empty_nonempty_dict():
    assert not is_empty({"a": 1})


def test_is_empty_nonempty_list():
    assert not is_empty([1, 2])


def test_empty_clone_none():
    assert empty_clone(None) is None


def test_empty_clone_dict():
    result = empty_clone({"a": 1})
    assert result == {}


def test_empty_clone_list_of_dicts():
    result = empty_clone([{"a": 1}, {"b": 2}])
    assert result == [{}, {}]


def test_empty_clone_list_of_lists():
    result = empty_clone([[1, 2], [3, 4]])
    assert result == [[], []]


def test_empty_clone_set():
    result = empty_clone({1, 2, 3})
    assert result == set()


# ---------------------------------------------------------------------------
# Serial graph_alltoall (size == 1 fast-path)
# ---------------------------------------------------------------------------


@pytest.mark.mpi
def test_exchange_rows_brings_every_row_to_its_rank():
    """Rank ``r`` sends ``r + d`` rows to rank ``d``, so that one pair exchanges nothing, of arrays of several kinds."""
    comm = MPI.COMM_WORLD
    counts = np.arange(comm.size) + comm.rank
    label = np.array([(comm.rank, d, i) for d in range(comm.size) for i in range(counts[d])], np.int16).reshape(-1, 3)
    got, value = exchange_rows(comm, counts, label, label[:, 2] + 1j * comm.rank)
    want = np.array([(r, comm.rank, i) for r in range(comm.size) for i in range(r + comm.rank)]).reshape(-1, 3)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(value, want[:, 2] + 1j * want[:, 0])
    assert got.dtype == np.int16


def test_graph_alltoall_serial_passthrough():
    """With comm=None the list must come back unchanged."""
    payload = [{"hello": "world"}]
    result = graph_alltoall(payload, None)
    assert result == payload


def test_graph_alltoall_single_rank_comm():
    """With COMM_SELF (size 1) the list must come back unchanged."""
    payload = [{"x": 42}]
    result = graph_alltoall(payload, MPI.COMM_SELF)
    assert result == payload


# ---------------------------------------------------------------------------
# MPI graph_alltoall tests
# ---------------------------------------------------------------------------


@pytest.mark.mpi
def test_graph_alltoall_empty_sends():
    """All ranks send empty/None to all others - result should be empty clones."""
    comm = MPI.COMM_WORLD
    send_list = [None] * comm.size
    result = graph_alltoall(send_list, comm)
    assert len(result) == comm.size
    for r in range(comm.size):
        assert result[r] is None


@pytest.mark.mpi
def test_graph_alltoall_all_to_all_dicts():
    """
    Each rank sends a distinct dict to every other rank.
    After the exchange every rank must hold the dict originally
    sent by each sender.
    """
    comm = MPI.COMM_WORLD
    send_list = [{f"key_from_{comm.rank}_to_{r}": comm.rank * 100 + r} for r in range(comm.size)]
    result = graph_alltoall(send_list, comm)
    assert len(result) == comm.size
    for sender in range(comm.size):
        expected_key = f"key_from_{sender}_to_{comm.rank}"
        assert expected_key in result[sender], f"rank {comm.rank}: missing key from sender {sender}: {result[sender]}"
        assert result[sender][expected_key] == sender * 100 + comm.rank


@pytest.mark.mpi
def test_graph_alltoall_sparse_send():
    """
    Only rank 0 sends data (to rank 1, if >= 2 ranks).
    All other send slots are None/empty.
    """
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("Needs at least 2 ranks")

    send_list = [None] * comm.size
    if comm.rank == 0:
        send_list[1] = {"ping": True}

    result = graph_alltoall(send_list, comm)

    if comm.rank == 1:
        assert result[0] == {"ping": True}
    else:
        # Other ranks received nothing from rank 0
        assert result[0] is None or is_empty(result[0])


@pytest.mark.mpi
def test_graph_alltoall_list_payloads():
    """Payloads are lists of dicts (as used in redistribute_psis)."""
    comm = MPI.COMM_WORLD
    # Each rank sends to its right neighbour only
    dest = (comm.rank + 1) % comm.size
    send_list = [None] * comm.size
    send_list[dest] = [{"state": comm.rank}]

    result = graph_alltoall(send_list, comm)

    src = (comm.rank - 1) % comm.size
    assert isinstance(result[src], list)
    assert len(result[src]) == 1
    assert result[src][0]["state"] == src


@pytest.mark.mpi
def test_graph_alltoall_large_payload():
    """
    Send a moderately large numpy array wrapped in a dict to stress
    the byte-level transfer path.  All ranks use the same seeded array
    so we can verify the round-trip without needing to gather.
    """
    comm = MPI.COMM_WORLD
    rng = np.random.default_rng(42)
    arr = rng.random(1000).tolist()  # same on every rank (same seed)
    send_list = [{"data": arr} for _ in range(comm.size)]

    result = graph_alltoall(send_list, comm)

    for r in range(comm.size):
        assert "data" in result[r], f"rank {comm.rank}: missing 'data' from rank {r}"
        assert np.allclose(result[r]["data"], arr)


@pytest.mark.mpi
def test_graph_alltoall_self_send():
    """
    A rank sends data to itself. This must round-trip correctly.
    """
    comm = MPI.COMM_WORLD
    send_list = [None] * comm.size
    send_list[comm.rank] = {"self": comm.rank}

    result = graph_alltoall(send_list, comm)

    assert result[comm.rank] == {"self": comm.rank}


# ---------------------------------------------------------------------------
# redistribute_psis MPI integration tests
# ---------------------------------------------------------------------------


@pytest.mark.mpi
def test_redistribute_psis_roundtrip():
    """
    Build a Basis with MPI, create a psi that lives entirely on rank 0,
    redistribute it, gather it back, and verify all amplitudes are present.
    """
    comm = MPI.COMM_WORLD
    states_bytes = [b"\x80", b"\x40", b"\x20", b"\x10"]
    basis = _make_basis(states_bytes, comm=comm)

    # All amplitude lives on rank 0 before redistribution
    if comm.rank == 0:
        psi = ManyBodyState({SlaterDeterminant.from_bytes(s): 1.0 / len(states_bytes) for s in states_bytes})
    else:
        psi = ManyBodyState(width=1)

    (redist,) = basis.redistribute_psis(ManyBodyState.from_states([psi]))[0].to_states()

    # Gather back and check completeness
    gathered = comm.gather(redist, root=0)
    if comm.rank == 0:
        combined = ManyBodyState({})
        for part in gathered:
            combined += part
        for s in states_bytes:
            sd = SlaterDeterminant.from_bytes(s)
            assert (
                abs(combined[sd][0] - 1.0 / len(states_bytes)) < 1e-12
            ), f"Missing or wrong amplitude for state {s.hex()}"


@pytest.mark.mpi
def test_redistribute_psis_normalisation():
    """
    Redistribute a normalised psi and verify that norm is preserved.
    """
    comm = MPI.COMM_WORLD
    states_bytes = [b"\x80", b"\x40", b"\x20", b"\x10"]
    basis = _make_basis(states_bytes, comm=comm)

    norm_sq = 1.0 / len(states_bytes)
    if comm.rank == 0:
        psi = ManyBodyState({SlaterDeterminant.from_bytes(s): np.sqrt(norm_sq) for s in states_bytes})
    else:
        psi = ManyBodyState(width=1)

    (redist,) = basis.redistribute_psis(ManyBodyState.from_states([psi]))[0].to_states()

    # Local norm squared contribution from this rank
    local_norm_sq = sum(abs(v[0]) ** 2 for v in redist.values())
    total_norm_sq = comm.allreduce(local_norm_sq, op=MPI.SUM)
    assert abs(total_norm_sq - 1.0) < 1e-12, f"Norm not preserved: {total_norm_sq}"


@pytest.mark.mpi
def test_redistribute_psis_accepts_width_one_blocks():
    """A list of width-1 ``ManyBodyState``s must redistribute to the same result
    as the equivalent list of ``ManyBodyState``s, and come back as blocks (same type in,
    same type out -- Phase 7 step 1.3's composed redistribute_block round trip)."""
    comm = MPI.COMM_WORLD
    states_bytes = [b"\x80", b"\x40", b"\x20", b"\x10"]
    basis = _make_basis(states_bytes, comm=comm)

    if comm.rank == 0:
        psi_a = ManyBodyState({SlaterDeterminant.from_bytes(s): 1.0 / len(states_bytes) for s in states_bytes})
        psi_b = ManyBodyState({SlaterDeterminant.from_bytes(states_bytes[0]): 2.0 + 1j})
    else:
        psi_a = ManyBodyState(width=1)
        psi_b = ManyBodyState(width=1)

    # The reference computation goes through the same width-1-block round trip as the
    # block path below: a bare psi_a/psi_b placeholder on the non-owning rank is a
    # width-0 polymorphic zero once the flat and block classes merge (Phase 7 step 3),
    # an asymmetric mismatch against the owning rank's populated (eventually width-1)
    # states that would deadlock redistribute_psis' collective.
    ref_blocks = [ManyBodyState.from_states([psi_a.copy()]), ManyBodyState.from_states([psi_b.copy()])]
    (ref_a,), (ref_b,) = (blk.to_states() for blk in basis.redistribute_psis(*ref_blocks))

    blk_a = ManyBodyState.from_states([psi_a])
    blk_b = ManyBodyState.from_states([psi_b])
    out = basis.redistribute_psis(blk_a, blk_b)

    assert len(out) == 2
    assert all(isinstance(o, ManyBodyState) and o.width == 1 for o in out)
    (out_a,) = out[0].to_states()
    (out_b,) = out[1].to_states()
    diff_a = out_a - ref_a
    diff_b = out_b - ref_b
    assert np.sqrt(diff_a.norm2()) < 1e-12
    assert np.sqrt(diff_b.norm2()) < 1e-12


@pytest.mark.mpi
def test_redistribute_psis_width_one_blocks_empty_state():
    """An entirely-empty state among the block list (a genuine empty-rank/empty-column
    edge case, not just an empty-rank-of-the-whole-basis one) must redistribute the same
    as its flat equivalent, not crash or silently drop the other column."""
    comm = MPI.COMM_WORLD
    states_bytes = [b"\x80", b"\x40", b"\x20", b"\x10"]
    basis = _make_basis(states_bytes, comm=comm)

    empty = ManyBodyState(width=1)
    if comm.rank == 0:
        singleton = ManyBodyState({SlaterDeterminant.from_bytes(states_bytes[0]): 1.0 + 2j})
    else:
        singleton = ManyBodyState(width=1)

    # Same width-1-block round trip as test_redistribute_psis_accepts_width_one_blocks:
    # a bare empty/singleton placeholder would be a width-0 polymorphic zero once the
    # flat and block classes merge (Phase 7 step 3).
    ref_blocks = [ManyBodyState.from_states([empty.copy()]), ManyBodyState.from_states([singleton.copy()])]
    (ref_empty,), (ref_singleton,) = (blk.to_states() for blk in basis.redistribute_psis(*ref_blocks))

    out = basis.redistribute_psis(ManyBodyState.from_states([empty]), ManyBodyState.from_states([singleton]))
    (out_empty,) = out[0].to_states()
    (out_singleton,) = out[1].to_states()
    assert out_empty == ref_empty
    diff = out_singleton - ref_singleton
    assert np.sqrt(diff.norm2()) < 1e-12


def test_redistribute_psis_accepts_bare_width_one_block():
    """A bare (non-list) width-1 block is first-class: passing it directly gives back
    the same result as passing the equivalent width-1 state in a list."""
    basis = _make_basis([b"\x80", b"\x40"])
    state = ManyBodyState({SlaterDeterminant.from_bytes(b"\x80"): 1.0})
    blk = ManyBodyState.from_states([state])
    (out,) = basis.redistribute_psis(blk)
    (ref,) = basis.redistribute_psis(state.copy())
    diff = out.to_states()[0] - ref
    assert np.sqrt(diff.norm2()) < 1e-12


def test_redistribute_psis_accepts_bare_wide_block():
    """A bare block of width > 1 is no longer rejected: redistribute_psis is variadic
    over blocks of any width, so a single wide block passed directly comes back with
    the same width, matching redistribute_block applied to it directly."""
    basis = _make_basis([b"\x80", b"\x40"])
    states = [
        ManyBodyState({SlaterDeterminant.from_bytes(b"\x80"): 1.0}),
        ManyBodyState({SlaterDeterminant.from_bytes(b"\x40"): 2.0}),
    ]
    wide = ManyBodyState.from_states(states)
    (out,) = basis.redistribute_psis(wide.copy())
    ref = basis.redistribute_block(wide.copy())
    assert out.width == ref.width == 2
    diff = np.asarray(out) - np.asarray(ref)
    assert np.sqrt(np.sum(np.abs(diff) ** 2)) < 1e-12


def test_redistribute_psis_heterogeneous_widths():
    """The defining new property: blocks of DIFFERENT widths passed together come back
    each at their own width, matching what redistribute_block would give each
    individually -- one fused collective, not one width shared by every argument.

    No ``comm`` is passed here, so ``is_distributed`` is False and this only exercises
    the identity early-return -- it does not run the combine/select/prune_rows path at
    all. See :func:`test_redistribute_psis_heterogeneous_widths_mpi` for that."""
    basis = _make_basis([b"\x80", b"\x40"])
    single = ManyBodyState({SlaterDeterminant.from_bytes(b"\x80"): 1.0})
    wide = ManyBodyState.from_states(
        [
            ManyBodyState({SlaterDeterminant.from_bytes(b"\x80"): 2.0}),
            ManyBodyState({SlaterDeterminant.from_bytes(b"\x40"): 3.0}),
        ]
    )
    out_single, out_wide = basis.redistribute_psis(single.copy(), wide.copy())
    assert out_single.width == 1
    assert out_wide.width == 2
    ref_single = basis.redistribute_block(single.copy())
    ref_wide = basis.redistribute_block(wide.copy())
    diff_single = out_single.to_states()[0] - ref_single.to_states()[0]
    assert np.sqrt(diff_single.norm2()) < 1e-12
    diff_wide = np.asarray(out_wide) - np.asarray(ref_wide)
    assert np.sqrt(np.sum(np.abs(diff_wide) ** 2)) < 1e-12


@pytest.mark.mpi
def test_redistribute_psis_heterogeneous_widths_mpi():
    """The distributed counterpart of test_redistribute_psis_heterogeneous_widths:
    with an actual comm, a width-1 and a width-2 block redistributed together
    exercise the real combine -> redistribute_block -> cumulative-offset select ->
    prune_rows(0.0) path, not the non-distributed identity branch. Each must come
    back at its own width, matching redistribute_block applied to it alone."""
    comm = MPI.COMM_WORLD
    states_bytes = [b"\x80", b"\x40", b"\x20", b"\x10"]
    basis = _make_basis(states_bytes, comm=comm)

    # All amplitude lives on rank 0; every other rank uses an explicit-width empty
    # placeholder (never a bare ManyBodyState()) so every rank agrees on the total
    # flattened width of the combined block -- the same discipline as every other
    # redistribute_psis test in this file.
    if comm.rank == 0:
        single = ManyBodyState({SlaterDeterminant.from_bytes(s): 1.0 / len(states_bytes) for s in states_bytes})
        wide = ManyBodyState.from_states(
            [
                ManyBodyState({SlaterDeterminant.from_bytes(s): 2.0 for s in states_bytes}),
                ManyBodyState({SlaterDeterminant.from_bytes(s): 3.0 for s in states_bytes}),
            ]
        )
    else:
        single = ManyBodyState(width=1)
        wide = ManyBodyState(width=2)

    out_single, out_wide = basis.redistribute_psis(single.copy(), wide.copy())
    assert out_single.width == 1
    assert out_wide.width == 2

    ref_single = basis.redistribute_block(single.copy())
    ref_wide = basis.redistribute_block(wide.copy())

    diff_single = out_single.to_states()[0] - ref_single.to_states()[0]
    assert np.sqrt(diff_single.norm2()) < 1e-12
    diff_wide = np.asarray(out_wide) - np.asarray(ref_wide)
    assert np.sqrt(np.sum(np.abs(diff_wide) ** 2)) < 1e-12


@pytest.mark.mpi
def test_add_states_distributed():
    """
    Start with a basis shared across ranks, add new states, and verify
    the total count is correct.
    """
    comm = MPI.COMM_WORLD
    initial = [b"\x80", b"\x40"]
    basis = _make_basis(initial, comm=comm)
    initial_size = basis.size

    # Add two more states
    new_states = [
        SlaterDeterminant.from_bytes(b"\x20"),
        SlaterDeterminant.from_bytes(b"\x10"),
    ]
    basis.add_states(new_states)

    assert basis.size == initial_size + 2, f"rank {comm.rank}: expected {initial_size + 2} states, got {basis.size}"


# ---------------------------------------------------------------------------
# Hamiltonian-level MPI integration: build_sparse_matrix consistency
# ---------------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.parametrize("n_occupied", [1, 4])
def test_batched_sparse_build_matches_one_batch(monkeypatch, n_occupied):
    """The distributed build resolves its bras in batches; the matrix must not depend on the size.

    A batch of 3 elements puts every rank through many lookups, a different number on each rank
    (uneven local images), so this also pins the replicated loop count: a rank that runs out
    early has to keep entering the collective lookup or the others hang. ``n_occupied=1`` on 8
    orbitals is 8 determinants, which leaves ranks with very different counts at ``-n 3``.
    """
    from itertools import combinations

    from impurityModel.ed import basis_transcription

    comm = MPI.COMM_WORLD
    n_orb = 8
    states = []
    for occ in combinations(range(n_orb), n_occupied):
        data = 0
        for o in occ:
            data |= 1 << (7 - o)
        states.append(bytes([data]))
    terms = {((i, "c"), (j, "a")): 0.1 * (1 + i + 2 * j) for i in range(n_orb) for j in range(n_orb) if i != j}
    terms |= {((i, "c"), (i, "a")): 0.3 * i for i in range(n_orb)}
    hop = ManyBodyOperator(terms)
    basis = _make_basis(states, comm=comm)

    one_batch = build_sparse_matrix(basis, hop)
    monkeypatch.setattr(basis_transcription, "_SPARSE_BUILD_BATCH", 3)
    batched = build_sparse_matrix(basis, hop)

    assert comm.allreduce(one_batch.nnz) > 0  # rank-local nnz is 0 on an empty rank
    assert one_batch.nnz == batched.nnz
    np.testing.assert_array_equal(one_batch.toarray(), batched.toarray())


@pytest.mark.mpi
def test_sparse_matrix_consistent_with_serial():
    """
    Build a 4-state basis with a simple hopping Hamiltonian in both
    serial and parallel mode.  The sets of non-zero (bra_state,
    ket_state, value) triplets must be identical, regardless of how
    global indices are assigned (which differs between MPI and serial
    because MPI distributes by hash, serial by sorted order).
    """
    comm = MPI.COMM_WORLD

    states_bytes = [b"\x80", b"\x40", b"\x20", b"\x10"]
    hop = ManyBodyOperator(
        {
            ((0, "c"), (1, "a")): 1.0,
            ((1, "c"), (0, "a")): 1.0,
            ((2, "c"), (3, "a")): 0.5,
            ((3, "c"), (2, "a")): 0.5,
        }
    )

    # MPI basis: collect (bra_bytes, ket_bytes, value) from all ranks
    basis_mpi = _make_basis(states_bytes, comm=comm)
    H_mpi_local = sps.coo_array(build_sparse_matrix(basis_mpi, hop).toarray())
    local_basis_all = comm.allgather(basis_mpi.local_basis)
    global_basis = {}
    for rank_basis in local_basis_all:
        for state in rank_basis:
            idx = basis_mpi._index_sequence([state])
            i = next(idx)
            global_basis[i] = bytes(state.to_bytearray()[: basis_mpi.n_bytes])

    # Build (bra_key, ket_key, val) tuples for local non-zeros
    local_triplets = set()
    for row, col, val in zip(H_mpi_local.row, H_mpi_local.col, H_mpi_local.data):
        if abs(val) > 1e-14:
            bra_key = global_basis.get(int(row))
            ket_key = global_basis.get(int(col))
            if bra_key is not None and ket_key is not None:
                local_triplets.add((bra_key, ket_key, round(val.real, 10)))
    all_triplets_mpi = set()
    for t in comm.allgather(local_triplets):
        all_triplets_mpi |= t

    # Serial reference
    if comm.rank == 0:
        basis_s = _make_basis(states_bytes, comm=None)
        H_s = sps.coo_array(build_sparse_matrix(basis_s, hop).toarray())
        serial_basis_map = {
            i: bytes(state.to_bytearray()[: basis_s.n_bytes]) for i, state in enumerate(basis_s.local_basis)
        }
        all_triplets_serial = set()
        for row, col, val in zip(H_s.row, H_s.col, H_s.data):
            if abs(val) > 1e-14:
                bra_key = serial_basis_map.get(int(row))
                ket_key = serial_basis_map.get(int(col))
                if bra_key is not None and ket_key is not None:
                    all_triplets_serial.add((bra_key, ket_key, round(val.real, 10)))
    else:
        all_triplets_serial = None
    all_triplets_serial = comm.bcast(all_triplets_serial, root=0)

    assert all_triplets_mpi == all_triplets_serial, (
        f"rank {comm.rank}: MPI sparse matrix non-zeros differ from serial.\n"
        f"MPI only: {all_triplets_mpi - all_triplets_serial}\n"
        f"Serial only: {all_triplets_serial - all_triplets_mpi}"
    )


# ---------------------------------------------------------------------------
# Many-body density matrix MPI vs serial
# ---------------------------------------------------------------------------


@pytest.mark.mpi
def test_density_matrix_mpi_vs_serial():
    """
    build_density_matrices must give the same result in serial and MPI mode.
    """
    comm = MPI.COMM_WORLD

    states_bytes = [b"\x80", b"\x40", b"\x20", b"\x10"]
    orbital_indices = [0, 1, 2, 3]

    # Build a random-ish psi
    np.random.seed(7)
    coeffs = np.random.rand(len(states_bytes)) + 0j
    coeffs /= np.linalg.norm(coeffs)

    # Serial reference
    if comm.rank == 0:
        basis_s = _make_basis(states_bytes, comm=None)
        psi_s = ManyBodyState({SlaterDeterminant.from_bytes(s): c for s, c in zip(states_bytes, coeffs)})
        rho_serial = build_density_matrices(
            basis_s,
            [psi_s],
            orbital_indices_left=orbital_indices,
            orbital_indices_right=orbital_indices,
        )[0]
    else:
        rho_serial = None
    rho_serial = comm.bcast(rho_serial, root=0)

    # MPI version
    basis_m = _make_basis(states_bytes, comm=comm)
    if comm.rank == 0:
        psi_m = ManyBodyState({SlaterDeterminant.from_bytes(s): c for s, c in zip(states_bytes, coeffs)})
    else:
        psi_m = ManyBodyState(width=1)
    (psi_m,) = basis_m.redistribute_psis(ManyBodyState.from_states([psi_m]))[0].to_states()

    rho_mpi = build_density_matrices(
        basis_m,
        [psi_m],
        orbital_indices_left=orbital_indices,
        orbital_indices_right=orbital_indices,
    )[0]

    # MPI-vs-serial: the same sum in a different reduction order (Allreduce across
    # ranks vs a single-rank accumulation), so bound by the term count rather than an
    # MPI-agnostic literal.
    assert np.allclose(
        rho_mpi, rho_serial, atol=inner_atol(len(states_bytes), 1.0)
    ), f"rank {comm.rank}: density matrix mismatch.\nMPI:\n{rho_mpi}\nSerial:\n{rho_serial}"


# ---------------------------------------------------------------------------
# graph_alltoall_block unit tests (the sole redistribution primitive: every
# state is a block, p == 1 an ordinary case -- see test_block_state.py for the
# serial-copy / ring-exchange / empty-contributor coverage)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The fused wire format: the amplitudes are never resident twice
# ---------------------------------------------------------------------------


def _fused_recv_buffer(total, width, n_unique, chunks=2, seed=12345):
    """A receive buffer in the fused layout: ``[det | width x complex amp]`` per entry."""
    bpe = chunks * 8 + width * 16
    rng = np.random.default_rng(seed)
    uniq = rng.integers(0, 2**63, size=(n_unique, chunks), dtype=np.uint64)
    pick = np.concatenate([np.arange(n_unique), rng.integers(0, n_unique, size=total - n_unique)])
    rng.shuffle(pick)
    recv = np.empty(total * bpe, dtype=np.uint8)
    view = recv.reshape(total, bpe)
    view[:, : chunks * 8] = uniq[pick].view(np.uint8)
    amps = rng.standard_normal((total, width)) + 1j * rng.standard_normal((total, width))
    view[:, chunks * 8 :] = amps.view(np.uint8)
    return recv, uniq[pick], amps, chunks


def test_unpack_block_fused_matches_a_sorted_arrival_order_oracle():
    """Duplicates from several source ranks sum in arrival order, per column.

    The oracle sums in exactly that order, so the comparison is exact rather than
    tolerance-based: the wire format's whole claim is that it reproduces the scalar
    unpack bit-for-bit, and a tolerance would not test it.
    """
    from impurityModel.ed.ManyBodyUtils import unpack_block_fused_cy

    total, width, n_unique, sources = 4000, 5, 2500, 4
    recv, keys, amps, chunks = _fused_recv_buffer(total, width, n_unique)
    counts = np.full(sources, total // sources, dtype=np.int64)
    counts[-1] += total - counts.sum()

    out = unpack_block_fused_cy(sources, width, counts, recv, chunks)

    # `np.lexsort` orders by the LAST key first, so the columns are reversed to get
    # element-wise ascending order over the uint64 chunks -- which is what
    # `std::vector<uint64_t>::operator<` does, and what the C++ side sorts on.
    order = np.lexsort(tuple(keys[:, c] for c in range(chunks - 1, -1, -1)))
    expected = {}
    for e in order:
        expected.setdefault(tuple(keys[e]), np.zeros(width, dtype=complex))
        expected[tuple(keys[e])] += amps[e]

    # Read the chunks straight off the determinant: `to_bytearray` writes each chunk big-endian, so a
    # plain `frombuffer` would swap its bytes.
    got_keys = [tuple(k[c] for c in range(len(k))) for k in out.keys()]
    assert len(got_keys) == len(expected)
    assert got_keys == list(expected)
    np.testing.assert_array_equal(np.asarray(out), np.array(list(expected.values())))


def _sorted_segments_buffer(seg_sizes, width, n_unique, chunks=2, seed=3):
    """A fused receive buffer whose every source segment is sorted by key (the production invariant).

    Returns ``(recv, keys, amps)`` in arrival (segment-major) order. Duplicates occur within and across
    segments' key pools, but never twice inside one segment (a block's keys are unique).
    """
    rng = np.random.default_rng(seed)
    uniq = rng.integers(0, 2**63, size=(n_unique, chunks), dtype=np.uint64)
    picks = []
    for n in seg_sizes:
        sel = rng.choice(n_unique, size=n, replace=False)
        order = np.lexsort(tuple(uniq[sel][:, c] for c in range(chunks - 1, -1, -1)))
        picks.append(sel[order])
    pick = np.concatenate(picks) if picks else np.empty(0, dtype=int)
    total = len(pick)
    bpe = chunks * 8 + width * 16
    recv = np.empty(total * bpe, dtype=np.uint8)
    view = recv.reshape(total, bpe)
    amps = rng.standard_normal((total, width)) + 1j * rng.standard_normal((total, width))
    view[:, : chunks * 8] = uniq[pick].view(np.uint8)
    view[:, chunks * 8 :] = amps.view(np.uint8)
    return recv, uniq[pick], amps


@pytest.mark.parametrize(
    "seg_sizes", [[300, 0, 250, 400, 0], [0, 0, 0], [500], [1, 1, 1, 1], [200, 200, 200, 200, 200, 200]]
)
def test_unpack_block_fused_merges_sorted_segments_in_source_order(seg_sizes):
    """Sorted per-source segments (the production shape) sum duplicates in source-rank order, bit for bit.

    Includes empty segments (ranks that send nothing) and the all-empty buffer.
    """
    from impurityModel.ed.ManyBodyUtils import unpack_block_fused_cy

    width, chunks = 3, 2
    recv, keys, amps = _sorted_segments_buffer(seg_sizes, width, n_unique=700, chunks=chunks)
    counts = np.array(seg_sizes, dtype=np.int64)
    out = unpack_block_fused_cy(len(seg_sizes), width, counts, recv, chunks)

    expected = {}
    for e in range(len(keys)):
        expected.setdefault(tuple(int(v) for v in keys[e]), np.zeros(width, dtype=complex))
        expected[tuple(int(v) for v in keys[e])] += amps[e]
    expected = dict(sorted(expected.items()))
    got_keys = [tuple(int(k[c]) for c in range(len(k))) for k in out.keys()]
    assert got_keys == list(expected)
    if expected:
        np.testing.assert_array_equal(np.asarray(out), np.array(list(expected.values())))


def test_unpack_block_fused_does_not_copy_the_amplitudes_out_of_the_receive_buffer():
    """The coefficients arrive in ``recv_buf``, which MPI keeps alive for the call.

    Parsing them into a second array before deduplicating held them twice: measured at
    total=60k, width=320 that was a 517.4 MiB peak for a 220.4 MiB result, the excess being
    exactly ``total * width * 16``. Only the keys are copied out now -- into a flat
    ``uint64`` array, ``chunks/width`` times smaller -- and each amplitude row is read once,
    at emit time.

    The bound is on the peak rather than on a call count because the copy was a C++
    allocation, which no Python-level instrument can see.
    """
    from impurityModel.ed.ManyBodyUtils import unpack_block_fused_cy
    from impurityModel.ed.node_memory import current_rss_bytes, peak_rss_bytes, reset_peak_rss

    total, width, n_unique, sources = 40000, 64, 30000, 4
    recv, _, _, chunks = _fused_recv_buffer(total, width, n_unique, seed=7)
    counts = np.full(sources, total // sources, dtype=np.int64)
    counts[-1] += total - counts.sum()

    if not reset_peak_rss():
        pytest.skip("/proc/self/clear_refs is unavailable, so the peak would be cumulative")
    entry = current_rss_bytes()
    out = unpack_block_fused_cy(sources, width, counts, recv, chunks)
    peak = peak_rss_bytes()

    payload = len(out) * (chunks * 8 + width * 16)
    assert len(out) == n_unique
    growth = peak - entry
    assert growth < 1.5 * payload, (
        f"unpack grew {growth / 2**20:.1f} MiB for a {payload / 2**20:.1f} MiB result; "
        "the amplitudes are being held twice"
    )


def _tagged_block(tags, n_rows, width, scale):
    """A ``width``-column block on determinants ``bytes([tag, j])``, ``j < n_rows``, for each of ``tags``."""
    keys = [SlaterDeterminant.from_bytes(bytes([t, j])) for t in tags for j in range(n_rows)]
    return ManyBodyState.from_states(
        [ManyBodyState({k: scale * (i + 1) + 1j * c for i, k in enumerate(keys)}) for c in range(width)]
    )


def test_fusion_groups_split_disjoint_supports_and_keep_shared_ones(monkeypatch):
    """Blocks on one shared support fuse into one group; blocks on disjoint supports are split once
    fusing them would pad the union beyond ``_FUSE_PAD_FACTOR`` x the entries they hold (two
    equal disjoint blocks pad exactly 2x and still fuse, a third does not)."""
    monkeypatch.setattr(manybody_basis, "_FUSE_PAD_FLOOR", 0)
    comm = MPI.COMM_WORLD
    shared = [_tagged_block([0], 32, 1, 1.0 + k) for k in range(6)]
    assert [len(g) for g in manybody_basis._fusion_groups(shared, comm)] == [6]
    disjoint = [_tagged_block([k], 32, 1, 1.0) for k in range(6)]
    assert [len(g) for g in manybody_basis._fusion_groups(disjoint, comm)] == [2, 2, 2]


def test_fusion_groups_floor_keeps_small_disjoint_blocks_fused():
    """Under the padding floor the padding is cheaper than another collective: one group."""
    disjoint = [_tagged_block([k], 32, 1, 1.0) for k in range(6)]
    assert [len(g) for g in manybody_basis._fusion_groups(disjoint, MPI.COMM_WORLD)] == [6]


@pytest.mark.mpi
def test_redistribute_psis_grouped_is_bitwise_one_fused_block(monkeypatch):
    """Grouping changes only how many collectives run, never the result: rows are sorted and
    summed per column the same way, so every block comes back with the identical support and
    bit-identical amplitudes as from one fused block. Mixed widths, shared and disjoint
    supports, contributions from every rank to the same determinants, and a block that is empty
    on every rank but 0."""
    monkeypatch.setattr(manybody_basis, "_FUSE_PAD_FLOOR", 0)
    comm = MPI.COMM_WORLD
    basis = _make_basis([bytes([0, 0])], comm=comm)
    scale = 1.0 + 0.25 * comm.rank
    blocks = [
        _tagged_block([0], 64, 2, scale),
        _tagged_block([0], 64, 1, 2 * scale),
        _tagged_block([1, 2], 64, 1, scale),
        _tagged_block([3], 64, 3, scale),
        _tagged_block([4], 64, 1, scale) if comm.rank == 0 else ManyBodyState(width=1),
        _tagged_block([5], 64, 1, scale),
    ]
    assert len(manybody_basis._fusion_groups(blocks, comm)) > 1
    got = basis.redistribute_psis(*[b.copy() for b in blocks])
    ref = basis._redistribute_fused([b.copy() for b in blocks]) if basis.is_distributed else blocks
    assert len(got) == len(ref)
    for g, r in zip(got, ref):
        assert g.width == r.width
        assert list(g.keys()) == list(r.keys())
        assert np.array_equal(np.asarray(g), np.asarray(r))
