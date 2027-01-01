"""``density_matrices``: the scatter kernel against the pre-redesign implementation (the oracle).

The oracle fuses the ``c_k|psi>`` into one dense block and is only usable on small states; the new
kernel must reproduce it exactly -- including off-diagonals, which are where the fermionic sign and
the bit order live -- for square and rectangular requests, split amplitudes, and a forced
multi-round scatter.
"""

import itertools

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import density_matrices, node_memory
from impurityModel.ed.density_matrices import build_density_matrices, group_rows, occupation_moments, occupations
from impurityModel.ed.ManyBodyUtils import ManyBodyState, SlaterDeterminant
from impurityModel.ed.mpi_comm import graph_alltoall_block
from impurityModel.ed.node_memory import MemoryLimit
from impurityModel.test.support.memory import in_a_fresh_process, resident_peak
from impurityModel.test.support.reference_density_matrices import reference_density_matrices

N_ORB = 11  # two bytes: signs and bit order across a byte boundary


class _FakeBasis:
    def __init__(self, comm, n_orb=N_ORB):
        self.comm = comm
        self.is_distributed = comm is not None and comm.size > 1
        self.num_spin_orbitals = n_orb
        self.n_bytes = (n_orb + 7) // 8

    def redistribute_block(self, block):
        return graph_alltoall_block(block, self.n_bytes, self.comm) if self.is_distributed else block

    def redistribute_psis(self, *blocks):
        if not self.is_distributed:
            return list(blocks)
        combined = self.redistribute_block(ManyBodyState.from_states([c for b in blocks for c in b.to_states()]))
        out, off = [], 0
        for b in blocks:
            sub = combined.select(list(range(off, off + b.width)))
            sub.prune_rows(0.0)
            out.append(sub)
            off += b.width
        return out


def _det(occupied, n_orb=N_ORB):
    nbytes = (n_orb + 7) // 8
    b = bytearray(nbytes)
    for i in occupied:
        b[i // 8] |= 1 << (7 - i % 8)
    return SlaterDeterminant.from_bytes(bytes(b))


def _global_states(width, seed=3, n_dets=40, n_el=4):
    rng = np.random.default_rng(seed)
    dets = list(itertools.combinations(range(N_ORB), n_el))
    pick = rng.choice(len(dets), size=n_dets, replace=False)
    amps = rng.standard_normal((n_dets, width)) + 1j * rng.standard_normal((n_dets, width))
    return [dets[p] for p in pick], amps


def _local_states(comm, width, mode):
    dets, amps = _global_states(width)
    states = []
    for n in range(width):
        d = {}
        for i, occ in enumerate(dets):
            if mode == "owned" and i % comm.size != comm.rank:
                continue
            a = amps[i, n] / (comm.size if mode == "split" else 1)
            d[_det(occ)] = a
        states.append(ManyBodyState(d))
    return states


@pytest.mark.mpi
@pytest.mark.parametrize("mode", ["owned", "split"])
@pytest.mark.parametrize("width", [1, 3])
@pytest.mark.parametrize(
    "left,right",
    [(None, None), ([0, 3, 9], [0, 3, 9]), ([1, 8, 2], [10, 0, 9, 8]), ([5, 5, 2], None)],
)
@pytest.mark.parametrize("rounds", [None, 1, 5, 400])  # 400: most rounds are empty on some rank
def test_matches_the_reference(mode, width, left, right, rounds):
    comm = MPI.COMM_WORLD
    basis = _FakeBasis(comm)
    psis = _local_states(comm, width, mode)
    want = reference_density_matrices(basis, psis, left, right)
    got = build_density_matrices(basis, psis, left, right, rounds=rounds)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=1e-12)


@pytest.mark.mpi
def test_is_a_density_matrix():
    comm = MPI.COMM_WORLD
    basis = _FakeBasis(comm)
    rho = build_density_matrices(basis, _local_states(comm, 2, "owned"))
    for r in rho:
        np.testing.assert_allclose(r, r.conj().T, atol=1e-12)
    # Each state has 4 electrons per determinant, so trace(rho_n) = <N> = 4 <psi|psi>.
    _dets, amps = _global_states(2)
    np.testing.assert_allclose([np.trace(r).real for r in rho], 4 * (abs(amps) ** 2).sum(axis=0), atol=1e-10)


@pytest.mark.mpi
@pytest.mark.parametrize("mode", ["owned", "split"])
def test_occupations_are_the_diagonal(mode):
    comm = MPI.COMM_WORLD
    basis = _FakeBasis(comm)
    psis = _local_states(comm, 3, mode)
    want = np.real(np.diagonal(reference_density_matrices(basis, psis), axis1=1, axis2=2))
    np.testing.assert_allclose(occupations(basis, psis), want, atol=1e-12)
    np.testing.assert_allclose(occupations(basis, psis, [7, 1]), want[:, [7, 1]], atol=1e-12)


@pytest.mark.mpi
def test_accepts_a_block_and_an_empty_rank():
    comm = MPI.COMM_WORLD
    basis = _FakeBasis(comm)
    # The oracle cannot take an empty rank (its width-0 placeholders deadlock), so the same global
    # state is given to it split over all ranks and to the kernel held entirely by rank 0.
    want = reference_density_matrices(basis, _local_states(comm, 2, "split"))
    dets, amps = _global_states(2)
    psis = [ManyBodyState(width=1) for _ in range(2)]
    if comm.rank == 0:
        psis = [ManyBodyState({_det(o): amps[i, n] for i, o in enumerate(dets)}) for n in range(2)]
    got = build_density_matrices(basis, ManyBodyState.from_states(psis))
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_counting_orbitals_above_gives_the_same_rho():
    """(-1)^(occupied above k) differs from (-1)^(occupied below k) by (-1)^(N-1) per determinant;
    rho multiplies two such signs from the same N-electron sector, so the factor cancels."""
    basis = _FakeBasis(None)
    psis = _local_states(MPI.COMM_SELF, 1, "owned")
    ref = reference_density_matrices(basis, psis)
    dets, amps = _global_states(1)
    # Direct evaluation with the "above" convention.
    rho = np.zeros((N_ORB, N_ORB), dtype=complex)
    phis = {}
    for occ, a in zip(dets, amps[:, 0]):
        for k in occ:
            s = (-1) ** sum(1 for o in occ if o > k)
            phis.setdefault(tuple(o for o in occ if o != k), {})[k] = s * a
    for g in phis.values():
        for i, ai in g.items():
            for j, aj in g.items():
                rho[i, j] += ai * np.conj(aj)
    np.testing.assert_allclose(rho, ref[0], atol=1e-12)


@pytest.mark.mpi
@pytest.mark.parametrize("mode", ["owned", "split"])
def test_occupation_moments_are_the_first_two_moments_of_the_subset_popcount(mode):
    """<N^2> is not <N>^2: determinants with different counts in the subset make the variance non-zero."""
    comm = MPI.COMM_WORLD
    basis = _FakeBasis(comm)
    subset = [0, 2, 3, 9]
    psis = _local_states(comm, 3, mode)
    dets, amps = _global_states(3)
    count = np.array([sum(o in subset for o in d) for d in dets], dtype=float)
    w = abs(amps) ** 2
    n1, n2 = occupation_moments(basis, psis, subset)
    np.testing.assert_allclose(n1, count @ w, atol=1e-12)
    np.testing.assert_allclose(n2, count**2 @ w, atol=1e-12)
    assert (n2 - n1**2 / w.sum(axis=0)).min() > 1e-3  # the fixture really spreads the count
    # the orbital-resolved occupations sum to the same <N>
    np.testing.assert_allclose(occupations(basis, psis, subset).sum(axis=1), n1, atol=1e-12)


@pytest.mark.parametrize("words", [1, 2, 3])
def test_group_rows_is_the_partition_of_equal_rows(words):
    """Equal rows share an id and different rows never do. Some differ only in their last bit, some in their first."""
    rng = np.random.default_rng(words)
    base = rng.integers(0, 2**64, size=(40, words), dtype=np.uint64)
    base[1::4] = base[2::4] = base[0::4]
    base[1::4, words - 1] ^= np.uint64(1)
    base[2::4, 0] ^= np.uint64(1 << 63)
    rows = base[rng.integers(0, len(base), 500)]
    group = group_rows(rows)
    _, expected = np.unique(rows, axis=0, return_inverse=True)
    np.testing.assert_array_equal(group, np.asarray(expected).reshape(-1))  # both in the order of the sorted rows


def test_group_rows_of_no_rows_is_empty():
    assert group_rows(np.zeros((0, 3), dtype=np.uint64)).shape == (0,)


def _many_determinants(n_dets, width, n_orb=100, n_el=40):
    """``n_dets`` determinants with random amplitudes, on one rank."""
    rng = np.random.default_rng(5)
    chosen = np.argsort(rng.random((n_dets, n_orb)), axis=1)[:, :n_el]
    bits = np.zeros((n_dets, 128), dtype=np.uint8)
    np.put_along_axis(bits, chosen, 1, axis=1)
    keys = [SlaterDeterminant.from_bytes(row.tobytes()) for row in np.packbits(bits, axis=1)]
    block = ManyBodyState.from_keys(keys)
    amps = rng.standard_normal((n_dets, width)) + 1j * rng.standard_normal((n_dets, width))
    return _FakeBasis(None, n_orb), ManyBodyState.from_keys_and_amps(block, amps)


def test_occupied_reads_the_determinants_as_they_are():
    _basis, block = _many_determinants(50, 1)
    bits = density_matrices.occupied(density_matrices.key_words(block, 100), 100)
    for row, det in zip(bits, block.keys()):
        as_bytes = bytes(det.to_bytearray())
        assert row.tolist() == [as_bytes[i // 8] >> (7 - i % 8) & 1 for i in range(100)]


def test_the_determinants_may_be_unpacked_a_few_at_a_time(monkeypatch):
    basis = _FakeBasis(None)
    dets, amps = _global_states(3, n_dets=200)  # of 330: most of them are one hop from many others
    block = ManyBodyState.from_states([ManyBodyState({_det(d): a for d, a in zip(dets, column)}) for column in amps.T])

    def measured(rounds):
        rho = build_density_matrices(basis, block, rounds=rounds)
        return rho, occupations(basis, block), occupation_moments(basis, block, [1, 10])

    everything = measured(1)
    monkeypatch.setattr(density_matrices, "_ROWS_AT_ONCE", 7)
    for whole, pieces in zip(everything, measured(5)):
        np.testing.assert_allclose(pieces, whole, atol=1e-10)


def _density_matrix_peaks(rooms):
    """What building them takes at most, for each size of the room there is for it."""
    basis, block = _many_determinants(20_000, 4)
    build_density_matrices(basis, block)  # the libraries take their own memory once
    peaks = []
    for room in rooms:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                density_matrices, "settle_memory_limit", lambda comm, room=room: MemoryLimit(0, growth=4 * room)
            )
            peaks.append(resident_peak(lambda: build_density_matrices(basis, block))[1])
    return peaks


def test_the_density_matrices_take_no_more_memory_than_there_is():
    """They took up to 31 kB for a determinant, where the solve before them needs 2 kB. In a container of 1 GiB that
    killed a NiO calculation after its ground state was found."""
    rooms = [8 * 2**20, 64 * 2**20]
    taken = in_a_fresh_process(_density_matrix_peaks, rooms)
    for room, peak in zip(rooms, taken):
        assert peak < 1.5 * room + 12 * 2**20
    assert taken[0] < 0.5 * taken[1]


@pytest.mark.mpi
def test_every_rank_works_with_the_same_amount_of_memory(monkeypatch):
    """The number of rounds, each of them collective, depends on it."""
    comm = MPI.COMM_WORLD
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: (1 + comm.rank) * 2**24 * comm.size)
    monkeypatch.setenv("MEMORY_FRACTION", "0.5")
    found = comm.allgather(density_matrices.work_bytes(comm))
    assert len(set(found)) == 1 and 0 < found[0] <= 2**24 // 8 * comm.size
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 2**50)
    assert density_matrices.work_bytes(comm) == 256 * 2**20
