r"""Single-particle density matrices of many-body states.

``rho_n[i, j] = <psi_n| c_j^dagger c_i |psi_n> = <chi_j|phi_i>`` with ``|phi_k> = c_k |psi_n>``.

Both factors live on the (N-1)-electron determinant ``d' = d - k``, so the only data movement
needed is to bring every ``(d', k, amplitude)`` triple to one rank. :func:`build_density_matrices`
does exactly that in one sparse all-to-all and finishes with a sparse product per rank; the
``phi_k`` are never materialised as states, so nothing is ever dense over the union of their
supports (the previous implementation fused them into one ``rows x n_orb`` block and ran out of
memory on large states). The entries are made and sent in rounds that fit in the memory that is free, and the
determinants are unpacked a few thousand at a time.

Both public functions are collective on ``basis.comm`` when the basis is distributed.

Conventions (verified against ``ManyBodyOperator`` by the tests): a determinant key is a byte
string, orbital ``i`` is bit ``7 - i % 8`` of byte ``i // 8``; ``c_k`` carries the sign
``(-1)^(number of occupied orbitals with index < k)``.
"""

from math import ceil

import numpy as np
import scipy.sparse as sp
from mpi4py import MPI

from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.mpi_comm import exchange_rows
from impurityModel.ed.node_memory import settle_memory_limit

#: The most a step of the report works with at once. More does not make it faster.
_MOST_WORK_BYTES = 256 * 1024**2

#: Determinants whose occupations are unpacked at a time: a byte for each spin orbital, eight where they are summed.
_ROWS_AT_ONCE = 1 << 11


def work_bytes(comm):
    """How much memory a step that can be cut into pieces may work with on each rank: a quarter of what it may take now,
    the same on all ranks. **Collective on** ``comm``, the communicator of the whole calculation."""
    return int(min(_MOST_WORK_BYTES, settle_memory_limit(comm).growth / 4))


def _as_block(psis):
    if isinstance(psis, ManyBodyState):
        return psis
    return ManyBodyState.from_states(list(psis))


def key_words(block, n_orb):
    """The determinants of a block, rows of ``uint64`` words. The first orbital is the highest bit of the first."""
    words = -(-n_orb // 64)
    return block.packed_keys(words).reshape(-1, words)


def occupied(words, n_orb):
    """Whether each spin orbital is occupied in each of the determinants ``words``: ``(rows, n_orb)`` zeros and ones."""
    as_bytes = np.ascontiguousarray(words.astype(">u8")).view(np.uint8).reshape(len(words), 8 * words.shape[1])
    return np.unpackbits(as_bytes, axis=1, count=n_orb)


def occupations_by_slices(words, n_orb):
    """``(slice, occupied(words[slice]))`` for :data:`_ROWS_AT_ONCE` determinants after the other."""
    for start in range(0, len(words), _ROWS_AT_ONCE):
        rows = slice(start, min(start + _ROWS_AT_ONCE, len(words)))
        yield rows, occupied(words[rows], n_orb)


def amplitudes(block):
    """The amplitudes of a block as they are stored, ``(rows, width)``; no copy."""
    amps = np.asarray(block)
    return amps[:, np.newaxis] if amps.ndim == 1 else amps


def _norm2(amps):
    return amps.real**2 + amps.imag**2


def _global_width(block, comm):
    """The block width, checked identical on every rank that owns rows (decided collectively)."""
    width = int(block.width)
    if comm is None or comm.size == 1:
        return width
    w_max = comm.allreduce(width, op=MPI.MAX)
    w_seen = comm.allreduce(width if len(block) else w_max, op=MPI.MIN)
    if w_seen != w_max:
        raise ValueError(f"ranks disagree on the number of states ({w_seen} vs {w_max})")
    return w_max


def _check_orbitals(orbitals, n_orb):
    orbitals = [int(o) for o in orbitals]
    if any(o < 0 or o >= n_orb for o in orbitals):
        raise ValueError(f"orbital index out of range [0, {n_orb}): {orbitals}")
    return orbitals


def occupations(basis, psis, orbitals=None):
    r"""``<psi_n| n_i |psi_n>`` for each state ``n`` and orbital ``i`` in ``orbitals`` (collective).

    Returns an array of shape ``(width, len(orbitals))``. No density matrix is built, and nothing but
    one ``Allreduce`` is communicated after the block is brought to its owner ranks.
    """
    n_orb = basis.num_spin_orbitals
    orbitals = _check_orbitals(range(n_orb) if orbitals is None else orbitals, n_orb)
    block = _as_block(psis)
    comm = basis.comm if basis.is_distributed else None
    width = _global_width(block, comm)
    if comm is not None:
        # A determinant's amplitude can be split across ranks (a freshly applied state); |a|^2 of a
        # split amplitude is not the sum of the |a_r|^2, so make every determinant whole first.
        block = basis.redistribute_block(block)
    occ, amps = np.zeros((width, len(orbitals))), amplitudes(block)
    for rows, bits in occupations_by_slices(key_words(block, n_orb), n_orb):
        occ += _norm2(amps[rows]).T @ bits[:, orbitals].astype(float)
    if comm is not None:
        comm.Allreduce(MPI.IN_PLACE, occ, op=MPI.SUM)
    return occ


def occupation_moments(basis, psis, orbitals):
    r"""``<psi_n|N|psi_n>`` and ``<psi_n|N^2|psi_n>`` for ``N = sum_{i in orbitals} n_i`` (collective).

    ``N`` is diagonal in the determinant basis, so ``<N^2>`` is the amplitude-weighted sum of the squared
    popcount over ``orbitals`` (not ``<N>**2``, and not the sum of the squared orbital occupations).
    Returns two arrays of shape ``(width,)``; one ``Allreduce`` is communicated.
    """
    n_orb = basis.num_spin_orbitals
    orbitals = _check_orbitals(orbitals, n_orb)
    block = _as_block(psis)
    comm = basis.comm if basis.is_distributed else None
    width = _global_width(block, comm)
    if comm is not None:
        block = basis.redistribute_block(block)
    out, amps = np.zeros((2, width)), amplitudes(block)
    for rows, bits in occupations_by_slices(key_words(block, n_orb), n_orb):
        count = bits[:, orbitals].sum(axis=1, dtype=float)
        out += np.stack([count, count**2]) @ _norm2(amps[rows])
    if comm is not None:
        comm.Allreduce(MPI.IN_PLACE, out, op=MPI.SUM)
    return out[0], out[1]


def _splitmix(h):
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> np.uint64(31))


def hash_words(words):
    """A hash of every row of ``uint64`` words, the same on every rank."""
    h = np.zeros(len(words), dtype=np.uint64)
    for column in words.T:
        h = _splitmix(h + column + np.uint64(0x9E3779B97F4A7C15))
    return h


def group_rows(words):
    """Group id (``0..n_groups-1``) of each row of a ``(n, words)`` uint64 array; equal rows share an id.

    The ids are in the order of the sorted rows. ``np.unique(words, axis=0)`` sorts the rows as opaque structured
    records, which measured at 12-18 s of a 24 s :func:`build_density_matrices` on the NiO 10-bath ground state.
    """
    n = len(words)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort(words.T[::-1])
    ordered = words[order]
    new = np.ones(n, dtype=bool)
    new[1:] = (ordered[1:] != ordered[:-1]).any(axis=1)
    group = np.empty(n, dtype=np.int64)
    group[order] = np.cumsum(new) - 1
    return group


def _entries_of(words, amps, bits, used, entry_hash, chosen):
    """The entries ``(d - k, k, amplitude, hash)`` of the determinants ``words`` for the orbitals ``k`` of ``used`` that
    are ``chosen``, ``(rows, len(used))``; none at all for ``None``."""
    if chosen is None:
        chosen = np.zeros((0, len(used)), dtype=bool)
        entry_hash = np.zeros((0, len(used)), dtype=np.uint64)
    row, k = np.nonzero(chosen)
    orb = used[k]
    keys = words[row]
    keys[np.arange(len(row)), orb // 64] ^= np.uint64(1) << (63 - orb % 64).astype(np.uint64)
    # (-1)^(occupied orbitals below k)
    odd = (np.bitwise_xor.accumulate(bits, axis=1) ^ bits)[row, orb]
    values = amps[row] * (1.0 - 2.0 * odd)[:, None]
    return keys, k.astype(np.int16), values, entry_hash[row, k]


def build_density_matrices(
    basis, psis, orbital_indices_left=None, orbital_indices_right=None, max_bytes=None, rounds=None
):
    r"""Single-particle density matrices ``rho[n, i, j] = <psi_n| c_{right_j}^dagger c_{left_i} |psi_n>``.

    Parameters
    ----------
    basis : Basis
    psis : ManyBodyState or list of ManyBodyState
        Rank-local states; a determinant's amplitude may be split across ranks (the pieces add).
    orbital_indices_left, orbital_indices_right : sequence of int, optional
        Each defaults independently to every spin-orbital. Any order, repeats allowed.
    max_bytes : int, optional
        Budget for the transient per-rank entry arrays of one round; the scatter is cut into
        hash-bucket rounds of the (N-1)-determinant so that a round fits. ``None``: :func:`work_bytes`.
    rounds : int, optional
        Force the number of rounds (tests); default is derived from ``max_bytes``.

    Returns
    -------
    ndarray of complex, shape ``(width, len(left), len(right))``, identical on every rank.
    """
    n_orb = basis.num_spin_orbitals
    left = _check_orbitals(range(n_orb) if orbital_indices_left is None else orbital_indices_left, n_orb)
    right = _check_orbitals(range(n_orb) if orbital_indices_right is None else orbital_indices_right, n_orb)
    block = _as_block(psis)
    comm = basis.comm if basis.is_distributed else None
    size = comm.size if comm is not None else 1
    width = _global_width(block, comm)

    used = sorted(set(left) | set(right))
    pos = {o: p for p, o in enumerate(used)}
    n_used = len(used)
    used_arr = np.asarray(used, dtype=np.int64)
    rho_used = np.zeros((width, n_used, n_used), dtype=complex)

    words = key_words(block, n_orb)
    amps = amplitudes(block)
    # The hash of d' = d - k is the hash of d minus k's weight: no key is built to route it.
    weights = np.random.default_rng(20261016).integers(0, 2**63, size=n_orb, dtype=np.uint64) * np.uint64(2) + 1
    row_hash = np.empty(len(words), dtype=np.uint64)
    n_entries = 0
    for rows, bits in occupations_by_slices(words, n_orb):
        row_hash[rows] = bits @ weights
        n_entries += int(np.count_nonzero(bits[:, used_arr]))

    if rounds is None:
        entry_bytes = 8 * words.shape[1] + 2 + 16 * width
        max_bytes = work_bytes(comm) if max_bytes is None else int(max_bytes)
        if comm is not None:
            n_entries = comm.allreduce(n_entries, op=MPI.MAX)
        # x4: the send copy, the received copy, the concatenation and the sparse assembly.
        rounds = max(1, ceil(4 * n_entries * entry_bytes / max(max_bytes, 1)))

    for r in range(int(rounds)):
        parts = [_entries_of(words[:0], amps[:0], np.zeros((0, n_orb), dtype=np.uint8), used_arr, row_hash[:0], None)]
        for rows, bits in occupations_by_slices(words, n_orb):
            entry_hash = _splitmix(row_hash[rows, None] - weights[used_arr])
            bits_now = bits[:, used_arr] & ((entry_hash >> np.uint64(32)) % np.uint64(rounds) == r)
            parts.append(_entries_of(words[rows], amps[rows], bits, used_arr, entry_hash, bits_now))
        keys, ks, values, hashes = (np.concatenate(arrays) for arrays in zip(*parts))
        del parts
        if comm is not None:
            dest = (hashes % np.uint64(size)).astype(np.int64)
            order = np.argsort(dest, kind="stable")
            counts = np.bincount(dest, minlength=size)
            keys, ks, values = keys[order], ks[order], values[order]
            keys, ks, values = exchange_rows(comm, counts, keys, ks, values)
        if len(ks) == 0:
            continue
        group = group_rows(keys)
        n_groups = int(group.max()) + 1
        for n in range(width):
            # COO -> CSR sums duplicate (group, orbital) pairs: split rows of one determinant add.
            a = sp.coo_matrix((values[:, n], (group, ks)), shape=(n_groups, n_used)).tocsr()
            rho_used[n] += (a.T @ a.conj()).toarray()

    if comm is not None:
        comm.Allreduce(MPI.IN_PLACE, rho_used, op=MPI.SUM)

    li = np.asarray([pos[o] for o in left], dtype=np.int64)
    ri = np.asarray([pos[o] for o in right], dtype=np.int64)
    return rho_used[:, li][:, :, ri]
