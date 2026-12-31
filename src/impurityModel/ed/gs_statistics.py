"""Ground-state configuration / determinant statistics.

This module owns the *occupation-weight* statistics of the (thermal) ground state:
how the weight of the many-body wavefunction is distributed over impurity / valence /
conduction configurations and over individual Slater determinants, plus a handful of
derived diagnostics (charge fluctuations, participation ratio / entropy, natural-orbital
occupations).

The density-matrix-based expectation values (``<N>``, ``<Lz>``, ``<L.S>``, ``<S^2>`` ...)
live in :mod:`impurityModel.ed.observables`; this module is complementary. Every rank makes one pass over its own
rows of the eigenstates and only small partial results are gathered on rank 0, never a state.
"""

import json
from collections import defaultdict
from math import comb

import numpy as np
from mpi4py import MPI

from impurityModel.ed.degeneracy import degenerate_groups
from impurityModel.ed.density_matrices import (
    amplitudes,
    hash_words,
    key_words,
    occupations_by_slices,
    occupied,
    work_bytes,
)
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.mpi_comm import exchange_rows
from impurityModel.ed.utils import format_index_ranges


def _boltzmann_weights(es, tau):
    """Normalised Boltzmann weights ``w_n = exp(-(E_n - E0)/tau) / Z``."""
    es = np.asarray(es, dtype=float)
    if es.size == 0:
        return es
    weights = np.exp(-(es - np.min(es)) / tau)
    return weights / np.sum(weights)


def _sorted_weight_rows(weight_map, total, weight_cutoff):
    """Turn ``{config: weight}`` into weight-sorted rows with fraction + cumulative.

    Rows with ``fraction < weight_cutoff`` are collapsed into a single ``remaining``
    row carrying the summed weight and the number of configurations it represents.
    """
    rows = []
    cumulative = 0.0
    remaining_weight = 0.0
    remaining_count = 0
    for config, weight in sorted(weight_map.items(), key=lambda kv: kv[1], reverse=True):
        fraction = weight / total if total > 0 else 0.0
        if fraction < weight_cutoff:
            remaining_weight += weight
            remaining_count += 1
            continue
        cumulative += fraction
        rows.append(
            {
                "config": tuple(int(n) for n in config),
                "weight": float(weight),
                "fraction": float(fraction),
                "cumulative": float(cumulative),
            }
        )
    remaining = None
    if remaining_count > 0:
        remaining = {
            "weight": float(remaining_weight),
            "fraction": float(remaining_weight / total) if total > 0 else 0.0,
            "count": int(remaining_count),
        }
    return rows, remaining


def _marginal(thermal_config, axis):
    """Marginal distribution + mean/variance of one occupation channel.

    ``axis`` selects the channel: 0 = impurity, 1 = valence, 2 = conduction.
    """
    dist = defaultdict(float)
    total = 0.0
    for config, weight in thermal_config.items():
        dist[int(config[axis])] += weight
        total += weight
    if total > 0:
        for n in dist:
            dist[n] /= total
    mean = sum(n * p for n, p in dist.items())
    variance = sum(n * n * p for n, p in dist.items()) - mean * mean
    return {
        "distribution": [(int(n), float(dist[n])) for n in sorted(dist)],
        "mean": float(mean),
        "variance": float(variance),
    }


def _excitation_order_distribution(thermal_config, n_valence_orbitals):
    """Thermal weight per total bath-excitation order ``k = (valence holes) + (conduction electrons)``.

    Shows whether the largest order the ground state reached carries real weight or only the last
    determinants CIPSI admitted. ``thermal_config`` keys are ``(n_imp, n_val, n_con)``.
    """
    dist = defaultdict(float)
    total = 0.0
    for (_n_imp, n_val, n_con), weight in thermal_config.items():
        dist[int(n_valence_orbitals - n_val + n_con)] += weight
        total += weight
    if total > 0:
        for k in dist:
            dist[k] /= total
    return [(int(k), float(dist[k])) for k in sorted(dist)]


def _participation(weight_map, total):
    """Effective number of entries ``1/Σ p²`` and Shannon entropy ``-Σ p ln p``."""
    if total <= 0:
        return {"effective_number": 0.0, "entropy": 0.0}
    probs = np.array([w / total for w in weight_map.values()], dtype=float)
    probs = probs[probs > 0]
    inv_participation = float(1.0 / np.sum(probs**2)) if probs.size else 0.0
    entropy = float(-np.sum(probs * np.log(probs))) if probs.size else 0.0
    return {"effective_number": inv_participation, "entropy": entropy}


def _local_partials(basis, psis, weights, top_k):
    """This rank's part of the statistics of the states ``psis``, whose determinants it owns.

    Returns the weight of every configuration ``(n_imp, n_val, n_con)`` in each state and in the thermal average, the
    thermal weight of every determinant, and for the ``top_k`` heaviest ``(weight, (configuration, occupied impurity,
    valence and conduction orbitals))``.
    """
    n_orb = basis.num_spin_orbitals
    channels = [
        np.asarray(indices, dtype=np.int64)
        for indices in (
            basis.impurity_spin_orbital_indices,
            basis.valence_spin_orbital_indices,
            basis.conduction_spin_orbital_indices,
        )
    ]
    words, amps = key_words(psis, n_orb), amplitudes(psis)
    per_config = {}  # configuration -> its weight in each state
    det_weights = np.empty(len(words))
    for rows, bits in occupations_by_slices(words, n_orb):
        counts = np.stack([bits[:, orbitals].sum(axis=1, dtype=np.int64) for orbitals in channels], axis=1)
        found, which = np.unique(counts @ [(n_orb + 1) ** 2, n_orb + 1, 1], return_inverse=True)
        populations = amps[rows].real ** 2 + amps[rows].imag ** 2
        sums = np.zeros((len(found), psis.width))
        np.add.at(sums, which, populations)
        for code, part in zip(found.tolist(), sums):
            config = (code // (n_orb + 1) ** 2, code // (n_orb + 1) % (n_orb + 1), code % (n_orb + 1))
            per_config[config] = per_config.get(config, 0.0) + part
        det_weights[rows] = populations @ weights
    state_configs = [{config: float(part[n]) for config, part in per_config.items()} for n in range(psis.width)]
    thermal_config = {config: float(part @ weights) for config, part in per_config.items()}

    top = np.argsort(-det_weights, kind="stable")[:top_k]
    heaviest = []
    for weight, bits in zip(det_weights[top].tolist(), occupied(words[top], n_orb)):
        filled = [[int(orb) for orb in orbitals if bits[orb]] for orbitals in channels]
        heaviest.append((weight, (tuple(map(len, filled)), *filled)))
    return state_configs, thermal_config, det_weights, heaviest


def gs_statistics_partials(basis, psis, es, tau, top_k=10):
    """One member's occupation statistics before they are assembled: small partial results, merged on rank 0.

    Collective. Computed with the Boltzmann weights of *this* ``es`` (so for one charge-sector member, the
    member-normalised weights); :func:`assemble_gs_statistics` rescales members onto the weights of their union.
    ``top_k`` is the number of determinants kept. Returns the partials on rank 0 and ``None`` on the other ranks of
    a distributed basis.
    """
    if not isinstance(psis, ManyBodyState):
        psis = ManyBodyState.from_states(list(psis))
    weights = _boltzmann_weights(es, tau)
    state_configs, thermal_config, lw, local_top = _local_partials(basis, psis, weights, top_k)

    # Determinant participation/entropy from scalar partials. Each determinant is owned
    # by a single rank, so summing these scalars across ranks is exact.
    local_sum_w = float(lw.sum())
    local_sum_w2 = float(np.sum(lw**2))
    local_sum_wlogw = float(np.sum(lw * np.log(lw))) if lw.size else 0.0
    local_n_dets = len(lw)

    if basis.is_distributed:
        comm = basis.comm
        gathered_state_configs = comm.gather(state_configs, root=0)
        gathered_thermal = comm.gather(thermal_config, root=0)
        gathered_top = comm.gather(local_top, root=0)
        sum_w = comm.reduce(local_sum_w, root=0)
        sum_w2 = comm.reduce(local_sum_w2, root=0)
        sum_wlogw = comm.reduce(local_sum_wlogw, root=0)
        n_dets = comm.reduce(local_n_dets, root=0)
        if comm.rank != 0:
            return None
        merged_state_configs = [defaultdict(float) for _ in state_configs]
        for rank_configs in gathered_state_configs:
            for n, c in enumerate(rank_configs):
                for cfg, w in c.items():
                    merged_state_configs[n][cfg] += w
        merged_thermal = defaultdict(float)
        for d in gathered_thermal:
            for cfg, w in d.items():
                merged_thermal[cfg] += w
        top_candidates = [item for sub in gathered_top for item in sub]
    else:
        merged_state_configs = state_configs
        merged_thermal = thermal_config
        top_candidates = local_top
        sum_w, sum_w2, sum_wlogw, n_dets = local_sum_w, local_sum_w2, local_sum_wlogw, local_n_dets
    return {
        "thermal_config": merged_thermal,
        "state_configs": merged_state_configs,
        "top_candidates": top_candidates,
        "sum_w": sum_w,
        "sum_w2": sum_w2,
        "sum_wlogw": sum_wlogw,
        "n_dets": n_dets,
    }


def channel_indices_of(basis):
    """The impurity / valence / conduction spin-orbital index lists a statistics dict records."""
    return {
        "impurity": [int(i) for i in basis.impurity_spin_orbital_indices],
        "valence": [int(i) for i in basis.valence_spin_orbital_indices],
        "conduction": [int(i) for i in basis.conduction_spin_orbital_indices],
    }


def assemble_gs_statistics(
    partials,
    scales,
    es,
    tau,
    thermal_rho,
    impurity_indices,
    channel_indices,
    order=None,
    top_k=10,
    weight_cutoff=1e-3,
):
    """Statistics dict (rank 0) from members' :func:`gs_statistics_partials`; no collective, no states.

    ``partials[k]`` was computed with member ``k``'s own normalised weights and ``scales[k]`` is that member's
    share of the union's thermal weight, so the union's partials are the scaled sums: configuration weights add,
    determinants are owner-disjoint across members (different ``N``), ``sum_w`` scales by ``c``, ``sum_w2`` by
    ``c**2`` and ``sum_wlogw`` by ``c (S + ln c * sum_w)``. A scale of exactly 1 (one member) multiplies nothing.

    ``es`` are the union's energies *sorted ascending* and ``order`` the permutation from the members' concatenated
    states to that order (``None``: the concatenation is already in order), which the per-state rows follow.
    ``thermal_rho`` is the thermal single-particle density matrix, replicated, and ``impurity_indices`` the impurity
    spin-orbitals in it. ``top_k`` rows are kept in the per-state and determinant tables; configurations below the
    weight ``weight_cutoff`` are summed into a ``remaining`` row. The dict is JSON-serialisable
    (:func:`save_gs_statistics`).
    """
    if len(partials) == 1 and scales[0] == 1.0:
        merged = partials[0]
        thermal, state_configs = merged["thermal_config"], merged["state_configs"]
        top_candidates = merged["top_candidates"]
        sum_w, sum_w2, sum_wlogw, n_dets = merged["sum_w"], merged["sum_w2"], merged["sum_wlogw"], merged["n_dets"]
    else:
        thermal = defaultdict(float)
        state_configs, top_candidates = [], []
        sum_w = sum_w2 = sum_wlogw = 0.0
        n_dets = 0
        for part, c in zip(partials, scales):
            for cfg, w in part["thermal_config"].items():
                thermal[cfg] += c * w
            state_configs.extend(part["state_configs"])
            top_candidates.extend((c * w, info) for w, info in part["top_candidates"])
            sum_w += c * part["sum_w"]
            sum_w2 += c * c * part["sum_w2"]
            if c > 0.0:
                sum_wlogw += c * (part["sum_wlogw"] + np.log(c) * part["sum_w"])
            n_dets += part["n_dets"]
    if order is not None:
        state_configs = [state_configs[k] for k in order]
    return _assemble_stats(
        thermal,
        state_configs,
        top_candidates,
        sum_w,
        sum_w2,
        sum_wlogw,
        n_dets,
        es,
        _boltzmann_weights(es, tau),
        tau,
        thermal_rho,
        impurity_indices,
        top_k,
        weight_cutoff,
        channel_indices=channel_indices,
    )


def _det_participation(sum_w, sum_w2, sum_wlogw):
    """Determinant effective-number / entropy from global scalar partials.

    With ``p = w / T`` and ``T = sum_w``:  ``1/Σ p² = T²/Σ w²`` and
    ``-Σ p ln p = -(Σ w ln w)/T + ln T``.
    """
    if sum_w <= 0:
        return {"effective_number": 0.0, "entropy": 0.0}
    return {
        "effective_number": float(sum_w**2 / sum_w2) if sum_w2 > 0 else 0.0,
        "entropy": float(-sum_wlogw / sum_w + np.log(sum_w)),
    }


def _assemble_stats(
    thermal_config,
    state_configs,
    top_candidates,
    sum_w,
    sum_w2,
    sum_wlogw,
    n_dets,
    es,
    weights,
    tau,
    thermal_rho,
    impurity_indices,
    top_k,
    weight_cutoff,
    channel_indices=None,
):
    """Build the final statistics dict from the merged (global) partial results."""
    config_total = sum(thermal_config.values())
    thermal_rows, thermal_remaining = _sorted_weight_rows(thermal_config, config_total, weight_cutoff)

    per_state = []
    es_arr = np.asarray(es, dtype=float)
    e0 = float(np.min(es_arr)) if es_arr.size else 0.0
    for n, configs in enumerate(state_configs):
        state_total = sum(configs.values())
        rows = []
        cumulative = 0.0
        for config, weight in sorted(configs.items(), key=lambda kv: kv[1], reverse=True)[:top_k]:
            fraction = weight / state_total if state_total > 0 else 0.0
            cumulative += fraction
            rows.append(
                {
                    "config": tuple(int(x) for x in config),
                    "weight": float(weight),
                    "fraction": float(fraction),
                    "cumulative": float(cumulative),
                }
            )
        per_state.append(
            {
                "energy_rel": float(es_arr[n] - e0),
                "boltzmann_weight": float(weights[n]),
                "rows": rows,
            }
        )

    marginals = {
        "impurity": _marginal(thermal_config, 0),
        "valence": _marginal(thermal_config, 1),
        "conduction": _marginal(thermal_config, 2),
    }

    excitation_order = (
        _excitation_order_distribution(thermal_config, len(channel_indices["valence"]))
        if channel_indices is not None
        else None
    )

    participation = {
        "configurations": _participation(thermal_config, config_total),
        "determinants": _det_participation(sum_w, sum_w2, sum_wlogw),
    }

    imp_block = np.asarray(thermal_rho)[np.ix_(impurity_indices, impurity_indices)]
    nat_eigvals, nat_eigvecs = np.linalg.eigh(imp_block)
    order = np.argsort(np.real(nat_eigvals))[::-1]
    nat_occ = np.real(nat_eigvals)[order]
    nat_vecs = nat_eigvecs[:, order]  # column k = natural orbital k, in impurity_indices order
    # One-body entanglement entropy of the free-fermion state with these occupations:
    # S_1b = -sum_k [n ln n + (1-n) ln(1-n)]. Zero iff every occupation is 0 or 1.
    n_clip = np.clip(nat_occ, 1e-12, 1 - 1e-12)
    one_body_entropy = float(-np.sum(n_clip * np.log(n_clip) + (1 - n_clip) * np.log(1 - n_clip)))

    top_dets = []
    for weight, info in sorted(top_candidates, key=lambda kv: kv[0], reverse=True)[:top_k]:
        config, imp_occ, val_occ, con_occ = info
        top_dets.append(
            {
                "config": tuple(int(x) for x in config),
                "weight": float(weight),
                "fraction": float(weight / sum_w) if sum_w > 0 else 0.0,
                "impurity_occupied": list(imp_occ),
                "valence_occupied": list(val_occ),
                "conduction_occupied": list(con_occ),
            }
        )

    return {
        "tau": float(tau),
        "num_determinants": int(n_dets),
        "thermal_config_weights": {"rows": thermal_rows, "remaining": thermal_remaining},
        "per_state": per_state,
        "marginals": marginals,
        "excitation_order": excitation_order,
        "participation": participation,
        "natural_orbital_occupations": [float(x) for x in nat_occ],
        "natural_orbital_vectors": nat_vecs,
        "natural_orbital_basis": [int(i) for i in impurity_indices],
        "one_body_entropy": one_body_entropy,
        "top_determinants": top_dets,
        "channel_indices": channel_indices,
    }


def _impurity_configurations(words, imp_idx, n_orb):
    """The electron count of the impurity in each determinant of ``words``, and which of the configurations with that
    count it has: the colex rank ``sum_i C(p_i, i + 1)`` of the ascending positions ``p_i`` of its electrons, a number
    below ``C(n_imp, count)``."""
    n_imp = len(imp_idx)
    ranks = np.array([[comb(p, i + 1) for i in range(n_imp)] for p in range(n_imp)], dtype=np.int64)
    count = np.empty(len(words), dtype=np.int16)
    which = np.empty(len(words), dtype=np.int64)
    for rows, bits in occupations_by_slices(words, n_orb):
        here = bits[:, imp_idx].astype(np.int64)
        count[rows] = here.sum(axis=1)
        below = np.cumsum(here, axis=1) - here
        which[rows] = (here * ranks[np.arange(n_imp), below]).sum(axis=1)
    return count, which


def _rdm_block_bytes(impurity_counts, n_imp, width):
    """Bytes the dense RDM blocks need for the given impurity electron counts."""
    return sum(comb(n_imp, n_e) ** 2 for n_e in impurity_counts) * 16 * max(width, 1)


def _impurity_counts(words, imp_idx, n_orb):
    """The electron counts of the impurity that occur in the determinants ``words``."""
    slices = occupations_by_slices(words, n_orb)
    return set().union(*(np.unique(bits[:, imp_idx].sum(axis=1)).tolist() for _rows, bits in slices))


def _all_of(comm, found):
    """The union over the ranks of the set ``found``. Collective."""
    return found if comm is None else set().union(*comm.allgather(found))


def _in_some_state(amps):
    """Whether a determinant has an amplitude in any of the states."""
    return np.concatenate(
        [np.any(amps[lo : lo + (1 << 16)] != 0, axis=1) for lo in range(0, len(amps), 1 << 16)] or [np.zeros(0, bool)]
    )


def compute_impurity_rdm(basis, psis, max_bytes=256 * 1024**2, states_at_once=None):
    r"""Many-body impurity reduced density matrices :math:`\rho_\mathrm{imp} =
    \mathrm{Tr}_\mathrm{bath}|\psi_n\rangle\langle\psi_n|`, one per eigenstate.

    Each :math:`\rho_\mathrm{imp}` is block-diagonal in the impurity electron count
    :math:`N_\mathrm{imp}` (the eigenstates have definite total ``N`` and the bath count
    is fixed within a bath configuration), so only the observed ``N`` blocks are built,
    each of dimension :math:`\binom{n_\mathrm{imp}}{N}` with impurity configurations
    indexed by their colex combination rank (:func:`_impurity_configurations`).

    Distributed evaluation (collective): each rank splits its local determinants into an
    impurity configuration and a bath configuration, whose hash says which rank gets all that
    share it (:func:`~impurityModel.ed.mpi_comm.exchange_rows`). The per-group outer products are accumulated there
    and the small blocks are ``Allreduce``-d. No state-vector gather. The states follow a few at a time, as many as
    there is memory for (:func:`~impurityModel.ed.density_matrices.work_bytes`).

    Parameters
    ----------
    basis : Basis
        Provides ``num_spin_orbitals``, ``impurity_spin_orbital_indices``, ``comm``,
        ``is_distributed``. The ``psis`` must be redistributed onto this basis (each
        determinant owned by exactly one rank).
    psis : ManyBodyState or list of ManyBodyState
        Rank-local eigenstates, one column/element per state.
    max_bytes : int, optional
        Memory guard: if the dense blocks for all states would exceed this, return
        ``None`` instead (e.g. a half-filled f shell with a wide occupation window).
    states_at_once : int, optional
        How many states are sent at a time (tests); by default as many as there is memory for.

    Returns
    -------
    state_blocks : list of dict or None
        ``state_blocks[n][N]`` is the :math:`N_\mathrm{imp}=N` block of state ``n``'s
        impurity RDM (identical on every rank), or ``None`` if the memory guard tripped.
    """
    if not isinstance(psis, ManyBodyState):
        psis = ManyBodyState.from_states(list(psis))
    width = psis.width
    n_orb = basis.num_spin_orbitals
    imp_idx = sorted(basis.impurity_spin_orbital_indices)
    n_imp = len(imp_idx)
    comm = basis.comm if basis.is_distributed and basis.comm.size > 1 else None

    # The blocks may be too large, which is known before anything large is built. The bound over every impurity count
    # needs no pass over the determinants; only where it is exceeded do the counts that occur have to be found.
    # Both decide by `guard_width`, not by this rank's `width`: a decision that differs between ranks is a deadlock.
    guard_width = width if comm is None else comm.allreduce(width, op=MPI.MAX)

    def too_large(counts):
        return _rdm_block_bytes(counts, n_imp, guard_width) > max_bytes

    words, amps = key_words(psis, n_orb), amplitudes(psis)
    keep = np.flatnonzero(_in_some_state(amps))
    if too_large(range(n_imp + 1)) and too_large(_all_of(comm, _impurity_counts(words[keep], imp_idx, n_orb))):
        return None
    n_e, m = _impurity_configurations(words[keep], imp_idx, n_orb)
    observed = _all_of(comm, set(np.unique(n_e).tolist()))

    # Every determinant goes to the rank that its bath configuration belongs to; its amplitudes follow, some states at
    # a time. `keep` is in the order in which they are sent.
    bath = words[keep]
    for orb in imp_idx:
        bath[:, orb // 64] &= ~(np.uint64(1) << np.uint64(63 - orb % 64))
    counts = None
    if comm is not None:
        dest = (hash_words(bath) % np.uint64(comm.size)).astype(np.int64)
        order = np.argsort(dest, kind="stable")
        counts = np.bincount(dest, minlength=comm.size)
        keep = keep[order]
        bath, n_e, m = exchange_rows(comm, counts, bath[order], n_e[order], m[order])

    # The determinants of one bath configuration and impurity count are a run of the sorted ones.
    order = np.lexsort((m, n_e, *bath.T))
    bath, n_e, m = bath[order], n_e[order], m[order]
    starts = np.ones(len(order), dtype=bool)
    starts[1:] = (bath[1:] != bath[:-1]).any(axis=1) | (n_e[1:] != n_e[:-1])
    if np.any(~starts[1:] & (m[1:] == m[:-1])):
        # Each determinant is owned by one rank. Adding to repeated indices would lose a term.
        raise AssertionError("duplicate impurity configuration within one bath group; RDM would drop a term")
    del bath
    begin = np.flatnonzero(starts)
    runs = list(zip(begin.tolist(), np.append(begin[1:], len(order)).tolist())) if len(order) else []

    blocks = {count: np.zeros((width, comb(n_imp, count), comb(n_imp, count)), dtype=complex) for count in observed}
    if states_at_once is None:
        most_rows = max(len(keep), len(order))
        if comm is not None:
            most_rows = comm.allreduce(most_rows, op=MPI.MAX)
        # Sent, received, sorted.
        states_at_once = max(1, work_bytes(comm) // (3 * 16 * max(1, most_rows)))
    for first in range(0, width, states_at_once):
        states = slice(first, min(first + states_at_once, width))
        part = amps[keep, states]
        if comm is not None:
            (part,) = exchange_rows(comm, counts, part)
        part = part[order]
        for lo, hi in runs:
            idx, a = m[lo:hi], part[lo:hi].T
            blocks[int(n_e[lo])][states, idx[:, None], idx] += a[:, :, None] * a[:, None, :].conj()
    if comm is not None:
        for count in sorted(observed):
            comm.Allreduce(MPI.IN_PLACE, blocks[count], op=MPI.SUM)
    return [{count: block[n] for count, block in blocks.items()} for n in range(width)]


def entanglement_partials(state_blocks, es, tau, degeneracy_tol=None):
    """One member's entanglement data from its per-state RDM blocks: small, with no dense per-state block kept.

    ``es`` are the member's energies; the thermal block uses the member-normalised Boltzmann weights, so the
    union's thermal block is :math:`\\sum_k c_k\\,\\rho_k` with the members' shares ``c_k`` (the RDM is linear in
    the weights). ``None`` (the memory guard tripped) in, ``None`` out.

    With ``degeneracy_tol`` the member's degenerate manifolds (:func:`~impurityModel.ed.degeneracy.degenerate_groups`)
    also get the spectrum of their *mean* RDM (``"manifolds"``): a state inside a manifold has no entropy of its
    own (it depends on the basis the solver happened to return), the manifold's mixture has.
    """
    if state_blocks is None:
        return None
    weights = _boltzmann_weights(es, tau)
    sectors = sorted(state_blocks[0].keys()) if state_blocks else []
    eigvals, sector_weights = [], []
    for blocks in state_blocks:
        ev = np.concatenate([np.linalg.eigvalsh(blocks[n_e]) for n_e in sectors])
        eigvals.append(np.clip(np.real(ev), 0.0, None))
        sector_weights.append({int(n_e): float(np.real(np.trace(blocks[n_e]))) for n_e in sectors})
    thermal = {n_e: sum(w * blocks[n_e] for w, blocks in zip(weights, state_blocks)) for n_e in sectors}
    manifolds = []
    if degeneracy_tol is not None and state_blocks:
        for group in degenerate_groups(np.asarray(es, dtype=float), degeneracy_tol, anchor="first"):
            idx = [int(i) for i in group]
            mean = [sum(state_blocks[i][n_e] for i in idx) / len(idx) for n_e in sectors]
            ev = np.concatenate([np.linalg.eigvalsh(m) for m in mean])
            manifolds.append({"states": idx, "eigvals": np.clip(np.real(ev), 0.0, None)})
    return {
        "dims": {int(n_e): int(thermal[n_e].shape[0]) for n_e in sectors},
        "manifolds": manifolds,
        "eigvals": eigvals,
        "sector_weights": sector_weights,
        "thermal": thermal,
    }


def assemble_entanglement(partials, scales, order, es, tau, top_k=8):
    r"""Impurity-bath entanglement from the members' many-body impurity density matrices.

    For each **pure** eigenstate the von Neumann entropy of
    :math:`\rho_\mathrm{imp} = \mathrm{Tr}_\mathrm{bath}|\psi_n\rangle\langle\psi_n|` is the impurity-bath
    entanglement entropy :math:`S_n = -\sum_i \lambda_i \ln\lambda_i`: 0 for a product state, :math:`\ln 2` for an
    impurity-bath singlet. The entropy of the *thermal* density matrix :math:`\sum_n w_n \rho^{(n)}_\mathrm{imp}`
    holds entanglement and thermal mixing together, so it is not a measure of entanglement; the mixture entropy
    :math:`-\sum_n w_n \ln w_n` is there to compare it with.
    ``partials`` are the members' :func:`entanglement_partials`.

    Per-state data are concatenated in member order and permuted by ``order`` (``None``: as is); ``es`` are the
    union's energies in that order and ``scales[k]`` is member ``k``'s share of the union weight. A sector a
    member never observed counts as a zero block of the dimension another member built, as one
    :func:`compute_impurity_rdm` over the union would have produced. Any ``None`` partial (the memory guard tripped)
    gives ``None``.

    Returns
    -------
    dict or None
        Keys: ``per_state_entropy``, ``manifold_entropy``, ``per_state_norm`` (:math:`\sum\lambda`, should be 1),
        ``spectrum_top`` (the ``top_k`` largest eigenvalues per state), ``sector_weights`` (per state,
        :math:`\mathrm{Tr}\,\rho[N]`, equal to the impurity marginal), ``thermal_entropy``, ``mixture_entropy``,
        ``n_imp_sectors``.
    """
    partials = list(partials)
    if any(p is None for p in partials):
        return None
    dims = {}
    for p in partials:
        for n_e, d in p["dims"].items():
            dims.setdefault(n_e, d)
    sectors = sorted(dims)
    entropy, norm, top, sector_weights = [], [], [], []

    def _entropy(ev):
        lam = ev[ev > 1e-14]
        return float(max(-np.sum(lam * np.log(lam)), 0.0))

    for p in partials:
        pad = sum(d for n_e, d in dims.items() if n_e not in p["dims"])
        for ev, sw in zip(p["eigvals"], p["sector_weights"]):
            full = np.concatenate([ev, np.zeros(pad)]) if pad else ev
            entropy.append(_entropy(full))
            norm.append(float(np.sum(full)))
            top.append([float(x) for x in np.sort(full)[::-1][:top_k]])
            sector_weights.append({n_e: sw.get(n_e, 0.0) for n_e in sectors})
    manifold_entropy, offset = [], 0
    for p in partials:
        for m in p.get("manifolds", []):
            manifold_entropy.append({"states": [offset + i for i in m["states"]], "entropy": _entropy(m["eigvals"])})
        offset += len(p["eigvals"])
    if order is not None:
        entropy, norm, top, sector_weights = ([lst[k] for k in order] for lst in (entropy, norm, top, sector_weights))
        position = np.empty(len(order), dtype=int)  # concatenated index -> place in the union's order
        position[np.asarray(order)] = np.arange(len(order))
        for m in manifold_entropy:
            m["states"] = sorted(int(position[i]) for i in m["states"])
    if len(partials) == 1:
        thermal = partials[0]["thermal"]
    else:
        thermal = {}
        for n_e in sectors:
            terms = [c * p["thermal"][n_e] for c, p in zip(scales, partials) if n_e in p["thermal"]]
            thermal[n_e] = sum(terms[1:], terms[0])
    thermal_eigvals = np.clip(np.real(np.concatenate([np.linalg.eigvalsh(thermal[n_e]) for n_e in sectors])), 0.0, None)
    weights = _boltzmann_weights(es, tau)
    w_pos = weights[weights > 1e-14]
    return {
        "per_state_entropy": entropy,
        "manifold_entropy": manifold_entropy,
        "per_state_norm": norm,
        "spectrum_top": top,
        "sector_weights": sector_weights,
        "thermal_entropy": _entropy(thermal_eigvals),
        "mixture_entropy": float(max(-np.sum(w_pos * np.log(w_pos)), 0.0)),
        "n_imp_sectors": [int(x) for x in sectors],
    }


def _print_config_table(rows, remaining, file, indent=""):
    """Print a weight-sorted (imp, val, con) configuration table."""
    print(
        f"{indent}{'Imp':>5s} {'Val':>5s} {'Con':>5s} {'Weight':>12s} {'%':>8s} {'Cumul%':>8s}",
        file=file,
    )
    for row in rows:
        n_imp, n_val, n_con = row["config"]
        print(
            f"{indent}{n_imp:>5d} {n_val:>5d} {n_con:>5d} "
            f"{row['weight']:>12.6f} {100 * row['fraction']:>8.3f} {100 * row['cumulative']:>8.3f}",
            file=file,
        )
    if remaining is not None:
        print(
            f"{indent}{'...':>5s} {'':>5s} {'':>5s} "
            f"{remaining['weight']:>12.6f} {100 * remaining['fraction']:>8.3f}"
            f"   ({remaining['count']} more configs below cutoff)",
            file=file,
        )


def print_gs_statistics(stats, file=None, verbose=1):
    """Pretty-print the statistics returned by :func:`assemble_gs_statistics`.

    ``verbose >= 2`` prints the top Slater determinants with their full per-channel
    occupation lists; the default prints the compact hole/particle notation (valence
    holes and conduction particles relative to the filled valence sea).
    """
    print("Thermal ground-state configuration weights (Impurity, Valence, Conduction)", file=file)
    print(f"({stats['num_determinants']} Slater determinants, tau = {stats['tau']:.4g})", file=file)
    _print_config_table(stats["thermal_config_weights"]["rows"], stats["thermal_config_weights"]["remaining"], file)

    print("\nMarginal occupation distributions (thermal):", file=file)
    for name in ("impurity", "valence", "conduction"):
        m = stats["marginals"][name]
        dist = "  ".join(f"P({n})={p:.4f}" for n, p in m["distribution"])
        print(f"  {name:>11s}: <N>={m['mean']:7.4f}  Var={m['variance']:7.4f}  | {dist}", file=file)

    order = stats.get("excitation_order")
    if order:
        dist = "  ".join(f"P({k})={p:.3g}" for k, p in order)
        print(f"  bath excitations (valence holes + conduction electrons): {dist}", file=file)

    cfg = stats["participation"]["configurations"]
    det = stats["participation"]["determinants"]
    print("\nParticipation / entropy (thermal):", file=file)
    print(
        f"  configurations: N_eff={cfg['effective_number']:8.3f}  S={cfg['entropy']:8.4f}",
        file=file,
    )
    print(
        f"  determinants  : N_eff={det['effective_number']:8.3f}  S={det['entropy']:8.4f}",
        file=file,
    )

    ent = stats.get("entanglement")
    if ent is not None:
        print("\nImpurity-bath entanglement (many-body impurity RDM):", file=file)
        print(
            "  per-state S_ent = " + "  ".join(f"{s:.4f}" for s in ent["per_state_entropy"]),
            file=file,
        )
        print(
            f"  thermal impurity entropy = {ent['thermal_entropy']:.4f}  "
            f"(mixture entropy = {ent['mixture_entropy']:.4f}; the thermal value includes classical mixing; "
            "a per-state value is pure entanglement only for a nondegenerate state, inside a degenerate "
            "manifold it depends on the basis, so the manifold values below are the reproducible ones)",
            file=file,
        )
        if ent.get("manifold_entropy"):
            print(
                "  manifold S_ent (mean RDM) = "
                + "  ".join(
                    f"{m['entropy']:.4f}" + (f" (g={len(m['states'])})" if len(m["states"]) > 1 else "")
                    for m in ent["manifold_entropy"]
                ),
                file=file,
            )
        print(
            "  impurity RDM spectrum (state 0, largest): " + "  ".join(f"{x:.4f}" for x in ent["spectrum_top"][0]),
            file=file,
        )
    elif "entanglement" in stats:
        print(
            "\nImpurity-bath entanglement: skipped (the impurity density matrix does not fit in the memory there is)",
            file=file,
        )

    nat = stats["natural_orbital_occupations"]
    print("\nImpurity natural-orbital occupations (thermal):", file=file)
    print("  " + "  ".join(f"{x:6.4f}" for x in nat), file=file)
    print(f"  one-body entanglement entropy S_1b = {stats['one_body_entropy']:.4f}", file=file)
    vecs = np.asarray(stats["natural_orbital_vectors"])
    orbital_labels = stats["natural_orbital_basis"]
    print("  composition (top components, |orb> = computational spin-orbital):", file=file)
    pure = {}
    for k, occ in enumerate(nat):
        weights = np.abs(vecs[:, k]) ** 2
        if weights.max() > 1.0 - 1e-6 and (occ < 1e-4 or occ > 1.0 - 1e-4):  # a filled/empty orbital of the basis
            pure.setdefault(round(float(occ), 4), []).append(int(orbital_labels[int(np.argmax(weights))]))
            continue
        top = np.argsort(weights)[::-1]
        parts = []
        covered = 0.0
        for idx in top[:3]:
            if weights[idx] < 0.01:
                break
            parts.append(f"{np.abs(vecs[idx, k]):.2f}|{orbital_labels[idx]}>")
            covered += weights[idx]
            if covered >= 0.95:
                break
        print(f"    n={occ:6.4f}: " + " + ".join(parts), file=file)
    for occ, orbs in sorted(pure.items(), reverse=True):
        print(f"    {len(orbs)} x n={occ:6.4f}: pure orbitals {format_index_ranges(sorted(orbs))}", file=file)

    print("\nTop Slater determinants (thermal weight):", file=file)
    channels = stats.get("channel_indices")
    compact = verbose < 2 and channels is not None
    occ_header = "imp occupied | val holes | con particles" if compact else "occupied (imp|val|con)"
    print(f"{'Imp':>5s} {'Val':>5s} {'Con':>5s} {'Weight':>12s} {'%':>8s}  {occ_header}", file=file)
    for d in stats["top_determinants"]:
        n_imp, n_val, n_con = d["config"]
        if compact:
            # Valence states are near-filled and conduction states near-empty, so holes /
            # particles relative to the filled valence sea are the short description.
            val_holes = sorted(set(channels["valence"]) - set(d["valence_occupied"]))
            occ = (
                f"imp {sorted(d['impurity_occupied'])} | val holes {val_holes} | con {sorted(d['conduction_occupied'])}"
            )
        else:
            occ = f"{sorted(d['impurity_occupied'])}|{d['valence_occupied']}|{d['conduction_occupied']}"
        print(
            f"{n_imp:>5d} {n_val:>5d} {n_con:>5d} {d['weight']:>12.6f} {100 * d['fraction']:>8.3f}  {occ}",
            file=file,
        )

    print("\nPer-eigenstate configuration weights (top entries):", file=file)
    for i, ps in enumerate(stats["per_state"]):
        print(
            f"  state {i:<3d} E-E0 = {ps['energy_rel']: .6f}   Boltzmann weight = {ps['boltzmann_weight']:.4f}",
            file=file,
        )
        _print_config_table(ps["rows"], None, file, indent="    ")
        print("", file=file)


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalars / arrays and complex values.

    Complex numbers are stored as ``[re, im]`` pairs (applied element-wise when a
    complex ndarray is expanded via ``tolist()``).
    """

    def default(self, o):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, (complex, np.complexfloating)):
            return [float(np.real(o)), float(np.imag(o))]
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


#: Version of the JSON layout. 2: ``schema_version`` itself, and the optional ``charge_sector_ensemble`` block
#: (members, weights, global e0; the per-state sector is ``info["state_sector"]``) when ``mixed_valence`` formed
#: an ensemble. A file without the key is version 1. 3: ``truncation`` carries ``cap_bound`` (the final basis is
#: still missing candidates), and is non-null whenever a cap cycle ran, including a transient one with
#: ``cap_bound`` false.
GS_STATISTICS_SCHEMA_VERSION = 4


def save_gs_statistics(stats, path):
    """Write ``stats`` to ``path`` as JSON (rank-0 caller's responsibility), stamped with ``schema_version``."""
    with open(path, "w") as fh:
        json.dump({"schema_version": GS_STATISTICS_SCHEMA_VERSION, **stats}, fh, indent=2, cls=_NumpyEncoder)
