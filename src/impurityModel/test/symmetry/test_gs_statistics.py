"""Unit tests for impurityModel.ed.gs_statistics.

These exercise the (serial) statistics math directly: configuration bucketing,
marginal occupation distributions, participation / entropy, natural-orbital
occupations, top determinants, and the JSON round-trip. The MPI reduction path is a
thin wrapper around the same partial results.
"""

import json
import math

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.basis_generation import SpinOrbitals
from impurityModel.ed.gs_statistics import (
    _det_participation,
    _marginal,
    _participation,
    _sorted_weight_rows,
    assemble_entanglement,
    assemble_gs_statistics,
    channel_indices_of,
    compute_impurity_rdm,
    entanglement_partials,
    gs_statistics_partials,
    save_gs_statistics,
)
from impurityModel.ed.ManyBodyUtils import ManyBodyState, SlaterDeterminant

N_ORBS = 8
IMPURITY = [0, 1]
VALENCE = [2, 3]
CONDUCTION = [4, 5]


class _FakeBasis:
    """Minimal stand-in for Basis exposing only what the statistics need."""

    num_spin_orbitals = N_ORBS
    orbitals = SpinOrbitals({0: [IMPURITY]}, ({0: [VALENCE]}, {0: [CONDUCTION]}))
    is_distributed = False
    comm: MPI.Comm | None = None


def _statistics(basis, psis, es, tau, thermal_rho, impurity_indices, top_k=10, **options):
    """The statistics of the states ``psis`` as one member (rank 0; ``None`` on the others)."""
    partials = gs_statistics_partials(basis, psis, es, tau, top_k)
    if partials is None:
        return None
    channels = channel_indices_of(basis)
    options["top_k"] = top_k
    return assemble_gs_statistics([partials], [1.0], es, tau, thermal_rho, impurity_indices, channels, **options)


def _entanglement(basis, psis, es, tau, **options):
    """The entanglement data of the states ``psis`` as one member."""
    blocks = compute_impurity_rdm(basis, psis, **options)
    return assemble_entanglement([entanglement_partials(blocks, es, tau)], [1.0], None, es, tau)


def _det(occupied):
    """SlaterDeterminant with the given occupied orbitals (MSB-first bit convention)."""
    data = bytearray((N_ORBS + 7) // 8)
    for orb in occupied:
        data[orb // 8] |= 1 << (7 - orb % 8)
    return SlaterDeterminant.from_bytes(bytes(data))


def _make_psis():
    """Two states with known configuration / determinant weights.

    state 0: |[0,1,2,4]>*sqrt(.6) + |[0,2,3,4,5]>*sqrt(.4)  -> configs (2,1,1),(1,2,2)
    state 1: |[0,2,4]>                                       -> config  (1,1,1)
    """
    psi0 = ManyBodyState({_det([0, 1, 2, 4]): math.sqrt(0.6), _det([0, 2, 3, 4, 5]): math.sqrt(0.4)})
    psi1 = ManyBodyState({_det([0, 2, 4]): 1.0})
    return [psi0, psi1]


def _stats():
    # es equal -> Boltzmann weights 0.5 / 0.5, giving exact, hand-checkable numbers.
    thermal_rho = np.zeros((N_ORBS, N_ORBS), dtype=complex)
    thermal_rho[np.ix_(IMPURITY, IMPURITY)] = np.array([[0.7, 0.1], [0.1, 0.3]], dtype=complex)
    return _statistics(
        _FakeBasis(),
        _make_psis(),
        es=np.array([0.0, 0.0]),
        tau=1.0,
        thermal_rho=thermal_rho,
        impurity_indices=IMPURITY,
    )


def test_thermal_config_weights_sum_to_one():
    stats = _stats()
    rows = stats["thermal_config_weights"]["rows"]
    assert stats["thermal_config_weights"]["remaining"] is None
    total_fraction = sum(r["fraction"] for r in rows)
    assert total_fraction == pytest.approx(1.0)
    # Rows are sorted by descending weight and the cumulative column reaches 1.
    weights = [r["weight"] for r in rows]
    assert weights == sorted(weights, reverse=True)
    assert rows[-1]["cumulative"] == pytest.approx(1.0)
    by_config = {r["config"]: r["weight"] for r in rows}
    assert by_config == {
        (1, 1, 1): pytest.approx(0.5),
        (2, 1, 1): pytest.approx(0.3),
        (1, 2, 2): pytest.approx(0.2),
    }


def test_marginals_and_fluctuations():
    stats = _stats()
    imp = stats["marginals"]["impurity"]
    assert dict(imp["distribution"]) == {1: pytest.approx(0.7), 2: pytest.approx(0.3)}
    assert imp["mean"] == pytest.approx(1.3)
    assert imp["variance"] == pytest.approx(0.21)
    val = stats["marginals"]["valence"]
    assert val["mean"] == pytest.approx(1.2)
    assert val["variance"] == pytest.approx(0.16)


def test_participation_and_entropy():
    stats = _stats()
    probs = [0.5, 0.3, 0.2]
    expected_neff = 1.0 / sum(p * p for p in probs)
    expected_entropy = -sum(p * math.log(p) for p in probs)
    cfg = stats["participation"]["configurations"]
    det = stats["participation"]["determinants"]
    assert cfg["effective_number"] == pytest.approx(expected_neff)
    assert cfg["entropy"] == pytest.approx(expected_entropy)
    # The three determinants happen to carry the same weight set here.
    assert det["effective_number"] == pytest.approx(expected_neff)
    assert det["entropy"] == pytest.approx(expected_entropy)
    assert stats["num_determinants"] == 3


def test_natural_orbital_occupations_match_eigvalsh():
    stats = _stats()
    expected = np.sort(np.linalg.eigvalsh(np.array([[0.7, 0.1], [0.1, 0.3]])))[::-1]
    assert stats["natural_orbital_occupations"] == pytest.approx(list(expected))


def test_one_body_entropy_and_natural_vectors():
    stats = _stats()
    occ = np.array(stats["natural_orbital_occupations"])
    # S_1b = -sum [n ln n + (1-n) ln(1-n)] over the natural occupations.
    n = np.clip(occ, 1e-12, 1 - 1e-12)
    expected = float(-np.sum(n * np.log(n) + (1 - n) * np.log(1 - n)))
    assert stats["one_body_entropy"] == pytest.approx(expected)
    # Vectors diagonalize the impurity block, columns ordered like the occupations.
    imp_block = np.array([[0.7, 0.1], [0.1, 0.3]], dtype=complex)
    vecs = np.asarray(stats["natural_orbital_vectors"])
    assert np.allclose(vecs.conj().T @ imp_block @ vecs, np.diag(occ), atol=1e-12)
    assert stats["natural_orbital_basis"] == IMPURITY

    # Trivial occupations (0/1) -> zero one-body entropy.
    thermal_rho = np.zeros((N_ORBS, N_ORBS), dtype=complex)
    thermal_rho[0, 0] = 1.0
    stats0 = _statistics(
        _FakeBasis(), _make_psis(), es=np.array([0.0, 0.0]), tau=1.0, thermal_rho=thermal_rho, impurity_indices=IMPURITY
    )
    assert stats0["one_body_entropy"] == pytest.approx(0.0, abs=1e-9)


def test_json_round_trip_complex_vectors(tmp_path):
    """Complex natural-orbital vectors serialize as [re, im] pairs."""
    stats = _stats()
    path = tmp_path / "stats_cplx.json"
    save_gs_statistics(stats, path)
    loaded = json.loads(path.read_text())
    vec00 = loaded["natural_orbital_vectors"][0][0]
    assert isinstance(vec00, list) and len(vec00) == 2  # [re, im]
    reconstructed = np.array([[complex(re, im) for re, im in row] for row in loaded["natural_orbital_vectors"]])
    assert np.allclose(reconstructed, np.asarray(stats["natural_orbital_vectors"]), atol=1e-12)


def test_top_determinants_sorted_and_labelled():
    stats = _stats()
    top = stats["top_determinants"]
    weights = [d["weight"] for d in top]
    assert weights == sorted(weights, reverse=True)
    assert weights[0] == pytest.approx(0.5)
    # Dominant determinant is |[0,2,4]> -> imp[0], val[2], con[4].
    assert top[0]["impurity_occupied"] == [0]
    assert top[0]["valence_occupied"] == [2]
    assert top[0]["conduction_occupied"] == [4]
    assert top[0]["config"] == (1, 1, 1)


def test_print_top_determinants_hole_notation(capsys):
    """Default printing shows valence holes / conduction particles; verbose>=2 full lists."""
    from impurityModel.ed.gs_statistics import print_gs_statistics

    stats = _stats()
    print_gs_statistics(stats)
    out = capsys.readouterr().out
    # Dominant determinant |[0,2,4]>: valence holes = {2,3} - {2} = [3], conduction particle [4].
    assert "imp occupied | val holes | con particles" in out
    assert "imp [0] | val holes [3] | con [4]" in out

    print_gs_statistics(stats, verbose=2)
    out = capsys.readouterr().out
    assert "occupied (imp|val|con)" in out
    assert "[0]|[2]|[4]" in out


def test_json_round_trip(tmp_path):
    stats = _stats()
    path = tmp_path / "stats.json"
    save_gs_statistics(stats, path)
    loaded = json.loads(path.read_text())
    assert loaded["num_determinants"] == 3
    assert loaded["marginals"]["impurity"]["mean"] == pytest.approx(1.3)
    # config keys round-trip as lists through JSON.
    assert loaded["thermal_config_weights"]["rows"][0]["config"] == [1, 1, 1]


def test_entanglement_entropy_analytic():
    """Impurity-bath entanglement: product state -> 0, Bell states -> ln 2."""
    tau = 1e-3
    # Product state: one impurity electron, one bath electron -> no entanglement.
    product = ManyBodyState({_det([0, 2]): 1.0})
    ent = _entanglement(_FakeBasis(), [product], np.array([0.0]), tau)
    assert ent["per_state_entropy"][0] == pytest.approx(0.0, abs=1e-12)
    assert ent["per_state_norm"][0] == pytest.approx(1.0)
    assert ent["n_imp_sectors"] == [1]

    # Bell state within one impurity sector: S = ln 2.
    bell = ManyBodyState({_det([1, 2]): math.sqrt(0.5), _det([0, 3]): -math.sqrt(0.5)})
    ent = _entanglement(_FakeBasis(), [bell], np.array([0.0]), tau)
    assert ent["per_state_entropy"][0] == pytest.approx(math.log(2))
    assert ent["spectrum_top"][0][:2] == pytest.approx([0.5, 0.5])

    # Bell state across impurity sectors (valence fluctuation): S = ln 2, two sectors.
    mixed_valence = ManyBodyState({_det([0, 1]): math.sqrt(0.5), _det([0, 2]): math.sqrt(0.5)})
    ent = _entanglement(_FakeBasis(), [mixed_valence], np.array([0.0]), tau)
    assert ent["per_state_entropy"][0] == pytest.approx(math.log(2))
    assert ent["n_imp_sectors"] == [1, 2]
    assert ent["sector_weights"][0] == {1: pytest.approx(0.5), 2: pytest.approx(0.5)}

    # Superposition on the impurity over the SAME bath configuration stays pure: S = 0.
    coherent = ManyBodyState({_det([0, 2]): math.sqrt(0.5), _det([1, 2]): math.sqrt(0.5)})
    ent = _entanglement(_FakeBasis(), [coherent], np.array([0.0]), tau)
    assert ent["per_state_entropy"][0] == pytest.approx(0.0, abs=1e-12)


def test_entanglement_thermal_vs_mixture():
    """Two orthogonal product eigenstates: thermal entropy = pure mixture entropy."""
    psis = [ManyBodyState({_det([0, 2]): 1.0}), ManyBodyState({_det([1, 3]): 1.0})]
    es = np.array([0.0, 0.5])
    tau = 1.0
    ent = _entanglement(_FakeBasis(), psis, es, tau)
    assert ent["per_state_entropy"] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert ent["thermal_entropy"] == pytest.approx(ent["mixture_entropy"])


def test_entanglement_sector_weights_match_config_marginal():
    """Tr rho_imp[N] reproduces the per-state impurity-occupation weights."""
    ent = _entanglement(_FakeBasis(), _make_psis(), np.array([0.0, 0.0]), 1.0)
    # psi0: config (2,1,1) with weight 0.6 and (1,2,2) with weight 0.4.
    assert ent["sector_weights"][0] == {1: pytest.approx(0.4), 2: pytest.approx(0.6)}
    assert ent["sector_weights"][1] == {1: pytest.approx(1.0), 2: pytest.approx(0.0)}


def test_entanglement_memory_guard():
    ent = _entanglement(_FakeBasis(), _make_psis(), np.array([0.0, 0.0]), 1.0, max_bytes=1)
    assert ent is None


@pytest.mark.mpi
def test_entanglement_entropy_distributed_matches_serial():
    """Distributed impurity-RDM path reproduces the serial analytic entropies.

    States are fed on rank 0 ONLY and distributed with redistribute_psis (each
    determinant owned by exactly one rank); feeding replicated copies on every rank
    would double-count amplitudes.
    """
    from mpi4py import MPI

    from impurityModel.ed.manybody_basis import Basis

    comm = MPI.COMM_WORLD
    dets = [_det(occ) for occ in ([1, 2], [0, 3], [0, 1], [0, 2])]
    basis = Basis(
        impurity_orbitals={0: [[0, 1]]},
        bath_states=({0: [[2, 3]]}, {0: [[4, 5]]}),
        initial_basis=dets,
        comm=comm,
        verbose=False,
    )
    if comm.rank == 0:
        bell = ManyBodyState({_det([1, 2]): math.sqrt(0.5), _det([0, 3]): -math.sqrt(0.5)})
        mixed_valence = ManyBodyState({_det([0, 1]): math.sqrt(0.5), _det([0, 2]): math.sqrt(0.5)})
    else:
        bell = ManyBodyState(width=1)
        mixed_valence = ManyBodyState(width=1)
    # Each seed goes through its own explicit width-1 block rather than a bare
    # ManyBodyState() placeholder on the non-owning rank: once the flat and block
    # classes merge (Phase 7 step 3), a bare placeholder is the width-0 polymorphic
    # zero, an asymmetric mismatch against the owning rank's populated (eventually
    # width-1) seeds that would deadlock redistribute_psis' collective.
    blocks = [ManyBodyState.from_states([psi]) for psi in (bell, mixed_valence)]
    psis = [blk.to_states()[0] for blk in basis.redistribute_psis(*blocks)]

    ent = _entanglement(basis, psis, np.array([0.0, 1.0]), tau=0.5)
    assert ent["per_state_entropy"] == pytest.approx([math.log(2), math.log(2)])
    assert ent["per_state_norm"] == pytest.approx([1.0, 1.0])
    assert ent["n_imp_sectors"] == [1, 2]
    assert ent["sector_weights"][1] == {1: pytest.approx(0.5), 2: pytest.approx(0.5)}


def test_participation_helpers_on_known_distributions():
    # Uniform over k entries -> N_eff = k, entropy = ln k.
    k = 4
    uniform = dict.fromkeys(range(k), 1.0)
    part = _participation(uniform, total=float(k))
    assert part["effective_number"] == pytest.approx(k)
    assert part["entropy"] == pytest.approx(math.log(k))
    # Delta distribution -> N_eff = 1, entropy = 0.
    delta = _participation({0: 1.0}, total=1.0)
    assert delta["effective_number"] == pytest.approx(1.0)
    assert delta["entropy"] == pytest.approx(0.0)
    # Determinant scalar-partial form agrees with the dict form (weights 0.3,0.2,0.5).
    w = np.array([0.3, 0.2, 0.5])
    det = _det_participation(w.sum(), np.sum(w**2), np.sum(w * np.log(w)))
    ref = _participation(dict(enumerate(w)), total=float(w.sum()))
    assert det["effective_number"] == pytest.approx(ref["effective_number"])
    assert det["entropy"] == pytest.approx(ref["entropy"])


def test_sorted_weight_rows_cutoff_collapses_small_configs():
    weight_map = {(2, 0, 0): 0.6, (1, 1, 0): 0.39, (0, 2, 0): 0.01}
    rows, remaining = _sorted_weight_rows(weight_map, total=1.0, weight_cutoff=0.05)
    assert [r["config"] for r in rows] == [(2, 0, 0), (1, 1, 0)]
    assert remaining is not None
    assert remaining["count"] == 1
    assert remaining["weight"] == pytest.approx(0.01)


def test_marginal_axis_selects_channel():
    thermal_config = {(2, 1, 1): 0.3, (1, 2, 2): 0.2, (1, 1, 1): 0.5}
    con = _marginal(thermal_config, axis=2)
    assert dict(con["distribution"]) == {1: pytest.approx(0.8), 2: pytest.approx(0.2)}


# --- the impurity-RDM memory guard is staged to refuse before it builds anything ---


def _rdm_budgets():
    """Exact and crude block budgets for the shared fixture, in bytes.

    The fixture's states carry impurity counts {1, 2} of a 2-orbital impurity, so the exact
    budget covers N=1,2 while the crude bound (used before any pass) also counts N=0.
    """
    from impurityModel.ed.gs_statistics import _rdm_block_bytes

    width = 2
    exact = _rdm_block_bytes({1, 2}, len(IMPURITY), width)
    crude = _rdm_block_bytes(range(len(IMPURITY) + 1), len(IMPURITY), width)
    assert crude > exact, "the crude bound must be strictly looser, or it tests nothing"
    return exact, crude


def test_rdm_guard_refuses_before_any_per_determinant_work(monkeypatch):
    """A refusal must cost nothing. `_impurity_configurations` is the first step of the build; if the guard still
    reaches it, the guard is behind the work it exists to prevent."""
    import impurityModel.ed.gs_statistics as gss

    def boom(*a, **k):
        raise AssertionError("per-determinant work ran before the memory guard refused")

    monkeypatch.setattr(gss, "_impurity_configurations", boom)
    assert gss.compute_impurity_rdm(_FakeBasis(), _make_psis(), max_bytes=1) is None


def test_rdm_crude_bound_does_not_change_the_decision():
    """Between the exact and crude budgets the crude bound is exceeded but the exact one is
    not, so the blocks must still be built. Guards against the cheap pre-pass bound being
    used as the decision rather than as a trigger for computing the exact one."""
    import impurityModel.ed.gs_statistics as gss

    exact, crude = _rdm_budgets()
    between = (exact + crude) // 2
    assert exact <= between < crude

    blocks = gss.compute_impurity_rdm(_FakeBasis(), _make_psis(), max_bytes=between)
    assert blocks is not None, "the crude bound refused something the exact budget admits"
    reference = gss.compute_impurity_rdm(_FakeBasis(), _make_psis(), max_bytes=crude * 100)
    assert set(blocks[0]) == set(reference[0])
    for n in range(len(blocks)):
        for n_e in blocks[n]:
            np.testing.assert_allclose(blocks[n][n_e], reference[n][n_e], atol=1e-14)


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="the alltoall branch needs comm.size > 1")
def test_rdm_guard_refuses_without_communicating(monkeypatch):
    """The distributed refusal must not pay for an alltoall of groups it will discard."""
    import impurityModel.ed.gs_statistics as gss

    def boom(*a, **k):
        raise AssertionError("exchange_rows ran before the memory guard refused")

    monkeypatch.setattr(gss, "exchange_rows", boom)

    class _DistBasis(_FakeBasis):
        is_distributed = True
        comm = MPI.COMM_WORLD

    assert gss.compute_impurity_rdm(_DistBasis(), _make_psis(), max_bytes=1) is None


# --- the impurity RDM carries entries as flat arrays; check it against a naive oracle ---

_RDM_N_ORB = 24
_RDM_IMP = [0, 1, 2, 3]


class _RdmBasis:
    num_spin_orbitals = _RDM_N_ORB
    orbitals = SpinOrbitals({0: [_RDM_IMP]}, ({0: []}, {0: []}))
    is_distributed = False
    comm: MPI.Comm | None = None


def _rdm_det(occupied):
    data = bytearray((_RDM_N_ORB + 7) // 8)
    for orb in occupied:
        data[orb // 8] |= 1 << (7 - orb % 8)
    return SlaterDeterminant.from_bytes(bytes(data))


def _naive_impurity_rdm(psis, n_orb, imp_idx, width):
    """Oracle: trace out the bath by grouping determinants on their bath occupation.

    Deliberately a re-derivation rather than a refactor of the implementation -- it groups
    with a Python dict keyed on a tuple of bath orbitals and takes the outer products one
    group at a time, so it shares no code path with the packed version under test.
    """
    from math import comb as _comb

    from impurityModel.ed import product_state_representation as _psr

    def rank(positions):  # colex
        return sum(_comb(p, i + 1) for i, p in enumerate(positions))

    imp_set = set(imp_idx)
    bath = [i for i in range(n_orb) if i not in imp_set]
    groups = {}
    observed = set()
    for state, row in psis.items():
        bits = _psr.bytes2bitarray(bytes(state.to_bytearray()), n_orb)
        positions = [k for k, orb in enumerate(imp_idx) if bits[orb]]
        key = tuple(1 if bits[o] else 0 for o in bath)
        for n in range(width):
            if row[n] != 0:
                groups.setdefault(key, []).append((n, len(positions), rank(positions), row[n]))
                observed.add(len(positions))
    blocks = [{n_e: np.zeros((_comb(len(imp_idx), n_e),) * 2, dtype=complex) for n_e in observed} for _ in range(width)]
    for entries in groups.values():
        for n, n_e, m, amp in entries:
            for n2, n_e2, m2, amp2 in entries:
                if n2 == n and n_e2 == n_e:
                    blocks[n][n_e][m, m2] += amp * np.conj(amp2)
    return blocks


def _build_rdm_state(width, seed, zero_fraction=0.25):
    rng = np.random.default_rng(seed)
    bath_orbs = list(range(len(_RDM_IMP), _RDM_N_ORB))
    imp_cfgs = [(0,), (1, 2), (0, 1, 3), (2,), (0, 2)]
    keys = []
    for _ in range(12):  # 12 bath configurations x 5 impurity configurations
        b = tuple(sorted(rng.choice(bath_orbs, size=4, replace=False).tolist()))
        for c in imp_cfgs:
            keys.append(_rdm_det(tuple(c) + b))
    # A second family whose configurations all carry the SAME impurity count. Entries are
    # ordered (bath group, state, N_imp, config), so in a group with several N_imp values the
    # count resets at every state boundary and accidentally marks it. Only a single-N_imp group
    # leaves consecutive entries differing by their state alone -- which is what catches a
    # segment boundary that forgets the state index. Established by injecting that bug: the
    # mixed family above does not catch it.
    for _ in range(6):
        b = tuple(sorted(rng.choice(bath_orbs, size=4, replace=False).tolist()))
        for c in [(0,), (1,), (3,)]:  # every one has N_imp = 1
            keys.append(_rdm_det(tuple(c) + b))
    block = ManyBodyState.from_keys(keys)
    amps = rng.standard_normal((len(block), width)) + 1j * rng.standard_normal((len(block), width))
    if zero_fraction:
        amps[rng.random(amps.shape) < zero_fraction] = 0  # exercise the nonzero-amplitude skip
    return ManyBodyState.from_keys_and_amps(block, amps)


@pytest.mark.parametrize("at_once", [None, 1, 2])
@pytest.mark.parametrize("width,zero_fraction", [(1, 0.25), (3, 0.25), (3, 0.0), (4, 0.0)])
def test_rdm_matches_a_naive_bath_trace(width, zero_fraction, at_once):
    """Several bath groups, several impurity counts, and exact zeros in the amplitudes --
    none of which the 3-determinant fixtures above reach."""
    from impurityModel.ed.gs_statistics import compute_impurity_rdm

    psis = _build_rdm_state(width, seed=4, zero_fraction=zero_fraction)
    got = compute_impurity_rdm(_RdmBasis(), psis, max_bytes=1 << 30, states_at_once=at_once)
    want = _naive_impurity_rdm(psis, _RDM_N_ORB, _RDM_IMP, width)

    assert got is not None
    assert len(got) == len(want) == width
    for n in range(width):
        assert set(got[n]) == set(want[n]), f"state {n}: N blocks {sorted(got[n])} != {sorted(want[n])}"
        for n_e in got[n]:
            np.testing.assert_allclose(got[n][n_e], want[n][n_e], atol=1e-12)
    assert sum(np.trace(got[0][k]).real for k in got[0]) > 0, "oracle comparison ran on an all-zero RDM"


def _spread(psis, comm):
    """The part of the states ``psis`` that this rank gets when the determinants are dealt out, the last rank none."""
    amps = np.array(np.asarray(psis))
    amps[np.arange(len(amps)) % max(1, comm.size - 1) != comm.rank] = 0
    mine = ManyBodyState.from_keys_and_amps(psis, amps)
    mine.prune_rows(0.0)
    return mine


class _SpreadRdmBasis(_RdmBasis):
    is_distributed = MPI.COMM_WORLD.size > 1
    comm = MPI.COMM_WORLD


@pytest.mark.mpi
@pytest.mark.parametrize("at_once", [None, 1, 2])
def test_the_impurity_rdm_does_not_depend_on_where_the_determinants_are(at_once):
    psis = _build_rdm_state(3, seed=4)
    got = compute_impurity_rdm(_SpreadRdmBasis(), _spread(psis, MPI.COMM_WORLD), states_at_once=at_once)
    want = _naive_impurity_rdm(psis, _RDM_N_ORB, _RDM_IMP, 3)
    for n in range(3):
        assert set(got[n]) == set(want[n])
        for n_e in got[n]:
            np.testing.assert_allclose(got[n][n_e], want[n][n_e], atol=1e-12)


def test_a_determinant_that_two_ranks_hold_is_an_error(monkeypatch):
    """Its amplitude would be counted once, not added."""
    import impurityModel.ed.gs_statistics as gss

    psis, real = _build_rdm_state(1, seed=4), gss.key_words
    monkeypatch.setattr(
        gss, "key_words", lambda block, n_orb: np.repeat(real(block, n_orb)[::2], 2, axis=0)[: len(block)]
    )
    with pytest.raises(AssertionError, match="duplicate impurity configuration"):
        gss.compute_impurity_rdm(_RdmBasis(), psis)


@pytest.mark.mpi
@pytest.mark.parametrize("rows_at_once", [7, 10_000])
def test_statistics_match_a_count_of_every_determinant(rows_at_once, monkeypatch):
    from impurityModel.ed import density_matrices

    monkeypatch.setattr(density_matrices, "_ROWS_AT_ONCE", rows_at_once)
    psis, comm = _build_rdm_state(3, seed=9), MPI.COMM_WORLD
    valence, conduction = list(range(4, 18)), list(range(18, _RDM_N_ORB))
    basis = _SpreadRdmBasis()
    basis.orbitals = SpinOrbitals({0: [_RDM_IMP]}, ({0: [valence]}, {0: [conduction]}))
    es, tau, top_k = np.array([0.0, 0.1, 0.3]), 0.2, 5
    boltzmann = np.exp(-es / tau) / np.exp(-es / tau).sum()
    states, thermal, dets = [{}, {}, {}], {}, []
    for det, row in psis.items():
        key = bytes(det.to_bytearray())
        filled = [
            [orb for orb in orbs if key[orb // 8] >> (7 - orb % 8) & 1] for orbs in (_RDM_IMP, valence, conduction)
        ]
        config, weight = tuple(map(len, filled)), np.abs(np.asarray(row)) ** 2
        for n in range(3):
            states[n][config] = states[n].get(config, 0.0) + weight[n]
        thermal[config] = thermal.get(config, 0.0) + weight @ boltzmann
        dets.append((weight @ boltzmann, (config, *filled)))
    got = gs_statistics_partials(basis, _spread(psis, comm), es, tau, top_k)
    assert (got is None) == (comm.rank != 0)
    if got is None:
        return
    assert got["thermal_config"] == pytest.approx(thermal)
    for n in range(3):
        assert got["state_configs"][n] == pytest.approx(states[n])
    top = sorted(got["top_candidates"], key=lambda item: -item[0])[:top_k]
    expected = sorted(dets, key=lambda item: -item[0])[:top_k]
    assert [info for _w, info in top] == [info for _w, info in expected]
    assert [w for w, _info in top] == pytest.approx([w for w, _info in expected])
    weights = np.array([w for w, _info in dets])
    assert got["n_dets"] == len(dets) and got["sum_w2"] == pytest.approx((weights**2).sum())


def test_numpy_bools_are_written_as_json_booleans(tmp_path):
    """A numpy bool in the report (``manifold_check['certified']``) made rank 0's write raise, so rank 0 left the
    collectives and the other ranks hung (review GS8 regression)."""
    path = tmp_path / "gs.json"
    save_gs_statistics({"certified": np.bool_(True), "flags": np.array([True, False])}, str(path))
    data = json.loads(path.read_text())
    assert data["certified"] is True and data["flags"] == [True, False]


# ---- members: the statistics of a union are the scaled sum of the members' partials -------------------------------


def _member_split():
    """Two disjoint-support members (N_imp = 2 and N_imp = 1) with distinct energies, and their union."""
    psis = _make_psis()  # state 0 mixes N_imp = 2 and 1 dets; split by determinant instead:
    member_a = [ManyBodyState({_det([0, 1, 2, 4]): 0.8, _det([0, 1, 3, 5]): 0.6})]
    member_b = [psis[1], ManyBodyState({_det([1, 2, 5]): 1.0})]
    return member_a, np.array([-1.0]), member_b, np.array([-0.7, -0.4])


def test_union_statistics_equal_the_scaled_member_partials():
    from impurityModel.ed.gs_statistics import _boltzmann_weights

    a, ea, b, eb = _member_split()
    tau = 0.5
    es = np.concatenate([ea, eb])
    thermal_rho = np.zeros((N_ORBS, N_ORBS), dtype=complex)
    union = _statistics(_FakeBasis(), a + b, es, tau, thermal_rho, IMPURITY)

    w = _boltzmann_weights(es, tau)
    scales = [w[:1].sum(), w[1:].sum()]
    parts = [
        gs_statistics_partials(_FakeBasis(), a, ea, tau),
        gs_statistics_partials(_FakeBasis(), b, eb, tau),
    ]
    got = assemble_gs_statistics(parts, scales, es, tau, thermal_rho, IMPURITY, channel_indices_of(_FakeBasis()))

    # The one-shot union lists every config in every state's table, with weight 0 for the configs that state
    # does not have; a member only knows its own configs.  Compare without those all-zero rows.
    def _nonzero(stats):
        stats = dict(stats)
        stats["per_state"] = [
            {**st, "rows": [r for r in st["rows"] if r["weight"] != 0.0]} for st in stats["per_state"]
        ]
        return stats

    assert _numerically_equal(_nonzero(got), _nonzero(union))


def _numerically_equal(x, y, tol=1e-12):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_numerically_equal(x[k], y[k], tol) for k in x)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(_numerically_equal(p, q, tol) for p, q in zip(x, y))
    if isinstance(x, (float, np.floating)):
        return abs(x - y) <= tol * max(1.0, abs(y))
    if isinstance(x, np.ndarray):
        return np.allclose(x, y, rtol=0, atol=tol)
    return x == y


def test_union_entanglement_equals_the_one_shot_entanglement():
    from impurityModel.ed.gs_statistics import _boltzmann_weights

    a, ea, b, eb = _member_split()
    tau, es = 0.5, np.concatenate([ea, eb])
    expected = _entanglement(_FakeBasis(), a + b, es, tau)
    parts = [entanglement_partials(compute_impurity_rdm(_FakeBasis(), m), e, tau) for m, e in ((a, ea), (b, eb))]
    w = _boltzmann_weights(es, tau)
    scales = [float(w[: len(ea)].sum()), float(w[len(ea) :].sum())]
    assert _numerically_equal(assemble_entanglement(parts, scales, None, es, tau), expected)
    # In the union's (sorted) order: the same data, permuted; the thermal and mixture entropies do not move.
    order = np.argsort(es, kind="stable")
    got = assemble_entanglement(parts, scales, order, es[order], tau)
    assert _numerically_equal(got["per_state_entropy"], [expected["per_state_entropy"][k] for k in order])
    assert _numerically_equal(got["thermal_entropy"], expected["thermal_entropy"])
    assert assemble_entanglement([None, parts[0]], scales, None, es, tau) is None
