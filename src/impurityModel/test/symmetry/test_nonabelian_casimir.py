"""``S^2`` as an operator: its eigenvalues, its symmetry, and the labels it gives a degenerate manifold."""

from itertools import combinations

import numpy as np

from impurityModel.ed.lie_algebra import discover_one_body_symmetries, is_abelian
from impurityModel.ed.ManyBodyUtils import (
    ManyBodyOperator,
    ManyBodyState,
    SlaterDeterminant,
    applyOp,
    inner,
)
from impurityModel.ed.observables import casimir_operator, make_spin_operators

# Hubbard dimer, 4 spin-orbitals. Layout: orbital = spin*2 + site, up={0,1}, down={2,3}.
T_HOP = 0.7
_HSITE = np.array([[0.0, -T_HOP], [-T_HOP, 0.0]], dtype=complex)
H_DIMER = np.kron(np.eye(2), _HSITE)  # spin-diagonal hopping

S2 = casimir_operator(*make_spin_operators([(2, 0), (3, 1)]))  # (dn, up) pairs


def _sd(occ, n=4):
    b = bytearray((n + 7) // 8)
    for o in occ:
        b[o // 8] |= 1 << (7 - o % 8)
    return SlaterDeterminant.from_bytes(bytes(b))


def _state(terms):
    psi = ManyBodyState({_sd(o): a for o, a in terms})
    return psi / psi.norm()


def test_the_symmetries_of_a_spin_degenerate_model_do_not_commute():
    assert not is_abelian(discover_one_body_symmetries(H_DIMER))


def test_detect_abelian():
    """A crystal-field-split (diagonal) one-body H has an abelian commutant."""
    h = np.diag([0.0, 0.3, 0.7, 1.1]).astype(complex)  # distinct energies
    gens = discover_one_body_symmetries(h)
    assert is_abelian(gens)


def test_s_squared_of_known_states():
    """``S (S + 1)`` of the three triplet components, the singlet and a single electron.

    ``S_-`` takes ``|0, 1>`` (both up) to ``|0, 3> - |1, 2>``, so the minus sign belongs to the triplet.
    """
    for terms, value in (
        ([([0, 1], 1.0)], 2.0),
        ([([0, 3], 1.0), ([1, 2], -1.0)], 2.0),
        ([([2, 3], 1.0)], 2.0),
        ([([0, 3], 1.0), ([1, 2], 1.0)], 0.0),
        ([([0], 1.0)], 0.75),
    ):
        psi = _state(terms)
        assert np.isclose(inner(psi, S2(psi, 0)), value, atol=1e-12)


def _matrix(apply_fn, dets):
    states = [ManyBodyState({d: 1.0}) for d in dets]
    n = len(states)
    m = np.zeros((n, n), dtype=complex)
    for j, sj in enumerate(states):
        col = apply_fn(sj)
        for i, si in enumerate(states):
            m[i, j] = inner(si, col)
    return m


def test_casimir_commutes_with_H():
    """[S^2, H] = 0 for a spin-symmetric interacting H."""
    # Hubbard dimer with on-site U (spin-symmetric).
    terms = {((a, "c"), (b, "a")): -T_HOP for a, b in ((0, 1), (1, 0), (2, 3), (3, 2))}
    for up, dn in ((0, 2), (1, 3)):
        terms[((up, "c"), (dn, "c"), (dn, "a"), (up, "a"))] = 2.5
    hOp = ManyBodyOperator(terms)

    dets = [_sd(list(o)) for ne in range(5) for o in combinations(range(4), ne)]
    h_mat = _matrix(lambda psi: applyOp(hOp, psi), dets)
    c_mat = _matrix(lambda psi: S2(psi, 0), dets)
    assert np.linalg.norm(h_mat @ c_mat - c_mat @ h_mat) < 1e-10


def test_multiplet_labeling():
    """A degenerate singlet+triplet manifold is labeled S=0 (x1) and S=1 (x3), with degeneracy 2S+1."""
    from impurityModel.ed.observables import casimir_to_quantum_number, manifold_observable_values

    # Two spatial orbitals (up:0/dn:2, up:1/dn:3), one electron each -> singlet + triplet.
    manifold = ManyBodyState.from_states(
        [
            _state([([0, 1], 1.0)]),  # both up (triplet S_z=+1)
            _state([([2, 3], 1.0)]),  # both down (triplet S_z=-1)
            _state([([0, 3], 1.0)]),  # up0 + dn1 (mixes singlet/triplet)
            _state([([2, 1], 1.0)]),  # dn0 + up1 (mixes singlet/triplet)
        ]
    )
    energies = np.zeros(4)  # degenerate manifold

    s2_vals = manifold_observable_values(manifold, energies, lambda blk: S2.apply_block(blk, 0))
    s_labels = sorted(round(casimir_to_quantum_number(v), 6) for v in s2_vals)
    assert s_labels == [0.0, 1.0, 1.0, 1.0]  # one singlet, one triplet (2S+1=3 states)
    assert sum(np.isclose(casimir_to_quantum_number(v), 1.0) for v in s2_vals) == 3
    assert sum(np.isclose(casimir_to_quantum_number(v), 0.0) for v in s2_vals) == 1


def test_manifold_matrices_reproduce_the_values_and_expose_the_blocks():
    """The k-th sorted eigenvalue of each block is the value written to slot k; the block is the Hermitian <m|S^2|n>."""
    from impurityModel.ed.observables import manifold_observable_matrices, manifold_observable_values

    manifold = ManyBodyState.from_states(
        [
            _state([([0, 1], 1.0)]),
            _state([([2, 3], 1.0)]),
            _state([([0, 3], 1.0)]),
            _state([([2, 1], 1.0)]),
        ]
    )
    energies = np.zeros(4)

    def apply_op(blk):
        return S2.apply_block(blk, 0)

    groups, blocks = manifold_observable_matrices(manifold, energies, apply_op)
    assert len(groups) == 1 and len(blocks) == 1
    np.testing.assert_array_equal(np.sort(groups[0]), np.arange(4))
    np.testing.assert_allclose(blocks[0], blocks[0].conj().T, atol=1e-14)
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(blocks[0])), [0.0, 2.0, 2.0, 2.0], atol=1e-12)
    values = manifold_observable_values(manifold, energies, apply_op)
    np.testing.assert_allclose(np.sort(values), [0.0, 2.0, 2.0, 2.0], atol=1e-12)

    # Split energies: two manifolds, groups in ascending energy.
    split = np.array([0.0, 0.0, 1.0, 1.0])
    groups, blocks = manifold_observable_matrices(manifold, split, apply_op)
    assert [sorted(g.tolist()) for g in groups] == [[0, 1], [2, 3]]
    assert [b.shape for b in blocks] == [(2, 2), (2, 2)]
