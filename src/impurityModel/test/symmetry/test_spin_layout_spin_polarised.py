"""The spin layout of a spin-polarised impurity, read off its rotation to spherical harmonics.

The fixture is the 10x10 Ni impurity block of the collinear AFM NiO archive (group ``NiUp 5``,
``AFM_NiO/impmod/8_BathStates_linked_chainGeometry/outdir-2026-11-09/outdir-3``). The two spins differ by up to 3e-3 in
the crystal field, so diagonalising each spin on its own gives them different orbitals: the two spins of an orbital can
then no longer be paired.
"""

import numpy as np

from impurityModel.ed.lie_algebra import tensors_to_operator
from impurityModel.ed.spin_pairs import _pairs_from_rotated_splus, spin_layout

N = 10
ALL = list(range(N))
DN, UP = slice(0, 5), slice(5, 10)
EXPECTED_PAIRS = [(k, k + 5) for k in range(5)]


def _matrix(entries):
    m = np.zeros((N, N), dtype=complex)
    for (i, j), value in entries.items():
        m[i, j] = value
    return m


#: Impurity block of ``H solver`` (real; the imaginary part is below 3e-4 and irrelevant here).
H_IMP = _matrix(
    {
        (i, i): e
        for i, e in enumerate(
            (-0.1782320292, -0.1761057327, -0.1753669281, -0.1761057327, -0.1753669281)
            + (-0.1785777743, -0.1763349405, -0.178239286, -0.1763349405, -0.178239286)
        )
    }
    | {(1, 2): 0.0001996244, (3, 4): 0.0001996244, (6, 7): 0.0001831449, (8, 9): 0.0001831449}
)
H_IMP += np.triu(H_IMP, 1).T
#: ``Rot to spherical`` of the archive (spherical -> input).
ROT = _matrix(
    {
        (0, 2): 1.0,
        (1, 0): 0.81443166002,
        (1, 3): 0.41030437878 - 0.4103064561j,
        (2, 0): -0.41030437878 - 0.4103064561j,
        (2, 3): 0.81443166002,
        (3, 1): 0.4103064561 + 0.41030437878j,
        (3, 4): -0.81443166002,
        (4, 1): 0.81443166002j,
        (4, 4): 0.41030437878 + 0.4103064561j,
        (5, 7): 1.0,
        (6, 5): 0.82222925968,
        (6, 8): 0.40245578838 - 0.40245295741j,
        (7, 5): -0.40245578838 - 0.40245295741j,
        (7, 8): 0.82222925968,
        (8, 6): 0.40245295741 + 0.40245578838j,
        (8, 9): -0.82222925968,
        (9, 6): 0.82222925968j,
        (9, 9): 0.40245578838 + 0.40245295741j,
    }
)


def _layout(u):
    """The layout of the model written in the basis of the columns of ``u``."""
    op = tensors_to_operator(u.conj().T @ H_IMP @ u)
    return spin_layout(op, {0: [ALL]}, ({}, {}), u.conj().T @ ROT, N)


def _eigenbasis(h_dn, h_up):
    u = np.zeros((N, N), dtype=complex)
    u[DN, DN], u[UP, UP] = np.linalg.eigh(h_dn)[1], np.linalg.eigh(h_up)[1]
    return u


def test_the_archives_own_basis_is_collinear():
    layout = _layout(np.eye(N, dtype=complex))
    assert sorted(layout.imp_pairs) == EXPECTED_PAIRS
    assert layout.grade in ("collinear", "su2")
    assert layout.labelled


def test_the_same_orbitals_for_both_spins_keep_the_pairing():
    h = 0.5 * (H_IMP[DN, DN] + H_IMP[UP, UP])
    u = _eigenbasis(h, h)
    assert sorted(_pairs_from_rotated_splus(ALL, u.conj().T @ ROT)) == EXPECTED_PAIRS
    layout = _layout(u)
    assert sorted(layout.imp_pairs) == EXPECTED_PAIRS
    assert layout.labelled


def test_different_orbitals_for_the_two_spins_lose_the_pairing_and_the_layout_says_so():
    u = _eigenbasis(H_IMP[DN, DN], H_IMP[UP, UP])
    assert _pairs_from_rotated_splus(ALL, u.conj().T @ ROT) is None
    assert any(r.startswith("rotation:") for r in _layout(u).rejected)
