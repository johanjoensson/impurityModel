"""Rotating the single-particle basis: ``rotate_two_body``, and results that do not depend on the basis."""

from itertools import combinations

import numpy as np

from impurityModel.ed.basis_transcription import build_dense_matrix
from impurityModel.ed.lie_algebra import extract_tensors, rotate_two_body
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant, applyOp, inner
from impurityModel.test.support.basis_rotation import rotate_operator


def _random_unitary(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    # Fix the phase so q is deterministic-ish (not required, just tidy).
    return q @ np.diag(np.exp(-1j * np.angle(np.diag(r))))


def _sd(occupied, n_orbs):
    n_bytes = (n_orbs + 7) // 8
    data = bytearray(n_bytes)
    for orb in occupied:
        data[orb // 8] |= 1 << (7 - (orb % 8))
    return SlaterDeterminant.from_bytes(bytes(data))


def _dense_matrix(op, n_orb, n_elec):
    """<det_a|op|det_b> over the complete n_elec-particle sector of n_orb orbitals."""
    dets = [_sd(occ, n_orb) for occ in combinations(range(n_orb), n_elec)]
    states = [ManyBodyState({d: 1.0}) for d in dets]
    n = len(states)
    mat = np.zeros((n, n), dtype=complex)
    for b, sb in enumerate(states):
        col = applyOp(op, sb)
        for a, sa in enumerate(states):
            mat[a, b] = inner(sa, col)
    return mat


def _hubbard_dimer_operator():
    """2-site Hubbard: orbitals 0,1 = sites (up); 2,3 = sites (down)."""
    t, u = 0.9, 2.3
    terms = {}
    # hopping (spin up: 0<->1, spin down: 2<->3)
    for a, b in ((0, 1), (2, 3)):
        terms[((a, "c"), (b, "a"))] = -t
        terms[((b, "c"), (a, "a"))] = -t
    # on-site U n_up n_dn, normal-ordered: c†_up c†_dn c_dn c_up
    for up, dn in ((0, 2), (1, 3)):
        terms[((up, "c"), (dn, "c"), (dn, "a"), (up, "a"))] = u
    return ManyBodyOperator(terms)


def test_rotating_back_recovers_the_two_body_tensor():
    """Rotating by U and then by U† gives the original tensor; rotating by the identity changes nothing."""
    _h, v, _const = extract_tensors(_hubbard_dimer_operator(), n_orb=4)
    u = _random_unitary(4, seed=1)
    np.testing.assert_allclose(rotate_two_body(rotate_two_body(v, u), u.conj().T), v, atol=1e-12)
    np.testing.assert_allclose(rotate_two_body(v, np.eye(4, dtype=complex)), v, atol=1e-14)


def test_python_basis_rotation_spectrum_invariant():
    """The many-body spectrum is invariant under a single-particle basis rotation.

    This is the decisive check of the two-body rotation index convention: it would
    fail for any inconsistency between rotate_two_body and extract_tensors' V.
    """
    op = _hubbard_dimer_operator()
    u = _random_unitary(4, seed=2)
    op_rot = rotate_operator(op, u)

    for n_elec in (1, 2, 3):
        ev = np.linalg.eigvalsh(_dense_matrix(op, 4, n_elec))
        ev_rot = np.linalg.eigvalsh(_dense_matrix(op_rot, 4, n_elec))
        np.testing.assert_allclose(ev, ev_rot, atol=1e-10)


def _full_fock(n_orb):
    return [_sd(occ, n_orb) for ne in range(n_orb + 1) for occ in combinations(range(n_orb), ne)]


def _trace_spectral_function(op, n_orb, omegas):
    """Tr A(omega) = -Im Tr G(omega) / pi over the full Fock space (basis-invariant)."""
    dets = _full_fock(n_orb)
    states = [ManyBodyState({d: 1.0}) for d in dets]
    n = len(states)

    def mat(o):
        m = np.zeros((n, n), dtype=complex)
        for j, sj in enumerate(states):
            col = applyOp(o, sj)
            for i, si in enumerate(states):
                m[i, j] = inner(si, col)
        return m

    h = mat(op)
    evals, evecs = np.linalg.eigh(h)
    e0, psi = evals[0], evecs[:, 0]
    c = [mat(ManyBodyOperator({((p, "a"),): 1.0})) for p in range(n_orb)]
    cdag = [ci.conj().T for ci in c]
    eye = np.eye(n)
    out = []
    for omega in omegas:
        r_add = np.linalg.inv(omega * eye - (h - e0 * eye))
        r_rem = np.linalg.inv(omega * eye + (h - e0 * eye))
        tr_g = sum(
            psi.conj() @ c[p] @ r_add @ cdag[p] @ psi + psi.conj() @ cdag[p] @ r_rem @ c[p] @ psi for p in range(n_orb)
        )
        out.append(-np.imag(tr_g) / np.pi)
    return np.array(out)


def test_pipeline_rotated_basis_matches_unrotated():
    """Re-expressing H in a rotated single-particle basis and running the real Basis
    pipeline reproduces the ground-state spectrum and the (basis-invariant) spectral
    function."""
    from impurityModel.ed.manybody_basis import Basis

    op = _hubbard_dimer_operator()
    u = _random_unitary(4, seed=5)
    op_rot = rotate_operator(op, u)

    # Full many-body spectrum through the real Basis.build_dense_matrix machinery.
    all_dets = _full_fock(4)
    kw = dict(impurity_orbitals={0: [[0, 1, 2, 3]]}, bath_states=({0: [[]]}, {0: [[]]}), verbose=False)

    def spectrum(o):
        basis = Basis(initial_basis=all_dets, **kw)
        return np.sort(np.linalg.eigvalsh(np.asarray(build_dense_matrix(basis, o))))

    np.testing.assert_allclose(spectrum(op), spectrum(op_rot), atol=1e-10)

    # The trace spectral function (GF poles) is invariant under the basis rotation.
    omegas = np.array([0.3 + 0.1j, 1.0 + 0.1j, 2.5 + 0.1j, -1.5 + 0.1j])
    np.testing.assert_allclose(
        _trace_spectral_function(op, 4, omegas),
        _trace_spectral_function(op_rot, 4, omegas),
        atol=1e-9,
    )
