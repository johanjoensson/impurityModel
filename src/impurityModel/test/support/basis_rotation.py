"""Express a model in another single-particle basis, for the tests that check a result does not depend on the basis."""

import numpy as np
import scipy.sparse as sp

from impurityModel.ed.lie_algebra import extract_tensors, rotate_two_body, tensors_to_operator


def rotate_operator(op, u, tol=1e-12):
    r"""The one- and two-body operator ``op`` in the basis given by the columns of ``u`` (``U† H U``).

    Coefficients of magnitude ``<= tol`` are dropped: they are the rounding noise of the dense products.
    """
    u = np.asarray(u, dtype=complex)
    h, v, const = extract_tensors(op, n_orb=u.shape[0])
    return tensors_to_operator(u.conj().T @ h @ u, rotate_two_body(v, u), const, tol=tol)


def impurity_eigenbasis(op, impurity_orbitals, n_orb):
    """The unitary that diagonalizes the one-body part among ``impurity_orbitals`` and leaves the other orbitals alone.

    Orbitals that are not coupled are diagonalized separately, so degenerate ones are not mixed.
    """
    h = extract_tensors(op, n_orb=n_orb, two_body=False)[0]
    imp = np.asarray(sorted(impurity_orbitals))
    h_imp = h[np.ix_(imp, imp)]
    u = np.eye(n_orb, dtype=complex)
    n_parts, part = sp.csgraph.connected_components(np.abs(h_imp) > 1e-10, directed=False)
    for k in range(n_parts):
        idx = np.where(part == k)[0]
        u[np.ix_(imp[idx], imp[idx])] = np.linalg.eigh(h_imp[np.ix_(idx, idx)])[1]
    return u
