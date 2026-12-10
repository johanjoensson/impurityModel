"""probe_basis_cost: the measured ground-state cost of a basis, and its extrapolation."""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.api import BasisOptions, ImpurityModel, atomic_u4, probe_basis_cost
from impurityModel.ed.basis_cost import extrapolate_determinants


def _rotate_u4(u4, T):
    return np.einsum("ia,jb,ijkl,kc,ld->abcd", np.conj(T), np.conj(T), u4, T, T, optimize=True)


def _d_shell(R=None):
    """A d shell with an axial crystal field, one bath orbital per spin-orbital, in spherical harmonics rotated by R."""
    n = 10
    m = np.tile(np.arange(-2, 3), 2)
    h_imp = np.diag(-1.0 + 0.05 * m.astype(float) ** 2).astype(complex)
    v = 0.4 * np.eye(n, dtype=complex)
    h_bath = np.diag(-2.0 + 0.1 * np.abs(m).astype(float)).astype(complex)
    u4 = atomic_u4(2, [3.0, 0.0, 0.6, 0.0, 0.4])
    rot_to_spherical = np.eye(n, dtype=complex)
    if R is not None:
        h_imp = np.conj(R.T) @ h_imp @ R
        v = v @ R
        u4 = _rotate_u4(u4, R)
        rot_to_spherical = np.conj(R.T) @ rot_to_spherical
    model = ImpurityModel.from_blocks(
        h_imp,
        v,
        h_bath,
        u4=u4,
        dc=np.zeros((n, n), dtype=complex),
        rot_to_spherical=rot_to_spherical,
        bath_valence_conduction=(list(range(n, 2 * n)), []),
    )
    basis = BasisOptions(nominal_occ={0: 8}, mixed_valence=None, tau=1e-3)
    return model, basis


def test_random_rotation_costs_more_and_keeps_the_energy():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(10, 10)) + 1j * rng.normal(size=(10, 10))
    R, _ = np.linalg.qr(X)
    comm = MPI.COMM_WORLD
    sph = probe_basis_cost(*_d_shell(), comm=comm, det_budget=4000)
    rot = probe_basis_cost(*_d_shell(R), comm=comm, det_budget=4000)
    assert sph.energy == pytest.approx(rot.energy, abs=1e-6)
    assert rot.nnz_per_state > sph.nnz_per_state
    assert rot.cost > sph.cost
    assert sph.gf_columns <= rot.gf_columns


def test_extrapolation():
    tol = 1e-5
    # Converged at the small cap: its size is the answer.
    assert extrapolate_determinants([(100, 1e-6), (100, 1e-6)], tol, 1e9) == 100
    # residual = n^-1: 1e-5 needs 1e5 determinants.
    assert extrapolate_determinants([(1e3, 1e-3), (1e4, 1e-4)], tol, 1e9) == pytest.approx(1e5)
    # A flat residual says nothing: the ceiling.
    assert extrapolate_determinants([(1e3, 1e-3), (4e3, 1e-3)], tol, 5e6) == 5e6
    # Never below the largest probe.
    assert extrapolate_determinants([(1e3, 2e-5), (4e3, 1.1e-5)], tol, 1e9) >= 4e3
