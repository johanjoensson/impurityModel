"""The self-energy of a NiO d shell against exact diagonalization, from ``calc_selfenergy``'s input to its output.

The model (10 impurity and 10 bath spin-orbitals, spin-orbit coupling, a small field along z) has everything that
once went wrong in a change of the orbital basis: the crystal field and the spin-orbit coupling do not share an
eigenbasis, and the lowest three states lie within a tenth of the temperature, so a thermal average that misses one
of them is off by 0.2 electrons in single orbitals. The ground-state sector has 190 determinants, so the reference is
computed here, in the basis of the input.
"""

import itertools
from dataclasses import replace

import numpy as np
import pytest
import scipy.sparse as sps
from mpi4py import MPI

from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant, applyOp
from impurityModel.ed.selfenergy import calc_selfenergy
from impurityModel.test.support._nio_workload import as_calc_selfenergy_args, build_selfenergy_inputs

N_IMP, N_ORB, N_ELECTRONS = 10, 20, 18


def _sector(n):
    """The determinants with ``n`` electrons as bit strings, orbital 0 first, and their positions."""
    bits = [sum(1 << (63 - o) for o in occupied) for occupied in itertools.combinations(range(N_ORB), n)]
    return bits, {b: i for i, b in enumerate(bits)}


def _matrix(op, n_from, n_to):
    bits, _ = _sector(n_from)
    _, position = _sector(n_to)
    entries = [
        (position[next(iter(key))], j, np.asarray(amp).ravel()[0])
        for j, b in enumerate(bits)
        for key, amp in applyOp(op, ManyBodyState({SlaterDeterminant((b,)): 1.0})).to_dict().items()
    ]
    rows, columns, values = zip(*entries)
    return sps.csr_matrix((values, (rows, columns)), shape=(len(position), len(bits))).toarray()


def _exact(model, tau, z):
    """The thermal density matrix of the impurity, and its self-energy ``G0^-1 - G^-1`` at the frequencies ``z``."""
    h = ManyBodyOperator(model.h0) - ManyBodyOperator(model.dc) + ManyBodyOperator(model.u4)
    levels = {n: np.linalg.eigh(_matrix(h, n, n)) for n in (N_ELECTRONS - 1, N_ELECTRONS, N_ELECTRONS + 1)}
    e, v = levels[N_ELECTRONS]
    assert e[0] < min(levels[N_ELECTRONS - 1][0][0], levels[N_ELECTRONS + 1][0][0])
    weights = np.exp(-(e - e[0]) / tau)
    weights /= weights.sum()

    rho, g = np.zeros((N_IMP, N_IMP), dtype=complex), np.zeros((len(z), N_IMP, N_IMP), dtype=complex)
    for n_final, kind, sign in ((N_ELECTRONS - 1, "a", -1), (N_ELECTRONS + 1, "c", 1)):
        e_final, v_final = levels[n_final]
        ops = [_matrix(ManyBodyOperator({((i, kind),): 1.0}), N_ELECTRONS, n_final) for i in range(N_IMP)]
        for k in np.flatnonzero(weights > 1e-12):
            amplitudes = np.array([v_final.conj().T @ (op @ v[:, k]) for op in ops])  # <final| op_i |k>
            poles = 1 / (z[:, None] - sign * (e_final - e[k]))
            if kind == "a":  # G_ij = <c+_j ... c_i>
                rho += weights[k] * amplitudes.conj() @ amplitudes.T
                g += weights[k] * np.einsum("if,jf,wf->wij", amplitudes, amplitudes.conj(), poles)
            else:  # G_ij = <c_i ... c+_j>
                g += weights[k] * np.einsum("if,jf,wf->wij", amplitudes.conj(), amplitudes, poles)

    one = np.zeros((N_ORB, N_ORB), dtype=complex)
    for ((i, _), (j, _)), value in ManyBodyOperator(model.h0).to_dict().items():
        one[i, j] = value
    for ((i, _), (j, _)), value in ManyBodyOperator(model.dc).to_dict().items():
        one[i, j] -= value
    g0 = np.linalg.inv(z[:, None, None] * np.eye(N_ORB) - one)[:, :N_IMP, :N_IMP]
    return rho, np.linalg.inv(g0) - np.linalg.inv(g)


@pytest.mark.mpi
@pytest.mark.parametrize(
    "basis_options, solver_options, rho_error, sigma_error",
    [({}, {}, 2e-5, 4e-3), ({"e_pt2_tol": 1e-9}, {"gf_pt2_tol": 1e-6}, 1e-9, 1e-4)],
    ids=["default tolerances", "tight tolerances"],
)
def test_the_nio_self_energy_is_the_exact_one(basis_options, solver_options, rho_error, sigma_error):
    """The error (of the self-energy: relative to its largest element) follows the tolerances."""
    args = as_calc_selfenergy_args(
        build_selfenergy_inputs(
            nBaths=10, n_omega=41, xi=0.096, chargeTransferCorrection=1.5, truncation_threshold=5000
        )
    )
    args["basis"] = replace(args["basis"], **basis_options)
    args["solver"] = replace(args["solver"], **solver_options)
    result = calc_selfenergy(**args, comm=MPI.COMM_WORLD)
    if MPI.COMM_WORLD.rank != 0:
        return
    meshes = args["meshes"]
    rho, sigma = _exact(args["model"], args["basis"].tau, meshes.w + 1j * meshes.delta)
    np.testing.assert_allclose(result["thermal_rho"][:N_IMP, :N_IMP], rho, atol=rho_error)
    np.testing.assert_allclose(result["sigma_real"], sigma, atol=sigma_error * np.max(np.abs(sigma)))
