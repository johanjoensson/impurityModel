"""The ground state has the quantum numbers of the Hamiltonian's symmetries.

The model is a cubic d-shell: an ``eg``/``t2g`` crystal field on 5 spatial orbitals in the down-then-up spin layout,
with a genuine Slater-Condon interaction and a hybridising bath. It conserves the charge and the total spin.
"""

import numpy as np

from impurityModel.ed.cipsi_solver import CIPSISolver
from impurityModel.ed.eigensolvers import Within
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.observables import (
    casimir_operator,
    casimir_to_quantum_number,
    make_spin_operators,
    manifold_observable_values,
)
from impurityModel.ed.spin_pairs import bath_spin_pairs, impurity_spin_pairs
from impurityModel.test.support.cubic_d_shell import cubic_d_shell
from impurityModel.test.support.testtol import ORACLE_E_PT2_TOL


def test_the_ground_state_is_a_spin_eigenstate():
    """The produced state, not the operators: ``S_z`` and ``S^2`` on a ``calc_gs``-style solve.

    ``H`` commutes with total spin, so its ground state carries good ``S_z`` and ``S^2``. On this
    two-electron sector the ground state is the ``S = 1`` triplet: ``S_z = -1, 0, +1``.
    """
    # One bath set, not two: the full 30-orbital layout takes ~60 s here, and the property under
    # test (good Sz / S^2 on the produced state) does not depend on having a conduction bath.
    _h_op, h_full, impurity_orbitals, bath_states = cubic_d_shell(n_bath_sets=1)
    pairs = impurity_spin_pairs(impurity_orbitals) + bath_spin_pairs(bath_states)
    s_plus, s_minus, s_z = make_spin_operators(pairs)

    basis = Basis.from_occupation(
        impurity_orbitals,
        bath_states,
        nominal_impurity_occ={0: 2},
        tau=1e-3,
        # Capped, which is both faster and closer to production: spin purity has to survive a
        # budget, not just the exact limit. Uncapped this model reaches 3589 determinants and
        # |S^2 - 2| ~ 5e-15; at this cap it is ~1e-8, still a clean quantum number.
        truncation_threshold=800,
        verbose=False,
        comm=None,
    )
    solver = CIPSISolver(basis)
    # Determinant-by-determinant selection (no orbits, unlike the production solve): the triplet's Sz = 0 member
    # sits ~r/5 off the Sz = +-1 pair (1.9e-6 at the 1e-5 default, 1.8e-9 here), so converge past the default.
    solver.expand(
        h_full,
        Within.thermal(solver.basis.tau),
        dense_cutoff=2000,
        de2_min=1e-10,
        slaterWeightMin=1e-12,
        e_pt2_tol=ORACLE_E_PT2_TOL,
    )
    # Six, not four: the ground state is a 3-fold triplet with a second triplet ~1e-5 above it.
    # `manifold_observable_values` diagonalises the observable inside each degenerate group, so a
    # request that cuts a group in half yields the eigenvalues of a *truncated* block -- which is
    # not a quantum number and reads as a spurious failure (measured <Sz> = -0.88).
    es, psis = solver.get_eigenvectors(
        h_full, Within.thermal(solver.basis.tau), dense_cutoff=2000, slaterWeightMin=1e-12
    )

    # A degenerate block is only defined up to a rotation inside the manifold, so the physical
    # values come from diagonalising the observable on it -- the same route calc_gs's own
    # Casimir reporting takes (groundstate.py, manifold_observable_values).
    psis_blk = psis if isinstance(psis, ManyBodyState) else ManyBodyState.from_states(psis)
    s2_op = casimir_operator(s_plus, s_minus, s_z)
    sz_values = np.real(manifold_observable_values(psis_blk, es, lambda blk: s_z.apply_block(blk, 0)))
    s2_values = np.real(manifold_observable_values(psis_blk, es, lambda blk: s2_op.apply_block(blk, 0)))

    ground = np.abs(np.asarray(es) - es[0]) < 1e-6
    assert ground.sum() == 3, f"expected a 3-fold ground manifold, got {ground.sum()} (energies {es})"

    # Good quantum numbers: Sz must be a half-integer and S(S+1) must come from a half-integer S.
    for value in sz_values[ground]:
        assert abs(2 * value - round(2 * value)) < 1e-6, f"<Sz> = {value} is not a half-integer"
    np.testing.assert_allclose(sorted(np.round(sz_values[ground], 9)), [-1.0, 0.0, 1.0], atol=1e-6)
    for value in s2_values[ground]:
        spin = casimir_to_quantum_number(value)
        assert abs(2 * spin - round(2 * spin)) < 1e-6, f"<S^2> = {value} does not correspond to a half-integer S"
        assert abs(spin - 1.0) < 1e-6, f"expected an S = 1 ground triplet, got S = {spin}"
