r"""Self-energy estimators: the operators whose Green's function is computed, and how the self-energy is read off it.

Layer: above :mod:`greens_function` (whose ``operator_families`` argument it feeds) and :mod:`sigma`, below
:mod:`selfenergy`, which picks one by ``SolverOptions.sigma_method``.

An estimator names a family of operators ``X`` for each block of impurity orbitals. The engine returns the family's
Green's function ``G_ab(z) = <X_a (z - H + E)^-1 X_b^dag> + <X_b^dag (z + H - E)^-1 X_a>``. The leading operators of
every family are the block's own ``c`` in block order, so its leading block is the impurity Green's function.

:class:`DysonEstimator` computes ``c`` alone and takes :math:`\Sigma = G_0^{-1} - G^{-1}`. That is the difference of two
large functions, and a ``G`` that is only nearly right can turn its imaginary part positive.
:class:`ImprovedEstimator` computes ``[c, q]`` with ``q = [c, H_int]``, twice as many operators, and never subtracts
:math:`G_0^{-1}`. Its self-energy is causal whatever determinants were left out.
"""

from dataclasses import dataclass
from typing import ClassVar, Protocol

import numpy as np

from impurityModel.ed import config
from impurityModel.ed.causality import find_violation, mesh_text, orbitals_text
from impurityModel.ed.greens_function import impurity_operator_family
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator
from impurityModel.ed.sigma import get_sigma


class SelfEnergyEstimator(Protocol):
    """What :func:`selfenergy.selfenergy_from_ground_state` needs from a self-energy estimator."""

    name: ClassVar[str]

    def operator_families(self, block, solver_basis):
        """``(addition_ops, removal_ops)`` for ``block``: ``X^dag`` and ``X``."""

    def impurity_gf(self, g_family, block):
        """The ``len(block)``-wide impurity Green's function inside the family's G."""

    def sigma(self, mesh, g_families, *, delta, solver_basis, blocks):
        """``(sigmas, terms)``, one entry per block: the self-energy on ``mesh``, and the functions whose difference it
        is, by name."""


@dataclass(frozen=True)
class DysonEstimator:
    r"""The Dyson-equation estimator, :math:`\Sigma = G_0^{-1} - G^{-1}` (:func:`sigma.get_sigma`)."""

    name: ClassVar[str] = "dyson"

    def operator_families(self, block, solver_basis=None):
        return impurity_operator_family(block)

    def impurity_gf(self, g_family, block):
        return g_family

    def sigma(self, mesh, g_families, *, delta, solver_basis, blocks):
        sigmas, terms = get_sigma(
            omega_mesh=mesh,
            impurity_orbitals=solver_basis.total_impurity_orbitals,
            nBaths=solver_basis.sum_bath_states,
            gs=g_families,
            h0op=solver_basis.h0_solve,
            delta=delta,
            blocks=blocks,
            return_components=True,
        )
        return sigmas, [{"G0^-1": g0_inv, "G^-1": g_inv} for g0_inv, g_inv in terms]


@dataclass(frozen=True, eq=False)
class ImprovedEstimator:
    r"""The symmetric improved estimator (Kugler, Phys. Rev. B 105, 245132 (2022)).

    With ``q = [c, H_int]`` and the Green's function of ``[c, q]`` in blocks,

    .. math:: \Sigma = \Sigma_{HF} + G_{qq} - G_{qc} G_{cc}^{-1} G_{cq} .

    The last two terms are the inverse of a block of the inverse of the whole. The recurrence gives a causal Green's
    function whatever determinants it leaves out, so this self-energy is causal too.

    ``static`` is the static part :math:`\Sigma_{HF} = \langle\{q, c^\dagger\}\rangle` on all impurity orbitals. The
    operators that are used are ``q' = q - static c``. The formula gives the same for any multiple of ``c`` that is
    taken out of ``q``. In numbers it does not: the static part is up to a hundred times larger than what fluctuates,
    and left in ``q`` it has to cancel between the last two terms. Taken out, ``c`` and ``q'`` are orthogonal in the
    sense of the anticommutator, a Gram-Schmidt step made once for all thermal states.
    """

    name: ClassVar[str] = "improved"
    static: np.ndarray

    def operator_families(self, block, solver_basis):
        c = impurity_operator_family(block)[1]
        # What is taken out is rounded: the last bits of `static` depend on the number of ranks, and a restarted run
        # must build the same operators to find its finished parts. Adding zero turns -0.0 into 0.0.
        taken_out = np.round(self.static[np.ix_(block, block)], 6) + 0.0
        q = [
            c_i.commutator(solver_basis.h_int)
            - ManyBodyOperator({((orbital, "a"),): value for orbital, value in zip(block, row) if value != 0})
            for c_i, row in zip(c, taken_out)
        ]
        removal = c + q
        return [op.adjoint() for op in removal], removal

    def impurity_gf(self, g_family, block):
        return g_family[:, : len(block), : len(block)]

    def sigma(self, mesh, g_families, *, delta, solver_basis, blocks):
        sigmas, terms = [], []
        for block, g in zip(blocks, g_families):
            n = len(block)
            through_c = g[:, n:, :n] @ np.linalg.solve(g[:, :n, :n], g[:, :n, n:])
            sigmas.append(self.static[np.ix_(block, block)] + g[:, n:, n:] - through_c)
            terms.append({"G_qq": g[:, n:, n:], "G_qc G^-1 G_cq": through_c})
        return sigmas, terms


#: A self-energy whose first moment (an energy squared) is smaller has no spectral weight to lose.
_NO_WEIGHT = 1e-10
#: The smallest missing part of the spectral weight that is reported.
_LOST_WEIGHT_WORTH_NAMING = 1e-2

#: The frequency axes, in the order :func:`~impurityModel.ed.greens_function.get_Greens_function` returns them.
AXES = ("Matsubara", "real-frequency")


@dataclass(frozen=True)
class SolvedBlock:
    """One block of impurity orbitals: its Green's function and self-energy by the estimator of this name, and where
    the self-energy is not causal (:class:`~impurityModel.ed.causality.Violation`).

    ``green``, ``sigma`` and ``violations`` are dicts with the axes asked for (:func:`axes`). ``weight`` is the total
    weight ``<{X_a, X_b^dag}>`` of the estimator's operators ``X`` that the calculation started from.
    """

    orbitals: list
    estimator: str
    weight: np.ndarray
    green: dict
    sigma: dict
    violations: dict

    def failing(self, tol):
        """The violations larger than ``tol``."""
        return {axis: v for axis, v in self.violations.items() if v.ratio > tol}

    def describe(self, violations, meshes):
        """``violations`` in words, one text each."""
        who = orbitals_text(self.orbitals)
        mesh = {axis: points for axis, (points, _delta) in axes(meshes).items()}
        return [
            f"The {axis} self-energy of {who}: {violation.describe(mesh[axis], self.orbitals)}"
            for axis, violation in violations.items()
        ]

    def change_from(self, other, meshes):
        """The largest difference to the self-energy of ``other`` on each axis, in words."""
        parts = []
        for axis, (mesh, _delta) in axes(meshes).items():
            change = np.abs(self.sigma[axis] - other.sigma[axis]).max(axis=(1, 2))
            k = int(np.argmax(change))
            parts.append(f"{change[k]:.2g} at w = {mesh_text(mesh[k])}")
        return " and ".join(parts)

    def lost_weight(self, sigma_moment_1):
        """In words, how much of the spectral weight of the self-energy is missing, or ``None`` if it is all there.

        Only the improved estimator can lose it: the weight is that of its operators ``q'``, and their action on a
        thermal state may leave the occupation windows of the calculation. The exact weight is the first moment of
        the self-energy, given on all impurity orbitals.
        """
        n = len(self.orbitals)
        if self.estimator != ImprovedEstimator.name:
            return None
        exact = float(np.trace(sigma_moment_1[np.ix_(self.orbitals, self.orbitals)]).real)
        lost = 1.0 - float(np.trace(self.weight[n:, n:]).real) / exact if exact > _NO_WEIGHT else 0.0
        if lost <= _LOST_WEIGHT_WORTH_NAMING:
            return None
        return (
            f"{lost:.1%} of the spectral weight of the improved self-energy of {orbitals_text(self.orbitals)} is "
            "missing: the occupation windows cut it off. Wider windows (a larger dN) bring it back."
        )


def axes(meshes):
    """The frequency axes asked for, as ``{name: (mesh, broadening)}``; the names are :data:`AXES`."""
    both = zip(AXES, ((meshes.iw, 0.0), (meshes.w, meshes.delta)))
    return {axis: (mesh, delta) for axis, (mesh, delta) in both if mesh is not None}


def solve_blocks(estimator, families, blocks, meshes, solver_basis):
    """One :class:`SolvedBlock` for each of ``blocks``, from the Green's functions of ``estimator``'s operators.

    ``families`` are the blocks' functions on the Matsubara axis, on the real axis, and their total weights (rank 0
    of :func:`~impurityModel.ed.greens_function.get_Greens_function`).
    """
    *functions, weights = families
    solved = [SolvedBlock(block, estimator.name, weight, {}, {}, {}) for block, weight in zip(blocks, weights)]
    by_axis = dict(zip(AXES, functions))
    for axis, (mesh, delta) in axes(meshes).items():
        sigmas, terms = estimator.sigma(mesh, by_axis[axis], delta=delta, solver_basis=solver_basis, blocks=blocks)
        for block, g, sigma, parts in zip(solved, by_axis[axis], sigmas, terms):
            block.green[axis] = estimator.impurity_gf(g, block.orbitals)
            block.sigma[axis] = sigma
            violation = find_violation(sigma, parts)
            if violation is not None:
                block.violations[axis] = violation
    return solved


def make_estimator(sigma_method, static) -> SelfEnergyEstimator:
    """The estimator called ``sigma_method`` (one of :data:`config.SIGMA_METHODS`). ``static`` is the static self-energy
    on all impurity orbitals."""
    if sigma_method not in config.SIGMA_METHODS:
        raise ValueError(f"unknown sigma_method {sigma_method!r}: expected one of {', '.join(config.SIGMA_METHODS)}")
    return ImprovedEstimator(static) if sigma_method == ImprovedEstimator.name else DysonEstimator()
