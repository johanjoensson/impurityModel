r"""Self-energy estimators: which operator family the Green's-function engine resolves, and how
the self-energy is read off it.

Layer: above :mod:`greens_function` (whose ``operator_families`` seam it feeds) and
:mod:`sigma`, below :mod:`selfenergy`, which picks one by ``SolverOptions.sigma_method``.

An estimator answers three questions:

* :meth:`~SelfEnergyEstimator.operator_families` -- which operators ``X`` to resolve for a
  block. The engine returns the Green's function of that family,
  ``G_ab(z) = <X_a (z - H + E)^-1 X_b^dag> + <X_b^dag (z + H - E)^-1 X_a>``, from addition seeds
  ``X^dag |psi>`` and removal seeds ``X |psi>``. By contract the family's leading
  ``len(block)`` operators are the block's own ``c`` in block order.
* :meth:`~SelfEnergyEstimator.impurity_gf` -- the impurity Green's function inside that
  family's G (the leading block).
* :meth:`~SelfEnergyEstimator.sigma` -- the self-energy from the family's G.

:class:`DysonEstimator` is the production estimator: the family is just ``c``, and
:math:`\Sigma = G_0^{-1} - G^{-1}`. The symmetric improved estimator resolves ``X = [c, q]``
with ``q = [c, H_int]`` (so the removal side needs width ``2n``) and reads :math:`\Sigma` off the
blocks of that G without inverting it; this module is where it plugs in. The interaction it
needs is :attr:`SolverBasis.h_int <impurityModel.ed.solver_basis.SolverBasis.h_int>`, defined
against the same ``h0_solve`` the Dyson estimator subtracts, so the two estimators measure the
same :math:`\Sigma`.
"""

from dataclasses import dataclass
from typing import ClassVar, Protocol

from impurityModel.ed import config
from impurityModel.ed.causality import find_violation, orbitals_text
from impurityModel.ed.greens_function import impurity_operator_family
from impurityModel.ed.sigma import get_sigma


class SelfEnergyEstimator(Protocol):
    """What :func:`selfenergy.calc_selfenergy` needs from a self-energy estimator."""

    name: ClassVar[str]

    def operator_families(self, block, solver_basis):
        """``(addition_ops, removal_ops)`` for ``block``: ``X^dag`` and ``X``, leading ``c`` first."""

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


#: The frequency axes, in the order :func:`~impurityModel.ed.greens_function.get_Greens_function` returns them.
AXES = ("Matsubara", "real-frequency")

#: ``SolverOptions.sigma_method`` -> estimator class. Its keys are :data:`config.SIGMA_METHODS`.
ESTIMATORS = {DysonEstimator.name: DysonEstimator}


@dataclass(frozen=True)
class SolvedBlock:
    """One block of impurity orbitals: its Green's function and self-energy, and where the self-energy is not causal
    (:class:`~impurityModel.ed.causality.Violation`). Each is a dict with the axes asked for (:func:`axes`)."""

    orbitals: list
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


def axes(meshes):
    """The frequency axes asked for, as ``{name: (mesh, broadening)}``; the names are :data:`AXES`."""
    both = zip(AXES, ((meshes.iw, 0.0), (meshes.w, meshes.delta)))
    return {axis: (mesh, delta) for axis, (mesh, delta) in both if mesh is not None}


def solve_blocks(estimator, families, blocks, meshes, solver_basis):
    """One :class:`SolvedBlock` for each of ``blocks``, from the Green's functions of ``estimator``'s operators.

    ``families`` is what :func:`~impurityModel.ed.greens_function.get_Greens_function` returns on the root rank: the
    blocks' functions on the Matsubara and on the real axis.
    """
    solved = [SolvedBlock(block, {}, {}, {}) for block in blocks]
    by_axis = dict(zip(AXES, families))
    for axis, (mesh, delta) in axes(meshes).items():
        sigmas, terms = estimator.sigma(mesh, by_axis[axis], delta=delta, solver_basis=solver_basis, blocks=blocks)
        for block, g, sigma, parts in zip(solved, by_axis[axis], sigmas, terms):
            block.green[axis] = estimator.impurity_gf(g, block.orbitals)
            block.sigma[axis] = sigma
            violation = find_violation(sigma, parts)
            if violation is not None:
                block.violations[axis] = violation
    return solved


def make_estimator(sigma_method: str) -> SelfEnergyEstimator:
    """The estimator ``sigma_method`` names; ``ValueError`` for any other value."""
    if sigma_method not in config.SIGMA_METHODS:
        raise ValueError(
            f"Unknown sigma_method {sigma_method!r}; expected one of {', '.join(map(repr, config.SIGMA_METHODS))}"
        )
    return ESTIMATORS[sigma_method]()
