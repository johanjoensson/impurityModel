"""The improved self-energy estimator (``ed/sigma_estimators.py``): its formula, its rounding errors, its purpose.

``test_gf_operator_families`` checks the Green's functions it is built from.
"""

import contextlib
import io
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from impurityModel.ed import atomic_physics
from impurityModel.ed.causality import find_violation
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator
from impurityModel.ed.model import BasisOptions, ImpurityModel, Meshes, SolverOptions
from impurityModel.ed.selfenergy import calc_selfenergy
from impurityModel.ed.sigma_estimators import ImprovedEstimator, SolvedBlock

BLOCK = [1, 4]  # two of the impurity's orbitals, not the first ones
W = np.linspace(-2, 2, 9)


def _poles(static, fluctuating, rng):
    """A self-energy with this static part and with poles of this size, and the Green's function of ``[c, [c, H_int]]``
    it belongs to: ``(G on W, Sigma on W, <{q, c^dag}>)``."""
    n = len(BLOCK)
    z = W + 0.1j
    residues = [r @ r.T for r in fluctuating * rng.normal(size=(3, n, n))]
    dynamic = sum(r / (z[:, None, None] - e) for r, e in zip(residues, (-0.7, 0.2, 1.1)))
    sigma = static + dynamic
    green = np.linalg.inv(z[:, None, None] * np.eye(n) - np.diag([0.3, -0.2]) - sigma)
    # The equations of motion: G_qc = Sigma G and G_qq = <{q, q^dag}>'s dynamic part + Sigma G Sigma.
    family = np.empty((len(W), 2 * n, 2 * n), dtype=complex)
    family[:, :n, :n], family[:, n:, :n], family[:, :n, n:] = green, sigma @ green, green @ sigma
    family[:, n:, n:] = dynamic + sigma @ green @ sigma
    return family, sigma


def _static(block_part):
    full = np.zeros((6, 6), dtype=complex)
    full[np.ix_(BLOCK, BLOCK)] = block_part
    return full


def test_the_self_energy_is_read_off_the_family():
    static = np.array([[2.0, 0.3], [0.3, 1.5]])
    family, sigma = _poles(static, 0.5, np.random.default_rng(0))
    estimator = ImprovedEstimator(_static(static))
    (found,), (terms,) = estimator.sigma(W, [family], delta=0.1, solver_basis=None, blocks=[BLOCK])
    np.testing.assert_allclose(found, sigma, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(estimator.impurity_gf(family, BLOCK), family[:, :2, :2])
    first, second = terms.values()
    np.testing.assert_allclose(static + first - second, sigma, rtol=0, atol=1e-12)


def _interaction(u=4.0):
    """A Hubbard interaction on each orbital of the block with a partner, and a hopping that is part of ``H_int``."""
    terms = {((o, "c"), (o, "a"), (o + 1, "c"), (o + 1, "a")): u for o in BLOCK}
    return ManyBodyOperator({**terms, ((1, "c"), (4, "a")): 0.25, ((4, "c"), (1, "a")): 0.25})


def test_the_static_part_is_taken_out_of_the_operators():
    static = _static(np.array([[2.0, 0.3 - 0.1j], [0.3 + 0.1j, 1.5]]))
    h_int = _interaction()
    addition, removal = ImprovedEstimator(static).operator_families(BLOCK, SimpleNamespace(h_int=h_int))
    c = [ManyBodyOperator({((o, "a"),): 1.0}) for o in BLOCK]
    assert [op.to_dict() for op in removal[:2]] == [op.to_dict() for op in c]
    for row, c_i, q in zip(static[BLOCK], c, removal[2:]):
        left = c_i.commutator(h_int) - q
        assert {k: v for k, v in left.to_dict().items() if v} == {((o, "a"),): row[o] for o in BLOCK}
    assert [op.to_dict() for op in addition] == [op.adjoint().to_dict() for op in removal]


def test_rounding_errors_in_the_static_part_give_the_same_operators():
    """The moments' last bits depend on the number of ranks. The operators name the finished parts of a stopped run."""
    from impurityModel.ed.restart import plain

    static = np.array([[2.0, 0.0], [0.0, 1.5]], dtype=complex)
    noise = np.array([[1e-15 - 1e-15j, -1e-17 + 1e-17j], [1e-17 - 1e-17j, -1e-15 + 1e-15j]])

    def operators(block_part):
        solver_basis = SimpleNamespace(h_int=_interaction())
        return repr(plain(ImprovedEstimator(_static(block_part)).operator_families(BLOCK, solver_basis)[1]))

    assert operators(static + noise) == operators(static - noise) == operators(static)


@pytest.mark.parametrize("cut, said", [(0.0, None), (0.004, None), (0.25, "25.0% of the spectral weight")])
def test_spectral_weight_that_the_windows_cut_off_is_reported(cut, said):
    moment = _static(np.diag([3.0, 1.0]))
    weight = np.diag([1.0, 1.0, 3.0 - 4 * cut, 1.0])
    block = SolvedBlock(BLOCK, ImprovedEstimator.name, weight, {}, {}, {})
    text = block.lost_weight(moment)
    assert (text is None) if said is None else (said in text and "orbitals 1, 4" in text)
    assert replace(block, estimator="dyson").lost_weight(moment) is None
    assert block.lost_weight(0 * moment) is None  # nothing to lose


# --- what it is for -------------------------------------------------------------------------------------------------


def _star(n_bath, u, half_width, v, shift):
    """One impurity orbital per spin at half filling, with ``n_bath`` levels of a semicircular bath, all shifted."""
    k = np.pi * (np.arange(n_bath) + 1) / (n_bath + 1)
    levels, hopping = half_width * np.cos(k) + shift, v * np.sin(k) * np.sqrt(2 / (n_bath + 1))
    h0 = {}
    for spin in (0, 1):
        h0[((spin, "c"), (spin, "a"))] = -u / 2
        for i in range(n_bath):
            b = 2 + spin * n_bath + i
            h0[((b, "c"), (b, "a"))] = levels[i]
            h0[((spin, "c"), (b, "a"))] = h0[((b, "c"), (spin, "a"))] = hopping[i]
    u4 = np.zeros((2, 2, 2, 2))
    u4[0, 1, 0, 1] = u4[1, 0, 1, 0] = u
    return ImpurityModel(
        h0=h0, u4=atomic_physics.getUop_from_rspt_u4(u4), impurity_orbitals={0: [0, 1]}, rot_to_spherical=np.eye(2)
    )


def _solve(e_pt2_tol=1e-4, **solver):
    basis = BasisOptions(
        nominal_occ={0: 1},
        mixed_valence=False,
        truncation_threshold=np.inf,
        chain_restrict=False,
        tau=0.002,
        e_pt2_tol=e_pt2_tol,
    )
    meshes = Meshes(iw=None, w=np.linspace(-2, 2, 401), delta=0.005)
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        result = calc_selfenergy(
            _star(7, 0.5, 0.5, 1.0, 0.02), meshes, basis, SolverOptions(**solver), comm=None, cluster_label="star"
        )
    return result["sigma_real"], said.getvalue()


def test_an_inaccurate_calculation_still_gives_a_causal_self_energy(tmp_path, monkeypatch):
    """With this coarse ground state ``G0^-1 - G^-1`` is acausal by as much as it is large. The repaired self-energy is
    causal, and closer to that of an accurate calculation (measured: off by 2e-4 instead of 0.12)."""
    monkeypatch.chdir(tmp_path)
    accurate, _ = _solve(e_pt2_tol=1e-7, gf_pt2_tol=1e-5, sigma_method="improved")
    dyson, said = _solve(sigma_causality_tol=10.0)
    assert find_violation(dyson).ratio > 0.1 and "warning (within sigma_causality_tol" in said
    repaired, said = _solve()
    assert find_violation(repaired) is None and "replaces G0^-1 - G^-1" in said
    assert np.abs(repaired - accurate).max() < 0.01 * np.abs(dyson - accurate).max()
