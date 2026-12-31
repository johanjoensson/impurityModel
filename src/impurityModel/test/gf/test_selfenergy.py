import json
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pytest

from impurityModel.ed import atomic_physics, selfenergy
from impurityModel.ed import gf_diagnostics as gd
from impurityModel.ed.causality import UnphysicalGreensFunctionError
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant, inner
from impurityModel.ed.model import BasisOptions, ImpurityModel, Meshes, SolverOptions


def _selfenergy_args(**overrides):
    """Grouped ``calc_selfenergy`` arguments for the single-orbital mocked-solver unit tests.

    The orchestration tests below mock ``calc_gs`` / ``get_Greens_function`` / ``get_sigma``,
    so the actual physics values are placeholders; only the plumbing matters. Override any
    field by name (e.g. ``verbosity=1``); returns the ``model, meshes, basis, solver`` kwargs
    (minus ``comm``, which each test passes explicitly).
    """
    v = dict(
        h0={((0, "c"), (0, "a")): 1.0},
        u4=np.zeros((1, 1, 1, 1)),
        iw=np.array([1j]),
        w=np.array([0.0]),
        delta=0.1,
        nominal_occ={0: 1},
        mixed_valence=False,
        impurity_orbitals={0: [0]},
        tau=0.1,
        verbosity=2,
        rot_to_spherical=np.eye(1),
        cluster_label="test",
        reort=None,
        dense_cutoff=100,
        chain_restrict=False,
        occ_cutoff=1e-12,
        truncation_threshold=100,
        slaterWeightMin=1e-12,
        dN=None,
        sparse_green=False,
    )
    v.update(overrides)
    model = ImpurityModel(
        h0=v["h0"],
        u4=atomic_physics.getUop_from_rspt_u4(v["u4"]),
        impurity_orbitals=v["impurity_orbitals"],
        rot_to_spherical=v["rot_to_spherical"],
    )
    meshes = Meshes(iw=v["iw"], w=v["w"], delta=v["delta"])
    basis = BasisOptions(
        nominal_occ=v["nominal_occ"],
        mixed_valence=v["mixed_valence"],
        dN=v["dN"],
        truncation_threshold=v["truncation_threshold"],
        chain_restrict=v["chain_restrict"],
        occ_cutoff=v["occ_cutoff"],
        slater_weight_min=v["slaterWeightMin"],
        tau=v["tau"],
    )
    solver = SolverOptions(dense_cutoff=v["dense_cutoff"], sparse_green=v["sparse_green"])
    return dict(
        model=model,
        meshes=meshes,
        basis=basis,
        solver=solver,
        verbosity=v["verbosity"],
        cluster_label=v["cluster_label"],
    )


def test_get_hcorr_v_hbath():
    # impurity_orbitals dict mapping cluster index to number of impurity orbitals
    impurity_orbitals = {0: 2}
    sum_bath_states = {0: 2}

    # h0op is a dict mapping ((i, "c"), (j, "a")) to val
    h0op = {
        ((0, "c"), (0, "a")): 1.0,
        ((1, "c"), (1, "a")): 2.0,
        ((0, "c"), (2, "a")): 0.5,
        ((2, "c"), (0, "a")): 0.5,
        ((2, "c"), (2, "a")): -1.0,
        ((3, "c"), (3, "a")): -2.0,
    }

    hcorr, v, v_dagger, h_bath = selfenergy.get_hcorr_v_hbath(h0op, impurity_orbitals, sum_bath_states)

    assert hcorr.shape == (2, 2)
    assert hcorr[0, 0] == 1.0
    assert hcorr[1, 1] == 2.0

    assert h_bath.shape == (2, 2)
    assert h_bath[0, 0] == -1.0
    assert h_bath[1, 1] == -2.0

    assert v_dagger.shape == (2, 2)
    assert v.shape == (2, 2)
    assert v[0, 0] == 0.5
    assert v_dagger[0, 0] == 0.5


def test_hyb():
    ws = np.array([0.0])
    delta = 0.1
    v = np.array([[1.0], [1.0]])
    hbath = np.array([[1.0, 0], [0, -1.0]])

    # Δ = v^dag [(ws+i*delta)I - hbath]^-1 V
    res = selfenergy.hyb(ws, v, hbath, delta)
    assert res.shape == (1, 1, 1)


@pytest.mark.parametrize("delta", [0.0, 0.07])
def test_hyb_matches_the_resolvent_form(delta):
    """The eigenbasis evaluation equals V^dag [(w + i delta) - h_bath]^-1 V, for a non-diagonal
    Hermitian bath and a rectangular V -- and an empty bath gives zero, not an error."""
    rng = np.random.default_rng(7)
    n_bath, n_imp = 9, 3
    a = rng.normal(size=(n_bath, n_bath)) + 1j * rng.normal(size=(n_bath, n_bath))
    hbath = a + a.conj().T
    v = rng.normal(size=(n_bath, n_imp)) + 1j * rng.normal(size=(n_bath, n_imp))
    ws = np.concatenate([np.linspace(-4, 4, 41) + 0.013, 1j * np.pi * 0.2 * (2 * np.arange(20) + 1)])
    ref = np.array([v.conj().T @ np.linalg.solve((w + 1j * delta) * np.eye(n_bath) - hbath, v) for w in ws])
    np.testing.assert_allclose(selfenergy.hyb(ws, v, hbath, delta), ref, rtol=1e-11, atol=1e-13)
    empty = selfenergy.hyb(ws, np.zeros((0, n_imp)), np.zeros((0, 0)), delta)
    assert empty.shape == (len(ws), n_imp, n_imp) and not np.any(empty)


def test_get_Sigma_static():
    """Hartree-Fock values for a two-orbital U/J model in RSPt's u4 convention.

    u4[i,j,k,l] = <ij|V|kl> (pairs (i,k),(j,l)): the direct element is
    u4[0,1,0,1] = U and the exchange element u4[0,1,1,0] = J, giving
    Sigma[0,0] = (U - J) n_1 and Sigma[1,1] = (U - J) n_0.
    """
    U, J = 2.3, 0.4
    U4 = np.zeros((2, 2, 2, 2))
    U4[0, 1, 0, 1] = U4[1, 0, 1, 0] = U  # direct
    U4[0, 1, 1, 0] = U4[1, 0, 0, 1] = J  # exchange
    n0, n1 = 1.0, 0.25
    rho = np.diag([n0, n1]).astype(complex)

    sigma = selfenergy.get_Sigma_static(U4, rho)
    assert sigma.shape == (2, 2)
    assert np.allclose(sigma, np.diag([(U - J) * n1, (U - J) * n0]))


def test_get_Sigma_static_consistent_with_operator():
    """For a single determinant D: <D|U_op|D> = 1/2 Tr[Sigma_static(rho_D) rho_D].

    Ties get_Sigma_static and getUop_from_rspt_u4 to the same u4 convention.
    """
    from itertools import combinations

    from impurityModel.ed.atomic_physics import getUop_from_rspt_u4

    n = 4
    rng = np.random.default_rng(1)
    r = rng.standard_normal((n, n, n, n)) + 1j * rng.standard_normal((n, n, n, n))
    r = r + r.transpose((1, 0, 3, 2))  # exchange symmetry
    U4 = r + np.conj(r.transpose((2, 3, 0, 1)))  # hermiticity
    u_op = ManyBodyOperator(getUop_from_rspt_u4(U4))

    for occupied in combinations(range(n), 2):
        data = bytearray((n + 7) // 8)
        for orb in occupied:
            data[orb // 8] |= 1 << (7 - orb % 8)
        det = ManyBodyState({SlaterDeterminant.from_bytes(bytes(data)): 1.0})
        rho = np.zeros((n, n), dtype=complex)
        for orb in occupied:
            rho[orb, orb] = 1.0
        e_op = inner(det, u_op(det, 0))
        e_hf = 0.5 * np.trace(selfenergy.get_Sigma_static(U4, rho) @ rho)
        assert np.isclose(e_op, e_hf, atol=1e-12)


def test_get_hcorr_v_hbath_reversed():
    """Anti-normal-ordered input is normal-ordered first: c_i c^dag_j = delta_ij - c^dag_j c_i.

    The Hamiltonian is always built normal-ordered in production, but ``ManyBodyOperator``
    accepts either order and canonicalizes, so the extraction must agree with the algebra
    rather than with the old hand-rolled ``1 - val`` convention (which folded the identity
    into the matrix element and was not even linear in ``val``).
    """
    impurity_orbitals = {0: 2}
    sum_bath_states = {0: 2}

    # 0.2 * c_0 c^dag_0 = 0.2 - 0.2 n_0 and 0.3 * c_1 c^dag_2 = -0.3 c^dag_2 c_1.
    h0op = {
        ((0, "a"), (0, "c")): 0.2,
        ((1, "a"), (2, "c")): 0.3,
    }

    for op in (h0op, ManyBodyOperator(h0op)):
        hcorr, v, v_dagger, _h_bath = selfenergy.get_hcorr_v_hbath(op, impurity_orbitals, sum_bath_states)
        assert hcorr[0, 0] == -0.2  # the constant +0.2 is dropped, not folded in here
        assert hcorr[1, 1] == 0.0  # not set
        # h0Matrix is 4x4 and n_corr == 2, so entry [2, 1] lands in v = h0Matrix[2:, 0:2].
        assert v[0, 1] == -0.3
        assert not np.any(v_dagger)


def test_get_hcorr_v_hbath_ignores_constant():
    """A ``()`` identity term (e.g. from ``z - hOp``) is dropped, not a crash."""
    impurity_orbitals = {0: 2}
    sum_bath_states = {0: 2}
    h0op = ManyBodyOperator({((0, "c"), (0, "a")): 1.0, ((3, "c"), (3, "a")): -2.0}) + 7.5

    assert h0op.constant == 7.5
    hcorr, _v, _v_dagger, h_bath = selfenergy.get_hcorr_v_hbath(h0op, impurity_orbitals, sum_bath_states)
    assert hcorr[0, 0] == 1.0
    assert h_bath[1, 1] == -2.0


def test_get_sigma():
    omega_mesh = np.array([0.0, 1.0])
    delta = 0.1
    impurity_orbitals = {0: 2}
    nBaths = {0: 2}
    h0op = {
        ((0, "c"), (0, "a")): 1.0,
        ((1, "c"), (1, "a")): 2.0,
        ((2, "c"), (2, "a")): -1.0,
        ((3, "c"), (3, "a")): -2.0,
        ((0, "c"), (2, "a")): 0.5,
        ((1, "c"), (3, "a")): 0.5,
    }
    blocks = [[0, 1]]

    # gs has shape (len(omega_mesh), len(block), len(block))
    # Let's provide a dummy non-interacting GS: g = g0
    # Then self-energy should be zero.

    hcorr, v_full, _, h_bath = selfenergy.get_hcorr_v_hbath(h0op, impurity_orbitals, nBaths)
    block_ix = np.ix_(blocks[0], blocks[0])
    wIs = (omega_mesh + 1j * delta)[:, np.newaxis, np.newaxis] * np.eye(2)[np.newaxis, :, :]

    hyb_func = selfenergy.hyb(omega_mesh, v_full[:, blocks[0]], h_bath, delta)
    g0_inv = wIs - hcorr[block_ix] - hyb_func
    g0 = np.linalg.inv(g0_inv)

    sigma = selfenergy.get_sigma(omega_mesh, impurity_orbitals, nBaths, [g0], h0op, delta, blocks)

    assert len(sigma) == 1
    assert sigma[0].shape == (2, 2, 2)
    np.testing.assert_allclose(sigma[0], np.zeros((2, 2, 2), dtype=complex), atol=1e-12)


def test_get_sigma_non_full_width_block_uses_matching_orbitals():
    """``get_sigma`` must index ``hcorr``/``hyb`` by the *same* orbitals as the ``g`` block it
    is given -- not, say, the first ``len(block)`` orbitals, or some other stale index.

    ``test_get_sigma`` above only exercises ``blocks = [[0, 1]]``, the *full* impurity width,
    where a block/index mixup is invisible (see the "impurity_indices shape bug" and the
    50+10-bath indexing bug in project history: both were invisible exactly when the block
    happened to be full-width). Here the impurity has three orbitals and the solved block is
    the single *middle* one, ``[1]`` -- neither the first orbital nor the whole impurity -- so a
    stride/offset bug in either ``hcorr[block_ix]`` or ``v_full[:, block]`` would misalign.
    """
    omega_mesh = np.array([0.0, 1.0])
    delta = 0.1
    impurity_orbitals = {0: 3}
    nBaths = {0: 3}
    # Each impurity orbital has a distinct energy and a distinct, orbital-specific
    # hybridization partner, so any cross-orbital mixup changes the result.
    h0op = {
        ((0, "c"), (0, "a")): 1.0,
        ((1, "c"), (1, "a")): 2.0,
        ((2, "c"), (2, "a")): 3.0,
        ((3, "c"), (3, "a")): -1.0,
        ((4, "c"), (4, "a")): -2.0,
        ((5, "c"), (5, "a")): -3.0,
        ((0, "c"), (3, "a")): 0.3,
        ((3, "c"), (0, "a")): 0.3,
        ((1, "c"), (4, "a")): 0.5,
        ((4, "c"), (1, "a")): 0.5,
        ((2, "c"), (5, "a")): 0.7,
        ((5, "c"), (2, "a")): 0.7,
    }
    block = [1]  # the middle orbital -- not the first, not the whole impurity.
    blocks = [block]

    hcorr, v_full, _, h_bath = selfenergy.get_hcorr_v_hbath(h0op, impurity_orbitals, nBaths)
    block_ix = np.ix_(block, block)
    wIs = (omega_mesh + 1j * delta)[:, np.newaxis, np.newaxis] * np.eye(len(block))[np.newaxis, :, :]

    # The correct g0 for *this* block: orbital 1's own on-site energy and hybridization.
    g0_inv_correct = wIs - hcorr[block_ix] - selfenergy.hyb(omega_mesh, v_full[:, block], h_bath, delta)
    g0_correct = np.linalg.inv(g0_inv_correct)
    sigma_correct = selfenergy.get_sigma(omega_mesh, impurity_orbitals, nBaths, [g0_correct], h0op, delta, blocks)
    np.testing.assert_allclose(sigma_correct[0], np.zeros_like(sigma_correct[0]), atol=1e-12)

    # Discriminating check: feeding get_sigma the *wrong* orbital's non-interacting g0 (built
    # from orbital 0 instead of orbital 1) for the same block must NOT come out zero -- if it
    # did, this test would be vacuous (unable to distinguish a real index bug from a passing
    # correct implementation).
    wrong_block = [0]
    wrong_block_ix = np.ix_(wrong_block, wrong_block)
    g0_inv_wrong = wIs - hcorr[wrong_block_ix] - selfenergy.hyb(omega_mesh, v_full[:, wrong_block], h_bath, delta)
    g0_wrong = np.linalg.inv(g0_inv_wrong)
    sigma_wrong = selfenergy.get_sigma(omega_mesh, impurity_orbitals, nBaths, [g0_wrong], h0op, delta, blocks)
    assert np.max(np.abs(sigma_wrong[0])) > 0.1


def _fake_calc_gs(psis, es, basis, thermal_rho, gs_info, truncation=None):
    """A ground-state stage stand-in with the real contract: a finished one-member :class:`GroundStateResult`.

    ``calc_selfenergy`` solves the ground state to completion and then runs its Green's function on the result;
    the fake skips the solve and hands back one member holding ``psis`` on ``basis``.
    """
    from impurityModel.ed.gs_stage import GroundStateMember, GroundStateResult

    def fake(problem, *_args, **_kwargs):
        es_arr = np.asarray(es, dtype=float)
        member = GroundStateMember(
            member=SimpleNamespace(total=0, walk_weight=1.0),
            visit_index=0,
            realised_index=0,
            es=es_arr,
            es_ref=es_arr,
            manifolds=None,
            truncation=truncation,
            convergence=None,
            e0=float(np.min(es_arr)),
            z=1.0,
            c_s=1.0,
            _states=psis,
            _basis=basis,
        )
        info = dict(gs_info)
        info["ensemble"] = {
            "members": [{"weight": 1.0, "total": 0, "e0": float(np.min(es))}],
            "es": list(es),
            "e0": float(np.min(es)),
            "tau": 0.1,
            "mixed_valence": False,
        }
        return GroundStateResult(
            members=(member,),
            union_es=es_arr,
            thermal_rho=thermal_rho,
            gs_info=info,
            mixed_valence=False,
            problem=problem,
        )

    return fake


def _solved(matsubara, real):
    """What get_Greens_function returns on rank 0 for one block: a function per axis (``None``: not asked for)."""
    report = gd.DiagnosticReport()
    given = next(g for g in (matsubara, real) if g is not None)
    report.weights = [np.eye(given.shape[1])]
    return *(None if g is None else [g] for g in (matsubara, real)), report


def _identity_moments(n_corr=1, max_order=3, second=0.0):
    """A stand-in for get_greens_function_moments in the mocked orchestration tests."""
    M = np.zeros((max_order + 1, n_corr, n_corr), dtype=complex)
    M[0] = np.eye(n_corr)
    M[2] = second * np.eye(n_corr)
    return M


@patch("impurityModel.ed.selfenergy.get_greens_function_moments")
@patch("impurityModel.ed.gs_problem.solve_ground_state_stage")
@patch("impurityModel.ed.selfenergy.get_Greens_function")
def test_calc_selfenergy(mock_get_gf, mock_calc_gs, mock_moments):
    # Setup mocks
    mock_calc_gs.side_effect = _fake_calc_gs(
        [np.array([1.0])],  # psis
        [0.0],  # es
        MagicMock(restrictions=None, impurity_orbitals={0: [[0]]}),  # ground_state_basis
        np.array([[1.0]]),  # thermal_rho
        {"rhos": [np.array([[1.0]])]},  # gs_info
    )

    mock_get_gf.return_value = _solved(np.array([[[-1j]]]), np.array([[[-1j]]]))
    mock_moments.return_value = _identity_moments()

    res = selfenergy.calc_selfenergy(**_selfenergy_args(), comm=None)

    assert res["sigma"] is not None
    assert res["sigma_real"] is not None
    assert res["sigma_moment_1"] is not None
    assert res["sigma_moment_2"] is not None
    assert res["sigma_moment_1"].shape == res["sigma_static"].shape
    assert mock_calc_gs.called
    assert mock_get_gf.called
    assert mock_moments.called


@patch("impurityModel.ed.selfenergy.get_greens_function_moments")
@patch("impurityModel.ed.gs_problem.solve_ground_state_stage")
@patch("impurityModel.ed.selfenergy.get_Greens_function")
def test_calc_selfenergy_solves_the_ground_state_once(mock_get_gf, mock_calc_gs, mock_moments):
    """The ground-state solve returns every state inside the thermal window, certified, so nothing the
    Green's-function report says runs it (the walk included) again."""
    mock_calc_gs.side_effect = _fake_calc_gs(
        [np.array([1.0])],
        [0.0],
        MagicMock(restrictions=None, impurity_orbitals={0: [[0]]}),
        np.array([[1.0]]),
        {"rhos": [np.array([[1.0]])]},
    )
    mock_get_gf.return_value = _solved(np.array([[[-1j]]]), np.array([[[-1j]]]))
    report = mock_get_gf.return_value[2]
    report.add("[0]", gd.check_lanczos_convergence(False, 0.1, 50, 1e-9))
    mock_moments.return_value = _identity_moments()

    selfenergy.calc_selfenergy(**_selfenergy_args(verbosity=1), comm=None)

    assert mock_calc_gs.call_count == 1
    assert mock_get_gf.call_count == 1


# fixed_peak_dc and fixed_occupation_dc are covered end-to-end in test_fixed_dc.py.


@patch("impurityModel.ed.selfenergy.get_greens_function_moments")
@patch("impurityModel.ed.gs_problem.solve_ground_state_stage")
@patch("impurityModel.ed.selfenergy.get_Greens_function")
def test_calc_selfenergy_no_matsubara(mock_get_gf, mock_calc_gs, mock_moments):
    mock_calc_gs.side_effect = _fake_calc_gs(
        [np.array([1.0])],
        [0.0],
        MagicMock(restrictions=None, impurity_orbitals={0: [[0]]}),
        np.array([[1.0]]),
        {"rhos": [np.array([[1.0]])]},
    )
    mock_get_gf.return_value = _solved(None, np.array([[[-1j]]]))
    mock_moments.return_value = _identity_moments()
    res = selfenergy.calc_selfenergy(**_selfenergy_args(iw=None), comm=None)
    assert res["sigma"] is None
    assert res["sigma_real"] is not None
    assert res["sigma_moment_1"] is not None
    assert res["sigma_moment_2"] is not None


@patch("impurityModel.ed.selfenergy.get_greens_function_moments", return_value=_identity_moments())
@patch("impurityModel.ed.gs_problem.solve_ground_state_stage")
@patch("impurityModel.ed.selfenergy.get_Greens_function")
def test_calc_selfenergy_exceptions(mock_get_gf, mock_calc_gs, _moments):
    # Test Unphysical greens function in matsubara
    mock_calc_gs.side_effect = _fake_calc_gs(
        [np.array([1.0])],
        [0.0],
        MagicMock(restrictions={((0,),): (0, 1)}, impurity_orbitals={0: [[0]]}),
        np.array([[1.0]]),
        {"rhos": [np.array([[1.0]])]},
    )
    mock_get_gf.return_value = _solved(np.array([[[1j]]]), None)  # Diagonal has positive imag part -> unphysical

    with pytest.raises(UnphysicalGreensFunctionError):
        selfenergy.calc_selfenergy(**_selfenergy_args(w=None), comm=None)

    # Test Unphysical greens function in realaxis
    mock_get_gf.return_value = _solved(None, np.array([[[1j]]]))
    with pytest.raises(UnphysicalGreensFunctionError):
        selfenergy.calc_selfenergy(**_selfenergy_args(iw=None), comm=None)


@pytest.fixture
def one_orbital_selfenergy(monkeypatch, tmp_path):
    """``run(sigma_real, sigma_iw)``: calc_selfenergy on stand-ins, with these self-energies on its two meshes.

    ``improved`` are the values the improved estimator finds there (without the static part, which is ``-h0 = -1``).
    ``run.calls`` lists how many operators each Green's-function calculation had.
    """
    monkeypatch.chdir(tmp_path)

    def run(sigma_real, sigma_iw, *, improved=(1j, 1j), green_real=-1j, meshes=("w", "iw"), truncation=None, **solver):
        def fake_sigma(*, omega_mesh, **_kwargs):
            value = sigma_iw if np.any(np.imag(omega_mesh)) else sigma_real
            # the components are read by the causality check, which localizes a violation against them
            return [np.array([[[value]]])], [(np.zeros((1, 1, 1), dtype=complex),) * 2]

        def fake_green(*, operator_families, blocks, **_kwargs):
            run.calls.append(len(operator_families(blocks[0])[1]))
            green = {"w": green_real, "iw": -1j}
            values = dict(zip(("w", "iw"), improved))

            def function(axis):
                if axis not in meshes:
                    return None
                diagonal = [green[axis], values[axis]][: run.calls[-1]]
                return np.diag(diagonal)[np.newaxis]

            solved = _solved(function("iw"), function("w"))
            solved[2].units = [
                gd.UnitRecord(
                    0, 0, "removal", (0,), (0.0,), (1.0,), 1.0, 7, 3, cap_hit=True, memory_frozen=True, seeds=2
                )
            ]
            return solved

        args = _selfenergy_args(**dict.fromkeys({"w", "iw"} - set(meshes)))
        args["solver"] = replace(args["solver"], **solver)
        with (
            patch("impurityModel.ed.selfenergy.get_greens_function_moments", return_value=_identity_moments()),
            patch("impurityModel.ed.gs_problem.solve_ground_state_stage") as ground_state,
            patch("impurityModel.ed.selfenergy.get_Greens_function", side_effect=fake_green),
            patch("impurityModel.ed.sigma_estimators.get_sigma", side_effect=fake_sigma),
        ):
            ground_state.side_effect = _fake_calc_gs(
                [np.array([1.0])],
                [0.0],
                MagicMock(restrictions=None, impurity_orbitals={0: [[0]]}),
                np.array([[1.0]]),
                {"rhos": [np.array([[1.0]])]},
                truncation,
            )
            return selfenergy.calc_selfenergy(**args, comm=None)

    run.calls = []
    return run


@pytest.mark.parametrize("bad", ["w", "iw"])
def test_an_acausal_self_energy_is_computed_again_with_the_improved_estimator(bad, one_orbital_selfenergy, capsys):
    """Both axes are replaced, whichever of them failed: they must be the same function."""
    values = {"w": -0.25j, "iw": -0.5j, bad: 1j}
    result = one_orbital_selfenergy(values["w"], values["iw"], improved=(-0.125j, -0.0625j))
    assert one_orbital_selfenergy.calls == [1, 2]
    assert result["sigma_real"][0, 0, 0] == -1 - 0.125j and result["sigma"][0, 0, 0] == -1 - 0.0625j
    assert result["gs_realaxis"][0, 0, 0] == result["gs_matsubara"][0, 0, 0] == -1j
    assert result["improved_blocks"] == [[0]]
    said = capsys.readouterr().out
    axis = {"w": "real-frequency", "iw": "Matsubara"}[bad]
    assert f"The {axis} self-energy of orbital 0: positive imaginary part" in said
    assert "These orbitals are computed again with the improved estimator" in said
    change = {"w": abs(-1 - 0.125j - values["w"]), "iw": abs(-1 - 0.0625j - values["iw"])}
    assert f"They differ by up to {change['iw']:.2g} at w = 1i and {change['w']:.2g} at w = 0" in said


def test_a_ground_state_that_was_cut_short_is_named_beside_the_green_functions(one_orbital_selfenergy, capsys):
    """It limits the self-energy as much as they do, and this is the one table users read."""
    held = {"memory_bound": True, "cap_hit": True, "retained": 350_000, "residual_pt2": -3e-4}
    one_orbital_selfenergy(-1j, -1j, truncation=held)
    row = next(line for line in capsys.readouterr().out.split("\n") if line.strip().startswith("ground state"))
    assert "WARN" in row and "350,000" in row


def test_a_causal_self_energy_is_not_computed_again(one_orbital_selfenergy, capsys):
    result = one_orbital_selfenergy(-0.25j, -0.5j)
    assert one_orbital_selfenergy.calls == [1] and result["improved_blocks"] == []
    assert "improved" not in capsys.readouterr().out


def test_a_repair_that_lost_spectral_weight_says_so(one_orbital_selfenergy, capsys):
    """The exact first moment of the self-energy is 2 here, the operators of the stand-in calculation have weight 1."""
    with patch(f"{__name__}._identity_moments", side_effect=partial(_identity_moments, second=2.0)):
        one_orbital_selfenergy(1j, -1j, improved=(-1j, -1j))
    said = capsys.readouterr().out
    assert "warning: 50.0% of the spectral weight of the improved self-energy of orbital 0 is missing" in said


def test_the_improved_estimator_can_be_asked_for(one_orbital_selfenergy):
    result = one_orbital_selfenergy(1j, 1j, improved=(-0.125j, -0.0625j), sigma_method="improved")
    assert one_orbital_selfenergy.calls == [2]
    assert result["sigma_real"][0, 0, 0] == -1 - 0.125j and result["improved_blocks"] == [[0]]
    with pytest.raises(UnphysicalGreensFunctionError, match="numerical failure"):
        one_orbital_selfenergy(-1j, -1j, improved=(1j, -1j), sigma_method="improved")
    assert one_orbital_selfenergy.calls == [2, 2], "it cannot be repaired by doing the same again"


@pytest.mark.parametrize("bad", ["w", "iw"])
def test_an_improved_self_energy_that_is_acausal_is_saved_before_it_raises(bad, one_orbital_selfenergy, tmp_path):
    """The Green's function is the expensive part: failing the check must not throw it away, nor the self-energy of
    the other mesh. The file is not the one a successful run writes, so nobody mistakes it for a result."""
    values = {"w": -0.25j, "iw": -0.5j, bad: 1j}
    (tmp_path / "selfenergy-test.h5").write_text("an earlier, good result")
    with pytest.raises(
        UnphysicalGreensFunctionError, match=r"numerical failure(.|\n)*positive imaginary part"
    ) as raised:
        one_orbital_selfenergy(1j, 1j, improved=(values["w"], values["iw"]))
    assert "selfenergy-test-acausal.h5" in str(raised.value), "the user must be told where the results are"
    assert sorted(f.name for f in tmp_path.glob("*")) == ["selfenergy-test-acausal.h5", "selfenergy-test.h5"]
    assert (tmp_path / "selfenergy-test.h5").read_text() == "an earlier, good result"
    with h5py.File(raised.value.saved_to) as f:
        saved = f["test"]
        assert b"positive imaginary part" in saved["failed check"][()]
        assert (
            saved["Sigma real"][0, 0, 0] == -1 + values["w"] and saved["Sigma Matsubara"][0, 0, 0] == -1 + values["iw"]
        )
        assert saved["Gimp real"][0, 0, 0] == saved["Gimp Matsubara"][0, 0, 0] == -1j
        # How large both calculations were, and what stopped them, is what one wants to know now.
        units = json.loads(saved["Green's function units"][()])
    assert [u["sigma_method"] for u in units] == ["dyson", "improved"]
    assert {(u["n_seeds"], u["n_determinants"], u["stopped_by"]) for u in units} == {(2, 7, "the memory limit")}


def test_both_meshes_are_named_when_both_are_acausal(one_orbital_selfenergy):
    with pytest.raises(UnphysicalGreensFunctionError) as raised:
        one_orbital_selfenergy(1j, 1j)
    assert "The real-frequency self-energy of orbital 0: " in str(raised.value)
    assert "The Matsubara self-energy of orbital 0: " in str(raised.value)


def test_the_verdict_survives_a_disk_that_cannot_be_written(one_orbital_selfenergy, monkeypatch):
    def full(*_args, **_kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(selfenergy, "write_selfenergy_result", full)
    with pytest.raises(UnphysicalGreensFunctionError, match="positive imaginary part") as raised:
        one_orbital_selfenergy(1j, -1j)
    assert "could not be saved" in str(raised.value) and "No space left" in str(raised.value)


@pytest.mark.parametrize("tol, raises", [(0.5, True), (2.0, False)])
def test_the_tolerance_decides_and_what_it_allows_is_a_warning(tol, raises, one_orbital_selfenergy, tmp_path, capsys):
    if raises:
        with pytest.raises(UnphysicalGreensFunctionError):
            one_orbital_selfenergy(1j, -1j, sigma_causality_tol=tol)
    else:
        assert one_orbital_selfenergy(1j, -1j, sigma_causality_tol=tol)["sigma_real"][0, 0, 0] == 1j
        assert not list(tmp_path.glob("*"))
        said = capsys.readouterr().out
        assert "warning (within sigma_causality_tol = 2): The real-frequency self-energy of orbital 0: " in said
        assert "The Matsubara self-energy" not in said


@pytest.mark.parametrize("only", ["w", "iw"])
def test_a_mesh_that_was_not_asked_for_is_not_judged(only, one_orbital_selfenergy):
    result = one_orbital_selfenergy(-1j, -1j, meshes=(only,))
    assert (result["sigma"] is None) == (only == "w") and (result["sigma_real"] is None) == (only == "iw")


def test_an_unphysical_green_function_is_saved_before_it_raises(one_orbital_selfenergy, tmp_path):
    """It has no self-energy worth computing, but it took the whole run to get and is what must be looked at."""
    with pytest.raises(UnphysicalGreensFunctionError, match="real-frequency Green's function of orbital 0") as raised:
        one_orbital_selfenergy(-1j, -1j, green_real=1j)
    with h5py.File(raised.value.saved_to) as f:
        saved = f["test"]
        assert b"positive imaginary part" in saved["failed check"][()]
        assert saved["Gimp real"][0, 0, 0] == 1j and saved["Gimp Matsubara"][0, 0, 0] == -1j
        assert not [name for name in saved if name.startswith("Sigma")]
        assert json.loads(saved["Green's function units"][()])[0]["stopped_by"] == "the memory limit"


@pytest.mark.mpi
@pytest.mark.parametrize("disk_is_full", [False, True])
def test_a_failed_check_raises_on_every_rank_after_rank_0_saved(disk_is_full):
    """Only rank 0 has the results and the verdict. Raising there alone would leave the others waiting for it."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    saved = []

    def save(message):
        saved.append(message)
        if disk_is_full:
            raise OSError("No space left on device")
        return "x-acausal.h5"

    with pytest.raises(UnphysicalGreensFunctionError, match="acausal here") as raised:
        selfenergy._save_and_raise(comm, "acausal here" if comm.rank == 0 else None, save)
    assert saved == (["acausal here"] if comm.rank == 0 else [])
    # saved_to names a file only when there is one: the command line adds its input to it
    assert raised.value.saved_to == (None if disk_is_full else "x-acausal.h5")
    assert ("No space left" in str(raised.value)) == disk_is_full
    selfenergy._save_and_raise(comm, None, None)  # nothing wrong: nobody saves or raises
    assert comm.allreduce(1) == comm.size


# --- Self-energy moments (Sigma_1, Sigma_2) --------------------------------------------------


def test_get_Sigma_moments_formulas():
    """get_Sigma_moments reproduces the three high-frequency coefficients and is Hermitian.

    Uses hand-built Green's-function moments and hybridization blocks; checks the closed forms
    Sigma_inf = M1 - hcorr, Sigma_1 = M2 - M1^2 - V^dag V,
    Sigma_2 = M3 - M1 M2 - M2 M1 + M1^3 - V^dag hbath V.
    """
    rng = np.random.default_rng(0)

    def herm(n):
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        return a + a.conj().T

    n_corr, n_bath = 2, 3
    M = np.stack([np.eye(n_corr).astype(complex), herm(n_corr), herm(n_corr), herm(n_corr)])
    hcorr = herm(n_corr)
    hbath = herm(n_bath)
    v = rng.standard_normal((n_bath, n_corr)) + 1j * rng.standard_normal((n_bath, n_corr))

    sigma_inf, sigma_1, sigma_2 = selfenergy.get_Sigma_moments(M, hcorr, v, hbath)

    m1, m2, m3 = M[1], M[2], M[3]
    np.testing.assert_allclose(sigma_inf, m1 - hcorr, atol=1e-12)
    np.testing.assert_allclose(sigma_1, m2 - m1 @ m1 - v.conj().T @ v, atol=1e-12)
    np.testing.assert_allclose(sigma_2, m3 - m1 @ m2 - m2 @ m1 + m1 @ m1 @ m1 - v.conj().T @ hbath @ v, atol=1e-12)
    # Sigma_1, Sigma_2 are Hermitian for Hermitian inputs.
    np.testing.assert_allclose(sigma_1, sigma_1.conj().T, atol=1e-12)
    np.testing.assert_allclose(sigma_2, sigma_2.conj().T, atol=1e-12)


def _serial_basis(impurity_orbitals, bath_states, initial_basis):
    from mpi4py import MPI

    from impurityModel.ed.manybody_basis import Basis

    return Basis(
        impurity_orbitals=impurity_orbitals,
        bath_states=bath_states,
        initial_basis=initial_basis,
        comm=MPI.COMM_SELF,
    )


def test_greens_function_moments_noninteracting():
    """For a non-interacting impurity+bath the exact GF moments are M_n = (h^n) restricted to
    the impurity, and both dynamic self-energy moments vanish.

    One impurity spin-orbital (0) hybridising with one bath spin-orbital (1); the many-body
    ground state is the vacuum (a valid Slater determinant), for which the impurity GF is the
    single-particle resolvent [(z - h)^-1]_00 independent of filling.
    """
    from impurityModel.ed.greens_function import get_greens_function_moments

    eps_d, eps_b, vhop = -0.4, 1.1, 0.7
    hOp = ManyBodyOperator(
        {
            ((0, "c"), (0, "a")): eps_d,
            ((1, "c"), (1, "a")): eps_b,
            ((0, "c"), (1, "a")): vhop,
            ((1, "c"), (0, "a")): vhop,
        }
    )
    h = np.array([[eps_d, vhop], [vhop, eps_b]], dtype=complex)

    basis = _serial_basis({0: [[0]]}, ({0: [[1]]}, {0: [[]]}), [b"\x00"])
    vac = ManyBodyState({SlaterDeterminant.from_bytes(b"\x00"): 1.0})

    M = get_greens_function_moments([vac], [0.0], tau=1.0, basis=basis, hOp=hOp, impurity_indices=[0])

    for n in range(4):
        np.testing.assert_allclose(M[n], np.linalg.matrix_power(h, n)[0:1, 0:1], atol=1e-10)

    sigma_inf, sigma_1, sigma_2 = selfenergy.get_Sigma_moments(
        M, np.array([[eps_d]], dtype=complex), np.array([[vhop]], dtype=complex), np.array([[eps_b]], dtype=complex)
    )
    np.testing.assert_allclose(sigma_inf, 0.0, atol=1e-10)
    np.testing.assert_allclose(sigma_1, 0.0, atol=1e-10)
    np.testing.assert_allclose(sigma_2, 0.0, atol=1e-10)


def test_greens_function_moments_hubbard_atom():
    """Half-filled single-orbital Hubbard atom: the thermally averaged impurity GF is a
    two-pole function with poles {eps, eps+U} and equal weights, giving the atomic self-energy
    Sigma_inf = U/2, Sigma_1 = U^2/4, Sigma_2 = (U^2/4)(eps + U/2)."""
    from impurityModel.ed.atomic_physics import getUop_from_rspt_u4
    from impurityModel.ed.greens_function import get_greens_function_moments

    eps, U = -0.7, 3.0
    U4 = np.zeros((2, 2, 2, 2))
    U4[0, 1, 0, 1] = U4[1, 0, 1, 0] = U  # density-density U n_up n_dn
    hOp = ManyBodyOperator({((0, "c"), (0, "a")): eps, ((1, "c"), (1, "a")): eps}) + ManyBodyOperator(
        getUop_from_rspt_u4(U4)
    )

    # The degenerate half-filled ground manifold: |up> (orbital 0) and |dn> (orbital 1), E = eps.
    basis = _serial_basis({0: [[0, 1]]}, ({0: [[]]}, {0: [[]]}), [b"\x80", b"\x40"])
    psi_up = ManyBodyState({SlaterDeterminant.from_bytes(b"\x80"): 1.0})
    psi_dn = ManyBodyState({SlaterDeterminant.from_bytes(b"\x40"): 1.0})

    M = get_greens_function_moments(
        [psi_up, psi_dn], [eps, eps], tau=1.0, basis=basis, hOp=hOp, impurity_indices=[0, 1]
    )

    # Reference: two-pole G per spin, poles {eps, eps+U}, weights {1/2, 1/2}; no spin mixing.
    poles = np.array([eps, eps + U])
    weights = np.array([0.5, 0.5])
    for n in range(4):
        m_n = np.sum(weights * poles**n)
        np.testing.assert_allclose(M[n], m_n * np.eye(2), atol=1e-10)

    hcorr = eps * np.eye(2, dtype=complex)
    empty_v = np.zeros((0, 2), dtype=complex)
    empty_hbath = np.zeros((0, 0), dtype=complex)
    sigma_inf, sigma_1, sigma_2 = selfenergy.get_Sigma_moments(M, hcorr, empty_v, empty_hbath)
    np.testing.assert_allclose(sigma_inf, (U / 2) * np.eye(2), atol=1e-10)
    np.testing.assert_allclose(sigma_1, (U**2 / 4) * np.eye(2), atol=1e-10)
    np.testing.assert_allclose(sigma_2, (U**2 / 4) * (eps + U / 2) * np.eye(2), atol=1e-10)


@pytest.mark.parametrize(
    "solver_kwargs,prune,rounds,pt2",
    [
        ({}, 0.0, 3, 1e-3),  # the defaults: the second-order growth rule (no amplitude rule) and swap refinement
        (dict(gf_prune_tol=0.0, gf_refine_rounds=0), 0.0, 0, None),  # explicit off: no swaps, the shift tables stay
        (dict(gf_prune_tol=5e-4, gf_refine_rounds=1), 5e-4, 1, None),
        (dict(gf_pt2_tol=0.0), 1e-3, 3, None),  # the second-order rule off: the amplitude rule's default
    ],
)
@patch("impurityModel.ed.gs_problem.solve_ground_state_stage")
@patch("impurityModel.ed.selfenergy.get_Greens_function")
@patch("impurityModel.ed.sigma_estimators.get_sigma")
@patch("impurityModel.ed.selfenergy.get_greens_function_moments", return_value=_identity_moments())
def test_calc_selfenergy_hands_the_default_pruning_and_refinement_to_the_green_function(
    _moments, mock_get_sigma, mock_get_gf, mock_calc_gs, solver_kwargs, prune, rounds, pt2
):
    mock_calc_gs.side_effect = _fake_calc_gs(
        [np.array([1.0])],
        [0.0],
        MagicMock(restrictions=None, impurity_orbitals={0: [[0]]}),
        np.array([[1.0]]),
        {"rhos": [np.array([[1.0]])]},
    )
    mock_get_gf.return_value = _solved(np.array([[[-1j]]]), np.array([[[-1j]]]))
    mock_get_sigma.return_value = ([np.array([[[-1j]]])], [(np.zeros((1, 1, 1), complex),) * 2])
    args = _selfenergy_args()
    args["solver"] = replace(args["solver"], **solver_kwargs)
    selfenergy.calc_selfenergy(**args, comm=None)
    kwargs = mock_get_gf.call_args.kwargs
    assert kwargs["gf_prune_tol"] == prune
    assert kwargs["gf_pt2_tol"] == pt2
    assert (None if kwargs["gf_refine"] is None else kwargs["gf_refine"].rounds) == rounds
    if rounds is not None:
        # The acceptance test's check shifts reach the units: one table per block, on both axes.
        spec = kwargs["gf_refine"]
        assert spec.check_tables and len(spec.check_tables) == len(spec.tables)
        assert all({axis for _z, _w, axis in table} == {0, 1} for table in spec.check_tables)
