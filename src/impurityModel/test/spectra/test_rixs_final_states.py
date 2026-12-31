"""The final-state resolvent of a RIXS map (``rixs._final_state_green``): the Green's-function engine every spectrum
uses, with the second-order growth rule, against the exact resolvent of a 252-determinant chain."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import impurityModel.ed.greens_function as gf
from impurityModel.ed import rixs, spectra_techniques
from impurityModel.ed.basis_transcription import build_dense_matrix
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState
from impurityModel.ed.options import RIXSOptions
from impurityModel.ed.thermal_states import ThermalStates
from impurityModel.test.basis.test_sparse_matrix_build import _basis, _det
from impurityModel.test.spectra.test_rixs_tensor import (
    D2,
    EPS_IN,
    EPS_OUT,
    WLOSS,
    _model,
    _run_rixs,
    _run_rixs_tensor,
    _thermal_states,
    _tin_tout,
)
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.gf_chain_fixtures import chain_operator

W_LOSS, DELTA, ENERGY = np.linspace(-1.0, 6.0, 41), 0.2, -3.0
OP = chain_operator(10)
SEEDS = [
    {_det([0, 1, 2, 3, 4]): 1.0, _det([0, 1, 2, 3, 5]): -0.5},
    {},
    {_det([1, 2, 3, 4, 5]): 1e-3},
]


def _exact(seeds):
    basis = _basis([_det(list(c)) for c in itertools.combinations(range(10), 5)], None, n_orb=10)
    index = {d: i for i, d in enumerate(basis.local_basis)}
    v = np.zeros((len(index), len(seeds)))
    for j, seed in enumerate(seeds):
        for det, amp in seed.items():
            v[index[det], j] = amp
    e, u = np.linalg.eigh(build_dense_matrix(basis, OP).real)
    uv = u.T @ v
    return np.einsum("ki,wk,kj->wij", uv, 1.0 / (W_LOSS[:, None] + 1j * DELTA + ENERGY - e[None, :]), uv)


def _solve(comm, seeds, pt2_tol=None, basis=None):
    """The resolvent, its support and the counters. Every rank brings a share of the seeds, and shares of a determinant
    in another sector that cancel; the basis holds something else."""
    if basis is None:
        basis = _basis([_det([5, 6, 7, 8, 9])], comm, n_orb=10)
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    states = [{d: complex(a) / size for d, a in s.items()} for s in seeds]
    if size > 1 and rank < 2:
        states[0][_det([0, 1, 2, 3, 4, 5])] = 1.0 - 2.0 * rank
    states = [ManyBodyState(s, width=1) for s in states]
    stats = rixs._new_rixs_solver_stats()
    g, size = rixs._final_state_green(
        ThermalStates(OP, [], [], 1.0, None, gf_pt2_tol=pt2_tol), states, basis, W_LOSS, ENERGY, DELTA, stats
    )
    return g, size, stats


@pytest.mark.parametrize("comm", COMMS)
def test_the_resolvent_matrix_is_exact_with_an_empty_and_a_weak_final_state(comm):
    g, size, stats = _solve(comm, SEEDS)
    exact = _exact(SEEDS)
    scale = np.sqrt(np.einsum("wii->i", abs(exact)))  # each pair of final states on its own scale
    scale[1] = 1.0
    np.testing.assert_allclose(g / np.outer(scale, scale), exact / np.outer(scale, scale), atol=1e-7)
    assert size == 252 and stats["r2_lanczos"] == 1 and stats["r2_unconverged"] == 0


@pytest.mark.parametrize("comm", COMMS)
def test_final_states_that_are_all_zero_give_zero(comm):
    g, size, stats = _solve(comm, [{}, {}])
    assert g.shape == (len(W_LOSS), 2, 2) and not g.any() and size == 0 and stats["r2_unconverged"] == 0


@pytest.mark.parametrize("comm", COMMS)
def test_the_growth_rule_leaves_determinants_out_within_its_tolerance(comm):
    exact, sizes, errors = _exact(SEEDS), [], []
    for tol in (0.1, 1e-3):
        g, size, _ = _solve(comm, SEEDS, tol)
        sizes.append(size)
        errors.append(abs(g - exact).max() / abs(exact).max())
    assert sizes[0] < sizes[1] <= 252 and errors[1] < 5e-3 and errors[1] < errors[0], (sizes, errors)


def test_the_basis_of_the_solve_before_is_not_carried_over():
    """Both solves use one basis: the second one's support is what its own seeds reach, not a union."""
    basis = _basis([_det([5, 6, 7, 8, 9])], None, n_orb=10)
    alone = _solve(None, SEEDS, 0.1)
    _solve(None, [{_det([4, 6, 7, 8, 9]): 1.0}], basis=basis)
    after = _solve(None, SEEDS, 0.1, basis=basis)
    assert after[1] == alone[1]
    np.testing.assert_array_equal(after[0], alone[0])


def test_an_unconverged_solve_is_counted_and_not_printed(capsys, monkeypatch):
    """One line for each of a map's thousands of solves buried everything else; the summary at the end names them."""
    from impurityModel.ed import gf_convergence

    monkeypatch.setattr(gf_convergence, "GF_FULL_REORT_MAX", 0)
    monkeypatch.setattr(gf_convergence, "EXHAUSTED_VECTORS_OVER_P", 0.1)
    _g, _size, stats = _solve(None, SEEDS)
    assert stats["r2_unconverged"] == 1 and capsys.readouterr().out == ""


@pytest.mark.parametrize("run", ("map", "tensor"))
def test_both_maps_grow_by_the_tolerance_they_are_given(run, monkeypatch):
    monkeypatch.setenv("GF_SECTOR_DENSE_MAX", "0")
    seen, real = [], gf.block_Green
    monkeypatch.setattr(
        gf, "block_Green", lambda *a, **k: seen.append((k["pt2_tol"], k["eval_meshes"])) or real(*a, **k)
    )
    op = _model()
    psis, es, dets, _states, _vecs = _thermal_states(op, 2)
    tin, tout = _tin_tout()
    if run == "map":
        _run_rixs(op, psis, es, tin, tout, dets, gf_pt2_tol=0.0123)
    else:
        _run_rixs_tensor(op, psis, es, tin, tout, dets, EPS_IN, EPS_OUT, gf_pt2_tol=0.0123)
    assert seen and all(tol == 0.0123 and len(meshes) == 1 for tol, meshes in seen), seen
    meshes = [mesh for _tol, (mesh,) in seen]  # where G is evaluated: the losses above the energy of one eigenstate
    assert all(any(np.allclose(mesh, WLOSS + 1j * D2 + e) for e in es) for mesh in meshes)


@pytest.mark.parametrize("projectors", ({}, {"p": {}}))
def test_the_technique_hands_the_tolerance_on(projectors, monkeypatch):
    given = {}
    for name in ("calc_map", "calc_tensor_map"):
        monkeypatch.setattr(
            spectra_techniques, name, lambda states, *a, _name=name, **k: given.setdefault(_name, states) and None
        )
    ops = SimpleNamespace(
        dipole=lambda *a, **k: [{((0, "a"),): 1}],
        daggered_dipole=lambda *a, **k: [{((0, "c"),): 1}],
        projector_operators=lambda projectors: [{}],
        combine=lambda left, right: left or right,
    )
    target = spectra_techniques.SpectraTarget(
        hOp=ManyBodyOperator({}), psis=[], es=[], tau=0.01, occ_cutoff=0, slater_weight_min=0.0, verbose=False,
        basis=SimpleNamespace(comm=SimpleNamespace(rank=1)), gf_pt2_tol=0.0123,
        layout=spectra_techniques.ShellLayout(valence_key=2, core_key=1, operators=ops),
    )  # fmt: skip
    spectra_techniques.rixs_spectrum(target, RIXSOptions(projectors=projectors))
    assert [states.gf_pt2_tol for states in given.values()] == [0.0123], given
