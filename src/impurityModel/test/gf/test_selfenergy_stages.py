"""The self-energy as two stages: a finished ground state, then the Green's function on it (C8b).

The minimal three-member SIAM of ``test_selfenergy_ensemble`` (``tau = 0.2``: N = 0, 1, 2 inside the window).
"""

import json
import os
from dataclasses import replace

import h5py
import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import atomic_physics, selfenergy, sigma_estimators
from impurityModel.ed.archive import selfenergy_filename, write_selfenergy_result
from impurityModel.ed.gs_problem import solve_valence_ground_state
from impurityModel.ed.gs_stage import ReleasedMemberError
from impurityModel.ed.model import BasisOptions, SolverOptions
from impurityModel.test.gf.test_selfenergy_end_to_end import _meshes, _siam_model

TAU = 0.2
_ARRAYS = ("sigma", "sigma_real", "sigma_static", "sigma_moment_1", "sigma_moment_2", "gs_matsubara", "thermal_rho")


def _options():
    basis = BasisOptions(
        nominal_occ={0: 1},
        mixed_valence="on",
        dN=None,
        truncation_threshold=np.inf,
        chain_restrict=False,
        occ_cutoff=1e-10,
        slater_weight_min=1e-10,
        tau=TAU,
    )
    return basis, SolverOptions(dense_cutoff=500, sparse_green=True)


def _ground_state(comm, report_dir=None):
    basis, solver = _options()
    return solve_valence_ground_state(
        _siam_model(), basis, solver, comm=comm, cluster_label="stages", report_dir=report_dir
    )


def _same(a, b):
    for key in _ARRAYS:
        if a[key] is None or b[key] is None:
            assert a[key] is None and b[key] is None, key
        else:
            assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key


@pytest.mark.mpi
def test_the_two_stages_are_calc_selfenergy_bit_for_bit():
    comm = MPI.COMM_WORLD
    basis, solver = _options()
    whole = selfenergy.calc_selfenergy(_siam_model(), _meshes(), basis, solver, comm=comm, cluster_label="stages")
    gs = _ground_state(comm)
    assert len(gs.members) == 3
    staged = selfenergy.selfenergy_from_ground_state(gs, _meshes(), solver)
    _same(whole, staged)
    assert not any(m.released for m in gs.members), "release=False keeps every member"


@pytest.mark.mpi
def test_a_held_ground_state_feeds_a_second_consumer_unchanged():
    """Nothing of the first consumer's Green's function (cap, memory limit, masks on H) reaches the second."""
    comm = MPI.COMM_WORLD
    _basis, solver = _options()
    gs = _ground_state(comm)
    first = selfenergy.selfenergy_from_ground_state(gs, _meshes(), solver)
    assert all(m.basis.memory_limit is None for m in gs.members)
    second = selfenergy.selfenergy_from_ground_state(gs, _meshes(), solver, release=True)
    _same(first, second)
    assert all(m.released for m in gs.members)
    with pytest.raises(ReleasedMemberError, match="selfenergy_from_ground_state"):
        selfenergy.selfenergy_from_ground_state(gs, _meshes(), solver)


def test_the_self_energy_of_non_interacting_electrons_is_accepted():
    """It is zero, so what is left of ``G0^-1 - G^-1`` are rounding errors, of either sign."""
    basis, solver = _options()
    model = replace(_siam_model(), u4=atomic_physics.getUop_from_rspt_u4(np.zeros((2, 2, 2, 2))))
    result = selfenergy.calc_selfenergy(model, _meshes(), basis, solver, comm=None, cluster_label="stages")
    assert np.max(result["sigma_real"].imag) > 0, "the case this test is about"
    np.testing.assert_allclose(result["sigma_real"], 0, atol=1e-12)


@pytest.mark.mpi
def test_the_ground_state_report_is_out_before_the_green_function_starts(tmp_path, monkeypatch, capsys):
    """A Green's function that fails (an OOM kill, a raise) no longer takes the ground-state report with it."""
    comm = MPI.COMM_WORLD
    report_dir = str(tmp_path)  # rank 0 writes the report
    seen = {}

    class _Boom(RuntimeError):
        pass

    def broken(*_args, **_kwargs):
        seen["report"] = os.path.exists(os.path.join(report_dir, "ground_state-stages.txt"))
        seen["stdout"] = capsys.readouterr().out
        raise _Boom("the Green's function failed")

    monkeypatch.setattr(selfenergy, "get_Greens_function", broken)
    basis, solver = _options()
    with pytest.raises(_Boom):
        selfenergy.calc_selfenergy(
            _siam_model(), _meshes(), basis, solver, comm=comm, cluster_label="stages", report_dir=report_dir
        )
    if comm.rank == 0:
        assert seen["report"], "the report file is written before the first Green's function"
        assert "N_imp" in seen["stdout"], "the printed report precedes the Green's function"


@pytest.mark.mpi
def test_a_susceptibility_between_two_self_energies_on_one_ground_state_changes_neither():
    """Sigma -> chi -> Sigma on one held ground state: chi's Green's functions (their caps, the masks they leave on
    H) must not reach the second self-energy."""
    from impurityModel.ed import susceptibility
    from impurityModel.ed.model import Meshes

    comm = MPI.COMM_WORLD
    _basis, solver = _options()
    gs = _ground_state(comm)
    first = selfenergy.selfenergy_from_ground_state(gs, _meshes(), solver)
    chi = susceptibility.susceptibility_from_ground_state(
        gs, Meshes(iw=None, w=np.linspace(-3.0, 3.0, 7), delta=0.1), n_matsubara=0
    )
    assert (chi is not None) == (comm.rank == 0)
    second = selfenergy.selfenergy_from_ground_state(gs, _meshes(), solver)
    _same(first, second)


@pytest.mark.mpi
@pytest.mark.parametrize("consumer", ["selfenergy", "susceptibility"])
def test_every_member_starts_from_an_unmasked_hamiltonian(consumer, monkeypatch):
    """Masks are sticky on ``h``: each member's work starts by clearing them, not only the consumer's first member
    (the second member would otherwise run under whatever the first member's last Green's function left on it)."""
    from impurityModel.ed import gs_stage, susceptibility

    module = selfenergy if consumer == "selfenergy" else susceptibility
    cleared = []

    def clear_masks(h):
        cleared.append(h)
        gs_stage.clear_masks(h)

    monkeypatch.setattr(module, "clear_masks", clear_masks)
    gs = _ground_state(MPI.COMM_WORLD)
    if consumer == "selfenergy":
        selfenergy.selfenergy_from_ground_state(gs, _meshes(), _options()[1])
    else:
        susceptibility.susceptibility_from_ground_state(gs, _meshes(), n_matsubara=0)
    assert len(gs.members) == 3 and len(cleared) == 3
    assert all(h is gs.problem.h for h in cleared)


@pytest.fixture
def damaged(monkeypatch):
    """``damaged(block)``: from now on Dyson's self-energy of this block has a large positive imaginary part at one
    frequency of the real axis."""

    def damage(block):
        get_sigma = sigma_estimators.get_sigma

        def acausal(*args, **kwargs):
            sigma, terms = get_sigma(*args, **kwargs)
            if not np.any(np.imag(kwargs["omega_mesh"])):
                sigma[block][3] += 100j
            return sigma, terms

        monkeypatch.setattr(sigma_estimators, "get_sigma", acausal)

    return damage


@pytest.mark.mpi
@pytest.mark.parametrize("block", [0, 1])
def test_one_block_of_a_charge_sector_ensemble_is_repaired(block, damaged, capsys):
    """Three sectors and two inequivalent spins. The model is solved exactly, so the repaired block must come out as it
    was before the damage; the other block must not be touched."""
    comm = MPI.COMM_WORLD
    basis, solver = _options()
    model = _siam_model()
    model = replace(model, h0={**model.h0, ((0, "c"), (0, "a")): -0.6})

    def solve():
        return selfenergy.calc_selfenergy(model, _meshes(), basis, solver, comm=comm, cluster_label="stages")

    whole = solve()
    damaged(block)
    capsys.readouterr()
    repaired = solve()
    said = comm.bcast(capsys.readouterr().out, root=0)
    assert f"The improved self-energy of orbital {block} replaces" in said
    assert f"The improved self-energy of orbital {1 - block} replaces" not in said
    differences = [None]
    if comm.rank == 0:
        assert len(whole["gs_ensemble"]["members"]) == 3
        differences = [
            float(np.abs(repaired[key][:, o, o] - whole[key][:, o, o]).max())
            for o in (block, 1 - block)
            for key in ("sigma", "sigma_real", "gs_matsubara", "gs_realaxis")
        ]
    differences = comm.bcast(differences, root=0)
    assert max(differences[:4]) < 1e-10 and max(differences[4:]) == 0.0, differences
    assert comm.bcast(repaired["improved_blocks"], root=0) == [[block]]


@pytest.mark.mpi
@pytest.mark.parametrize("method", ["dyson", "improved"])
def test_the_output_file_tells_the_size_of_every_calculation(tmp_path, method):
    comm = MPI.COMM_WORLD
    folder = comm.bcast(str(tmp_path), root=0)
    gs, solver = _ground_state(comm, folder), replace(_options()[1], sigma_method=method)
    summary = gs.summary()
    result = selfenergy.selfenergy_from_ground_state(gs, _meshes(), solver, release=True)
    if comm.rank != 0:
        assert result["gf_units"] == []
        return
    path = selfenergy_filename("sizes", folder)
    write_selfenergy_result(path, "sizes", result, _meshes(), ground_state=summary)
    with h5py.File(path) as f:
        units = json.loads(f["sizes/Green's function units"][()])
        members = json.loads(f["sizes"].attrs["ground state"])["members"]
    assert units == result["gf_units"]
    assert {u["sigma_method"] for u in units} == {method} and {u["n_imp"] for u in units} == {0, 1, 2}
    of_one = [u for u in units if u["n_imp"] == 1]
    (one,) = [m for m in members if m["n_imp"] == 1]
    assert {u["side"] for u in of_one} == {"addition", "removal"}
    assert sorted({s for u in of_one for s in u["states"]}) == list(range(one["n_states"]))
    # The model has one impurity orbital of each spin and is small enough that nothing stops a unit.
    assert {o for u in units for o in u["orbitals"]} <= {0, 1}
    assert all(u["converged"] and u["stopped_by"] is None for u in units)
    grown = [u for u in units if u["n_determinants"]]
    assert grown and all(0 < u["n_seeds"] <= u["n_determinants"] for u in grown)
