r"""A replay of an archived solver call must pass the archive's options on, not the library's defaults.

``real_workload`` rebuilds a production ``calc_selfenergy`` call from ``impurityModel_data.h5``. It once
dropped the archive's ``excitation_budget`` (8 for the SrMnO3 run) and ``BasisOptions`` fell back to 4 (the
budget is retired now; the same rule holds for every option that remains): the
replay's ground state had 169k determinants where production's had 277k, E0 sat 1.2 meV high, and every
Green's-function support came out several times smaller. Nothing failed; the numbers were just for another
problem. These tests pin that every solver-relevant attribute the archive records reaches the options, and
that an attribute the helper does not consume is reported instead of vanishing.
"""

import h5py
import numpy as np
import pytest

from impurityModel.ed.archive import load_selfenergy_archive
from impurityModel.test.support.real_workload import WORKLOADS, build_options, load_workload, store_workload

N_IMP = 10


def _archive(path, **attrs):
    """A minimal one-group archive with a 10-orbital impurity and no bath."""
    base = {"nominal occupation": 3, "tau": 0.025, "delta": 0.01, "slater_min": 1.49e-8}
    with h5py.File(path, "w") as f:
        g = f.create_group("Mn 1")
        g.create_dataset("H solver", data=np.diag(np.linspace(-1.0, 1.0, N_IMP)))
        g.create_dataset("U", data=np.zeros((N_IMP,) * 4))
        g.create_dataset("Matsubara frequency mesh", data=np.linspace(0.1, 5.0, 8))
        g.create_dataset("Real frequency mesh", data=np.linspace(-1.0, 1.0, 9))
        g.create_dataset("Rot to spherical", data=np.eye(N_IMP))
        g.create_dataset("Impurity orbitals", data=np.arange(N_IMP))
        for key, value in {**base, **attrs}.items():
            g.attrs[key] = value
    return path


def test_a_retired_excitation_budget_is_reported_not_replayed(tmp_path):
    workload = load_workload(_archive(tmp_path / "a.h5", excitation_budget=8))
    assert "excitation_budget" not in workload and workload["ignored_attrs"] == []
    assert workload["retired_attrs"] == ["excitation_budget"]  # said aloud, not dropped without a word
    build_options(workload)  # BasisOptions has no such field any more


def test_the_other_solver_attributes_are_passed_on_too(tmp_path):
    # An archive is self-consistent: the Lanczos tolerances and the thermal cutoff on a Lanczos run ...
    lanczos_archive = _archive(
        tmp_path / "lanczos.h5",
        e_pt2_tol=1e-9,
        de2_min=1e-12,
        gf_real_tol=1e-4,
        gf_min_weight=1e-3,
    )
    workload = load_workload(lanczos_archive)
    _model, _meshes, basis, solver = build_options(workload, gf_real_tol="archive")
    assert (basis.e_pt2_tol, basis.de2_min) == (1e-9, 1e-12)
    assert solver.gf_real_tol == 1e-4
    assert solver.gf_min_weight == 1e-3, "the archive's thermal-weight cutoff, unless the caller overrides it"
    assert build_options(workload, gf_min_weight=0.5)[3].gf_min_weight == 0.5


def test_the_second_order_growth_tolerance_is_replayed(tmp_path):
    """An LMO archive (``gf_pt2_tol 1e-6``, ``hyb_tol 0.05``) was refused as ignoring both: the growth rule is a solver
    option, and the hybridizing-shell threshold is the interface's, already applied to the archived datasets."""
    workload = load_workload(_archive(tmp_path / "a.h5", gf_pt2_tol=1e-6, hyb_tol=0.05))
    assert workload["ignored_attrs"] == []
    assert build_options(workload)[3].gf_pt2_tol == 1e-6


def test_an_attribute_nobody_consumes_is_reported_not_dropped(tmp_path):
    workload = load_workload(_archive(tmp_path / "a.h5", excitation_budget=8, mystery_option=3))
    assert workload["ignored_attrs"] == ["mystery_option"]


def test_the_bath_fit_provenance_is_not_flagged(tmp_path):
    path = _archive(
        tmp_path / "a.h5",
        bath_geometry="linked_chain",
        n_baths=4,
        weight_function="unit",
        **{"solver line": "3 4 8 linked_chain", "impurityModel version": "1.0"},
    )
    assert load_workload(path)["ignored_attrs"] == []


def test_retired_kernel_and_admission_attributes_are_reported_as_retired(tmp_path):
    """An archive from a bicgstab run replays on the one Lanczos path; its attributes are retired, not ignored."""
    workload = load_workload(_archive(tmp_path / "b.h5", gf_method="bicgstab", gf_admission="outer", gf_admit_tol=1e-3))
    assert workload["ignored_attrs"] == []
    assert workload["retired_attrs"] == ["gf_admission", "gf_admit_tol", "gf_method"]


def test_the_archived_prune_options_reach_the_solver_and_an_explicit_argument_beats_them(tmp_path):
    archive = _archive(tmp_path / "p.h5", gf_prune_tol=1e-4, gf_first_shell_tol=1e-6)
    workload = load_workload(archive)
    assert workload["ignored_attrs"] == []
    solver = build_options(workload)[3]
    assert (solver.gf_prune_tol, solver.gf_first_shell_tol) == (1e-4, 1e-6)
    solver = build_options(workload, gf_prune_tol=3e-3, gf_first_shell_tol=0.0)[3]
    assert (solver.gf_prune_tol, solver.gf_first_shell_tol) == (3e-3, 0.0)


def test_an_explicit_prune_tolerance_reaches_the_solver_options(tmp_path):
    archive = _archive(tmp_path / "s.h5", gf_method="lanczos")
    workload = load_workload(archive)
    assert build_options(workload)[3].gf_prune_tol is None
    assert build_options(workload, gf_prune_tol=1e-3)[3].gf_prune_tol == 1e-3


def test_the_bath_fit_and_dc_cap_attributes_are_not_flagged(tmp_path):
    path = _archive(tmp_path / "a.h5", warm_start=True, warm_tol=1e-3, symm_prec=1e-5, spin_flip_dj=False)
    workload = load_workload(path)
    assert workload["ignored_attrs"] == []
    assert workload["retired_attrs"] == ["spin_flip_dj"]
    workload = load_workload(_archive(tmp_path / "c.h5", **{"DC ground state cap": 1234}))
    assert workload["ignored_attrs"] == [] and workload["dc_cap"] == 1234


def test_the_replayed_iteration_is_the_one_whose_dc_cap_is_used(tmp_path, capsys):
    path = tmp_path / "two.h5"
    _archive(path)
    with h5py.File(path, "a") as f:
        f.attrs["last iteration"] = 2
        f.copy("Mn 1", "Mn 2")
        f["Mn 1"].attrs["DC ground state cap"] = 111
        f["Mn 2"].attrs["DC ground state cap"] = 222
    last = load_workload(path)
    assert (last["iteration"], last["last_iteration"], last["dc_cap"]) == (2, 2, 222)
    from mpi4py import MPI

    if MPI.COMM_WORLD.rank == 0:  # the loader says it on the root only
        assert "replaying 'Mn 2'" in capsys.readouterr().out
    first = load_workload(path, iteration=1)
    assert (first["iteration"], first["dc_cap"]) == (1, 111)


def test_the_archived_dc_cap_reaches_the_cap_ledger(tmp_path, monkeypatch):
    from impurityModel.test.support import real_workload

    seen = {}
    monkeypatch.setattr(real_workload, "calc_selfenergy", lambda *a, **kw: seen.update(kw) or {})
    workload = load_workload(_archive(tmp_path / "a.h5", **{"DC ground state cap": 4321}))
    real_workload.run_selfenergy(workload, comm=None)
    assert seen["cap_ledger"].ceiling == 4321
    real_workload.run_selfenergy(load_workload(_archive(tmp_path / "b.h5")), comm=None)
    assert seen["cap_ledger"].ceiling is None


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b


def test_the_benchmarks_workloads_are_stored_here():
    assert {"fcc_ni_4", "fcc_ni_15", "nio_5", "nio_10", "smo_3"} <= WORKLOADS.keys()
    with pytest.raises(FileNotFoundError, match="nio_5"):  # says what there is
        load_workload("no such workload")


@pytest.mark.parametrize("name", WORKLOADS)
def test_a_stored_workload_is_the_same_problem_to_both_readers(name):
    workload = load_workload(name)
    assert workload["ignored_attrs"] == workload["retired_attrs"] == []
    model, meshes, basis, _solver = build_options(workload)
    direct, direct_meshes, direct_basis, _solver, label = load_selfenergy_archive(WORKLOADS[name])
    assert label == workload["label"]
    assert _same(model.h0, direct.h0) and _same(model.u4, direct.u4) and _same(model.dc, direct.dc)
    assert _same(meshes.iw, direct_meshes.iw) and _same(meshes.w, direct_meshes.w)
    assert (basis.nominal_occ, basis.tau) == (direct_basis.nominal_occ, direct_basis.tau)


def test_storing_a_workload_keeps_the_problem_and_drops_the_results(tmp_path):
    path = _archive(tmp_path / "run.h5", e_pt2_tol=1e-9, truncation_threshold="None", excitation_budget=8)
    with h5py.File(path, "a") as f:
        f["Mn 1"]["Sigma real"] = np.ones((9, N_IMP, N_IMP))
        f["Mn 1"].create_group("Operators").attrs.update({"source": "rspt", "frame": "crystal"})
        f["Mn 1"]["Operators"]["Sz"] = np.eye(N_IMP)
    stored = store_workload(path, "mn_0", source="a test", directory=tmp_path)
    old, new = load_workload(path), load_workload(stored)
    assert old.pop("retired_attrs") == ["excitation_budget"] and new.pop("retired_attrs") == []
    assert _same(old, new) and new["e_pt2_tol"] == 1e-9
    with h5py.File(stored) as f:
        assert "Sigma real" not in f["Mn 1"] and "truncation_threshold" not in f["Mn 1"].attrs
        np.testing.assert_array_equal(f["Mn 1"]["Operators"]["Sz"], np.eye(N_IMP))
        assert f["Mn 1"]["Operators"].attrs["frame"] == "crystal"
