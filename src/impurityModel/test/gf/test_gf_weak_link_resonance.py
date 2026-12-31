"""A pole of ``G_bb`` carried by determinants that each weigh little.

``build_two_channel_siam``: a half-filled spin-up impurity beside an empty spin-down one, coupled by ``U n_a n_b``
alone. The ground state is exact and its reference causal; the determinants that carry the ``b``-chain poles
(one ``b``-chain site, spread over the up configurations) are not seeds, and their individual weights are small
next to the seeds'. A rule that looks at the amplitudes alone drops them, and the self-energy on the real axis is off by
its own size. This pins that the second-order rule at its default finds them.
"""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.options import DEFAULT_GF_PT2_TOL
from impurityModel.test.support.aim_fixtures import build_two_channel_siam
from impurityModel.test.support.basis_size_harness import Mesh, run_cell


@pytest.fixture(scope="module")
def model():
    aim = build_two_channel_siam(5, U=0.5, chain_b=([0.7, 0.6, 0.8, 0.8, 0.8], [0.3, 0.25, 0.25, 0.25, 0.25]))
    omega = np.linspace(-1.5, 2.0, 351)
    mats = 1j * np.pi * 0.05 * (2 * np.arange(8) + 1)
    return aim, Mesh(aim, omega, mats, 0.01, n_real=30, n_mats=4)


def test_the_ground_state_is_exact_and_the_closure_is_larger_than_the_seeds(model):
    aim, mesh = model
    cell = run_cell(aim, mesh, "lanczos-cap")
    assert cell["acausal_real"] < 1e-8 and cell["dSigma"] < 1e-8
    assert cell["size"] > 3 * cell["seed_size"]


def test_the_default_tolerance_finds_the_b_chain_pole_and_a_coarse_one_loses_it(model):
    aim, mesh = model
    closure = run_cell(aim, mesh, "lanczos-cap")["size"]
    fine = run_cell(aim, mesh, "lanczos-pruned", eta=DEFAULT_GF_PT2_TOL)
    coarse = run_cell(aim, mesh, "lanczos-pruned", eta=0.2)
    assert fine["dSigma_real"] < 1e-6 and fine["acausal_real"] < 1e-8
    assert coarse["size"] < closure and coarse["dSigma_real"] > 0.1


def _shift_tables(aim, mesh):
    """The shift tables of the fixture's one block, as ``selfenergy`` builds them from ``G0^-1``."""
    from impurityModel.ed.gf_refinement import RefineSpec, g0_zero_shifts
    from impurityModel.test.support.aim_fixtures import free_G_inverse

    zs, weights = g0_zero_shifts(
        lambda zs: free_G_inverse(aim, np.asarray(zs, dtype=complex)), mesh.omega, mesh.matsubara, mesh.delta
    )
    return RefineSpec(rounds=0, tables=(tuple(zip(zs, weights)),))


def test_a_spec_with_no_rounds_reports_the_peak_shifts_and_does_not_refine(model, monkeypatch):
    """The shift tables ride on every unit: with ``rounds=0`` it still gets its peak-shift line, and the basis is left
    as it is."""
    import impurityModel.ed.gf_recurrence as recurrence
    import impurityModel.test.support.basis_size_harness as harness

    aim, mesh = model
    checks = []
    check, knobs = recurrence.peak_shift_check, harness._knobs
    monkeypatch.setattr(recurrence, "peak_shift_check", lambda *a, **k: checks.append(check(*a, **k)) or checks[-1])
    plain = run_cell(aim, mesh, "lanczos-pruned", eta=0.2)
    assert not checks  # no tables, no line

    def with_tables(*args):
        spec = knobs(*args)
        return {**spec, "options": {**spec["options"], "gf_refine": _shift_tables(aim, mesh)}}

    monkeypatch.setattr(harness, "_knobs", with_tables)
    cell = run_cell(aim, mesh, "lanczos-pruned", eta=0.2)
    assert cell["unit_sizes"] == plain["unit_sizes"] and cell["dSigma_real"] == plain["dSigma_real"]
    assert checks and all(c["n_shifts"] > 0 for c in checks)


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="a distributed matrix needs more than one rank")
@pytest.mark.parametrize("eta", [0.03, DEFAULT_GF_PT2_TOL])
def test_a_unit_spread_over_the_ranks_ends_as_on_one(model, monkeypatch, eta):
    aim, mesh = model
    make_basis = aim.basis

    def unified(*args, **kwargs):  # never split the communicator: the unit's matrix is spread over every rank
        basis = make_basis(*args, **kwargs)
        basis.split_threshold = 0
        return basis

    monkeypatch.setattr(aim, "basis", unified, raising=False)
    serial = run_cell(aim, mesh, "lanczos-pruned", eta=eta)
    spread = run_cell(aim, mesh, "lanczos-pruned", eta=eta, comm=MPI.COMM_WORLD)
    assert spread["unit_sizes"] == serial["unit_sizes"]
    assert spread["dSigma_real"] == pytest.approx(serial["dSigma_real"], abs=1e-8)
