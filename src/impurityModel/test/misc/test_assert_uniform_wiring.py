"""Every public solver entry checks that the env knobs agree across ranks, on the comm it collects on (M1)."""

import inspect

import pytest
from mpi4py import MPI

from impurityModel.ed import (
    config,
    dc_gap,
    dc_occupation,
    dc_peak,
    groundstate,
    gs_ensemble,
    gs_problem,
    gs_stage,
    rixs,
    selfenergy,
    spectroscopy,
    susceptibility,
)

# (function, the comm expression its collectives run on)
ENTRIES = [
    (groundstate.solve_ground_state, "comm"),
    (gs_ensemble.solve_charge_sector_ensemble, "comm"),
    (gs_stage.solve_ground_state_stage, "problem.comm"),
    (groundstate.find_ground_state_sector, "comm"),
    (groundstate.solve_sector, "comm"),
    (selfenergy.calc_selfenergy, "comm"),
    (gs_problem.solve_valence_ground_state, "comm"),
    (selfenergy.selfenergy_from_ground_state, "comm"),
    (spectroscopy.calc_spectroscopy, "comm"),
    (spectroscopy.solve_spectroscopy_ground_state, "comm"),
    (spectroscopy.spectroscopy_from_ground_state, "comm"),
    (susceptibility.calc_susceptibility, "basis.comm"),
    (susceptibility.calc_susceptibility_workflow, "comm"),
    (susceptibility.susceptibility_from_ground_state, "comm"),
    (rixs.calc_map, "basis.comm"),
    (rixs.calc_tensor_map, "basis.comm"),
    (dc_peak.fixed_peak_dc, "comm"),
    (dc_gap.fixed_gap_dc, "comm"),
    (dc_occupation.occupation_and_energy_at_mu, "comm"),
    (dc_occupation.fixed_occupation_dc, "comm"),
]


@pytest.mark.parametrize("func, comm_expr", ENTRIES, ids=[f.__name__ for f, _ in ENTRIES])
def test_entry_asserts_uniform_knobs_on_its_own_comm(func, comm_expr):
    assert f"config.assert_uniform({comm_expr})" in inspect.getsource(func)


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs two ranks to disagree")
def test_solve_ground_state_raises_on_every_rank_when_a_knob_differs(monkeypatch):
    """Before this check, GS_CERTIFY_MAX_SEED=1 on one rank deadlocked the solve."""
    from impurityModel.test.support import gs_oracle

    comm = MPI.COMM_WORLD
    if comm.rank == 1:
        monkeypatch.setenv("GS_CERTIFY_MAX_SEED", "1")
    h_op, imp, bath, N0, _n_orb, _n_val, _params = gs_oracle.pinned_model(1, 3, False)
    with pytest.raises(config.NonUniformKnobError, match="GS_CERTIFY_MAX_SEED"):
        groundstate.solve_ground_state(h_op, imp, bath, dict(N0), tau=0.05, slaterWeightMin=1e-12, comm=comm, verbose=0)


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs two ranks to disagree")
def test_a_bare_sector_solve_raises_on_every_rank_when_a_knob_differs(monkeypatch):
    """H-GS3: solve_sector is public (calc_energy and the DC search's sector solves call it directly)."""
    from impurityModel.ed.eigensolvers import Lowest
    from impurityModel.test.support import gs_oracle

    comm = MPI.COMM_WORLD
    if comm.rank == 1:
        monkeypatch.setenv("GS_CERTIFY_MAX_SEED", "1")
    h_op, imp, bath, N0, _n_orb, _n_val, _params = gs_oracle.pinned_model(1, 3, False)
    with pytest.raises(config.NonUniformKnobError, match="GS_CERTIFY_MAX_SEED"):
        groundstate.solve_sector(
            h_op, imp, bath, dict(N0), tau=0.05, chain_restrict=False, dense_cutoff=1000, manifold=Lowest(),
            slaterWeightMin=1e-12, comm=comm, verbose=False,
        )  # fmt: skip


def test_solve_ground_state_takes_its_rank_from_the_communicator():
    """``rank=`` was a second source of truth for what ``comm.rank`` says: a caller passing the wrong one printed
    the warnings of rank 0 from every rank (or from none). There is one source now."""
    import inspect

    assert "rank" not in inspect.signature(groundstate.solve_ground_state).parameters


@pytest.mark.parametrize(
    "func",
    [
        dc_peak.fixed_peak_dc,
        dc_gap.fixed_gap_dc,
        dc_occupation.occupation_and_energy_at_mu,
        dc_occupation.fixed_occupation_dc,
    ],
    ids=lambda f: f.__name__,
)
def test_dc_searches_require_a_communicator(func):
    """One layer down ``comm=None`` means a serial solve, so a DC search with a ``None`` default would
    silently run a replicated serial search on every rank. ``comm`` has no default: forgetting it is a
    ``TypeError``, not a quiet change of semantics."""
    param = inspect.signature(func).parameters["comm"]
    assert param.default is inspect.Parameter.empty
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
