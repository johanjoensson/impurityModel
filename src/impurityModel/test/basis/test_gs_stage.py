"""The ground-state stage (:mod:`impurityModel.ed.gs_stage`): it finishes, and its result holds every member."""

import dataclasses
import gc
import json
import weakref

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.block_structure import BlockStructure
from impurityModel.ed.gs_report import ReportFiles
from impurityModel.ed.gs_stage import (
    GroundStateProblem,
    GroundStateSpec,
    OrbitalLayout,
    ReleasedMemberError,
    solve_ground_state_stage,
)
from impurityModel.ed.memory_estimate import CapPolicy
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.ground_state import calc_gs
from impurityModel.test.support.gs_oracle import pinned_model

TAU = 0.15


def _problem(index, comm, mixed_valence):
    h_op, imp, bath, N0, _n_orb, _n_val, _ = pinned_model(20261016, index)
    n_imp = len(imp[0][0])
    block_structure = BlockStructure(
        blocks=[list(range(n_imp))],
        identical_blocks=[[0]],
        transposed_blocks=[[]],
        particle_hole_blocks=[[]],
        particle_hole_transposed_blocks=[[]],
        inequivalent_blocks=[0],
    )
    layout = OrbitalLayout(
        impurity_orbitals=imp,
        bath_states=bath,
        N0=N0,
        block_structure=block_structure,
        rot_to_spherical=np.eye(n_imp, dtype=complex),
    )
    spec = GroundStateSpec(tau=TAU, dense_cutoff=1000, truncation_threshold=np.inf, mixed_valence=mixed_valence)
    return GroundStateProblem(h=h_op, layout=layout, spec=spec, slater_weight_min=1e-12, comm=comm)


def _calc_gs(problem, tmp_path):
    layout = problem.layout
    setup = {"impurity_orbitals": layout.impurity_orbitals, "bath_states": layout.bath_states, "N0": layout.N0}
    setup["comm"] = problem.comm
    return calc_gs(
        problem.h,
        setup,
        layout.block_structure,
        layout.rot_to_spherical,
        0,
        slaterWeightMin=problem.slater_weight_min,
        spec=problem.spec,
        report_files=ReportFiles(json=str(tmp_path / "calc_gs.json")),
    )


def _stage(problem, tmp_path):
    return solve_ground_state_stage(problem, verbose=0, report_files=ReportFiles(json=str(tmp_path / "stage.json")))


def _dense(psi, basis):
    """Rank-local ``{det: amplitude}`` of a width-1 state (for comparing two runs' states on one rank)."""
    return {det: complex(row[0]) for det, row in psi.items()}


@pytest.mark.mpi
@pytest.mark.parametrize("comm", COMMS)
def test_one_member_stage_is_calc_gs_bit_for_bit(comm, tmp_path):
    problem = _problem(20, comm, "off")
    psis, es, basis, rho, _ = _calc_gs(problem, tmp_path)
    result = _stage(problem, tmp_path)
    assert len(result.members) == 1
    member = result.dominant()
    assert np.array_equal(result.thermal_rho, rho)
    assert np.array_equal(np.asarray(result.union_es), np.asarray(es))
    assert member.c_s == 1.0 and member.visit_index == 0 and member.realised_index == 0
    assert len(member.states) == len(psis) == len(member.es)
    for a, b in zip(member.states, psis):
        assert _dense(a, member.basis) == _dense(b, basis)
    assert member.basis.size == basis.size


@pytest.mark.mpi
@pytest.mark.parametrize("comm", COMMS)
def test_every_member_is_held_in_realised_order_with_the_states_a_driver_would_get(comm, tmp_path, monkeypatch):
    """The plan reversed, so the realised order differs from the visit order: each member must still carry its own
    states on its own basis, and its visit position."""
    from impurityModel.ed import gs_ensemble

    real = gs_ensemble.plan_ensemble

    def reversed_plan(solved, tau, **kw):
        plan = real(solved, tau, **kw)
        return plan if plan.needs else dataclasses.replace(plan, members=plan.members[::-1])

    monkeypatch.setattr(gs_ensemble, "plan_ensemble", reversed_plan)
    problem = _problem(3, comm, "on")
    result = _stage(problem, tmp_path)
    assert len(result.members) >= 2
    assert [m.realised_index for m in result.members] == list(range(len(result.members)))
    assert sorted(m.visit_index for m in result.members) == list(range(len(result.members)))
    assert [m.visit_index for m in result.members] != list(range(len(result.members)))  # the order really differs
    assert [m.e0 for m in result.members] == sorted(m.e0 for m in result.members)
    assert sum(m.c_s for m in result.members) == pytest.approx(1.0)
    for m in result.members:
        assert sum(m.basis.ground_state_occupation.values()) == m.total
        local = set(m.basis.local_basis)
        assert all(det in local for state in m.states for det in _dense(state, m.basis))
        assert len(m.states) == len(m.es)  # on every rank, an empty one included
        assert m.e0 == pytest.approx(float(np.min(m.es_ref)))


@pytest.mark.mpi
@pytest.mark.parametrize("comm", COMMS)
def test_release_drops_the_member_and_a_later_read_says_who_released_it(comm, tmp_path):
    result = _stage(_problem(3, comm, "on"), tmp_path)
    member = result.members[-1]
    basis_ref, size = weakref.ref(member.basis), member.basis.size
    result.release(member, by="the test")
    result.release(member, by="someone else")  # idempotent; the first releaser is the one named
    gc.collect()
    assert basis_ref() is None and member._states is None  # ManyBodyState takes no weakref; the basis does
    with pytest.raises(ReleasedMemberError, match="released by the test"):
        _ = member.states
    with pytest.raises(ReleasedMemberError):
        _ = member.basis
    # The other members are untouched, and the replicated data stays.
    assert all(not m.released for m in result.members[:-1])
    assert result.thermal_rho is not None and result.summary()["members"][-1]["n_imp"] == member.total
    assert json.loads(json.dumps(result.summary()))["members"][-1]["n_imp"] == member.total  # what RSPt records
    # The released one's too: the archive is written when the states are gone.
    sizes = [m["n_determinants"] for m in result.summary()["members"]]
    assert sizes[:-1] == [m.basis.size for m in result.members[:-1]] and sizes[-1] == size
    # Every basis goes with its member -- the first-visited one too, which the report was read from.
    refs = [weakref.ref(m.basis) for m in result.members if not m.released]
    assert any(m.visit_index == 0 for m in result.members if not m.released)
    result.release_all()
    gc.collect()
    assert all(m.released for m in result.members)
    assert all(ref() is None for ref in refs)


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="the replicated fields need ranks to compare")
def test_the_result_is_replicated_where_it_must_be(tmp_path):
    comm = MPI.COMM_WORLD
    result = _stage(_problem(3, comm, "on"), tmp_path)
    mine = [(m.total, m.visit_index, m.e0, m.c_s, tuple(m.es_ref)) for m in result.members]
    assert comm.allgather(mine) == [mine] * comm.size


@pytest.mark.parametrize(
    "cap, said", [(np.inf, (None, None)), (4000, (4000, "you")), (CapPolicy(gs=5000), (5000, "the free memory"))]
)
def test_the_summary_says_what_capped_the_ground_state(tmp_path, cap, said):
    problem = _problem(3, None, "on")
    problem = dataclasses.replace(problem, spec=dataclasses.replace(problem.spec, truncation_threshold=cap))
    result = _stage(problem, tmp_path)
    summary = result.summary()
    assert (summary["determinant_cap"], summary["cap_set_by"]) == said
    assert len(summary["members"]) == len(result.members) > 1
    result.members[1].convergence.update(converged=False, residual_pt2=np.float64(2e-3), limited_by="memory")
    members = json.loads(json.dumps(result.summary()))["members"]
    assert (members[1]["converged"], members[1]["residual_pt2"]) == (False, 2e-3)
    assert members[1]["stopped_by"] == "the memory limit" and members[0]["stopped_by"] is None
    result.members[1].convergence = None  # a member that was not expanded has no record
    assert result.summary()["members"][1]["converged"] is None
