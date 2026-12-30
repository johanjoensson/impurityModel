"""The Green's-function units keep to a memory limit (``basis.memory_limit``).

The byte model behind an auto GF cap has never been validated at scale, so, like the ground state,
the GF recurrence checks what the ranks *hold*. ``run_units_distributed`` settles one limit for the whole stage; a unit
that has used it up freezes its support where it stands, and one under a cap the user set (which is final) only warns.
"""

from dataclasses import replace

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import gf_units, node_memory
from impurityModel.ed.gf_primitives import SupportPolicy, guarded_proxy
from impurityModel.ed.greens_function import get_Greens_function
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant
from impurityModel.ed.memory_estimate import CapPolicy, reset_memory_warnings
from impurityModel.ed.node_memory import MemoryLimit
from impurityModel.test.support.memory import PretendProcess

# Six impurity orbitals with nearest-neighbour hopping: the removal recurrence provably grows past
# its one-determinant seed (the same fixture shape as test_gf_unit_basis_report).
_TERMS = {((i, "c"), (i, "a")): 0.1 * (i + 1) for i in range(6)}
for _i in range(5):
    _TERMS[((_i, "c"), (_i + 1, "a"))] = 0.4
    _TERMS[((_i + 1, "c"), (_i, "a"))] = 0.4
HOP = ManyBodyOperator(_TERMS)
GROUND = b"\xe0"
BLOCKS = [[0], [1]]
GIB = 2**30
CAP = 100_000  # never reached by this fixture: any freeze below it is the memory guard's


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("MEMORY_FRACTION", raising=False)
    reset_memory_warnings()
    yield
    reset_memory_warnings()


def _allow_one_byte(monkeypatch):
    """Each rank holds more than it may from the start, although the caps are sized as ever."""
    real = gf_units.settle_memory_limit
    monkeypatch.setattr(gf_units, "settle_memory_limit", lambda *a, **k: replace(real(*a, **k), limit=1))


def _basis(comm, policy, split_threshold=None):
    kwargs = {} if split_threshold is None else {"split_threshold": split_threshold}
    basis = Basis(
        impurity_orbitals={0: [[0, 1, 2, 3, 4, 5]]},
        bath_states=({0: [[]]}, {0: [[]]}),
        initial_basis=[GROUND],
        comm=comm,
        truncation_threshold=CAP,
        **kwargs,
    )
    basis.cap_policy = policy
    return basis


def _gf(comm, policy, split_threshold=None):
    rank0 = comm is None or comm.rank == 0
    psi = ManyBodyState({SlaterDeterminant.from_bytes(GROUND): 1.0} if rank0 else {}, width=1)
    return get_Greens_function(
        matsubara_mesh=None,
        omega_mesh=np.linspace(-3.0, 3.0, 21),
        psis=[psi],
        es=[0.0],
        tau=1.0,
        basis=_basis(comm, policy, split_threshold),
        hOp=HOP,
        delta=0.1,
        blocks=BLOCKS,
        verbose=False,
        verbose_extra=False,
        reort=None,
        dN=3,
        occ_cutoff=1e-9,
        slaterWeightMin=0.0,
        sparse=True,
    )


def _basis_cap_messages(report):
    return [d.message for d in report.diagnostics if d.name == "basis_cap"]


def test_the_growth_steps_do_not_hide_the_peak_of_their_unit(monkeypatch):
    """Each of them measures its own."""
    from impurityModel.ed import gf_primitives, solver_trace

    process, resets = PretendProcess(monkeypatch, held=GIB), []
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 100 * GIB)
    real_note = gf_primitives.SupportDecisions.note_memory

    def note(self, apart=0):
        process.spike((7 if not resets else 2) * GIB)
        resets.append(1)
        real_note(self, apart)

    monkeypatch.setattr(gf_primitives.SupportDecisions, "note_memory", note)
    with solver_trace.tracing() as trace:
        _gf(None, CapPolicy(gs=CAP, gf=CAP, from_memory=True))
    grown = [unit for unit in trace.of_kind("gf_unit_memory") if unit["retained_size"]]
    assert len(resets) > 2 and all(unit["peak_is_unit_transient"] for unit in grown)
    assert [unit["peak_rss_bytes"] for unit in grown] == [7 * GIB, 2 * GIB]


def test_a_basis_without_a_limit_is_not_checked():
    proxy = SupportPolicy(_basis(None, None), CAP)
    assert proxy.memory is None and not proxy.decisions.out_of_memory()


def test_an_auto_gf_unit_freezes_when_its_memory_is_used_up(monkeypatch, capfd):
    """The auto unit's support freezes at its seed, and the report attributes it to the memory, not to the cap."""
    _allow_one_byte(monkeypatch)
    _, _, report = _gf(None, CapPolicy(gs=CAP, gf=CAP, from_memory=True))
    messages = _basis_cap_messages(report)
    assert any("memory guard" in m for m in messages), messages
    out, _err = capfd.readouterr()
    assert "stopped at the memory limit" in out, out


def test_a_user_gf_cap_is_not_frozen_by_memory_only_warned_about(monkeypatch, capfd):
    _allow_one_byte(monkeypatch)
    _, _, report = _gf(None, CapPolicy(gs=CAP, gf=CAP, from_memory=False))
    messages = _basis_cap_messages(report)
    assert not any("memory guard" in m for m in messages), messages
    _out, err = capfd.readouterr()
    assert err.count("WARNING") == err.count("determinants a Green's-function unit is growing to") == 1, err


def test_a_limit_that_is_not_reached_changes_nothing(monkeypatch):
    """On a toy problem: bit-identical to the checks switched off."""
    monkeypatch.setenv("MEMORY_FRACTION", "0")
    reference = _gf(None, CapPolicy(gs=CAP, gf=CAP, from_memory=True))
    monkeypatch.delenv("MEMORY_FRACTION")
    guarded = _gf(None, CapPolicy(gs=CAP, gf=CAP, from_memory=True))
    np.testing.assert_array_equal(reference[1][0], guarded[1][0])
    np.testing.assert_array_equal(reference[1][1], guarded[1][1])


@pytest.mark.mpi
def test_the_gf_guard_is_collective_safe_mpi(monkeypatch):
    """Run at -n 2 and -n 3 (an empty rank): the check's own reduction sits on the pre-freeze path
    beside the admission count's, so a freeze must be reached on every rank of a color together
    -- a mismatch deadlocks here instead of passing."""
    _allow_one_byte(monkeypatch)
    comm = MPI.COMM_WORLD
    # split_threshold=0 forces one color spanning every rank, so the check's reduction really
    # runs across ranks (and across an empty one at -n 3) instead of on one-rank colors.
    _, _, report = _gf(comm, CapPolicy(gs=CAP, gf=CAP, from_memory=True), split_threshold=0)
    if comm.rank == 0:
        assert any("memory guard" in m for m in _basis_cap_messages(report))
    _gf(comm, CapPolicy(gs=CAP, gf=CAP, from_memory=False), split_threshold=0)
    comm.Barrier()


@pytest.mark.mpi
def test_the_memory_limit_note_names_every_colours_units_on_rank_0(monkeypatch, capfd):
    """The per-unit report is printed from rank 0's records, which hold the units other colours ran: every
    (block, side) the guard froze carries the note, however the ranks were split."""
    _allow_one_byte(monkeypatch)
    comm = MPI.COMM_WORLD
    _gf(comm, CapPolicy(gs=CAP, gf=CAP, from_memory=True))
    out, _err = capfd.readouterr()
    comm.Barrier()
    if comm.rank == 0:
        # an addition unit with no seeds (0 determinants) ran nothing, so only the units that ran carry the note
        rows = [
            line for line in out.splitlines() if line.lstrip().startswith("block ") and " 0 determinants" not in line
        ]
        assert rows, out
        assert all("stopped at the memory limit" in line for line in rows), rows


def test_an_unlimited_gf_unit_is_still_memory_guarded(monkeypatch):
    """`unlimited` sets no cap but keeps the limit: the GF recurrence is proxied for its sake alone, and freezes when
    the memory is used up."""
    _allow_one_byte(monkeypatch)
    _, _, report = _gf(None, CapPolicy(gs=float("inf"), gf=float("inf"), from_memory=True))
    messages = _basis_cap_messages(report)
    assert any("memory guard" in m for m in messages), messages


def test_auto_gf_caps_are_pinned_per_kernel_and_clamped():
    """One pinned number per kernel (reort on/off) for a calculation; a later, wider stage that cannot
    afford it on all ranks is clamped instead of trusted to a guard it may not have."""
    room = 2 * 2**20
    basis = _basis(None, CapPolicy(gs=CAP, gf=None, from_memory=True))
    narrow = gf_units._pinned_auto_gf_cap(basis, 1, 1, None, room)
    assert gf_units._pinned_auto_gf_cap(basis, 1, 1, None, 10 * room) == narrow, "pinned"
    assert gf_units._pinned_auto_gf_cap(basis, 1, 1, None, room / 2) < narrow, "less room than when it was pinned"
    wide = gf_units._pinned_auto_gf_cap(basis, 1, 40, None, room)
    assert wide < narrow, "a wider stage is clamped to what it can afford"
    other = gf_units._pinned_auto_gf_cap(basis, 1, 1, True, room)
    assert set(gf_units.gf_run_state(basis).pins) == {False, True}
    assert other != narrow


def test_clones_carry_the_cap_policy_and_the_limit():
    """Kernels build their solve bases by cloning; the limit must reach them whichever basis
    they were handed, not only the split basis `run_units_distributed` configured."""
    policy, memory = CapPolicy(gs=CAP, gf=None, from_memory=True), MemoryLimit(123, enforced=False)
    basis = _basis(None, policy)
    basis.memory_limit = memory
    for derived in (basis.clone(initial_basis=[]), basis.clone()):
        assert derived.cap_policy is policy and derived.memory_limit is memory
    assert _basis(None, None).clone(initial_basis=[]).memory_limit is None


def test_a_basis_is_proxied_for_a_cap_or_a_limit_only():
    bare = _basis(None, None)
    assert guarded_proxy(bare, np.inf) is bare
    assert isinstance(guarded_proxy(bare, 50), SupportPolicy)
    bare.memory_limit = MemoryLimit(np.inf)
    assert guarded_proxy(bare, np.inf) is bare, "the checks are switched off"
    bare.memory_limit = MemoryLimit(10**12, enforced=False)
    unlimited = guarded_proxy(bare, np.inf)
    assert isinstance(unlimited, SupportPolicy) and unlimited.memory is bare.memory_limit


@pytest.mark.mpi
@pytest.mark.parametrize("scheduler", ["queue", "static"])
def test_every_unit_has_the_limit_the_stage_started_with(scheduler, monkeypatch):
    """Whichever group of ranks runs it, and whenever: what the units before it have taken from the node, or another
    group is using now, says nothing about it. Each group used to settle a limit of its own, for every unit anew."""
    comm = MPI.COMM_WORLD
    monkeypatch.setattr(gf_units, "_SCHEDULER", scheduler)
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: comm.size * 2**30)
    settled, real = [], gf_units.settle_memory_limit
    monkeypatch.setattr(gf_units, "settle_memory_limit", lambda *a, **k: settled.append(real(*a, **k)) or settled[-1])
    basis = _basis(comm, CapPolicy(gs=CAP, gf=None, from_memory=True))
    seen = []

    def kernel(split_basis, u, seeds):
        # The node looks full from here on, as far as these ranks are concerned.
        monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 0)
        seen.append((split_basis.memory_limit, split_basis.truncation_threshold))
        return u

    # Six one-determinant units: more than groups, so that some are taken from the queue later.
    mine = {SlaterDeterminant.from_bytes(GROUND): 1.0} if comm.rank == 0 else {}
    unit_seeds = [[ManyBodyState(dict(mine), width=1)] for _ in range(6)]
    got = gf_units.run_units_distributed(basis, unit_seeds, np.ones(6), kernel)
    assert comm.rank > 0 or got == list(range(6))
    assert len(settled) == 1 and all(memory is settled[0] for memory, _cap in seen)
    caps = {cap for part in comm.allgather(seen) for _memory, cap in part}
    assert len(caps) == 1 and 1 < caps.pop() < np.inf
    assert basis.memory_limit is None and basis.truncation_threshold == CAP, "the caller's basis is as it was"
