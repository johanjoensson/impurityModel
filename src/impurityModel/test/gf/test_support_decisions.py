"""``gf_primitives.SupportDecisions``: the block-agnostic decisions of a capped support, on scalars and arrays.

:class:`SupportPolicy` holds one and forwards its state under the old names; the recurrence on a
discovered-key matrix uses the same object on dense frontier rows. Pinned: the forwarding is two-way,
the boundary ranking admits exactly the free slots, and the memory guard counts no memory that is only waiting to be
handed back to the system.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from impurityModel.ed import gf_primitives
from impurityModel.ed.gf_primitives import SupportDecisions, SupportPolicy
from impurityModel.ed.gf_recurrence import _Admission
from impurityModel.test.gf.test_gf_lanczos_pruning import _seed_basis
from impurityModel.test.support.comms import COMMS


def test_the_policy_forwards_its_state_both_ways():
    policy = SupportPolicy(_seed_basis(), 10**9)
    d = policy.decisions
    assert policy.retained_size == d.global_count and not policy.cap_hit
    policy.cap_hit = True  # the growth code assigns it
    assert d.cap_hit
    d.global_count += 5
    assert policy.retained_size == d.global_count


def test_the_boundary_ranking_fills_exactly_the_free_slots():
    d = SupportDecisions(None, cap=10, global_count=7)
    norms2 = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    above, _boundary, n_fill = d.rank_boundary(norms2)
    admitted = int((norms2 > above).sum()) + n_fill
    assert admitted == 3
    d.freeze_at_cap(3)
    assert d.frozen and d.cap_hit and d.global_count == 10
    assert d.stop_phrase() == "GF basis frozen at the cap at"


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("freed, full", [(30, False), (5, True)], ids=["enough was freed", "too little was freed"])
def test_the_guard_hands_freed_memory_back_before_it_calls_a_unit_full(comm, freed, full, monkeypatch):
    """One rank is over the budget of 100, with ``freed`` of it free already. All ranks give the same answer, and all
    measure again (a rank that did not would leave the others in the reduction)."""
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    held, calls = [115 if rank == size - 1 else 50], []

    def release():
        calls.append(held[0])
        held[0] -= freed if rank == size - 1 else 0

    monkeypatch.setattr(gf_primitives, "resident_set_bytes", lambda: held[0])
    monkeypatch.setattr(gf_primitives, "release_freed_heap", release)
    d = SupportDecisions(comm, cap=10**6, global_count=7, memory_budget=100)
    assert d.over_memory_budget() is full
    assert len(calls) == 1
    held[0] = 99
    assert d.over_memory_budget() is False and len(calls) == 1, "under the budget nothing has to be handed back"
    assert d.over_memory_budget(to_come=freed + 1 if rank == 0 else 0) is True, "what is to come counts"


@pytest.mark.parametrize("scorer, to_come", [(None, 70), (30, 40), (90, 0)], ids=["alone", "goes first", "is larger"])
def test_a_growing_unit_counts_the_columns_it_has_yet_to_store(scorer, to_come):
    """Less the accumulator of the second-order rule, which is gone before they come."""
    asked = []
    decisions = SimpleNamespace(
        over_memory_budget=lambda more: asked.append(more) or True, freeze_on_memory=lambda: asked.append("frozen")
    )
    support = SimpleNamespace(
        decisions=decisions,
        matrix=SimpleNamespace(pending_bytes=70),
        scorer=None if scorer is None else SimpleNamespace(nbytes=scorer),
    )
    admitted = _Admission(support, 0.0)._decide(np.arange(3), np.ones((3, 2)), None)
    assert asked == [to_come, "frozen"] and len(admitted) == 0
