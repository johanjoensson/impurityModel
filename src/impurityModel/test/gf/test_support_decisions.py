"""``gf_primitives.SupportDecisions``: the block-agnostic decisions of a capped support, on scalars and arrays.

:class:`SupportPolicy` holds one and forwards its state under the old names; the recurrence on a
discovered-key matrix uses the same object on dense frontier rows. Pinned: the forwarding is two-way,
the boundary ranking admits exactly the free slots, and a support stops growing where the memory runs out unless the
user has set its cap.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from impurityModel.ed.gf_primitives import SupportDecisions, SupportPolicy
from impurityModel.ed.gf_recurrence import _Admission
from impurityModel.ed.memory_estimate import reset_memory_warnings
from impurityModel.ed.node_memory import Room
from impurityModel.test.gf.test_gf_lanczos_pruning import _seed_basis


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


@pytest.fixture
def warnings_start_anew():
    """Each warning is printed once in a calculation, and the tests of a process are one calculation."""
    reset_memory_warnings()
    yield
    reset_memory_warnings()


def _limit(left, enforced=True):
    """A limit of 100 bytes with ``left`` of them left, which counts how often it is asked."""
    asked = []

    def room(comm, to_come=0):
        asked.append(to_come)
        return Room(left - to_come, 100 - left + to_come)

    return SimpleNamespace(watched=True, enforced=enforced, room=room, asked=asked)


@pytest.mark.parametrize("left, to_come, stops", [(1, 0, False), (0, 0, True), (40, 39, False), (40, 40, True)])
def test_a_unit_is_out_of_memory_when_nothing_is_left_beside_what_is_to_come(
    left, to_come, stops, warnings_start_anew, capfd
):
    memory = _limit(left)
    d = SupportDecisions(None, cap=10**6, global_count=7, memory=memory)
    assert d.out_of_memory(to_come) is stops and memory.asked == [to_come]
    assert ("stopped growing at 7 determinants" in capfd.readouterr().err) == stops


def test_a_cap_the_user_set_is_kept_with_one_warning(warnings_start_anew, capfd):
    memory = _limit(-20, enforced=False)
    d = SupportDecisions(None, cap=10**6, global_count=7, memory=memory)
    assert [d.out_of_memory() for _ in range(3)] == [False] * 3
    err = capfd.readouterr().err
    assert err.count("WARNING") == 1 and "needs 120.0 B of memory, more than the 100.0 B it should" in err
    assert len(memory.asked) == 1, "nothing depends on the answer any more"


@pytest.mark.parametrize("scorer, to_come", [(None, 70), (30, 40), (90, 0)], ids=["alone", "goes first", "is larger"])
def test_a_growing_unit_counts_the_columns_it_has_yet_to_store(scorer, to_come):
    """Less the accumulator of the second-order rule, which is gone before they come."""
    asked = []
    decisions = SimpleNamespace(
        out_of_memory=lambda more: asked.append(more) or True, freeze_on_memory=lambda: asked.append("frozen")
    )
    support = SimpleNamespace(
        decisions=decisions,
        matrix=SimpleNamespace(pending_bytes=70),
        scorer=None if scorer is None else SimpleNamespace(nbytes=scorer),
    )
    admitted = _Admission(support, 0.0)._decide(np.arange(3), np.ones((3, 2)), None)
    assert asked == [to_come, "frozen"] and len(admitted) == 0
