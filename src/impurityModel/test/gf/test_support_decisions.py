"""``gf_primitives.SupportDecisions``: the block-agnostic decisions of a capped support, on scalars and arrays.

:class:`SupportPolicy` holds one and forwards its state under the old names; the recurrence on a
discovered-key matrix uses the same object on dense frontier rows. Pinned: the forwarding is two-way,
the boundary ranking admits exactly the free slots, and a support stops growing where the memory runs out unless the
user has set its cap.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from impurityModel.ed import gf_primitives, node_memory
from impurityModel.ed.gf_primitives import SupportDecisions, SupportPolicy
from impurityModel.ed.gf_recurrence import _Admission
from impurityModel.ed.ManyBodyUtils import SlaterDeterminant
from impurityModel.ed.memory_estimate import reset_memory_warnings
from impurityModel.ed.node_memory import MemoryLimit, Room
from impurityModel.ed.options import DEFAULT_GF_PRUNE_TOL
from impurityModel.test.gf.test_gf_lanczos_pruning import _seed_basis
from impurityModel.test.support.memory import PretendProcess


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
    above, _boundary, n_fill = d.rank_boundary(norms2, 3)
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


class _Memory:
    """A limit of ``limit`` bytes that a support of ``n`` determinants fills as ``takes(n)`` says; ``n`` is set by the
    test. ``peak`` is what it takes at the most on the way there."""

    watched = True

    def __init__(self, limit, takes, enforced=True):
        self.limit, self.takes, self.enforced = limit, takes, enforced
        self.n, self.asked, self.transient = 0, 0, 0

    def held(self):
        return self.takes(self.n) if self.n else 0

    def peak(self, since=None):
        return self.held() + self.transient

    def room(self, comm, to_come=0):
        self.asked += 1
        held = self.held() + to_come
        return Room(self.limit - held, held)


def _support(memory, n, cap=10**6):
    """A support that started from nothing and has ``n`` determinants now."""
    d = SupportDecisions(None, cap=cap, global_count=n, memory=memory)
    memory.n = n
    return d


def test_new_determinants_are_priced_at_what_the_present_ones_have_taken():
    memory = _Memory(1000, lambda n: 10 * n)
    d = _support(memory, 40)
    d.note_memory()
    assert d.memory_for(60) == 60, "1,000 bytes hold 100 of them"
    assert d.memory_for(61) == 60
    assert d.memory_for(10**5) == 60 and d.memory_for(0) == 0
    memory.transient = 400  # a step holds more on the way than afterwards: 20 bytes for each of the 40
    assert d.memory_for(10**5) == 60, "nothing new was measured"
    d.note_memory()
    assert d.memory_for(10**5) == 10


def test_a_support_that_has_taken_too_much_gets_a_negative_answer():
    d = _support(_Memory(1000, lambda n: 10 * n), 125)
    d.note_memory()
    assert d.memory_for(7) == d.memory_for(0) == -25


def test_what_was_held_before_the_support_is_not_its_own():
    """The determinants of the support are priced at what they have taken since it was made, and may take what is left
    of the limit from there."""
    memory = _Memory(1000, lambda n: 700 + 10 * n)
    memory.held = lambda: 700 + 10 * memory.n
    d = _support(memory, 20)
    d.note_memory()
    assert d.memory_for(10**5) == 10


def test_a_support_is_charged_with_what_it_takes_itself(monkeypatch):
    """Heap that was freed before it is handed back first: the support would fill it again and seem to take nothing. A
    peak on the way to one size is not charged to a later one."""
    process = PretendProcess(monkeypatch, held=1000)
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 2**60)
    monkeypatch.setattr(gf_primitives, "release_freed_heap", lambda: setattr(process, "held", 400))
    d = SupportDecisions(None, cap=10**6, global_count=10, memory=MemoryLimit(4400))
    process.held = 900
    process.spike(3400)
    d.note_memory()
    assert d.memory_for(10**5) == 4000 // 300 - 10, "300 bytes each at the most, on the way to ten of them"
    d.global_count, process.held = 100, 2400
    d.note_memory()
    assert d.memory_for(10**5) == 100, "20 bytes each: ten are too few to go by, and that peak is long past"
    # Where the mark cannot be reset, the peak may be older than the support.
    monkeypatch.setattr(gf_primitives, "reset_peak_rss", lambda: None)
    process.held = 1000
    d = SupportDecisions(None, cap=10**6, global_count=10, memory=MemoryLimit(4400))
    process.held = 800
    d.note_memory()
    assert d.memory_for(10**5) == 90


def test_scores_and_columns_are_counted_as_they_are_told():
    """The scores are needed on top of what was measured; the columns come when the scores have gone, so only the larger
    of the two needs counts."""
    d = _support(_Memory(1000, lambda n: 10 * n), 40)
    d.note_memory()
    assert d.memory_for(10**5, apart=400) == 10, "20 bytes each"
    assert d.memory_for(10**5, afterwards=400) == 10
    assert d.memory_for(10**5, apart=400, afterwards=400) == 10
    assert d.memory_for(10**5, apart=400, afterwards=1200) == -15, "the columns alone are too many already"
    d = _support(_Memory(1000, lambda n: 10 * n), 40)
    d.note_memory(apart=200)  # that much of what is held is told to the next question instead
    assert d.memory_for(10**5, apart=200) == 60


@pytest.mark.parametrize("left, stops", [(1, False), (0, True), (-5, True)])
def test_a_unit_is_out_of_memory_when_nothing_is_left(left, stops):
    memory = _Memory(100, lambda n: 100 - left)
    assert _support(memory, 7).out_of_memory() is stops and memory.asked == 1


def test_a_cap_the_user_set_is_kept_with_one_warning(warnings_start_anew, capfd):
    memory = _Memory(100, lambda n: 120, enforced=False)
    d = _support(memory, 7)
    assert [d.out_of_memory() for _ in range(3)] == [False] * 3
    err = capfd.readouterr().err
    assert err.count("WARNING") == 1 and "holds 120.0 B of memory, more than the 100.0 B it should" in err
    assert memory.asked == 1, "nothing depends on the answer any more"


def test_a_cap_the_user_set_lets_all_in_with_one_warning(warnings_start_anew, capfd):
    memory = _Memory(1000, lambda n: 10 * n, enforced=False)
    d = _support(memory, 40)
    d.note_memory()
    assert d.memory_for(60) == 60 and not capfd.readouterr().err
    assert [d.memory_for(100) for _ in range(3)] == [100] * 3
    err = capfd.readouterr().err
    assert err.count("WARNING") == 1 and "the 140 determinants" in err and not d.watches
    assert "take 1.4 KiB, more than the 1000.0 B it should" in err


def _growing(fits, weights, wanted=None, count=100, cap=10**6, prunes=True, scorer=None):
    """What :meth:`_Admission._admit` lets in of rows with these ``weights`` when there is memory for ``fits`` more, and
    the decisions afterwards."""
    answers = list(fits) if isinstance(fits, (list, tuple)) else [fits]
    d = SupportDecisions(None, cap=cap, global_count=count)
    d.memory = SimpleNamespace(watched=True, enforced=True)
    d.note_memory = lambda apart=0: None
    d.memory_for = lambda n_new, apart=0, afterwards=0: min(n_new, answers.pop(0) if len(answers) > 1 else answers[0])
    support = SimpleNamespace(
        decisions=d,
        prunes=prunes,
        scorer=scorer,
        pt2=scorer is not None,
        matrix=SimpleNamespace(pending_bytes=0, n_k_local=0),
    )
    weights = np.asarray(weights, dtype=float)
    keys = [SlaterDeterminant.from_bytes(bytes([i, 0, 0, 0, 0, 0, 0, 0])) for i in range(len(weights))]
    admitted = _Admission(support, 0.0)._admit(lambda sel: [keys[i] for i in sel], np.arange(len(weights)), weights, 1)
    return sorted(admitted), d, support


def test_what_does_not_fit_is_left_out_by_weight(warnings_start_anew):
    weights = [1, 9, 3, 8, 7, 2, 6, 5, 4, 0.5, 0.6, 0.7]
    admitted, d, _s = _growing(12, weights)
    assert len(admitted) == 12 and d.global_count == 112 and not d.frozen, "all fit"
    admitted, d, _s = _growing(6, weights)
    assert admitted == [1, 3, 4, 6, 7, 8] and d.global_count == 106
    assert not d.frozen and not d.memory_frozen, "6 of 100 are worth another step: the rows left out may still enter"


def test_the_growth_ends_when_there_is_room_for_less_than_a_twentieth(warnings_start_anew, capfd):
    weights = [1, 9, 3, 8, 7, 2, 6]
    admitted, d, _s = _growing(4, weights)
    assert admitted == [1, 3, 4, 6] and d.global_count == 104
    assert d.frozen and d.cap_hit and d.memory_frozen
    err = capfd.readouterr().err
    assert "stops growing at 104 determinants, because the memory is used up. 3 more would have followed." in err
    admitted, d, _s = _growing(-3, weights)
    assert admitted == [] and d.global_count == 100 and d.memory_frozen
    admitted, d, _s = _growing(3, [5, 4, 3])
    assert len(admitted) == 3 and not d.frozen, "three were all it wanted"


def test_a_support_that_is_not_pruned_is_final_as_soon_as_a_row_is_left_out(warnings_start_anew):
    """Its recurrence is the answer: it cannot take a row in late."""
    admitted, d, _s = _growing(50, np.arange(60.0), prunes=False)
    assert admitted == list(range(10, 60)) and d.global_count == 150 and d.memory_frozen


def test_at_the_cap_the_memory_is_not_blamed(warnings_start_anew):
    admitted, d, _s = _growing(100, [1, 9, 3, 8], cap=102)
    assert admitted == [1, 3] and d.global_count == 102 and d.frozen and d.cap_hit and not d.memory_frozen
    admitted, d, _s = _growing(1, [1, 9, 3, 8], cap=102)
    assert admitted == [1] and d.memory_frozen, "less than a place under the cap"


class _Scorer:
    thinned, acc, held_bytes = False, None, 0

    def __init__(self, exists):
        self.acc, self.released = (object() if exists else None), False

    def thin(self):
        self.thinned = True

    def bytes_for(self, n_rows, width):
        return 0

    def release(self):
        self.released = True


def test_the_scoring_mesh_gives_way_before_the_growth_ends(warnings_start_anew):
    rows = np.arange(50.0)
    # Room for 20 of 100: the growth goes on with the whole mesh.
    admitted, d, s = _growing([20, 50], rows, scorer=_Scorer(True))
    assert len(admitted) == 20 and not d.frozen and not s.scorer.thinned
    # Room for 4: that would be the end of it.
    admitted, d, s = _growing([4, 30], rows, scorer=_Scorer(True))
    assert len(admitted) == 30 and not d.frozen and s.scorer.thinned
    # Once only, and scores that exist are never dropped.
    admitted, d, s = _growing([4, 3], rows, scorer=_Scorer(True))
    assert len(admitted) == 3 and d.memory_frozen and s.scorer.thinned and s.pt2


def test_scores_that_cannot_be_made_hand_the_growth_to_the_amplitude_rule(warnings_start_anew):
    rows, scorer = np.arange(50.0), _Scorer(False)
    support = _growing([4, 3, 50], rows, scorer=scorer)
    admitted, d, s = support
    assert len(admitted) == 50 and not d.frozen
    assert s.scorer is None and not s.pt2 and scorer.thinned and scorer.released and "no memory" in scorer.declined
    assert s._eta == DEFAULT_GF_PRUNE_TOL and s._eta2 == DEFAULT_GF_PRUNE_TOL**2
    # Nothing to let in, but the scores are about to be made: they are looked at all the same.
    _admitted, d, s = _growing([-1, -1, 0], [], scorer=_Scorer(False))
    assert s.scorer is None and not d.frozen
    _admitted, d, s = _growing([0], [], scorer=_Scorer(False))
    assert s.scorer is not None and not s.scorer.thinned


def test_a_growing_unit_counts_the_columns_it_has_yet_to_store():
    """Less the scores, which are gone before the columns come."""
    matrix = SimpleNamespace(pending_bytes=70, n_k_local=5)
    support = SimpleNamespace(decisions=None, matrix=matrix, scorer=None)
    assert _Admission(support, 0.0)._scores_and_columns(2) == (0, 70)
    support.scorer = SimpleNamespace(bytes_for=lambda n_rows, width: 100 * n_rows + width, held_bytes=90)
    assert _Admission(support, 0.0)._scores_and_columns(2) == (502, -20)
