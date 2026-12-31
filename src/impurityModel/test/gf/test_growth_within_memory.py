"""A Green's-function unit grows into the memory there is, and stops there.

The memory is a made-up one whose contents are known to the byte: a rank holds :data:`ROW` bytes for each of its rows of
the matrix, and the scores of the second-order rule at their true size. Pinned: the unit asks before it takes, so it is
never above its limit by more than a part of the 5 % that no limit includes; it uses nearly all of it when it
is stopped; what it returns is exact on what it kept; and all
of this is the same on any number of ranks.
"""

import types
from itertools import pairwise

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import gf_growth_score, gf_recurrence, node_memory
from impurityModel.ed.gf_convergence import _gf_eval_meshes
from impurityModel.ed.gf_growth_score import GrowthScorer
from impurityModel.ed.greens_function import calc_G
from impurityModel.ed.memory_estimate import K_OVER_P_ESTIMATE, matrix_need_bytes
from impurityModel.ed.node_memory import MemoryLimit, reset_memory_warnings
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.gf_chain_fixtures import DELTA, OMEGA, SECTOR, exact_chain_g, run_chain

ROW = 100
RULES = {
    "not pruned": {},
    "second order": {"pt2_tol": 1e-9, "eval_meshes": _gf_eval_meshes(None, OMEGA, 0, DELTA, [0.0])},
}


class _Rows(MemoryLimit):
    """Holds the rows and the scores of the unit that is running, :attr:`unit`."""

    unit = types.SimpleNamespace(support=None, steps=[])

    def held(self):
        support = self.unit.support
        if support is None:
            return 0
        return ROW * support.matrix.n_k_local + (0 if support.scorer is None else support.scorer.held_bytes)

    def peak(self, since=None):
        return self.held()


@pytest.fixture(autouse=True)
def _known_memory(monkeypatch):
    reset_memory_warnings()
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 2**60)
    start, admit = gf_recurrence._Admission.__init__, gf_recurrence._Admission._admit

    def starts(self, support, *args):
        start(self, support, *args)
        _Rows.unit.support = support

    def admits(self, keys_of, slots, *args):
        d, before = self.d, self.d.global_count
        held = 0 if d.memory is None else d.memory.held()
        out = admit(self, keys_of, slots, *args)
        _Rows.unit.steps.append([before, d.global_count - before, len(slots), held])
        return out

    monkeypatch.setattr(gf_recurrence._Admission, "__init__", starts)
    monkeypatch.setattr(gf_recurrence._Admission, "_admit", admits)
    yield
    _Rows.unit.support, _Rows.unit.steps = None, []
    reset_memory_warnings()


def _run(rule, bytes_of_all, comm=None):
    """``(G, determinants kept, info, steps)`` of a unit whose ranks together may hold ``bytes_of_all``; a step is
    ``[determinants before, admitted, wanted, bytes that all ranks held]``."""
    n_ranks = 1 if comm is None else comm.size
    _Rows.unit.support, _Rows.unit.steps = None, []
    a, b, r, info = run_chain(comm=comm, memory=_Rows(bytes_of_all / n_ranks), **RULES[rule])
    keys = info["support"].retained_keys()
    steps = np.array(_Rows.unit.steps, dtype=np.int64)
    if comm is not None:
        keys = [k for part in comm.allgather(keys) for k in part]
        steps[:, 2:] = comm.allreduce(steps[:, 2:])
    return calc_G(a, b, r, OMEGA, 0.0, DELTA), sorted(set(keys)), info, steps


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("limit", [350_000, 250_000])
def test_a_pruned_unit_fills_its_memory_and_is_exact_on_what_it_kept(limit, comm):
    rule = "second order"
    g, keys, info, steps = _run(rule, limit, comm)
    _g, all_keys, free, _steps = _run(rule, 2**50, comm)
    assert info["memory_frozen"] and not free["memory_frozen"] and len(keys) < len(all_keys)
    before, new, wanted, held = steps.T
    # Priced like those before them, the last determinants reach a few more others than that (2 % here).
    assert 0.85 * limit <= held.max() <= 1.03 * limit
    np.testing.assert_allclose(g, exact_chain_g(keys), atol=1e-8)
    # It goes on with what fits as long as that is worth a step, and the mesh gives way before the growth ends.
    short = np.flatnonzero(new < wanted)
    assert len(short) > 1 and short[-1] == len(steps) - 1, "held back more than once, the last time for good"
    assert np.all(new[short[:-1]] >= 0.05 * before[short[:-1]]) and new[-1] < 0.05 * before[-1]
    short_of_memory = ["to fit the memory" in unit["passes"]["growth_rule"] for unit in (info, free)]
    assert short_of_memory == [True, False]


@pytest.mark.parametrize("comm", COMMS)
def test_a_unit_that_is_not_pruned_stops_at_the_first_row_that_does_not_fit(comm):
    """What fills the memory is the rows of the matrix: those of the basis, and those it reached last."""
    g, keys, info, steps = _run("not pruned", 1500 * ROW, comm)
    _before, new, wanted, held = steps.T
    assert info["memory_frozen"] and 0.6 * 1500 < len(keys) < 1500
    assert 0.8 * 1500 * ROW <= held.max() <= 1500 * ROW
    assert list(np.flatnonzero(new < wanted)) == [len(steps) - 1]
    np.testing.assert_allclose(g, exact_chain_g(keys), atol=1e-8)


@pytest.mark.parametrize("rule", RULES)
def test_memory_that_is_never_short_changes_nothing(rule):
    a, b, r, info = run_chain(**RULES[rule])
    g, keys, watched, _steps = _run(rule, 10**7)
    assert not watched["cap_hit"] and keys == sorted(set(info["support"].retained_keys()))
    np.testing.assert_array_equal(g, calc_G(a, b, r, OMEGA, 0.0, DELTA))
    if rule == "not pruned":
        assert len(keys) == SECTOR


@pytest.mark.mpi
@pytest.mark.parametrize("rule, limit", [("not pruned", 171_714), ("second order", 250_506)])
def test_what_is_kept_does_not_depend_on_the_number_of_ranks(rule, limit):
    """The same memory in all, divided over more ranks (evenly: six divides it)."""
    comm = MPI.COMM_WORLD
    g_one, one, _info, _steps = _run(rule, limit)
    g, keys, info, _steps = _run(rule, limit, comm if comm.size > 1 else None)
    assert info["memory_frozen"] and keys == one
    np.testing.assert_allclose(g, g_one, atol=1e-9)


def test_a_growing_unit_is_priced_with_its_scores():
    """This is what decides how many units run side by side. The mesh is the smallest that the growth goes on with."""
    n_dets, n_ranks, fanout, width = 1_000_000, 7, 20.0, 3
    n_p = int(np.ceil(n_dets / n_ranks))
    n_k = int(np.ceil(K_OVER_P_ESTIMATE * n_p))
    scorer = GrowthScorer(np.linspace(-1, 1, gf_growth_score.PT2_MESH_POINTS) + 0.1j, 1e-3, None)
    scorer.thin()
    scorer.scored = 1
    matrix = matrix_need_bytes(n_p, n_k, fanout, n_ranks * n_k, n_ranks, width)
    need = gf_recurrence.unit_need_bytes
    assert need(n_dets, n_ranks, fanout, width) == matrix + scorer.bytes_for(n_k, width)
    needs = [need(n_dets, ranks, fanout, width) for ranks in range(1, 9)]
    assert all(more > less for more, less in pairwise(needs)), "the ranks of a group share it"
