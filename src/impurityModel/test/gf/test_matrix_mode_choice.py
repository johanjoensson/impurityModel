"""``choose_matrix_mode``: which matrix a Green's-function unit keeps, from what is left of the memory.

The discovered-key matrix holds the rows outside the basis as well, which the growth rules score, and takes more memory
than ``P H P``. It is priced before the first step at a size the unit can be expected to reach, not at a cap that may be
far above it. Pinned here: the price and what it is compared with, what gives way when it is too high, and that every
rank gives the same answer whatever its own share of the determinants is.
"""

import types
from itertools import pairwise

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import gf_growth_score, gf_recurrence, gf_solvers, node_memory
from impurityModel.ed.gf_growth_score import GrowthScorer
from impurityModel.ed.gf_recurrence import (
    GROWTH_PRICE_FACTOR,
    K_OVER_P_ESTIMATE,
    choose_matrix_mode,
    matrix_need_bytes,
    unit_need_bytes,
)
from impurityModel.ed.node_memory import MemoryLimit, Room
from impurityModel.test.basis.test_sparse_matrix_build import _all_dets, _basis, _operator
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.gf_chain_fixtures import N_ORB, chain_operator, chain_seeds

GIB = 2**30
WIDTH = 2


@pytest.fixture
def empty_node(monkeypatch):
    """The process holds nothing and the node has all the memory there is: a limit is then what is left of it."""
    monkeypatch.setattr(MemoryLimit, "held", lambda self: 0)
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 2**60)


def _chain(comm):
    return _basis(sorted({d for s in chain_seeds() for d in s}), comm, n_orb=N_ORB), chain_operator()


def _need(basis, op, n_dets):
    """The price of the discovered matrix with ``n_dets`` determinants in the basis, for each rank."""
    n_ranks = basis.comm.size if basis.comm is not None else 1
    n_p = int(np.ceil(n_dets / n_ranks))
    n_k = int(K_OVER_P_ESTIMATE * n_p)
    return matrix_need_bytes(n_p, n_k, gf_solvers.mean_fanout(basis, op), n_k * n_ranks, n_ranks, WIDTH)


@pytest.mark.parametrize("comm", COMMS)
def test_the_mode_follows_the_memory_that_is_left(comm, empty_node):
    basis, op = _chain(comm)
    assert choose_matrix_mode(basis, op, 3000, WIDTH, None) == "discovered", "no limit"
    assert choose_matrix_mode(basis, op, 3000, WIDTH, MemoryLimit(np.inf)) == "discovered", "the checks are off"
    need, report = _need(basis, op, min(3000, GROWTH_PRICE_FACTOR * basis.size)), {}
    assert choose_matrix_mode(basis, op, 3000, WIDTH, MemoryLimit(need), report) == "discovered"
    assert report["room"] == Room(0, need) and report["fanout"] == gf_solvers.mean_fanout(basis, op)
    # One byte less. Never "none" from this price: the freeze compares the real basis and falls back there.
    assert choose_matrix_mode(basis, op, 3000, WIDTH, MemoryLimit(need - 1)) == "retained"
    # Without a consumer of the frontier rows the discovered matrix is never chosen: it costs more memory and a
    # slower frozen matvec for nothing.
    for memory in (None, MemoryLimit(2**60), MemoryLimit(1)):
        assert choose_matrix_mode(basis, op, 3000, WIDTH, memory, want_discovered=False) == "retained"


def test_a_growing_unit_is_priced_with_its_scores():
    """This is what decides how many units run side by side. The mesh is the smallest that the growth goes on with."""
    n_dets, n_ranks, fanout, width = 1_000_000, 7, 20.0, 3
    n_p = int(np.ceil(n_dets / n_ranks))
    n_k = int(np.ceil(K_OVER_P_ESTIMATE * n_p))
    scorer = GrowthScorer(np.linspace(-1, 1, gf_growth_score.PT2_MESH_POINTS) + 0.1j, 1e-3, None)
    scorer.thin()
    scorer.scored = 1
    matrix = matrix_need_bytes(n_p, n_k, fanout, n_ranks * n_k, n_ranks, width)
    assert unit_need_bytes(n_dets, n_ranks, fanout, width) == matrix + scorer.bytes_for(n_k, width)
    needs = [unit_need_bytes(n_dets, ranks, fanout, width) for ranks in range(1, 9)]
    assert all(more > less for more, less in pairwise(needs)), "the ranks of a group share it"


@pytest.mark.parametrize("comm", COMMS)
def test_a_unit_that_cannot_hold_the_scores_of_a_refinement_runs_retained(comm, empty_node):
    basis, op = _chain(comm)
    n_dets = min(3000, GROWTH_PRICE_FACTOR * basis.size)
    n_ranks = comm.size if comm is not None else 1
    scores = 2 * 16 * int(np.ceil(n_dets / n_ranks)) * WIDTH * 16  # x and p at 16 shifts, complex
    memory = MemoryLimit(_need(basis, op, n_dets) + scores)
    assert choose_matrix_mode(basis, op, 3000, WIDTH, memory, refine_shifts=16) == "discovered"
    memory = MemoryLimit(memory.limit - 1)
    assert choose_matrix_mode(basis, op, 3000, WIDTH, memory) == "discovered"
    assert choose_matrix_mode(basis, op, 3000, WIDTH, memory, refine_shifts=16) == "retained"


@pytest.mark.parametrize("comm", COMMS)
def test_a_cap_far_above_the_unit_does_not_price_the_matrix_out(comm, empty_node):
    """A cap of 1e9 priced the discovered matrix at 4.7e12 B, so a pruned unit with room silently ran
    ``retained`` and never refined. The price is the cap or ``GROWTH_PRICE_FACTOR`` times the starting basis."""
    basis, op = _chain(comm)
    for cap in (10**9, np.inf):
        report = {}
        assert choose_matrix_mode(basis, op, cap, WIDTH, MemoryLimit(10**9), report) == "discovered"
        assert report["n_dets"] == GROWTH_PRICE_FACTOR * basis.size and "seeds" in report["priced_from"]
    report = {}
    choose_matrix_mode(basis, op, basis.size + 1, WIDTH, MemoryLimit(10**9), report)
    assert report["n_dets"] == basis.size + 1 and report["priced_from"] == "the cap"


# --- a unit of the cubic SrMnO3 run -----------------------------------------------------------------------------------


def _heavy_unit(monkeypatch, left_gib, refine_shifts=0, pt2=False):
    """The shape its log gives: 26 ranks, 2.6M seed rows, a cap of 21.05M, a fan-out of 23.8. ``left_gib`` is what each
    rank may still take: 5.5 GiB of memory, of which it held 2.4."""

    class Left:
        def room(self, comm, to_come=0):
            return Room(left_gib * GIB - to_come, 2.4 * GIB + to_come)

    monkeypatch.setattr(gf_solvers, "mean_fanout", lambda basis, hop: 23.8)
    basis = types.SimpleNamespace(comm=types.SimpleNamespace(size=26), is_distributed=True, size=2_600_000)
    report = {}
    mode = choose_matrix_mode(basis, None, 21_047_324, 1, Left(), report, refine_shifts=refine_shifts, pt2=pt2)
    return mode, report


def test_a_unit_that_reaches_a_quarter_of_its_cap_is_not_priced_at_the_cap(monkeypatch):
    """These units ended at 3.6-5.4M determinants of a 21M cap: priced at the cap, the matrix plus the refinement's
    scores needed more than there was, and the unit applied the operator in every step."""
    monkeypatch.setattr(gf_recurrence, "GROWTH_PRICE_FACTOR", 10)
    mode, report = _heavy_unit(monkeypatch, 3.1, refine_shifts=60)
    assert (mode, report["priced_from"]) == ("retained", "the cap"), "premise: the old price refuses"
    monkeypatch.undo()
    mode, report = _heavy_unit(monkeypatch, 3.1, refine_shifts=60)
    assert mode == "discovered" and report["priced_from"] == "4 x the seeds"
    assert report["n_dets"] == 4 * 2_600_000


def test_a_second_order_unit_is_priced_at_its_seeds(monkeypatch):
    """The rule needs the frontier rows: rather than lose it to ``retained`` (and the amplitude trickle: SMO unit 5,
    2,387 growth blocks against unit 12's 536 under the rule), the unit runs discovered until its memory is used up."""
    mode, report = _heavy_unit(monkeypatch, 1.0)
    assert (mode, report["priced_from"]) == ("retained", "4 x the seeds"), "premise: the growth price refuses"
    for left, expected in ((1.0, "discovered"), (3.1, "discovered"), (0.3, "retained")):
        mode, report = _heavy_unit(monkeypatch, left, pt2=True)
        assert mode == expected and report["priced_from"].startswith("the seeds;")
        assert report["n_dets"] == 2_600_000 and (report["room"].left > 0) == (expected == "discovered")


# --- the ranks --------------------------------------------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs a rank that differs from another")
def test_the_ranks_decide_alike_whatever_their_shares(monkeypatch):
    """The second price was asked for only where a rank's own share of the seeds was below its share of the cap. With a
    cap between the smallest and the largest share some ranks waited in a reduction the others never reached."""
    comm = MPI.COMM_WORLD
    basis, op = _basis(_all_dets(), comm), _operator()
    shares = comm.allgather(len(basis.local_basis))
    assert min(shares) < basis.size / comm.size < max(shares), "premise: the determinants are spread unevenly"
    monkeypatch.setattr(MemoryLimit, "held", lambda self: comm.rank * 1000)
    for cap in (10, int(basis.size), int(1.05 * basis.size), 10**9):
        for limit in (1, _need(basis, op, basis.size) + 1000 * comm.size, 2**40):
            memory = MemoryLimit(limit, node_ranks=comm.size)
            for pt2 in (False, True):
                report = {}
                mode = choose_matrix_mode(basis, op, cap, WIDTH, memory, report, pt2=pt2)
                assert len(set(comm.allgather((mode, report["n_dets"], report["room"])))) == 1
