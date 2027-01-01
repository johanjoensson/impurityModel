"""The ``keep_frontier`` matrix is priced before it is built, and each solver learns its real price from its builds.

UO2 (2026-12): priced at 30 B/entry and measured at 40.7, a matrix near the cap passed the price check, was built
(9.5 s, a 7 kB/determinant transient) and then failed the keep test on its real size -- every capped cycle.
"""

import pytest

from impurityModel.ed import cipsi_solver
from impurityModel.ed.eigensolvers import Within
from impurityModel.ed.groundstate import GS_DE2_MIN
from impurityModel.test.restrictions.test_cipsi_memory_budget_guard import (  # noqa: F401
    _fresh_warning_latch,
    _hamiltonian,
    _make_solver,
)


def _grown(comm=None):
    solver = _make_solver(comm, truncation_threshold=1000)
    solver.basis.verbose = False
    solver.expand(_hamiltonian(), Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN)
    return solver


def test_a_build_raises_the_price_to_what_it_measured():
    solver = _grown()
    solver._snapshot_budget = 1 << 40
    H = _hamiltonian()
    for price in (1.0, 1000.0):  # less than any matrix costs; more, which stays
        solver._frontier_price = price
        solver._h_matrix = None
        H_mat = solver._build_h_matrix(H)
        measured = H_mat.nbytes / (len(solver.basis.local_basis) * solver._frontier_fanout)
        assert 1.0 < measured < 1000.0
        # Measured at the build; lookup tables built afterwards (the nnz count) add a little.
        assert solver._frontier_price == pytest.approx(max(price, measured), rel=0.1)


def test_a_matrix_priced_at_its_measured_cost_is_not_built_where_it_cannot_be_kept(monkeypatch):
    solver = _grown()
    H = _hamiltonian()
    solver._snapshot_budget = 1 << 40
    solver._h_matrix = None
    solver._build_h_matrix(H)
    fanout = solver._frontier_fanout
    n = len(solver.basis.local_basis)
    # A budget the old price fits under and the measured one does not.
    solver._frontier_price = 60.0
    solver._snapshot_budget = n * fanout * 45.0 / cipsi_solver._SNAPSHOT_BUDGET_FRACTION
    assert not solver._frontier_matrix_fits(H)
    built = []
    real = cipsi_solver.DistributedSparseMatrix
    monkeypatch.setattr(cipsi_solver, "DistributedSparseMatrix", lambda *a, **k: built.append(1) or real(*a, **k))
    solver._h_matrix = None
    solver._build_h_matrix(H)
    assert not built, "a frontier matrix the price check refuses must not be built"
