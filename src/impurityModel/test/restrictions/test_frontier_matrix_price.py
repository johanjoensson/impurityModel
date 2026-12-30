"""The ``keep_frontier`` matrix is priced before it is built, and each solver learns its real price from its builds.

UO2 (2026-12): priced at 30 B/entry and measured at 40.7, a matrix near the cap passed the price check, was built
(9.5 s, a 7 kB/determinant transient) and then failed the keep test on its real size -- every capped cycle.
"""

import pytest

from impurityModel.ed import cipsi_solver, node_memory
from impurityModel.ed.eigensolvers import Within
from impurityModel.ed.groundstate import GS_DE2_MIN
from impurityModel.ed.node_memory import MemoryLimit
from impurityModel.test.restrictions.test_cipsi_memory_budget_guard import (  # noqa: F401
    _fresh_warning_latch,
    _hamiltonian,
    _make_solver,
)


def _grown(comm=None):
    solver = _make_solver(comm, truncation_threshold=1000)
    solver.basis.verbose = False
    solver.expand(_hamiltonian(), Within.thermal(solver.basis.tau), de2_min=GS_DE2_MIN)
    solver._keeps_matrix, solver._memory = True, MemoryLimit(1 << 40)  # as while it runs
    return solver


def test_a_build_raises_the_price_to_what_it_measured():
    solver = _grown()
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
    solver._h_matrix = None
    solver._build_h_matrix(H)
    fanout = solver._frontier_fanout
    n = len(solver.basis.local_basis)
    # Room for a matrix at the old price, a tenth of which it may take, and not at the measured one.
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 1 << 40)
    monkeypatch.setattr(MemoryLimit, "held", lambda self: 0)
    solver._memory = MemoryLimit(n * fanout * 45.0 / cipsi_solver._KEPT_MATRIX_SHARE)
    solver._frontier_price = 30.0
    assert solver._frontier_matrix_fits(H)
    solver._frontier_price = 60.0
    assert not solver._frontier_matrix_fits(H)
    built = []
    real = cipsi_solver.DistributedSparseMatrix
    monkeypatch.setattr(cipsi_solver, "DistributedSparseMatrix", lambda *a, **k: built.append(1) or real(*a, **k))
    solver._h_matrix = None
    solver._build_h_matrix(H)
    assert not built, "a frontier matrix the price check refuses must not be built"
