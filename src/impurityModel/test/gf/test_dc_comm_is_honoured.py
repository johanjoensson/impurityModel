"""The double-counting searches run every collective on the communicator they are given.

They used to accept ``comm`` and run on ``MPI.COMM_WORLD`` anyway (the sector solves, the cap resolution,
the broadcasts that keep the branch decisions rank-identical). Here ``MPI.COMM_WORLD`` is replaced by an
object that raises on any use while the search runs on the real world communicator passed as ``comm``,
so a leftover hard-coded ``MPI.COMM_WORLD`` fails on every rank alike instead of deadlocking.
"""

import pytest
from mpi4py import MPI

from impurityModel.ed.dc_gap import fixed_gap_dc
from impurityModel.ed.dc_occupation import fixed_occupation_dc
from impurityModel.ed.dc_peak import fixed_peak_dc
from impurityModel.test.gf.test_fixed_dc import common_kwargs
from impurityModel.test.support.dc_diagnostics import occupation_and_energy_at_mu


class _NoWorld:
    """Stands in for ``MPI.COMM_WORLD``: any attribute access means a hard-coded world communicator."""

    def __getattr__(self, name):
        raise AssertionError(f"MPI.COMM_WORLD.{name} reached: the search ignored its comm argument")


CASES = [
    ("occupation", lambda kw: fixed_occupation_dc(occupation=1.0, **kw), dict(v=0.3, tau=1e-2)),
    ("peak", lambda kw: fixed_peak_dc(peak_position=1.2, **kw), dict(v=0.4, tau=1e-3)),
    ("gap", lambda kw: fixed_gap_dc(offset=0.0, **kw), dict(v=0.01, tau=1e-3)),
    ("occupation_at_mu", lambda kw: occupation_and_energy_at_mu(mu=0.0, **kw), dict(v=0.3, tau=1e-2)),
]


@pytest.mark.mpi
@pytest.mark.parametrize("run, params", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_a_dc_search_never_reaches_comm_world(run, params, monkeypatch):
    world = MPI.COMM_WORLD
    kwargs, _dc_guess = common_kwargs(**params)
    kwargs["comm"] = world
    monkeypatch.setattr(MPI, "COMM_WORLD", _NoWorld())
    try:
        run(kwargs)
    finally:
        monkeypatch.undo()
    # Every rank reaches here or none does: the sentinel raises on each rank at the same point.
    world.Barrier()
