"""Memory limits for tests, whatever the machine they run on has free."""

import numpy as np

from impurityModel.ed import gf_units
from impurityModel.ed.node_memory import MemoryLimit


def stage_may_take(monkeypatch, growth, module=gf_units):
    """A stage that ``module`` starts sizes its caps and its groups of ranks for ``growth`` bytes on every rank.

    What the ranks really hold is not checked, so nothing stops growing for want of memory."""

    def settle(comm=None, enforced=True):
        return MemoryLimit(np.inf, free=2.0 * growth, growth=float(growth), enforced=enforced)

    monkeypatch.setattr(module, "settle_memory_limit", settle)
