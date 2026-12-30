"""Memory for tests, whatever the machine they run on has free: limits, and what a process holds."""

import io

import numpy as np

from impurityModel.ed import gf_units, node_memory
from impurityModel.ed.node_memory import MemoryLimit


class PretendProcess:
    """This process, holding as many bytes as the test says (:attr:`held`). Its high-water mark follows, and goes down
    to what it holds when the library resets it."""

    def __init__(self, monkeypatch, held=0):
        self._held = self.high = held
        status = {"VmRSS:": lambda: self._held, "VmHWM:": lambda: self.high}
        monkeypatch.setattr(node_memory, "_proc_status_bytes", lambda key: status[key]() if key in status else 0)
        monkeypatch.setattr(node_memory, "_marks_before", [(0, 0)])
        monkeypatch.setattr(node_memory, "open", self._open, raising=False)

    @property
    def held(self):
        return self._held

    @held.setter
    def held(self, n_bytes):
        self._held = n_bytes
        self.high = max(self.high, n_bytes)

    def spike(self, n_bytes):
        """Hold ``n_bytes`` for a moment."""
        before, self.held = self._held, n_bytes
        self.held = before

    def _open(self, path, *args):
        if path != "/proc/self/clear_refs":
            return open(path, *args)
        self.high = self._held
        return io.StringIO()


def stage_may_take(monkeypatch, growth, module=gf_units):
    """A stage that ``module`` starts sizes its caps and its groups of ranks for ``growth`` bytes on every rank.

    What the ranks really hold is not checked, so nothing stops growing for want of memory."""

    def settle(comm=None, enforced=True):
        return MemoryLimit(np.inf, free=2.0 * growth, growth=float(growth), enforced=enforced)

    monkeypatch.setattr(module, "settle_memory_limit", settle)
