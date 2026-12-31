"""Memory for tests, whatever the machine they run on has free: limits, and what a process holds."""

import io

import numpy as np
import pytest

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


def leave_a_hole_in_the_heap():
    """Allocate and free many small objects: the C library then has room for a large array in its heap."""
    objects = [bytes(700) for _ in range(300_000)]
    del objects


def resident_peak(run):
    """``(result, bytes)`` of ``run()``: how much more memory this process has in use at its peak than before.

    Memory that is allocated and never touched does not count, as it does not for the kernel."""
    node_memory.release_freed_heap()  # else what was freed earlier is used again, and nothing grows
    held = node_memory.current_rss_bytes()
    if node_memory.reset_peak_rss() is None:
        pytest.skip("the peak of the resident memory cannot be reset here")
    result = run()
    return result, node_memory.peak_rss_bytes() - held


def stage_may_take(monkeypatch, growth, module=gf_units):
    """A stage that ``module`` starts sizes its caps and its groups of ranks for ``growth`` bytes on every rank.

    What the ranks really hold is not checked, so nothing stops growing for want of memory."""

    def settle(comm=None, enforced=True):
        return MemoryLimit(np.inf, free=2.0 * growth, growth=float(growth), enforced=enforced)

    monkeypatch.setattr(module, "settle_memory_limit", settle)
