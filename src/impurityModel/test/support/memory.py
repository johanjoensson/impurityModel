"""Memory for tests, whatever the machine they run on has free: limits, and what a process holds."""

import io
import json
import os
import subprocess
import sys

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


def skip_under_a_sanitizer():
    """Skip a test of what a process holds. AddressSanitizer and ThreadSanitizer keep notes on all memory in memory of
    their own, and hold on to what is freed: the process is then several times as large as what it works with."""
    if any(name in os.environ.get("LD_PRELOAD", "") for name in ("libasan", "libtsan")):
        pytest.skip("a sanitizer's own memory counts as the process's")


def resident_peak(run):
    """``(result, bytes)`` of ``run()``: how much more memory this process has in use at its peak than before.

    Memory that is allocated and never touched does not count, as it does not for the kernel. What earlier tests left
    behind does play a part: arrays of a few MB that go into holes of the heap stay with the process when they are
    freed, and huge pages round up by 2 MB. Measure something large in comparison, or use :func:`in_a_fresh_process`."""
    skip_under_a_sanitizer()
    node_memory.release_freed_heap()  # else what was freed earlier is used again, and nothing grows
    held = node_memory.current_rss_bytes()
    if node_memory.reset_peak_rss() is None:
        pytest.skip("the peak of the resident memory cannot be reset here")
    result = run()
    return result, node_memory.peak_rss_bytes() - held


#: Without MPI: the child of a rank would otherwise try to join its parent's job.
_CALL_IN_CHILD = """
import importlib, json, sys
import mpi4py
mpi4py.rc.initialize = False
module, name, args = json.loads(sys.argv[1])
import pytest
try:
    answer = {"value": getattr(importlib.import_module(module), name)(*args)}
except pytest.skip.Exception as skipped:
    answer = {"skip": str(skipped)}
print(json.dumps(answer))
"""


def in_a_fresh_process(function, *args):
    """``function(*args)`` in a Python of its own, whose heap no other test has used.

    ``function`` is one of a module, and works without MPI; its arguments and its value are what JSON can hold."""
    skip_under_a_sanitizer()  # also because no process can be started under TSan once MPI is (see test_routing_hash)
    call = json.dumps([function.__module__, function.__name__, args])
    done = subprocess.run(
        [sys.executable, "-c", _CALL_IN_CHILD, call], capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout.splitlines()[-1])
    if "skip" in answer:
        pytest.skip(answer["skip"])
    return answer["value"]


def stage_may_take(monkeypatch, growth, module=gf_units):
    """A stage that ``module`` starts sizes its caps and its groups of ranks for ``growth`` bytes on every rank.

    What the ranks really hold is not checked, so nothing stops growing for want of memory."""

    def settle(comm=None, enforced=True):
        return MemoryLimit(np.inf, free=2.0 * growth, growth=float(growth), enforced=enforced)

    monkeypatch.setattr(module, "settle_memory_limit", settle)
