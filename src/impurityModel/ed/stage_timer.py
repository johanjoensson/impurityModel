"""Where the time of a Green's-function recurrence goes, stage by stage (``IMPMOD_MATVEC_PROF``)."""

import contextlib
import sys
import time

from impurityModel.ed import config

#: Opt-in stage timer (``IMPMOD_MATVEC_PROF=1``): seconds, calls and the resident-set high-water per stage of the
#: Green's-function recurrence, printed to stderr every 30 s (a killed run still leaves numbers). Measurement
#: aid only: no collective inside, nothing read back.
_PROF = config.IMPMOD_MATVEC_PROF.get()
_STAGES: dict = {}
_LAST_DUMP = [0.0]


@contextlib.contextmanager
def _timed(name):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        from impurityModel.ed.memory_estimate import current_rss_bytes

        now = time.perf_counter()
        entry = _STAGES.setdefault(name, [0.0, 0, 0])
        entry[0] += now - t0
        entry[1] += 1
        entry[2] = max(entry[2], current_rss_bytes())
        if now - _LAST_DUMP[0] >= 30.0:
            _LAST_DUMP[0] = now
            for key, (sec, calls, rss) in sorted(_STAGES.items(), key=lambda kv: -kv[1][0]):
                print(f"STAGE {key:16s} {sec:10.2f} s {calls:7d} calls  rss<= {rss / 2**30:.2f} GiB", file=sys.stderr)
            print("STAGE ----", file=sys.stderr, flush=True)


def stage(name):
    """A context manager that records the time spent inside it under ``name`` (a no-op without the env knob)."""
    return _timed(name) if _PROF else contextlib.nullcontext()
