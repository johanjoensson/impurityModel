"""What a rank holds of its node's memory, what is free there, and how much the calculation may take.

Every stage of a calculation watches its memory by one definition, :class:`MemoryLimit`. All ranks settle it together
when the stage starts (:func:`settle_memory_limit`): what is free on a node at that moment is divided evenly over the
calculation's ranks there, less the part :data:`~impurityModel.ed.config.MEMORY_FRACTION` keeps back. Nothing of an
earlier calculation enters.

What is compared with the limit is measured, not predicted, and it is what the ranks that work together hold on a node,
not what each of them holds: the determinants are spread unevenly over the ranks (:meth:`MemoryLimit.room`).

This module knows nothing of determinants. What a basis of some size is expected to need is in
:mod:`~impurityModel.ed.memory_estimate`, and what cap follows from both in :mod:`~impurityModel.ed.cap_policy`.

The messages about memory start here too (:func:`emit_memory_warning`), so that each is printed once per calculation,
and so does the measurement of what a step took (:func:`measured_phase`).
"""

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from mpi4py import MPI

from impurityModel.ed import config, solver_trace
from impurityModel.ed.mpi_comm import node_group
from impurityModel.ed.utils import V_DEBUG, Reporter

# cgroup v1 reports "no limit" as a huge number (PAGE_COUNTER_MAX); anything this large
# is unlimited in practice.
_CGROUP_UNLIMITED = 1 << 60

#: Byte counts are kept below this (1 PiB) before they are summed over the ranks of a node, so that no sum overflows.
_MOST_BYTES = 1 << 50


def _read_cgroup_int(path):
    """Integer content of a cgroup file; ``None`` on missing file or non-numeric (``max``)."""
    try:
        with open(path) as f:
            text = f.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _cgroup_file_cache(path, name):
    """Bytes of file cache in a cgroup's usage that nobody uses at the moment, line ``name`` of its ``memory.stat``."""
    try:
        with open(path) as f:
            for line in f:
                key, _, value = line.partition(" ")
                if key == name:
                    return int(value)
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_available_bytes(proc_path="/proc/self/cgroup", v2_root="/sys/fs/cgroup", v1_root="/sys/fs/cgroup/memory"):
    """Least memory left under any of the limits this process's cgroups set, ``None`` when there is no limit.

    Job schedulers (SLURM) enforce ``--mem`` through cgroup limits, which can lie far below the node's
    ``MemAvailable`` on a shared node. Handles cgroup v2 (``memory.max``/``memory.current``) and v1
    (``memory.limit_in_bytes``/``memory.usage_in_bytes``).

    The usage includes the cache of the files the job has read and written, which the kernel gives up before it ends a
    process: the part nobody uses (``inactive_file``) is counted as free. A job that has written large files would find
    its memory full otherwise.
    """
    try:
        with open(proc_path) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    left = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy_id, controllers, cgroup_path = parts
        if hierarchy_id == "0" and not controllers:
            base, limit_name, usage_name, cache_name = v2_root, "memory.max", "memory.current", "inactive_file"
        elif "memory" in controllers.split(","):
            base, limit_name, usage_name = v1_root, "memory.limit_in_bytes", "memory.usage_in_bytes"
            cache_name = "total_inactive_file"
        else:
            continue
        stop = os.path.normpath(base)
        node = os.path.normpath(os.path.join(base, cgroup_path.lstrip("/")))
        while node.startswith(stop):
            limit = _read_cgroup_int(os.path.join(node, limit_name))
            if limit is not None and limit < _CGROUP_UNLIMITED:
                usage = _read_cgroup_int(os.path.join(node, usage_name)) or 0
                cache = min(usage, _cgroup_file_cache(os.path.join(node, "memory.stat"), cache_name))
                here = max(0, limit - usage + cache)
                left = here if left is None else min(left, here)
            if node == stop:
                break
            node = os.path.dirname(node)
    return left


def _meminfo_bytes(key):
    """A line of ``/proc/meminfo`` in bytes; ``None`` if it cannot be read."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def node_available_bytes():
    """Memory that is free on this node for this job: the least of what the node has (``MemAvailable``) and what the
    job's own limit leaves (:func:`_cgroup_available_bytes`), either of which ends the job when it runs out."""
    available = _meminfo_bytes("MemAvailable:")
    if available is None:
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    cgroup = _cgroup_available_bytes()
    return available if cgroup is None else min(available, cgroup)


def _proc_status_bytes(key):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def release_freed_heap():
    """Return freed heap to the OS (glibc ``malloc_trim(0)``); rank-local, a no-op elsewhere.

    The limits are compared with what the process holds, and glibc keeps the memory a finished piece of work has freed
    (measured ~230 MiB per Lanczos solve at 4 ranks): the next one would find it taken, though it would use it again.
    Returns whether a trim was attempted.
    """
    try:
        import ctypes

        return bool(ctypes.CDLL("libc.so.6").malloc_trim(0) >= 0)
    except (OSError, AttributeError):
        return False


#: ``(number of the reset, what the high-water mark stood at before it)`` for the resets made so far, less those where a
#: later one found it higher: what :func:`peak_rss_bytes` needs to look back over a reset.
_marks_before = [(0, 0)]


def peak_rss_bytes(since=None):
    """This process's high-water-mark RSS (``VmHWM`` from /proc/self/status); 0 if unreadable.

    ``since``, what a :func:`reset_peak_rss` has returned, gives the peak since that one, and ``0`` the peak since the
    process started. Without it the peak is the one since the last reset, whoever made it."""
    peak = _proc_status_bytes("VmHWM:")
    if since is None:
        return peak
    return max([peak, *(mark for number, mark in _marks_before if number > since)])


def current_rss_bytes():
    """This process's resident set right now (``VmRSS`` from /proc/self/status); 0 if unreadable."""
    return _proc_status_bytes("VmRSS:")


def rss_breakdown():
    """This process's resident set split into ``anon``, ``file`` and ``shmem`` bytes.

    ``VmRSS`` (:func:`current_rss_bytes`) is the **sum** of these three, and they behave completely differently under
    MPI:

    ``anon``
        ``RssAnon``: this process's own heap and stacks. What a determinant basis, a Krylov store
        or a selection round's temporaries actually cost, and the only part a code change moves.
    ``shmem``
        ``RssShmem``: pages of shared-memory segments this rank has *touched*. Under an MPI that
        uses shared memory for intra-node transport these are one node-wide pool, so every rank
        counts the same physical pages and a per-rank sum over-reports the node by the
        ranks-per-node factor -- measured at 19.0 GiB summed against 0.39 GiB physically present
        (``doc/plans/dc_smo_memory.md``, round 6). They also do not move ``MemAvailable``.
    ``file``
        ``RssFile``: mapped executables and libraries. Effectively a constant floor.

    Returns a dict; values are 0 where ``/proc/self/status`` cannot be read.
    """
    return {
        "anon": _proc_status_bytes("RssAnon:"),
        "file": _proc_status_bytes("RssFile:"),
        "shmem": _proc_status_bytes("RssShmem:"),
    }


def node_shmem_bytes():
    """The node's shared memory in use (``Shmem`` from /proc/meminfo: tmpfs and shared-memory segments, each page
    once); 0 if unreadable."""
    return _meminfo_bytes("Shmem:") or 0


def reset_peak_rss():
    """Reset this process's ``VmHWM`` to its current RSS, so the next :func:`peak_rss_bytes` reads
    the peak of what runs *after* this call rather than of the whole process lifetime.

    Writes ``5`` to ``/proc/self/clear_refs`` (Linux >= 4.0; needs no privilege). Returns the number of this reset, for
    :func:`peak_rss_bytes`: a step that is measured on its own may be part of a longer one that is measured too. Returns
    ``None`` where it did not work: a caller that cannot reset must treat the peak as cumulative, not as its own.

    Why it exists: ``VmHWM`` never decreases, so once one solve has set a high mark every later
    step's own peak is invisible behind it. The SrMnO3 double-counting crash log shows exactly
    that -- three CIPSI cycles whose selection rounds grew 10x each all reported the previous
    sector's "2.0 GiB" (``doc/plans/dc_smo_memory.md``, round 6).
    """
    before = peak_rss_bytes()
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        return None
    number = _marks_before[-1][0] + 1
    while _marks_before and _marks_before[-1][1] <= before:
        _marks_before.pop()
    _marks_before.append((number, before))
    return number


class PricePerDeterminant:
    """What a determinant of a growing basis takes of each rank, from what has been measured at its earlier sizes.

    The price goes by the dearest measurement on a basis at least a third as large as the present one. It varies: two
    solves on one basis have differed by a factor of two. On a much smaller basis, what does not grow with it would
    count as well.
    """

    def __init__(self):
        self._seen = []

    def note(self, n_dets, taken):
        """With ``n_dets`` determinants a rank has taken ``taken`` bytes. An empty basis says nothing."""
        if n_dets > 0:
            self._seen.append((n_dets, max(0.0, taken) / n_dets))

    def at(self, n_dets):
        """Bytes per determinant, seen from a basis of ``n_dets``; ``None`` when nothing comparable was measured."""
        return max((price for n, price in self._seen if 3 * n >= n_dets), default=None)


class Room(NamedTuple):
    """What the ranks of a group may still take on the node where that is least: bytes per rank there."""

    #: Negative when they hold too much.
    left: float
    #: What a rank there holds on average, with everything counted that is still to come.
    held: float

    @property
    def limit(self):
        """What a rank there may hold on average."""
        return self.held + self.left


@dataclass(frozen=True)
class MemoryLimit:
    """How much memory each rank may hold during one stage of a calculation (:func:`settle_memory_limit`).

    Every rank may take ``growth`` more than it held when the limit was settled. So a piece of work finds the same room
    whichever ranks run it, and whenever: what other ranks take in the meantime changes nothing.

    Attributes
    ----------
    limit : float
        What this rank may hold, in the measure of :meth:`held`. Not the same number on every rank. ``inf`` when the
        checks are switched off (``MEMORY_FRACTION=0``): there is then always room.
    free : float
        What was free for every rank when the limit was settled: the least of any node, the same on all ranks.
    growth : float
        The part of ``free`` that each rank may take: what a cap on the number of determinants is sized to.
    node_ranks : int
        Ranks of the whole calculation on this rank's node. Shared memory is charged to them in equal parts.
    enforced : bool
        ``False`` when the user has set the cap on the number of determinants, which is final: too much memory in use is
        then worth a warning and stops nothing.
    """

    limit: float
    free: float = 0.0
    growth: float = 0.0
    node_ranks: int = 1
    enforced: bool = True

    @property
    def watched(self):
        """Whether there is anything to check. The same on all ranks."""
        return bool(np.isfinite(self.limit))

    def held(self):
        """What this rank holds: its own memory and its part of the memory the node's ranks share. Rank-local.

        Every rank that touches a shared page has it in its ``VmRSS``. Counted that way the ranks of a node together
        hold far more than there is: with four of them, 1.6 of the 2.3 GiB of each were one and the same memory.
        """
        parts = rss_breakdown()
        if self.node_ranks == 1 or not any(parts.values()):
            return current_rss_bytes()
        return parts["anon"] + parts["file"] + node_shmem_bytes() // self.node_ranks

    def peak(self, since=None):
        """The most this rank has held since :func:`reset_peak_rss` (``since`` as in :func:`peak_rss_bytes`), in the
        measure of :meth:`held`. Rank-local.

        The high-water mark has no part for shared memory. What this rank has of it now is taken out and the rank's part
        of the node's put back. Where the shared memory grew after the peak, the answer is low by that growth, but
        never below what is held now.
        """
        parts = rss_breakdown()
        if self.node_ranks == 1 or not any(parts.values()):
            return peak_rss_bytes(since)
        own_peak = max(0, peak_rss_bytes(since) - parts["shmem"])
        return max(own_peak + node_shmem_bytes() // self.node_ranks, self.held())

    def room_beside(self, comm, held):
        """:class:`Room` for ranks that hold, or have held at some moment, ``held`` bytes (this rank's number).

        The ranks of a node are judged by their mean. One that holds more than its part is no danger while its
        neighbours hold less, and the most loaded rank of a few hundred has two to three times the mean.

        **Collective on** ``comm``; the answer is the same on all its ranks.
        """
        return _worst_node(comm, held, self.limit - held)

    def room(self, comm, to_come=0):
        """:class:`Room` when each rank of ``comm`` has taken ``to_come`` bytes (this rank's number) more than now.

        There is never more of it than is free on the node at this moment, whoever took the rest. Memory that was freed
        but not handed back to the system counts as held, though the next step would use it again: before the answer is
        that nothing is left, every rank hands it back and is measured once more.

        **Collective on** ``comm``; the answer is the same on all its ranks.
        """
        room = self._room_now(comm, to_come)
        if room.left <= 0:
            release_freed_heap()
            room = self._room_now(comm, to_come)
        return room

    def _room_now(self, comm, to_come):
        held = self.held() + int(to_come)
        if not self.watched:
            return _worst_node(comm, held, self.limit)
        ranks_here = 1 if comm is None or comm.size == 1 else node_group(comm).ranks_here
        return _worst_node(comm, held, self.limit - held, node_available_bytes() // ranks_here - int(to_come))

    def fits(self, comm, need):
        """Whether every rank of ``comm`` can take ``need`` bytes (this rank's number) more. **Collective**, as
        :meth:`room`."""
        return self.room(comm, need).left >= 0


def _node_means(comm, values):
    """For each node the means over the ranks of ``comm`` there of ``values`` (this rank's bytes): ``(nodes, n)``.

    Whole bytes are summed, so all ranks get the same to the last digit. **Collective on** ``comm``."""
    mine = np.array([int(min(max(v, -_MOST_BYTES), _MOST_BYTES)) for v in values], dtype=np.int64)
    if comm is None or comm.size == 1:
        return mine[None, :].astype(float)
    return node_group(comm).means(comm, mine)


def heaviest_node(comm, *taken):
    """What a rank has taken on average on the node where that is most; ``taken`` is this rank's number of bytes. For
    several numbers, a list with the most of each.

    **Collective on** ``comm``; the answer is the same on all its ranks."""
    most = _node_means(comm, taken).max(axis=0).tolist()
    return most if len(most) > 1 else most[0]


def _worst_node(comm, held, *lefts):
    """The :class:`Room` of the node with the least left, where a node's is the smallest of the means of ``lefts``."""
    means = _node_means(comm, (held, *lefts))
    left = means[:, 1:].min(axis=1)
    worst = int(np.argmin(left))
    return Room(float(left[worst]), float(means[worst, 0]))


def settle_memory_limit(comm=None, enforced=True):
    """The :class:`MemoryLimit` of a stage that starts now, from the memory that is free now.

    ``comm`` is the communicator of the whole calculation: a part of it would not know who else is on the node.
    ``enforced`` is as in :class:`MemoryLimit`. **Collective on** ``comm``, on every rank alike.
    """
    release_freed_heap()  # what earlier stages have freed is free
    fraction = float(config.MEMORY_FRACTION.get())
    node_ranks = 1
    free = share = node_available_bytes()
    if comm is not None and comm.size > 1:
        fraction = comm.bcast(fraction, root=0)
        group = node_group(comm)
        node_ranks = group.ranks_here
        comm.Barrier()  # everyone has handed back what it had freed
        shares = np.full(len(group.ranks_on), _MOST_BYTES, dtype=np.int64)
        shares[group.index] = node_available_bytes() // node_ranks
        comm.Allreduce(MPI.IN_PLACE, shares, op=MPI.MIN)  # the ranks of a node read it at different moments
        free, share = int(shares.min()), int(shares[group.index])
    part = fraction if fraction > 0.0 else config.MEMORY_FRACTION.default  # a cap has to be sized all the same
    settled = MemoryLimit(np.inf, free=float(free), growth=part * free, node_ranks=node_ranks, enforced=enforced)
    return settled if fraction <= 0.0 else replace(settled, limit=settled.held() + fraction * share)


#: Cap and memory messages of the current calculation, counted per kind ("gs-memory",
#: "gf-memory", "gs-cap"), so one kind never silences another. Rank-local; the conditions that
#: update it are replicated, and only rank 0 (of a GF color, its root) prints.
_MEMORY_WARNINGS: dict[str, int] = {}


def note_memory_warning(kind="memory"):
    """Record one message of ``kind``; ``True`` only for the first of the calculation.

    A double-counting search runs dozens of expansions -- printing each would bury the line that
    matters. Every driver resets the counts when it resolves its cap (:func:`resolve_cap_policy`),
    so each calculation -- each DMFT iteration under RSPt -- still says each thing once, at any
    verbosity. Under a GF color split each color's root prints its own first message.
    """
    _MEMORY_WARNINGS[kind] = _MEMORY_WARNINGS.get(kind, 0) + 1
    return _MEMORY_WARNINGS[kind] == 1


#: Depth of :func:`quiet_memory_warnings` blocks; inside one, :func:`emit_memory_warning` neither prints nor counts.
_QUIET_DEPTH = [0]


@contextmanager
def quiet_memory_warnings():
    """Silence :func:`emit_memory_warning` (and the CIPSI not-converged warning) for a measurement that hits its caps
    on purpose.

    A probe (:func:`impurityModel.ed.basis_cost.probe_basis_cost`) runs the ground-state expansion under a small
    cap by design; its cap warnings would read as the calculation's own and would use up the once-per-calculation
    message the real solve must still print.  Enter it on every rank alike.
    """
    _QUIET_DEPTH[0] += 1
    try:
        yield
    finally:
        _QUIET_DEPTH[0] -= 1


def memory_warnings_quiet():
    """Whether a :func:`quiet_memory_warnings` block is active (a probe's cap-bound solve says nothing)."""
    return _QUIET_DEPTH[0] > 0


def reset_memory_warnings():
    """Start a new calculation's counts; returns how many messages the previous one recorded."""
    previous = sum(_MEMORY_WARNINGS.values())
    _MEMORY_WARNINGS.clear()
    return previous


def emit_memory_warning(message, *, root, kind, force=False):
    """Print ``message`` on ``root`` to stdout and stderr, once per calculation per ``kind``.

    ``force`` prints every occurrence (``-vv`` behaviour). stderr as well as stdout, because under
    the RSPt interface rank 0's stdout goes to a per-cluster file nobody reads when a job dies.
    Every rank must call it (the count is kept on all of them); only ``root`` prints.
    """
    if _QUIET_DEPTH[0]:
        return False
    first = note_memory_warning(kind)
    if root and (first or force):
        tail = "" if force else " (More of the same is not printed.)"
        print(message + tail, flush=True)
        print(message + tail, file=sys.__stderr__ or sys.stderr, flush=True)
    return first


class PhaseMemory:
    """What :func:`measured_phase` recorded: the phase's peak RSS, the resident set before it, and its size."""

    def __init__(self, name):
        self.name = name
        self.dets = 0
        self.peak = 0
        self.resident = 0
        self.own_peak = False

    @property
    def increment(self):
        """Bytes the phase added above the resident set it started from (0 if the peak was not its own)."""
        return max(0, self.peak - self.resident) if self.own_peak else 0

    def bytes_per_det(self, ranks):
        """The increment per rank-local determinant (``dets`` is global), or 0 when unknown."""
        return self.increment * max(1, ranks) / self.dets if self.dets and self.own_peak else 0.0


@contextmanager
def measured_phase(name, comm=None, *, verbose=False):
    """Measure the peak RSS of the block, MAX-reduced over ``comm`` and reported once. Collective on ``comm``.

    The high-water mark is reset on entry, so the peak is the block's own (:func:`reset_peak_rss`;
    when the reset is refused the peak is cumulative and ``own_peak`` is False -- nothing is claimed
    from it). The body sets ``record.dets`` to the global determinant count the phase ran on. Rank 0
    prints one line when ``verbose``, and a ``gs_phase_memory`` trace note records it either way:
    this is the measurement the cap model is checked against (``estimate_gs_peak_bytes``).
    """
    say = Reporter.on(comm, verbose)
    record = PhaseMemory(name)
    ranks = comm.size if comm is not None else 1
    start = reset_peak_rss()
    resident = current_rss_bytes()
    yield record
    peak, own = peak_rss_bytes(start), start is not None
    if comm is not None and ranks > 1:
        # Unconditional: a rank-local `own` must not decide whether this reduction runs.
        peak, resident, own_all = comm.allreduce((peak, resident, int(own)), op=_phase_reduce)
        own = bool(own_all)
    record.peak, record.resident, record.own_peak = int(peak), int(resident), bool(own)
    solver_trace.note(
        "gs_phase_memory",
        phase=name,
        peak_bytes=record.peak,
        resident_bytes=record.resident,
        own_peak=record.own_peak,
        dets=int(record.dets),
        ranks=int(ranks),
    )
    if say.enabled(V_DEBUG):
        if record.own_peak:
            per = record.bytes_per_det(ranks)
            detail = f"+{format_bytes(record.increment)} over the {format_bytes(record.resident)} resident"
            if per:
                detail += f", {per / 1024:.1f} kB per local determinant on {record.dets:,}"
        else:
            detail = "peak not isolable on this system (cumulative VmHWM)"
        say(f"memory, {name}: peak {format_bytes(record.peak)} ({detail})", level=V_DEBUG)


def _phase_reduce(a, b):
    """MAX of peak and resident, AND of ``own``: a tuple reduction for :func:`measured_phase`."""
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]))


def format_bytes(n):
    """Human-readable bytes (binary units)."""
    x = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if x < 1024 or unit == "TiB":
            return f"{x:.1f} {unit}"
        x /= 1024
    return f"{x:.1f} TiB"
