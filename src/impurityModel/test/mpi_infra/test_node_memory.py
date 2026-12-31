"""``node_memory``: what a rank holds, what is free on its node, and the limit a stage of the calculation keeps to.

Pinned here: the job's own limits (cgroups) count, with the file cache nobody uses as free memory; shared memory is
charged to the ranks of a node in equal parts; a group of ranks is judged by the mean on each node, and by the node with
the least left; every rank gets the same answer, also when the ranks' environments differ; and memory that was freed but
not handed back does not make a node look full.
"""

import mmap

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import mpi_comm, node_memory
from impurityModel.ed.node_memory import MemoryLimit, PricePerDeterminant, heaviest_node, settle_memory_limit
from impurityModel.test.support.memory import PretendProcess

MIB = 2**20
GIB = 2**30

needs_two_ranks = pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs a rank that differs from another")


@pytest.fixture
def world():
    """A communicator of this test's own: what is cached on it cannot come from another test."""
    comm = MPI.COMM_WORLD.Dup()
    yield comm
    mpi_comm.forget_comm(comm)
    comm.Free()


@pytest.fixture
def two_nodes(monkeypatch, world):
    """``world`` on two pretended nodes: rank 0 alone on the first, the others on the second."""
    monkeypatch.setattr(mpi_comm, "_split_by_node", lambda comm: comm.Split(min(comm.rank, 1)))
    return world


# --- the job's own limit ----------------------------------------------------------------------------------------------


def _cgroup_v2(tmp_path, groups):
    """A cgroup v2 tree: ``{path: (memory.max, memory.current, inactive file cache or None)}``."""
    root = tmp_path / "cgroup"
    for path, (limit, usage, cache) in groups.items():
        folder = root / path
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "memory.max").write_text(f"{limit}\n")
        (folder / "memory.current").write_text(f"{usage}\n")
        if cache is not None:
            (folder / "memory.stat").write_text(
                f"anon 1\nfile {2 * cache}\ninactive_file {cache}\nactive_file {cache}\n"
            )
    return root


def _proc_file(tmp_path, text):
    path = tmp_path / "proc_cgroup"
    path.write_text(text)
    return str(path)


def test_the_tightest_limit_above_the_process_counts(tmp_path):
    root = _cgroup_v2(tmp_path, {"slurm/job_1": (8 * GIB, 1 * GIB, None), "slurm/job_1/step_0": (16 * GIB, 0, None)})
    proc = _proc_file(tmp_path, "0::/slurm/job_1/step_0\n")
    assert node_memory._cgroup_available_bytes(proc_path=proc, v2_root=str(root)) == 7 * GIB


def test_file_cache_nobody_uses_is_free(tmp_path):
    """A job that has written 6 GiB of files under a limit of 8 has not used up its memory: the kernel gives the cache
    back. What is being used of it (``active_file``) is not counted as free, nor can the cache exceed the usage."""
    root = _cgroup_v2(tmp_path, {"job": (8 * GIB, 7 * GIB, 6 * GIB)})
    proc = _proc_file(tmp_path, "0::/job\n")
    assert node_memory._cgroup_available_bytes(proc_path=proc, v2_root=str(root)) == 7 * GIB
    root = _cgroup_v2(tmp_path, {"job": (8 * GIB, 2 * GIB, 6 * GIB)})
    assert node_memory._cgroup_available_bytes(proc_path=proc, v2_root=str(root)) == 8 * GIB


def test_no_limit_is_no_number(tmp_path):
    root = _cgroup_v2(tmp_path, {"user": ("max", 12345, None)})
    proc = _proc_file(tmp_path, "0::/user\n")
    assert node_memory._cgroup_available_bytes(proc_path=proc, v2_root=str(root)) is None
    assert node_memory._cgroup_available_bytes(proc_path=str(tmp_path / "nope")) is None


def test_cgroup_version_1(tmp_path):
    folder = tmp_path / "memory" / "slurm" / "job_2"
    folder.mkdir(parents=True)
    proc = _proc_file(tmp_path, "3:cpu:/ignored\n2:memory:/slurm/job_2\n")
    (folder / "memory.limit_in_bytes").write_text(f"{2**63 - 4096}\n")
    (folder / "memory.usage_in_bytes").write_text("0\n")
    v1 = {"proc_path": proc, "v1_root": str(tmp_path / "memory")}
    assert node_memory._cgroup_available_bytes(**v1) is None, "a huge number stands for no limit"
    (folder / "memory.limit_in_bytes").write_text(f"{4 * GIB}\n")
    (folder / "memory.usage_in_bytes").write_text(f"{2 * GIB}\n")
    assert node_memory._cgroup_available_bytes(**v1) == 2 * GIB
    (folder / "memory.stat").write_text(f"inactive_file 1\ntotal_inactive_file {GIB}\n")
    assert node_memory._cgroup_available_bytes(**v1) == 3 * GIB


def test_the_least_of_the_node_and_the_job_is_available(monkeypatch):
    node = node_memory.node_available_bytes()
    assert node > 0
    monkeypatch.setattr(node_memory, "_cgroup_available_bytes", lambda: 12345)
    assert node_memory.node_available_bytes() == 12345
    monkeypatch.setattr(node_memory, "_cgroup_available_bytes", lambda: None)
    assert node_memory.node_available_bytes() >= min(node, 12345)


# --- what a rank holds ------------------------------------------------------------------------------------------------


def test_the_breakdown_sums_to_the_resident_set():
    parts = node_memory.rss_breakdown()
    assert set(parts) == {"anon", "file", "shmem"}
    if any(parts.values()):  # 0 everywhere only if /proc/self/status is unreadable
        # Sampled a moment apart, so allow the process to have moved a little in between.
        assert abs(sum(parts.values()) - node_memory.current_rss_bytes()) < 8 * MIB


def test_an_anonymous_allocation_lands_in_anon_and_not_in_shmem():
    """Round 5 read a ratcheting ``VmRSS`` as the solver's own allocations and round 9 called the
    crashed run's 2.5 GiB "retained heap"; both were largely ``RssShmem``, which is a node-wide
    pool every rank counts, does not move ``MemAvailable``, and no allocator tuning returns
    (``malloc_trim`` measured 0% at 256 ranks). A site's cost is its ``anon`` delta.
    """
    node_memory.release_freed_heap()  # else memory that earlier tests have freed may be used again, and nothing grows
    before = node_memory.rss_breakdown()
    block = np.ones((3000, 3000))  # ~68.7 MiB, touched by `ones` so it is resident
    after = node_memory.rss_breakdown()
    assert after["anon"] - before["anon"] > 32 * MIB, (before, after)
    assert after["shmem"] - before["shmem"] < 8 * MIB, (before, after)
    assert after["file"] - before["file"] < 8 * MIB, (before, after)
    del block


def _pretend_process(monkeypatch, parts, peak=0, node_shmem=0):
    monkeypatch.setattr(node_memory, "rss_breakdown", lambda: dict(parts))
    monkeypatch.setattr(node_memory, "current_rss_bytes", lambda: sum(parts.values()))
    monkeypatch.setattr(node_memory, "peak_rss_bytes", lambda since=None: peak)
    monkeypatch.setattr(node_memory, "node_shmem_bytes", lambda: node_shmem)


def test_shared_memory_is_charged_to_a_nodes_ranks_in_equal_parts(monkeypatch):
    """The LMO ground state: 1.6 GiB of a rank's 2.3 GiB ``VmRSS`` were pages that all ranks have."""
    parts = {"anon": 640 * MIB, "file": 60 * MIB, "shmem": 1600 * MIB}
    _pretend_process(monkeypatch, parts, peak=2400 * MIB, node_shmem=3200 * MIB)
    assert MemoryLimit(1, node_ranks=128).held() == (640 + 60 + 25) * MIB
    assert MemoryLimit(1, node_ranks=128).peak() == (2400 - 1600 + 25) * MIB
    alone = MemoryLimit(1)
    assert (alone.held(), alone.peak()) == (2300 * MIB, 2400 * MIB), "with one rank on the node nothing is shared"
    # A peak that the shared pages held now would push below what is held now is not one.
    _pretend_process(monkeypatch, parts, peak=1700 * MIB, node_shmem=3200 * MIB)
    assert MemoryLimit(1, node_ranks=128).peak() == MemoryLimit(1, node_ranks=128).held()
    # No breakdown readable: the resident set, never an estimate from zeros.
    monkeypatch.setattr(node_memory, "rss_breakdown", lambda: {"anon": 0, "file": 0, "shmem": 0})
    monkeypatch.setattr(node_memory, "current_rss_bytes", lambda: 2300 * MIB)
    assert (MemoryLimit(1, node_ranks=128).held(), MemoryLimit(1, node_ranks=128).peak()) == (2300 * MIB, 1700 * MIB)


def test_what_is_allocated_is_missing_from_the_room(monkeypatch):
    # What other programs on the machine take meanwhile is not this rank's.
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 64 * GIB)
    memory = settle_memory_limit()
    before = memory.room(None)
    block = mmap.mmap(-1, 256 * MIB)
    np.frombuffer(block, dtype=np.uint8)[:] = 1
    after = memory.room(None)
    assert before.left - after.left == pytest.approx(256 * MIB, abs=32 * MIB)
    assert after.held - before.held == pytest.approx(256 * MIB, abs=32 * MIB)
    assert memory.room(None, 128 * MIB).left == pytest.approx(after.left - 128 * MIB, abs=8 * MIB)
    assert before.limit == pytest.approx(memory.limit, abs=8 * MIB)


# --- the limit --------------------------------------------------------------------------------------------------------


def _pretend_node(monkeypatch, available, held=0):
    """What is free on this rank's node and what this rank holds, as numbers or as functions."""
    monkeypatch.setattr(node_memory, "node_available_bytes", available if callable(available) else lambda: available)
    monkeypatch.setattr(MemoryLimit, "held", held if callable(held) else lambda self: held)


@pytest.mark.parametrize("fraction", ["0.5", "0.9"])
def test_the_limit_is_the_free_memory_of_the_node_shared_out(monkeypatch, world, fraction):
    monkeypatch.setenv("MEMORY_FRACTION", fraction)
    _pretend_node(monkeypatch, 8 * GIB, held=(world.rank + 1) * GIB)
    memory = settle_memory_limit(world)
    ranks = mpi_comm.node_group(world).ranks_here
    assert memory.node_ranks == ranks and memory.free == 8 * GIB // ranks and memory.enforced and memory.watched
    assert memory.growth == pytest.approx(float(fraction) * memory.free)
    assert memory.limit == pytest.approx((world.rank + 1) * GIB + memory.growth), "on top of what each rank holds"


def test_a_group_is_judged_by_what_its_ranks_hold_together_on_a_node(monkeypatch, world):
    """One rank with more than its part is no danger while its neighbours have less: the determinants are spread
    unevenly over the ranks, up to 2.8 times the mean. All of them together count."""
    _pretend_node(monkeypatch, 100 * GIB, held=GIB)
    memory = MemoryLimit(4 * GIB, node_ranks=world.size)
    mine = 3 * GIB * world.size if world.rank == 0 else 0
    assert memory.fits(world, mine)
    assert not memory.fits(world, mine + (world.size if world.rank == 0 else 0))
    room = memory.room(world, mine)
    assert (room.left, room.held, room.limit) == (0, 4 * GIB, 4 * GIB)
    assert memory.room_beside(world, mine).held == 3 * GIB


@pytest.mark.mpi
@needs_two_ranks
def test_the_node_with_the_least_left_decides(monkeypatch, two_nodes):
    comm = two_nodes
    _pretend_node(monkeypatch, 100 * GIB, held=GIB)
    memory = MemoryLimit(4 * GIB, node_ranks=mpi_comm.node_group(comm).ranks_here)
    # Rank 0 is alone on its node, and what the others do not use does not help it.
    assert memory.fits(comm, 3 * GIB if comm.rank == 0 else 0)
    assert not memory.fits(comm, 3 * GIB + 1 if comm.rank == 0 else 0)
    room = memory.room(comm, 2 * GIB if comm.rank == 0 else GIB)
    assert (room.left, room.held) == (GIB, 3 * GIB)
    # The last rank holds more than its part of a node on which the others hold less.
    others = comm.size - 1
    mine = 3 * GIB * others if comm.rank == others else 0
    assert memory.fits(comm, mine)
    assert not memory.fits(comm, mine + (others if comm.rank == others else 0))
    assert node_memory.heaviest_node(comm, mine) == 3 * GIB


@pytest.mark.mpi
@needs_two_ranks
def test_the_nodes_need_not_have_the_same_memory(monkeypatch, two_nodes):
    """A cap must be the same everywhere, so it is sized to the poorer node; a rank's own limit follows its node."""
    comm = two_nodes
    monkeypatch.setenv("MEMORY_FRACTION", "0.5")
    _pretend_node(monkeypatch, 2 * GIB if comm.rank == 0 else 8 * GIB * (comm.size - 1), held=0)
    memory = settle_memory_limit(comm)
    assert (memory.free, memory.growth) == (2 * GIB, GIB)
    assert memory.limit == (GIB if comm.rank == 0 else 4 * GIB)
    assert memory.node_ranks == (1 if comm.rank == 0 else comm.size - 1)


@pytest.mark.mpi
@needs_two_ranks
def test_every_rank_gets_the_same_answer_when_they_read_different_numbers(monkeypatch, world):
    """The ranks of a node read what is free at different moments, and an environment may differ between them. A limit
    that did too would send them into different collectives."""
    monkeypatch.setenv("MEMORY_FRACTION", "0.5" if world.rank == 0 else "0")
    _pretend_node(monkeypatch, (world.rank + 4) * GIB, held=0)
    memory = settle_memory_limit(world)
    assert memory.watched and memory.growth == 0.5 * (4 * GIB // world.size)
    assert len(set(world.allgather((memory.free, memory.growth, memory.limit)))) == 1
    answers = world.allgather(memory.room(world, world.rank * MIB))
    assert len(set(answers)) == 1


def test_there_is_never_more_room_than_the_node_has_now(monkeypatch, world):
    """Another program has taken memory since the limit was settled."""
    _pretend_node(monkeypatch, 100 * GIB, held=GIB)
    memory = MemoryLimit(9 * GIB, node_ranks=world.size)
    assert memory.room(world).left == 8 * GIB
    _pretend_node(monkeypatch, 2 * GIB * world.size, held=GIB)
    assert memory.room(world).left == 2 * GIB
    assert memory.room(world, GIB).left == GIB
    assert not memory.fits(world, 2 * GIB + 1)


def test_freed_memory_is_handed_back_before_the_answer_is_no(monkeypatch, world):
    """The heap keeps what is freed: only when all ranks have handed it back is what they hold what they need."""
    freed = []
    monkeypatch.setattr(node_memory, "release_freed_heap", lambda: freed.append(1) or True)
    _pretend_node(monkeypatch, 100 * GIB, held=lambda self: GIB if freed else 5 * GIB)
    memory = MemoryLimit(4 * GIB, node_ranks=world.size)
    assert memory.room(world).left == 3 * GIB and len(freed) == 1
    assert memory.room(world).left == 3 * GIB and len(freed) == 1, "not needed again"
    assert not memory.fits(world, 4 * GIB) and len(freed) == 2


def test_a_fraction_of_zero_switches_the_checks_off(monkeypatch, world):
    """Everything fits then, but an automatic cap still has to be some number."""
    monkeypatch.setenv("MEMORY_FRACTION", "0")
    memory = settle_memory_limit(world)
    assert not memory.watched and memory.growth > 0
    assert memory.fits(world, 2**70) and memory.room(world).left > 0


def test_a_rank_that_cannot_reset_its_peak_says_so(monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError

    monkeypatch.setattr("builtins.open", refuse)
    assert node_memory.reset_peak_rss() is None


def test_a_peak_is_that_of_the_work_since_the_reset():
    first = node_memory.reset_peak_rss()
    if first is None:
        pytest.skip("/proc/self/clear_refs is unavailable")
    held = node_memory.current_rss_bytes()
    block = mmap.mmap(-1, 128 * MIB)
    np.frombuffer(block, dtype=np.uint8)[:] = 1
    del block
    assert node_memory.peak_rss_bytes() - held > 100 * MIB
    second = node_memory.reset_peak_rss()
    assert node_memory.peak_rss_bytes() - held < 64 * MIB
    assert node_memory.peak_rss_bytes(second) - held < 64 * MIB
    assert node_memory.peak_rss_bytes(first) - held > 100 * MIB


def test_a_step_that_is_measured_may_be_part_of_a_longer_one(monkeypatch):
    """The kernel has one mark for a process. A growth step inside a unit, or a selection round inside a cycle, resets
    it for itself."""
    process = PretendProcess(monkeypatch, held=10)
    unit = node_memory.reset_peak_rss()
    process.spike(70)
    step = node_memory.reset_peak_rss()
    process.spike(40)
    assert [node_memory.peak_rss_bytes(since) for since in (unit, step, None)] == [70, 40, 40]
    later = node_memory.reset_peak_rss()
    assert [node_memory.peak_rss_bytes(since) for since in (unit, step, later, None)] == [70, 40, 10, 10]
    process.spike(50)
    node_memory.reset_peak_rss()
    assert [node_memory.peak_rss_bytes(since) for since in (unit, step, later, None)] == [70, 50, 50, 10]


def test_every_reset_can_be_looked_back_to(monkeypatch):
    """Against the whole history, over many resets; and what is kept for it stays small."""
    rng = np.random.default_rng(5)
    process = PretendProcess(monkeypatch, held=500)
    history, resets = [500], []
    for _ in range(2000):
        process.held = int(rng.integers(1, 1000))
        history.append(process.held)
        if rng.random() < 0.3:
            resets.append((node_memory.reset_peak_rss(), len(history) - 1))
            number, when = resets[int(rng.integers(len(resets)))]
            assert node_memory.peak_rss_bytes(number) == max(history[when:])
    assert len(resets) > 500 and len(node_memory._marks_before) < 50


def test_a_determinant_is_priced_at_the_dearest_measurement_on_a_basis_of_like_size():
    price = PricePerDeterminant()
    assert price.at(100) is None
    price.note(10, 5000)
    price.note(40, 400)
    price.note(90, 1800)
    price.note(100, -5)
    price.note(0, 7)
    assert price.at(30) == 500 and price.at(31) == 20, "a basis less than a third as large says nothing"
    assert price.at(270) == 20 and price.at(300) == 0 and price.at(301) is None


@pytest.mark.mpi
def test_several_numbers_are_each_taken_where_they_are_largest(two_nodes):
    """Not all from the same node."""
    comm = two_nodes
    here = 1 if comm.rank == 0 else 5
    assert heaviest_node(comm, here, 100 - here) == [5 if comm.size > 1 else 1, 99]
    assert heaviest_node(None, 3, -4) == [3, -4] and heaviest_node(None, 3) == 3
