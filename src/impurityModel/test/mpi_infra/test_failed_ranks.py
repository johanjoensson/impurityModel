"""What the ranks do after an error: agree on it when all of them can, and never wait for each other otherwise."""

import sys
import time
from types import SimpleNamespace

import pytest
from mpi4py import MPI

from impurityModel.ed import mpi_root
from impurityModel.ed.dc_search import resolve_cap_at_max
from impurityModel.ed.mpi_root import FailedElsewhere, collective_finally, everyone_is_here, raise_on_every_rank
from impurityModel.inputformat.reader import InputError
from impurityModel.scripts import cli
from impurityModel.scripts._program import run_program

COMM = MPI.COMM_WORLD
needs_two_ranks = pytest.mark.skipif(COMM.size == 1, reason="needs a rank that does not fail")


@pytest.fixture
def comm_with_a_missing_rank(monkeypatch):
    """A communicator on which only the last rank acts: the others stay away, as if stuck in a collective call."""
    monkeypatch.setattr(mpi_root, "FAILURE_PATIENCE_SECONDS", 0.2)
    comm = COMM.Dup()
    posted = []
    recording = SimpleNamespace(
        size=comm.size, rank=comm.rank, Ibarrier=lambda: posted.append(comm.Ibarrier()) or posted[-1]
    )
    yield recording
    for _ in range(COMM.bcast(len(posted), root=COMM.size - 1) - len(posted)):
        posted.append(comm.Ibarrier())  # the late arrival, so that the communicator can be freed
    MPI.Request.Waitall(posted)
    comm.Free()


@pytest.mark.mpi
def test_ranks_that_fail_together_find_each_other():
    if COMM.rank == 0:
        time.sleep(0.2)  # a little apart, as ranks always are
    assert everyone_is_here(COMM)


@pytest.mark.mpi
@needs_two_ranks
def test_a_rank_that_fails_alone_finds_out(comm_with_a_missing_rank):
    if COMM.rank == COMM.size - 1:
        start = time.monotonic()
        assert not everyone_is_here(comm_with_a_missing_rank)
        assert time.monotonic() - start < 5.0


@pytest.mark.mpi
def test_a_collective_cleanup_runs_after_an_error_that_every_rank_has():
    freed = []
    with collective_finally(COMM, lambda: freed.append(1)):
        pass
    with pytest.raises(ValueError), collective_finally(COMM, lambda: freed.append(2)):
        raise ValueError("on every rank")
    assert freed == [1, 2]


@pytest.mark.mpi
@needs_two_ranks
def test_a_rank_that_fails_alone_skips_the_collective_cleanup(comm_with_a_missing_rank):
    """In a ``finally`` it would wait there forever, and its error would never be seen."""
    freed = []
    if COMM.rank == COMM.size - 1:
        with pytest.raises(ValueError), collective_finally(comm_with_a_missing_rank, lambda: freed.append(1)):
            raise ValueError("on this rank only")
    assert not freed


@pytest.mark.mpi
@needs_two_ranks
def test_a_rank_that_runs_out_of_memory_alone_does_not_ask_the_others_to_retreat(comm_with_a_missing_rank):
    def quantity(cap):
        raise MemoryError("on this rank only")

    if COMM.rank == COMM.size - 1:
        with pytest.raises(MemoryError, match="on this rank only"):
            resolve_cap_at_max(quantity, 1e-2, memory_cap=8000, comm=comm_with_a_missing_rank)


@pytest.mark.mpi
@needs_two_ranks
def test_an_error_on_one_rank_is_raised_on_all_and_marked_as_passed_on():
    error = ValueError("broken") if COMM.rank == 1 else None
    with pytest.raises(Exception) as raised:
        raise_on_every_rank(COMM, error)
    assert raised.value is error if COMM.rank == 1 else isinstance(raised.value, FailedElsewhere)
    assert "broken" in str(raised.value)


# ---------------------------------------------------------------- the program


class _Alone:
    """The communicator of a rank whose partners never come."""

    rank, size = 2, 4

    def __init__(self):
        self.aborted = []

    def Ibarrier(self):
        return SimpleNamespace(Test=lambda: False)

    def Abort(self, code):
        self.aborted.append(code)


def test_a_program_that_fails_on_one_rank_ends_the_job(monkeypatch, capfd):
    monkeypatch.setattr(mpi_root, "FAILURE_PATIENCE_SECONDS", 0.05)
    comm = _Alone()

    def main():
        raise MemoryError("no room for the Krylov basis")

    assert run_program(main, comm) == 1
    assert comm.aborted == [1]
    err = capfd.readouterr().err
    assert "ERROR on rank 2 of 4" in err and "Traceback" in err and "no room for the Krylov basis" in err


@pytest.mark.mpi
def test_an_error_on_every_rank_is_reported_once_and_does_not_abort(capfd):
    def main():
        raise ValueError("the same everywhere")

    assert run_program(main, COMM) == 1
    err = capfd.readouterr().err
    assert err.count("ValueError: the same everywhere") == (1 if COMM.rank == 0 else 0)


@pytest.mark.mpi
@needs_two_ranks
def test_only_the_rank_with_the_error_is_quoted(capfd):
    def main():
        raise_on_every_rank(COMM, ValueError("broken here") if COMM.rank == 1 else None)

    assert run_program(main, COMM) == 1
    err = capfd.readouterr().err
    if COMM.rank == 0:
        assert err.count("ERROR") == 1 and "ERROR on rank 1: Traceback" in err
        assert "FailedElsewhere" not in err


def test_a_mistake_in_the_input_is_shown_without_a_traceback(capfd):
    def main():
        raise InputError("[shell]: unknown key 'nominal_ocupation'.")

    assert run_program(main, MPI.COMM_SELF) == 1
    assert capfd.readouterr().err.strip() == "ERROR: [shell]: unknown key 'nominal_ocupation'."


@pytest.mark.parametrize("status", [0, 2, "usage"])
def test_a_deliberate_exit_passes_through(status):
    def main():
        raise SystemExit(status)

    with pytest.raises(SystemExit) as stop:
        run_program(main, _Alone())
    assert stop.value.code == status


def test_the_module_runs_the_wrapped_program(monkeypatch):
    """`python -m impurityModel` and the installed command go through the wrapper, not straight to `cli.main`."""
    import runpy

    seen = []
    monkeypatch.setattr(cli, "run_program", lambda main, comm: seen.append((main, comm)) or 3)
    monkeypatch.setattr(sys, "argv", ["impurityModel"])
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("impurityModel", run_name="__main__")
    assert stop.value.code == 3
    assert seen == [(cli.main, MPI.COMM_WORLD)]
