"""One verdict for all ranks: rank-0 computations, and what the ranks can still do together after an error.

Layer 0: imports nothing from the package.
"""

import time
from contextlib import contextmanager

#: Seconds a rank that failed waits for the others before it concludes that it failed alone. Ranks that fail
#: together do so at the same point of the program, moments apart.
FAILURE_PATIENCE_SECONDS = 5.0


class FailedElsewhere(RuntimeError):
    """Raised on a rank that has no error of its own because another rank reported one."""


def on_root(comm, compute):
    """``compute()`` on rank 0 (collective): its result there, ``None`` elsewhere.

    An exception on rank 0 is announced to every rank before anything else is exchanged and raised
    everywhere, so no rank is left waiting in the broadcast that would have carried the result.
    """
    result = error = None
    if comm is None or comm.rank == 0:
        try:
            result = compute()
        except Exception as exc:  # re-raised below, on every rank
            error = exc
    if comm is not None:
        failure = comm.bcast(None if error is None else f"{type(error).__name__}: {error}", root=0)
        if failure is not None:
            if error is not None:
                raise error
            raise FailedElsewhere(f"rank 0 failed: {failure}")
    elif error is not None:
        raise error
    return result


def from_root(comm, compute):
    """``compute()`` of rank 0 on every rank (collective), or its failure raised on all of them (:func:`on_root`)."""
    result = on_root(comm, compute)
    return result if comm is None else comm.bcast(result, root=0)


def on_every_rank(comm, compute):
    """``compute()`` on every rank (collective): its result, or the same failure raised on all ranks.

    For a step that runs everywhere but can only fail on some ranks (a merge that works on rank 0's data and
    on ``None`` elsewhere): each rank's verdict is exchanged before anyone moves on, so a failure on one rank
    is raised on every rank instead of leaving the others in the next collective.
    """
    result = error = None
    try:
        result = compute()
    except Exception as exc:  # re-raised below, on every rank
        error = exc
    raise_on_every_rank(comm, error)
    return result


def raise_on_every_rank(comm, error):
    """Raise when any rank has an ``error`` (collective): its own where there is one, elsewhere the first one reported.

    ``error`` is this rank's exception or ``None``. Returns when every rank passed ``None``.
    """
    if comm is not None:
        verdicts = comm.allgather(None if error is None else f"rank {comm.rank}: {type(error).__name__}: {error}")
        failure = next((v for v in verdicts if v is not None), None)
        if failure is not None and error is None:
            error = FailedElsewhere(failure)
    if error is not None:
        raise error


def everyone_is_here(comm, patience=None):
    """Whether every rank of ``comm`` gets here within ``patience`` seconds. For a rank that is handling an error.

    An error that all ranks share brings them all here at once, and they can go on with collective calls. A rank that
    failed alone left the others inside a collective call it will never make: they do not come, and it must not make
    any further collective call itself. All it can do is raise, and the program must end the job.
    """
    if comm is None or comm.size == 1:
        return True
    arrived = comm.Ibarrier()
    deadline = time.monotonic() + (FAILURE_PATIENCE_SECONDS if patience is None else patience)
    while not arrived.Test():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.001)
    return True


@contextmanager
def collective_finally(comm, action):
    """Run ``action`` (collective on ``comm``) at the end of the block, after an error only if every rank has one.

    A plain ``finally`` is wrong for a collective call: a rank that failed alone would wait in it for the others, who
    never come, and its error would never be seen (:func:`everyone_is_here`).
    """
    try:
        yield
    except BaseException:
        if everyone_is_here(comm):
            action()
        raise
    action()


def raise_together(comm, message, error=RuntimeError):
    """Turn rank 0's verdict into a raise on every rank (collective: a broadcast of ``message`` from rank 0).

    ``message`` is the failure on rank 0 (``None`` there when the check passed, and ignored elsewhere); every
    rank raises ``error(message)`` at the same point, so none is left waiting in the next collective. Call it
    unconditionally on every rank.
    """
    if comm is not None:
        message = comm.bcast(message, root=0)
    if message is not None:
        raise error(message)


def ranks_text(ranks):
    """``rank 7``, or ``ranks 0-3, 7`` for the ascending ``[0, 1, 2, 3, 7]``."""
    spans = []
    for rank in ranks:
        if spans and rank == spans[-1][1] + 1:
            spans[-1][1] = rank
        else:
            spans.append([rank, rank])
    text = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)
    return f"rank{'' if len(ranks) == 1 else 's'} {text}"
