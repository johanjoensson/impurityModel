"""The outermost frame of the command-line programs: how a run ends when something goes wrong.

An MPI rank that stops with an error while the others wait for it keeps the whole job running, silently, until its
time limit. :func:`run_program` ends the job instead and says what happened. The commands themselves
(:func:`cli.main`, the ``run`` functions) only raise, so tests and other programs can call them.
"""

import sys
import traceback

from impurityModel.ed.causality import UnphysicalGreensFunctionError
from impurityModel.ed.dc_search import DoubleCountingUnreachable
from impurityModel.ed.h0_format import H0FormatError
from impurityModel.ed.mpi_root import FailedElsewhere, everyone_is_here, ranks_text
from impurityModel.inputformat.capabilities import InvalidShellCombination, UnsupportedCalculation
from impurityModel.inputformat.reader import InputError

#: Errors whose message tells the user what is wrong with the input or the result: shown without a traceback.
_FOR_THE_USER = (
    InputError,
    H0FormatError,
    InvalidShellCombination,
    UnsupportedCalculation,
    DoubleCountingUnreachable,
    UnphysicalGreensFunctionError,
)


def run_program(main, comm):
    """``main()`` as a whole program on the ranks of ``comm``: its exit status, or 1 after an error it reports.

    When every rank failed, rank 0 prints each error once, without those that only pass on another rank's. When only
    some ranks failed, each of those prints its own error and ends the job for all of them (``Abort``). ``SystemExit``
    (``--help``, a wrong command line) passes.
    """
    if hasattr(sys.stdout, "reconfigure"):
        # Into a file, Python writes in blocks: what was printed last would be lost when the job is ended.
        sys.stdout.reconfigure(line_buffering=True)
    try:
        return main()
    except SystemExit:
        raise
    except BaseException as error:
        passed_on = isinstance(error, FailedElsewhere)
        text = f"{error}\n" if passed_on or isinstance(error, _FOR_THE_USER) else traceback.format_exc()
        sys.stdout.flush()
    if not everyone_is_here(comm):
        print(
            f"\nERROR on rank {comm.rank} of {comm.size}. The other ranks would wait for it forever, so the whole job "
            f"is ended now.\n{text}",
            file=sys.stderr,
            flush=True,
        )
        comm.Abort(1)
        return 1
    messages = comm.gather(None if passed_on else text, root=0)
    if comm.rank == 0:
        ranks_of = {}
        for rank, message in enumerate(messages):
            if message is not None:
                ranks_of.setdefault(message, []).append(rank)
        for message, ranks in (ranks_of or {text: [0]}).items():
            where = "" if len(ranks) == comm.size else f" on {ranks_text(ranks)}"
            print(f"\nERROR{where}: {message}", file=sys.stderr, flush=True)
    return 1
