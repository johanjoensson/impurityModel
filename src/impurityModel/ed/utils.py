from typing import Any, Callable, Iterable, List, Optional, Tuple

import numpy as np


def rotate_matrix(M, T):
    r"""
    Rotate the matrix, M, using the matrix T.
    Returns :math:`M' = T^{\dagger} M T`
    Parameters
    ==========
    M : NDArray - Matrix to rotate
    T : NDArray or dict - Rotation matrix to use, or dict of rotation matrices for blocks.
    Returns
    =======
    M' : NDArray - The rotated matrix
    """
    if isinstance(T, dict):
        from scipy.linalg import block_diag

        sorted_keys = sorted(T.keys())
        T_matrix = block_diag(*(T[k] for k in sorted_keys))
        return np.conj(T_matrix.T) @ M @ T_matrix
    return np.conj(T.T) @ M @ T


def _float_field_width(values: np.ndarray, n_prec: int, force_sign: bool = False) -> int:
    """Field width for printing ``values`` with ``n_prec`` decimals, columns aligned.

    The width reserves room for the integer digits of the largest-magnitude entry, the
    decimal point, ``n_prec`` decimals, and a leading sign column when any value is
    negative (or always, if ``force_sign`` — e.g. the ``+`` flag used for imaginary parts).
    """
    flat = np.real(np.asarray(values)).ravel()
    max_abs = round(float(np.max(np.abs(flat))), n_prec) if flat.size else 0.0
    int_digits = max(1, int(np.floor(np.log10(max_abs))) + 1) if max_abs >= 1 else 1
    sign = 1 if force_sign or (flat.size and np.any(flat < 0)) else 0
    return sign + int_digits + 1 + n_prec


def vector_to_string(
    v: np.ndarray,
    realvalue: Optional[bool] = None,
    n_prec: int = 15,
    real_width: Optional[int] = None,
    imag_width: Optional[int] = None,
) -> str:
    """Pretty string representation of a (row) vector.

    Parameters
    ----------
    v : np.ndarray
        The vector to print.
    realvalue : bool, optional
        If True, only print the real parts. If None, it is automatically
        determined based on whether imaginary parts are close to zero.
    n_prec : int, default 15
        Number of decimal places to print.
    real_width, imag_width : int, optional
        Field widths for the real/imaginary parts. When None they are derived from ``v``;
        :func:`matrix_to_string` passes matrix-wide widths so every row lines up.

    Returns
    -------
    str
        Formatted string representation of the vector.
    """
    assert v.ndim == 1, f"{v.shape=}"
    if realvalue is None:
        realvalue = not np.any(np.abs(v.imag) > float(f"1e-{n_prec}"))
    if real_width is None:
        real_width = _float_field_width(v.real, n_prec)
    if realvalue:
        return " ".join(f"{np.real(el):>{real_width}.{n_prec}f}" for el in v)
    if imag_width is None:
        imag_width = _float_field_width(v.imag, n_prec, force_sign=True)
    return " ".join(f"{np.real(el):>{real_width}.{n_prec}f} {np.imag(el):>+{imag_width}.{n_prec}f}j" for el in v)


def matrix_to_string(m: np.ndarray, n_prec: int = 15, offset: int = 0) -> str:
    """Pretty string representation of a matrix.

    Columns are right-aligned to a common width derived from the whole matrix, so the
    entries form an aligned grid regardless of sign or magnitude.

    Parameters
    ----------
    m : np.ndarray
        The matrix to print.
    n_prec : int, default 15
        Number of decimal places to print.
    offset : int, default 0
        Indentation offset (number of spaces) for each line.

    Returns
    -------
    str
        Formatted string representation of the matrix.
    """
    realvalue = not np.any(np.abs(m.imag) > float(f"1e-{n_prec}"))
    real_width = _float_field_width(m.real, n_prec)
    imag_width = None if realvalue else _float_field_width(m.imag, n_prec, force_sign=True)
    pad = " " * offset
    return "\n".join(
        pad + vector_to_string(row, realvalue, n_prec, real_width=real_width, imag_width=imag_width) for row in m
    )


def format_index_ranges(indices: Iterable[int]) -> str:
    """Compress a collection of integer indices into a compact ``0-3,7,9-11`` string.

    Long orbital lists are the bulk of the occupation/grouping reports, and spelled out in
    full (``[0, 1, 2, ..., 9]``) they hide the one thing the reader is after -- which
    orbitals a group holds. Consecutive runs collapse to ``lo-hi``; isolated indices stay
    as they are. An empty collection formats as ``-``.

    Parameters
    ----------
    indices : Iterable of int
        Indices to compress; need not be sorted or unique.

    Returns
    -------
    str
        The compressed representation.
    """
    values = sorted({int(i) for i in indices})
    if not values:
        return "-"
    runs = []
    start = prev = values[0]
    for value in values[1:]:
        if value == prev + 1:
            prev = value
            continue
        runs.append((start, prev))
        start = prev = value
    runs.append((start, prev))
    return ",".join(f"{lo}" if lo == hi else f"{lo}-{hi}" for lo, hi in runs)


def matrix_print(m: np.ndarray, label: Optional[str] = None, n_prec: int = 15, **kwargs) -> None:
    """Pretty print the matrix m.

    Parameters
    ----------
    m : np.ndarray
        Matrix to print.
    label : str, optional
        Text to print above the matrix.
    n_prec : int, default 15
        Number of decimal places to print.
    **kwargs : dict
        Additional keyword arguments passed to the print function.
    """
    if label is not None:
        print(label)
    if len(m.shape) == 1:
        print(vector_to_string(m, n_prec=n_prec), **kwargs)
        return
    print(matrix_to_string(m, n_prec, 4 + (len(label) - len(label.lstrip())) if label is not None else 0), **kwargs)


REPORT_WIDTH = 80


def print_density_matrix_summary(m: np.ndarray, label: Optional[str] = None, offdiag_tol: float = 1e-4) -> None:
    """Compact summary of a (nearly diagonal) density matrix.

    Prints the diagonal occupations (wrapped, eight per row, with index ranges) and only
    the off-diagonal entries with ``|m_ij| > offdiag_tol`` (upper triangle, sparse
    ``(i, j) = value`` lines with a count summary), instead of the full matrix.

    Parameters
    ----------
    m : np.ndarray
        The (square) density matrix to summarize.
    label : str, optional
        Text to print above the summary.
    offdiag_tol : float, default 1e-4
        Magnitude threshold above which off-diagonal entries are listed.
    """
    if label is not None:
        print(label)
    diag = np.real(np.diag(m))
    per_row = 8
    print("  diagonal occupations:")
    for start in range(0, len(diag), per_row):
        chunk = diag[start : start + per_row]
        idx = f"[{start:>3d}-{min(start + per_row, len(diag)) - 1:>3d}]"
        print(f"    {idx}  " + "  ".join(f"{x:8.5f}" for x in chunk))
    iu, ju = np.triu_indices_from(m, k=1)
    big = np.abs(m[iu, ju]) > offdiag_tol
    n_big = int(np.count_nonzero(big))
    print(f"  off-diagonal entries with |value| > {offdiag_tol:g}: {n_big} of {iu.size}")
    order = np.argsort(np.abs(m[iu[big], ju[big]]), kind="stable")[::-1]
    # Symmetry copies carry one value: list it once with its multiplicity.
    seen: dict[tuple[float, float], list[Any]] = {}
    for k in order:
        i, j = int(iu[big][k]), int(ju[big][k])
        val = m[i, j]
        key = (round(float(val.real), 5) + 0.0, round(float(val.imag), 5) + 0.0)
        if key in seen:
            seen[key][1] += 1
            continue
        seen[key] = [(i, j, val), 1]
    for (i, j, val), count in seen.values():
        val_str = f"{val.real: .5f}" if abs(val.imag) < 1e-12 else f"{val.real: .5f}{val.imag:+.5f}j"
        print(f"    ({i:>3d},{j:>3d}) = {val_str}" + (f"   x{count}" if count > 1 else ""))


def report_banner(title: str, file=None) -> None:
    """Print a top-level report section banner.

    Parameters
    ----------
    title : str
        Section title.
    file : file-like, optional
        Destination stream (defaults to stdout).
    """
    rule = "=" * REPORT_WIDTH
    print(f"\n{rule}\n  {title}\n{rule}", file=file)


def report_rule(title: str, file=None) -> None:
    """Print a light sub-section rule: ``-- title ------``.

    Parameters
    ----------
    title : str
        Sub-section title.
    file : file-like, optional
        Destination stream (defaults to stdout).
    """
    head = f"-- {title} "
    print(f"\n{head}{'-' * max(0, REPORT_WIDTH - len(head))}", file=file)


#: Verbosity levels shared by the CLIs and drivers. ``V_RESULT`` (0, the default) is not
#: gated on directly -- warnings and results print unconditionally (rank 0 only); the
#: named levels below gate everything else.
V_RESULT = 0
V_SUMMARY = 1
V_DETAIL = 2
V_DEBUG = 3


class Reporter:
    """Rank- and verbosity-gated print helper for driver-layer code.

    The verbosity is passed down unchanged to every layer, and each message states its own level:

    ============ ===========================================================================
    `V_RESULT`   always: results, what a result rests on, warnings (:meth:`warn`), files written
    `V_SUMMARY`  ``-v``: what each stage does and what came out of it
    `V_DETAIL`   ``-vv``: the full ground-state report, each symmetry class and Green's-function unit
    `V_DEBUG`    ``-vvv``: every cycle of an iteration, seeds, memory of each phase
    ============ ===========================================================================

    Build it with :meth:`on` from the communicator the code runs on: inside a group of ranks (a Green's-function
    unit) that is the group's, whose rank 0 prints. It holds the rank, never the communicator, so it cannot
    communicate, and may be built on one rank alone.

    Parameters
    ----------
    verbosity : int
        Current verbosity level (0-3); compare against ``V_RESULT``..``V_DEBUG``.
    rank : int, default 0
        Rank of the calling process within the local communicator.
    """

    def __init__(self, verbosity: int, rank: int = 0):
        self.verbosity = int(verbosity)
        self.rank = rank

    @classmethod
    def on(cls, comm, verbosity: int = 0) -> "Reporter":
        """The reporter of the ranks of ``comm`` (``None``: a serial calculation). Only reads the rank."""
        return cls(verbosity, 0 if comm is None else comm.rank)

    def enabled(self, level: int) -> bool:
        """Whether a message at ``level`` would be printed on this rank."""
        return self.rank == 0 and self.verbosity >= level

    def __call__(self, msg: str = "", *, level: int = V_SUMMARY) -> None:
        """Print ``msg`` if ``level`` is enabled at the current verbosity, on rank 0 only.

        Every line is flushed: what a run printed last must survive when the job is killed."""
        if self.enabled(level):
            print(msg, flush=True)

    def warn(self, msg: str) -> None:
        """Print ``WARNING: msg`` at every verbosity, on rank 0 only."""
        self(f"WARNING: {msg}", level=V_RESULT)

    def banner(self, title: str, *, level: int = V_SUMMARY) -> None:
        """``report_banner`` gated on ``level``."""
        if self.enabled(level):
            report_banner(title)

    def rule(self, title: str, *, level: int = V_SUMMARY) -> None:
        """``report_rule`` gated on ``level``."""
        if self.enabled(level):
            report_rule(title)


def partition(l: Iterable[Any], predicate: Callable[[Any], bool] = bool) -> Tuple[List[Any], List[Any]]:
    """Partition elements of an iterable into two lists based on a predicate.

    Parameters
    ----------
    l : Iterable
        The collection of elements to partition.
    predicate : callable, optional
        A function that takes an element and returns a boolean value.
        Defaults to `bool(a)`.

    Returns
    -------
    passed : list
        Elements for which the predicate returned True.
    failed : list
        Elements for which the predicate returned False.
    """
    passed = []
    failed = []
    for item in l:
        if predicate(item):
            passed.append(item)
        else:
            failed.append(item)
    return passed, failed


class Heartbeat:
    """Rate-limited "still running" notice on stderr, for solves too long to look alive.

    Purely rank-local: ``beat`` reads a clock and prints, it never communicates, so a caller may
    invoke it on the master rank only without gating any collective. ``interval`` seconds (default
    five minutes) must pass between two emissions; the first call only starts the clock.
    """

    def __init__(self, interval=300.0, clock=None):
        import time

        self.interval = float(interval)
        self._clock = clock or time.monotonic
        self._last = self._clock()

    def beat(self, message):
        """Emit ``message`` to stderr if ``interval`` has elapsed since the last emission; return whether it did."""
        import sys

        now = self._clock()
        if now - self._last < self.interval:
            return False
        self._last = now
        print(f"[still running] {message}", file=sys.stderr, flush=True)
        return True
