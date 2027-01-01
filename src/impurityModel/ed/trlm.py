"""Thick-restart block Lanczos (TRLM) on distributed dense blocks.

One implementation, written against the ``block_*`` primitives of
:mod:`impurityModel.ed.BlockLanczosCore`. A block is an ``(n_local, k)`` complex array whose rows are
distributed over ``comm``; the operator is a ``DistributedSparseMatrix`` (or anything
:meth:`DistributedSparseMatrix.coerce` accepts).

Two stopping rules share one restart loop:

* **count mode** (``window=None``): the ``num_wanted`` lowest Ritz pairs, ``num_converge`` of which
  must reach ``tol``;
* **window mode** (``window=Window(...)``): *every* Ritz pair inside an energy window, plus one
  bracket pair just above it. The number of retained vectors follows the window -- it grows when
  the window turns out to hold more states than were being kept -- so the caller never has to
  guess a multiplicity beforehand.

Collective on ``comm``. Every branch is decided from replicated data (the Allreduced ``T`` and a
root-broadcast ``eigh``), so all ranks leave the loop together.
"""

import zlib
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import scipy.linalg as sp
from mpi4py import MPI

from impurityModel.ed.BlockLanczosCore import (
    BREAKDOWN_TOL,
    DEFAULT_EIGEN_TOL,
    DenseKrylovStore,
    _build_full_T,
    block_apply,
    block_cols,
    block_normalize,
    block_orthogonalize,
    block_tsqr,
    eigh_block_tridiagonal,
    project_small_columns,
)
from impurityModel.ed.degeneracy import absorb_degenerate_tail
from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.memory_estimate import fewest_krylov_blocks, most_retained_blocks
from impurityModel.ed.solver_trace import note as _trace_note
from impurityModel.ed.solver_trace import timed as _trace_timed
from impurityModel.ed.utils import V_DEBUG, Reporter

__all__ = ["CollectiveDesync", "CorruptRitzVectors", "TRLMResult", "Window", "trlm"]

#: Continuation blocks between mid-restart convergence checks. One check is a dense ``eigh`` of the
#: current ``T``; one block is a matvec plus two CGS passes against the whole basis. Checking every
#: block costs more than it saves, never checking wastes the tail of every restart; the minimum is a
#: broad plateau around 8-12 (``doc/plans/gs_redesign.md``).
CONTINUATION_CHECK_EVERY = 8

#: Restarts of no real progress before the loop gives up. The residual is not monotone across
#: restarts, so progress is judged on the best value seen so far.
STAGNATION_PATIENCE = 20
#: Factor the best-so-far residual must improve by within one patience window to count as progress.
STAGNATION_FACTOR = 10.0

#: Exit statuses of :func:`trlm`. ``"ceiling"``, ``"stagnated"`` and ``"restart_cap"`` mean the
#: requested accuracy (and, in window mode, the completeness of the window) was *not* reached.
STATUS_CONVERGED = (
    "converged",
    "continuation_converged",
    "invariant_subspace_sweep",
    "invariant_subspace_continuation",
)


class CollectiveDesync(RuntimeError):
    """A root broadcast arrived on this rank as something other than what this rank was waiting for.

    Either this rank and rank 0 are in different MPI collectives (some earlier branch was decided on
    rank-local data), or the payload was damaged in transit. Both used to surface as a bare
    ``UnpicklingError`` -- or not at all, when the wrong payload happened to unpickle."""


def _checksum(a):
    return zlib.crc32(np.ascontiguousarray(a).view(np.uint8))


def _root_bcast(comm, site, key, payload):
    """Rank 0's ``payload`` on every rank, as **one** tagged broadcast. Collective on ``comm``.

    ``site`` names the call site and ``key`` is a tuple of values every rank already holds (a dimension,
    a restart counter): the receiver compares both with its own, so a rank that is waiting in a
    different collective raises :class:`CollectiveDesync` naming the two positions instead of consuming
    another call's bytes. ``payload`` is a tuple; its arrays are checksummed on rank 0 and verified on
    receipt, which tells a damaged message apart from a desynchronized one.
    """
    if comm is None:
        return payload
    key = tuple(int(k) for k in key)
    msg = None
    if comm.rank == 0:
        sums = tuple(_checksum(a) if isinstance(a, np.ndarray) else None for a in payload)
        msg = (site, key, sums, payload)
    try:
        got = comm.bcast(msg, root=0)
    except Exception as exc:
        raise CollectiveDesync(
            f"TRLM {site} {key} on rank {comm.rank}: the broadcast from rank 0 could not be decoded "
            f"({type(exc).__name__}: {exc}). This rank and rank 0 are not in the same MPI collective."
        ) from exc
    if not (isinstance(got, tuple) and len(got) == 4 and isinstance(got[0], str)):
        raise CollectiveDesync(
            f"TRLM {site} {key} on rank {comm.rank}: expected rank 0's tagged broadcast, received a "
            f"{type(got).__name__}. This rank and rank 0 are not in the same MPI collective."
        )
    r_site, r_key, r_sums, r_payload = got
    if r_site != site or tuple(r_key) != key:
        raise CollectiveDesync(
            f"TRLM on rank {comm.rank} is at {site} {key} but rank 0 broadcast from {r_site} {tuple(r_key)}: "
            "the ranks took different branches before this point."
        )
    for idx, (a, want) in enumerate(zip(r_payload, r_sums)):
        if want is not None and _checksum(a) != want:
            raise CollectiveDesync(
                f"TRLM {site} {key} on rank {comm.rank}: item {idx} of rank 0's broadcast (shape {a.shape}) "
                "fails its checksum: the message was damaged in transit, the ranks are in step."
            )
    return r_payload


def check_width_sync(Q, widths, where, exact=False):
    """Assert the block-width table and the stored Krylov basis agree.

    The restart loop indexes ``T`` (sized from ``widths``) and ``Q`` by the *same* cumulative offsets, so
    ``sum(widths)`` must never exceed ``Q``'s column count. A sweep ends either with a trailing residual
    block appended but not counted (``sum(widths) == cols - w_last``) or with the last block counted and
    no residual stored (``sum(widths) == cols``) -- never with a counted block whose vectors were never
    stored. ``exact=True`` where the residual block has already been split off.

    Raises
    ------
    RuntimeError
        If the invariant is violated.
    """
    cols = block_cols(Q)
    total = int(sum(widths)) if widths is not None else 0
    if total > cols:
        raise RuntimeError(
            f"{where}: block widths sum to {total} but the Krylov basis holds only {cols} "
            f"columns ({widths!r}). The recurrence counted a block whose vectors were never stored."
        )
    if exact and total != cols:
        raise RuntimeError(
            f"{where}: block widths sum to {total} but the Krylov basis holds {cols} columns ({widths!r}). "
            "The residual block has already been split off here, so the stored columns must be exactly "
            "the ones T is expressed in."
        )


def width_synced_total(Q_basis, widths, m_act, p, where, exact=False):
    """:func:`check_width_sync`, then the true (possibly deflation-shrunk) subspace dimension ``sum(widths)``."""
    check_width_sync(Q_basis, widths, where, exact=exact)
    return int(sum(widths)) if widths is not None else m_act * p


def trim_trailing_beta(betas, m_act):
    """Drop the trailing residual-block coupling from ``betas`` (a running sweep has one entry per step,
    including the not-yet-accepted residual); a sweep that already split it off is returned unchanged."""
    return betas[: m_act - 1] if len(betas) == m_act else betas


class StagnationMonitor:
    """Windowed no-progress detector for the restart loop.

    The residual is not monotone across restarts, so the test is on the best value seen so far,
    compared across a window of ``patience`` restarts.
    """

    def __init__(self, patience=None, factor=None):
        # Read at construction, not as default arguments, so a test can monkeypatch the module-level
        # calibration.
        self.patience = STAGNATION_PATIENCE if patience is None else int(patience)
        self.factor = STAGNATION_FACTOR if factor is None else float(factor)
        self.best = float("inf")
        self._window_ref = float("inf")
        self._window_start = None

    def update(self, restart, residual):
        """Record one restart; return True when the loop has stopped making progress."""
        residual = float(residual)
        self.best = min(self.best, residual)
        if self._window_start is None:
            self._window_ref = residual
            self._window_start = restart
            return False
        if restart - self._window_start < self.patience:
            return False
        advanced = self.best <= self._window_ref / self.factor
        self._window_ref = self.best
        self._window_start = restart
        return not advanced


@dataclass(frozen=True)
class Window:
    """Energy window ``[ref, ref + max_energy]`` of Ritz values that must be returned whole.

    ``ref`` is the lowest Ritz value, or ``e0`` when the caller knows the absolute origin (a solve
    in the complement of locked vectors, whose own lowest Ritz value is not the spectrum's).
    A degenerate group (gaps ``<= deg_tol``) straddling the upper edge is absorbed whole, never
    bisected. ``bracket_fraction``: the first Ritz pair above the window counts as converged once
    its residual is below this fraction of its distance to the window edge.
    """

    max_energy: float
    deg_tol: float
    e0: float | None = None
    bracket_fraction: float = 0.1

    def split(self, theta):
        """``(n_in, top)`` for ascending ``theta``: the number of Ritz values inside the window and its upper edge."""
        ref = theta[0] if self.e0 is None else self.e0
        edge = ref + self.max_energy
        n_in = int(np.count_nonzero(theta <= edge))
        n_in = absorb_degenerate_tail(theta, n_in, self.deg_tol)
        return n_in, (max(edge, float(theta[n_in - 1])) if n_in else edge)


#: A Ritz value counts as an eigenvalue in the window when its residual is below this part of the window's width.
_CERTAIN = 0.1


class TRLMResult(NamedTuple):
    """``eigvals`` ascending, ``eigvecs`` ``(n_local, len(eigvals))``, exit ``status``, and ``n_in``.

    ``n_in`` is the number of returned pairs inside the window (``None`` in count mode); the one
    pair after them is the bracket. In window mode ``status in STATUS_CONVERGED`` certifies that the
    in-window pairs reached ``tol`` and the bracket sits above them. ``columns`` is how many Krylov
    vectors the solve had room for at most.
    """

    eigvals: np.ndarray
    eigvecs: np.ndarray
    status: str
    n_in: int | None
    columns: int


def _assess(theta, res, tol, window, n_converge):
    """``(metric, n_ret, n_in)``: the quantity the loop drives below ``tol``, and what to return.

    Count mode: the largest residual of the ``n_converge`` lowest pairs. Window mode: the largest
    in-window residual, and the bracket pair's residual rescaled so that "bracket converged" is
    ``metric < tol`` too (infinite when no pair lies above the window yet).
    """
    if window is None:
        return float(np.max(res[:n_converge])), None, None
    n_in, top = window.split(theta)
    if n_in >= len(theta):
        return float("inf"), n_in, n_in
    r_in = float(np.max(res[:n_in])) if n_in else 0.0
    gap = float(theta[n_in]) - top
    threshold = max(tol, window.bracket_fraction * gap)
    return max(r_in, float(res[n_in]) * tol / threshold), n_in + 1, n_in


#: Largest magnitude an entry of an orthonormal Ritz block may have before it is called damaged. The
#: true bound is 1; the slack only has to clear rounding.
RITZ_ENTRY_MAX = 2.0


class CorruptRitzVectors(FloatingPointError):
    """Ritz vectors came out non-finite or far larger than an orthonormal block can be.

    They are ``Q @ S`` with ``Q`` orthonormal and ``S`` unitary, so every entry is at most 1 in
    magnitude. Anything else is damaged data, and continuing turns it into ``nan`` energies or a
    ``LinAlgError`` several calls later with nothing left to say where it came from."""


def _largest(x):
    """The largest magnitude in ``x``; ``nan`` if there is one."""
    with np.errstate(all="ignore"):
        return float(np.max(np.abs(x))) if x.size else 0.0


def _damage(Q, Y, product):
    """What is wrong with ``product = Q Y``, some rows of an orthonormal block; ``None`` if every entry is as small as
    that allows.

    Names the input that was damaged before, and if both are sound, whether the product done again without BLAS is
    (then the first product is at fault, not its inputs)."""
    peak = _largest(product)
    if peak <= RITZ_ENTRY_MAX:
        return None
    with np.errstate(all="ignore"):
        again = np.einsum("ij,jk->ik", np.ascontiguousarray(Q), np.ascontiguousarray(Y), optimize=False)
    q_peak, y_peak, again_peak = _largest(Q), _largest(Y), _largest(again)
    if not q_peak <= RITZ_ENTRY_MAX:
        cause = "this rank's rows of the Lanczos basis were already damaged"
    elif not y_peak <= RITZ_ENTRY_MAX:
        cause = "this rank's copy of the rotation was already damaged"
    elif again_peak <= RITZ_ENTRY_MAX:
        cause = (
            "both inputs are sound and the product redone without BLAS is sound: "
            "the matrix product returned wrong values"
        )
    else:
        cause = "both inputs look sound but their product is not, with or without BLAS"
    return (
        f"max |entry| {peak:.3g} in {product.shape} rows of a block that should be orthonormal (basis {Q.shape} max "
        f"{q_peak:.3g}, rotation {Y.shape} max {y_peak:.3g}, product redone without BLAS max {again_peak:.3g}); "
        f"{cause}."
    )


def _ritz_vectors(store, Y, comm):
    """The Krylov basis of ``store`` combined by ``Y``, as an array that takes the place of the basis.

    **Collective** (one ``Allreduce``) when ``comm`` is given: every rank raises :class:`CorruptRitzVectors` when the
    rows of any are damaged, each naming what it holds itself (:func:`_damage`)."""
    with np.errstate(all="ignore"):  # what is wrong is said below
        damage = store.rotate(Y, _damage)
    bad = np.array([damage is not None], dtype=np.int64)
    if comm is not None:
        worst = np.empty_like(bad)
        comm.Allreduce(bad, worst, op=MPI.MAX)
        bad = worst
    rank = comm.rank if comm is not None else 0
    if damage is not None:
        raise CorruptRitzVectors(f"TRLM: damaged Ritz vectors on rank {rank}: {damage}")
    if bad[0]:
        raise CorruptRitzVectors(f"TRLM: another rank holds damaged Ritz vectors; the rows of rank {rank} are sound.")
    return store.array()


def _extract(T, store, dim, num_wanted, comm, window):
    """Ritz pairs of the leading ``dim`` x ``dim`` block of ``T``, formed from the first ``dim`` columns of ``store``,
    which is empty afterwards.

    ``num_wanted`` lowest pairs (count mode), or the window plus its bracket. The ``eigh`` runs on
    rank 0 and is broadcast so every rank forms identical Ritz vectors.
    """
    theta, S = sp.eigh(T[:dim, :dim])
    theta, S = _root_bcast(comm, "extract", (dim,), (theta, S))
    return _lowest_pairs(theta, S, store, num_wanted, comm, window)


def _lowest_pairs(theta, S, store, num_wanted, comm, window):
    """``(energies, vectors, n_in)`` of the ``num_wanted`` lowest pairs, or of the window's and its bracket."""
    if window is None:
        n_ret, n_in = num_wanted, None
    else:
        n_in, _ = window.split(theta)
        n_ret = min(len(theta), n_in + 1)
    wanted = np.argsort(theta)[:n_ret]
    return theta[wanted], _ritz_vectors(store, S[:, wanted], comm), n_in


def _extract_invariant_subspace(alphas, betas_off, widths, store, num_wanted, comm, window, m_actual, m, q_m):
    """Terminal early exit for the initial sweep when the block-Krylov space is **closed**.

    Closed means the sweep returned fewer blocks than asked (``m_actual < m``) or stored no trailing
    residual block (``q_m is None``). Its Ritz pairs are then exact, ``T`` is block-tridiagonal and
    the banded solver suffices. **Block deflation is not closure**: a rank-deficient residual
    narrows the block but leaves a live residual block, and the restart loop is what converges the
    pairs then. Returns :func:`_lowest_pairs`, or ``None`` when the restart loop should run.
    """
    if not (m_actual < m or q_m is None):
        return None
    theta, S = eigh_block_tridiagonal(alphas, betas_off, block_widths=widths)
    theta, S = _root_bcast(comm, "invariant_subspace_sweep", (len(theta),), (theta, S))
    return _lowest_pairs(theta, S, store, num_wanted, comm, window)


def _deflate(wp, locked, mpi, comm):
    """Project ``wp`` out of ``span(locked)`` (two CGS passes); the identity when ``locked`` is None.

    Runs *last*, after the passes against the stored basis and right before normalization: the
    stored columns carry an O(eps) locked component that those passes put back into ``wp``, and
    normalization amplifies it. Collective on ``comm`` whenever ``locked`` is given, which is a
    rank-invariant argument.
    """
    if locked is not None:
        for _ in range(2):
            wp, _ = block_orthogonalize(wp, locked, mpi=mpi, comm=comm)
    return wp


def trlm(
    psi0,
    h_op,
    comm,
    *,
    num_wanted,
    max_subspace_blocks,
    tol=DEFAULT_EIGEN_TOL,
    max_restarts=100,
    verbose=False,
    num_converge=None,
    locked=None,
    window=None,
    max_columns=None,
):
    """Thick-restart block Lanczos for the lowest eigenpairs of ``h_op``.

    Runs one block-Lanczos sweep of ``m`` blocks, diagonalizes the block-tridiagonal ``T``, keeps
    the lowest ``nkeep = k_blocks * p`` Ritz pairs as one retained super-block, hangs the residual
    block on it as a thick-restart spike, and continues the recurrence from block ``k_blocks``
    until the stopping rule is met or ``max_restarts`` is exhausted. Every new vector is fully
    reorthogonalized against the stored basis (two CGS passes), so the textbook thick-restart
    coefficients ``diag(theta_keep)`` and ``beta_res @ Y_last`` are exact up to roundoff.

    Parameters
    ----------
    psi0 : ndarray (n_local, p)
        Start block; projected out of ``locked`` and orthonormalized here.
    h_op
        The operator, ``DistributedSparseMatrix`` or coercible.
    comm
        ``mpi4py`` communicator or ``None``.
    num_wanted : int
        Count mode: pairs returned. Window mode: the initial number of retained Ritz vectors
        (``nkeep`` grows from it as the window demands).
    max_subspace_blocks : int
        Krylov depth ``m`` in blocks; must exceed ``ceil(num_wanted / p)``. In window mode it grows by two blocks for
        every block more that is retained: a solve that builds few new blocks between restarts stagnates.
    num_converge : int, optional
        Count mode: how many of the lowest pairs must reach ``tol`` (default all).
    locked : ndarray (n_local, L), optional
        Orthonormal columns; the solve is restricted to their orthogonal complement.
    window : Window, optional
        Window mode, see the module docstring.
    max_columns : int, optional
        Window mode: the most Krylov vectors there is memory for. The depth is cut to that. When the window holds more
        states than such a depth can retain (:func:`~impurityModel.ed.memory_estimate.fewest_krylov_blocks`), or the
        solve does not converge at it, the status is ``"ceiling"`` -- the window is then *not* certified whole.

    Returns
    -------
    TRLMResult
        May hold fewer pairs than requested when the space closes on an invariant subspace.
        Callers must use ``len(eigvals)``.
    """
    say = Reporter.on(comm, verbose)
    from impurityModel.ed.BlockLanczosCore import block_lanczos

    mpi = comm is not None and getattr(comm, "size", 1) > 1
    h_op = DistributedSparseMatrix.coerce(h_op, comm)

    psi0 = np.ascontiguousarray(psi0 if psi0.ndim == 2 else np.reshape(psi0, (-1, 1)), dtype=complex)
    if locked is not None:
        locked = np.ascontiguousarray(locked, dtype=complex)
        psi0 = _deflate(psi0, locked, mpi, comm)
    psi0, _ = block_normalize(psi0, mpi, comm, 0.0)

    p = psi0.shape[1]
    k_blocks = int(np.ceil(num_wanted / p))
    m = max_subspace_blocks
    if m <= k_blocks:
        raise ValueError("max_subspace_blocks must be strictly greater than ceil(num_wanted / p).")
    spare = max(1, m - 2 * k_blocks)

    def depth(k, at_least):
        """``(blocks, blocks wanted)`` of a sweep that retains ``k`` blocks; the first is what fits ``max_columns``."""
        wanted = max(at_least, 2 * k + spare)
        return (wanted if max_columns is None else min(wanted, max_columns // p - 1)), wanted

    if window is not None:
        m = max(k_blocks + 1, depth(k_blocks, m)[0])
    short = m < max_subspace_blocks
    n_converge = num_wanted if num_converge is None else max(1, min(int(num_converge), num_wanted))

    # --- Initial sweep ---------------------------------------------------
    # The Krylov space is what a solve needs most memory for. One buffer holds it: allocated here for the m blocks of
    # the sweep and its residual, filled by the sweep, rotated in place by every restart, which then goes on in it, and
    # taken over by the result. No view of it is kept.
    columns = (m + 1) * p
    store = DenseKrylovStore(psi0.shape[0], capacity=columns)
    alphas, betas, _, widths, _status = block_lanczos(
        psi0=psi0,
        h_op=h_op,
        converged=lambda a, b, **kw: False,
        max_iter=m,
        verbose=say.enabled(V_DEBUG),
        reort=True,
        return_widths=True,
        return_status=True,
        comm=comm,
        locked=locked,
        krylov_store=store,
    )
    del _
    m_actual = len(alphas)
    if m_actual == 0:
        raise RuntimeError("Block Lanczos produced zero iterations.")
    # The sweep can shrink blocks (rank-deficient beta -> deflation), so the subspace dimension is
    # sum(widths), not m_actual * p.
    total = width_synced_total(store.columns, widths, m_actual, p, "TRLM initial sweep")
    if total < m_actual * p:
        say(f"[TRLM] Sweep deflated to dim {total} (< {m_actual * p}); continuing to the restart loop.", level=V_DEBUG)
    q_m = store.columns[:, total:].copy() if len(store) > total else None
    betas_off = trim_trailing_beta(betas, m_actual)

    closed = _extract_invariant_subspace(alphas, betas_off, widths, store, num_wanted, comm, window, m_actual, m, q_m)
    if closed is not None:
        vals, vecs, n_in = closed
        return TRLMResult(vals, vecs, "invariant_subspace_sweep", n_in, columns)

    # The thick restart builds an arrowhead T (a spike couples the retained block to the residual),
    # which is not banded, so this path keeps the dense T_full.
    T_full = _build_full_T(alphas, betas_off, block_widths=widths)
    nkeep = k_blocks * p
    p_resid = block_cols(q_m)
    # betas[-1] is the trailing coupling, padded to (p, p) by the kernel; its real shape is
    # (width of the block it couples to, width of the block it couples from).
    beta_res = betas[len(betas) - 1][:p_resid, : widths[len(widths) - 1]]
    cur_widths = list(widths)

    monitor = StagnationMonitor()
    stagnated = False
    done = False
    status = "restart_cap"
    n_in = None

    for restart in range(max_restarts):
        # The residual block of the first sweep is still stored; the restarts keep theirs aside.
        check_width_sync(store.columns, cur_widths, f"TRLM restart {restart}", exact=restart > 0)
        D = int(sum(cur_widths))
        p_last = cur_widths[len(cur_widths) - 1]
        theta, S = sp.eigh(T_full[:D, :D])
        theta, S = _root_bcast(comm, "restart", (restart, D), (theta, S))
        res = np.linalg.norm(beta_res @ S[D - p_last : D, :], axis=0)
        metric, _n_ret, n_in = _assess(theta, res, tol, window, n_converge)

        # Stop threshold for a residual block: ||beta|| < tol (every Ritz residual is then under tol)
        # or numerically zero against the operator scale (a genuine invariant subspace).
        t_scale = float(np.max(np.abs(theta))) if theta.size else 1.0
        stop_beta = max(float(tol), BREAKDOWN_TOL * t_scale)

        say(
            f"[TRLM] Restart {restart:3d} | MinEigval={theta[0]:.6f} | Metric={metric:.2e} | n_in={n_in}", level=V_DEBUG
        )

        done = metric < tol
        stagnated = monitor.update(restart, metric)
        if mpi:
            # One collective for both decisions on every rank: a rank-local disagreement would send
            # two ranks out of a collective loop body through different breaks.
            done, stagnated = _root_bcast(comm, "restart_verdict", (restart, D), (bool(done), bool(stagnated)))
        if done:
            status = "converged"
            break
        if stagnated:
            status = "stagnated"
            break

        if window is not None:
            # The window holds more states than are being retained: retain more.
            want = n_in + 1 + p
            if want > nkeep:
                new_blocks = int(np.ceil(want / p))
                deeper, unlimited = depth(new_blocks, m)
                if deeper < min(unlimited, fewest_krylov_blocks(new_blocks)):
                    # As many Ritz values as that would not fit, but early on there may be more of them in the window
                    # than eigenvalues. Each has an eigenvalue within its residual: those that are certain count.
                    new_blocks = max(k_blocks, most_retained_blocks(deeper))
                    certain = int(np.count_nonzero(res[:n_in] < _CERTAIN * window.max_energy))
                    if mpi:
                        (certain,) = _root_bcast(comm, "certain", (restart, D), (certain,))
                    if certain + 1 > new_blocks * p:
                        status = "ceiling"
                        break
                if new_blocks > k_blocks:
                    k_blocks, nkeep = new_blocks, new_blocks * p
                    monitor = StagnationMonitor()
                m, short = deeper, deeper < unlimited

        keep = np.argsort(theta)[:nkeep]
        k_ret = len(keep)  # less than nkeep when the whole subspace is
        Y_k = S[:, keep]
        cross = beta_res @ Y_k[D - p_last : D, :]  # (p_resid, k_ret)
        # The carried-over residual block q_m is already the whole residual: (I - P) H Q Y_k = q_m cross has
        # rank <= p_resid.

        dim = k_ret + (m - k_blocks) * p_resid
        _trace_note(
            "trlm_restart", restart=int(restart), k_ret=int(k_ret), p_resid=int(p_resid), dim=int(dim), n_in=n_in
        )
        T_full = np.zeros((dim, dim), dtype=complex)
        T_full[:k_ret, :k_ret] = np.diag(theta[keep])
        T_full[k_ret : k_ret + p_resid, :k_ret] = cross
        T_full[:k_ret, k_ret : k_ret + p_resid] = np.conj(cross.T)

        # The retained block Q Y_k is as orthonormal as Q: Y_k has orthonormal columns, so a restart adds rounding and
        # nothing grows. It takes the place of Q in the store.
        store.rotate(Y_k)
        store.reserve(dim)
        columns = max(columns, dim)
        store.append_block(q_m)

        cur_widths = [k_ret, p_resid]
        off = k_ret
        w1 = p_resid
        q1 = q_m
        q_m = None

        for i in range(k_blocks, m):
            with _trace_timed("block_apply", site="continuation", w=block_cols(q1)):
                wp = block_apply(h_op, q1, None, mpi, 0.0)
            # CGS2 against the stored basis. The first pass's overlaps, taken before it projects,
            # are Q^H H q1, so their last w1 rows are alpha_i.
            wp, overlaps = store.project(wp, comm if mpi else None)
            T_full[off : off + w1, off : off + w1] = overlaps[overlaps.shape[0] - w1 :, :]
            wp, _ = store.project(wp, comm if mpi else None)
            wp = _deflate(wp, locked, mpi, comm)

            try:
                q_next, beta_i, width, sv = block_tsqr(wp, mpi, comm)
                if width > 0:
                    q_next, beta_i, _ = project_small_columns(q_next, beta_i, sv, store, locked, mpi, comm, t_scale)
            except (sp.LinAlgError, ValueError):
                q_next = None

            if q_next is None or np.linalg.norm(beta_i, ord=2) <= stop_beta:
                say(f"[TRLM] Invariant subspace found during restart at block {i}.", level=V_DEBUG)
                vals, vecs, n_in = _extract(T_full, store, off + w1, num_wanted, comm, window)
                return TRLMResult(vals, vecs, "invariant_subspace_continuation", n_in, columns)

            D_now = off + w1
            if i < m - 1 and D_now > nkeep and (i - k_blocks + 1) % CONTINUATION_CHECK_EVERY == 0:
                theta_now, s_now = sp.eigh(T_full[:D_now, :D_now])
                res_now = np.linalg.norm(beta_i @ s_now[D_now - w1 : D_now, :], axis=0)
                metric_now, _, _ = _assess(theta_now, res_now, tol, window, n_converge)
                done_now = metric_now < tol
                # `eigh` is a rank-local LAPACK call on a replicated T_full and a threaded BLAS can
                # make its last bits differ between ranks: decide on rank 0 and broadcast.
                if mpi:
                    (done_now,) = _root_bcast(comm, "continuation_check", (restart, i, D_now), (bool(done_now),))
                if done_now:
                    vals, vecs, n_in = _extract(T_full, store, D_now, num_wanted, comm, window)
                    return TRLMResult(vals, vecs, "continuation_converged", n_in, columns)

            w_next = block_cols(q_next)
            if i < m - 1:
                T_full[off + w1 : off + w1 + w_next, off : off + w1] = beta_i
                T_full[off : off + w1, off + w1 : off + w1 + w_next] = np.conj(beta_i.T)
                store.append_block(q_next)
                cur_widths.append(w_next)
                off += w1
                w1 = w_next
                q1 = q_next
            else:
                beta_res = beta_i
                q_m = q_next
                p_resid = w_next

    if short and status not in STATUS_CONVERGED:
        status = "ceiling"
    vals, vecs, n_in = _extract(T_full, store, int(sum(cur_widths)), num_wanted, comm, window)
    say(f"[TRLM] Final eigvals:\n{vals}", level=V_DEBUG)
    return TRLMResult(vals, vecs, status, n_in, columns)
