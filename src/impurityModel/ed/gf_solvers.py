"""The per-frequency solves of RIXS's intermediate states.

:func:`solve_shifted_block` solves one shifted system ``(z - H) X = Y``: BiCGSTAB, restarted while it makes progress,
then GMRES. :class:`_FrozenShiftedSystem` does the same on a support that has stopped growing, with its stored matrix.
"""

import numpy as np
from mpi4py import MPI

from impurityModel.ed import basis_transcription, config
from impurityModel.ed.basis_transcription import (
    build_sparse_matrix,
    iter_local_operator_images,
)
from impurityModel.ed.BiCGSTAB import block_bicgstab
from impurityModel.ed.gf_primitives import (
    FrozenColumnMatvec,
    block_to_local_dense,
    boundary_residual,
    local_dense_to_block,
)
from impurityModel.ed.GMRES import block_gmres
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.memory_estimate import MATRIX_BATCH_ELEMENT_BYTES, stored_columns_bytes
from impurityModel.ed.mpi_comm import matvec_column_chunk_width

# --- Shifted linear solves (RIXS R1 chain) -------------------------
# The tunable parameters (atol, iteration bound, restarts, the GMRES fallback's restart
# lengths) are declared in `ed/config.py` and read at call time -- an import-time constant
# cannot be set by a caller that has already imported this module (which silently voided a
# slicing test once).


# A restart must shrink the reported residual by at least this factor to earn the next one, so
# a genuinely stuck point stops early and is reported rather than looping.
_GF_BICGSTAB_RESTART_PROGRESS = 0.5
#: Test seam, not a user knob: the per-frequency (BiCGSTAB, RIXS R1) closure freeze is always on. A test turns it
#: off here (``test/support/gf_switches.py``) to exercise the plain path it replaces.
_BICGSTAB_CLOSURE_FREEZE = True
#: Restarts granted to a non-converged BiCGSTAB point (the current iterate warm-starts each) before the GMRES fallback.
_GF_BICGSTAB_RESTARTS = 10
#: Restart cycles GMRES gets before the point is reported as unconverged.
_GF_GMRES_MAX_RESTARTS = 25


#: Local determinants whose ``H`` images estimate the frozen CSR's fan-out for the memory check.
_CSR_FANOUT_SAMPLE = 256


def _frozen_matrix_need(n_local, fanout, n_global, n_ranks, width, work_blocks):
    """Upper bound on the bytes this rank needs for solves with the frozen ``P H P``.

    The matrix (:func:`~impurityModel.ed.memory_estimate.stored_columns_bytes` of ``n_local * fanout`` elements), and on
    top of it the larger of the two phases that follow each other:
    the build's batch transient, or the solver's working set -- ``work_blocks`` dense blocks
    (:func:`_bicgstab_work_blocks`) and, on more than one rank, the graph exchange's send, receive and self buffers.
    Those are row-sized, not element-sized: up to every other rank's rows go out (``n_global -
    n_local``) and ``n_local`` rows come back from each other rank, ``w_c`` columns at a time, and
    ``w_c`` is at least one column whatever ``GS_MATVEC_EXCHANGE_BYTES`` says
    (``mpi_comm.matvec_column_chunk_width``). On SrMnO3's 4-rank colours that is ~0.45 GiB, more
    than the matrix's row pointer the column blocks removed.
    """
    elements = n_local * fanout
    matrix = stored_columns_bytes(n_local, elements)
    batch = min(basis_transcription._SPARSE_BUILD_BATCH, elements) * MATRIX_BATCH_ELEMENT_BYTES
    working = work_blocks * 16 * n_local * width
    if n_ranks > 1:
        send_rows = max(n_global - n_local, 0)
        recv_rows = n_local * (n_ranks - 1)
        w_c = matvec_column_chunk_width(max(send_rows, recv_rows), width, config.GS_MATVEC_EXCHANGE_BYTES.get())
        working += 16 * w_c * (send_rows + recv_rows + n_local)
    return matrix + max(batch, working)


def mean_fanout(basis, hOp):
    """How many determinants ``hOp`` reaches from one of ``basis`` on average: an upper bound on the elements of a
    column of ``P H P``. From a strided sample of every rank's determinants (not its first ones: those share the
    occupation of their leading orbitals). Replicated; **collective** on a distributed basis, whose ranks may be empty.
    """
    n_local = len(basis.local_basis)
    positions = ()
    if n_local:
        positions = np.unique(np.linspace(0, n_local - 1, min(_CSR_FANOUT_SAMPLE, n_local)).astype(np.int64))
    counts = np.zeros(2, dtype=np.int64)
    for image in iter_local_operator_images(basis, hOp, 0, indices=positions):
        counts += (len(image), 1)
    if basis.is_distributed:
        basis.comm.Allreduce(MPI.IN_PLACE, counts, op=MPI.SUM)
    return float(counts[0]) / max(int(counts[1]), 1)


def _frozen_matrix_fits(frozen_basis, hOp, width, work_blocks):
    """Whether the ``P H P`` matrix of ``frozen_basis`` and a solve with a block ``width`` wide on it
    (:func:`_frozen_matrix_need`) fit in the memory that is left (``frozen_basis.memory_limit``; without one it always
    fits). Replicated; **collective** when there is a limit."""
    memory = frozen_basis.memory_limit
    if memory is None:
        return True
    comm = frozen_basis.comm if frozen_basis.is_distributed else None
    n_ranks = 1 if comm is None else comm.size
    n_local, fanout = len(frozen_basis.local_basis), mean_fanout(frozen_basis, hOp)
    return memory.fits(comm, _frozen_matrix_need(n_local, fanout, frozen_basis.size, n_ranks, width, work_blocks))


def solve_shifted_block(A_op, x0, rhs, basis, slaterWeightMin, atol, rtol=0.0, max_iter=None, info=None):
    r"""Restart-while-progressing BiCGSTAB, escalated to ``block_gmres`` on stagnation.

    Shared by the per-frequency resolvent solves (the RIXS R1 fallback in ``rixs._rixs_map_flat``): runs up to
    ``1 + _GF_BICGSTAB_RESTARTS`` :func:`~impurityModel.ed.BiCGSTAB.block_bicgstab` attempts, restarting with the
    current iterate as long as each attempt still makes at least ``_GF_BICGSTAB_RESTART_PROGRESS`` progress over the
    previous residual (each restart re-deflates ``Y - A x0`` and picks a fresh shadow residual,
    which is what cures near-pole stagnation -- a plain re-solve from the same iterate would not).
    If still unconverged after the restarts, escalates to :func:`~impurityModel.ed.GMRES.block_gmres`,
    warm-started from BiCGSTAB's last iterate, before that iterate can poison a warm-start chain
    downstream.

    Every field of ``info`` derives from allreduce'd norms (``block_bicgstab``/``block_gmres`` are
    collective), so this restart loop is collective-consistent: every rank takes the same branch.

    Parameters
    ----------
    A_op, x0, rhs, basis, slaterWeightMin, atol
        Forwarded to ``block_bicgstab``/``block_gmres`` (``x0`` is the warm start; ``rhs`` is
        the right-hand side block, ``y`` in their signature). ``x0``/``rhs`` are
        ``ManyBodyState`` on the sparse path; the restart loop below carries the same
        block ``X`` through every attempt (and into the GMRES escalation) with no
        list round trip in between.
    rtol : float, optional
        BiCGSTAB-only relative tolerance floor (some callers pin the RIXS R1 solve to one
        additionally); 0 (default) omits it and uses ``block_bicgstab``'s own default.
    max_iter : int, optional
        BiCGSTAB-only per-attempt iteration bound; ``None`` uses ``block_bicgstab``'s default.
    info : dict, optional
        Filled (created if not supplied) with ``converged``, ``rel_residual`` (both as reported
        by whichever solver ran last), cumulative ``iterations`` across every attempt and any
        GMRES escalation, ``gmres_used`` and ``gmres_iterations``.

    Returns
    -------
    ManyBodyState
        The solution block.
    """
    if info is None:
        info = {}
    bicgstab_kwargs = {"atol": atol, "info": info}
    if rtol:
        bicgstab_kwargs["rtol"] = rtol
    if max_iter is not None:
        bicgstab_kwargs["max_iter"] = max_iter

    iterations = 0
    X = x0
    prev_residual = np.inf
    for _attempt in range(1 + _GF_BICGSTAB_RESTARTS):
        X = block_bicgstab(A_op, X, rhs, basis, slaterWeightMin, **bicgstab_kwargs)
        iterations += info["iterations"]
        if info["converged"] or info["rel_residual"] > _GF_BICGSTAB_RESTART_PROGRESS * prev_residual:
            break
        prev_residual = info["rel_residual"]

    gmres_used = False
    gmres_iterations = 0
    if not info["converged"]:
        X = block_gmres(
            A_op,
            X,
            rhs,
            basis,
            slaterWeightMin,
            atol=atol,
            restart=config.GF_GMRES_RESTART.get(),
            max_restarts=_GF_GMRES_MAX_RESTARTS,
            info=info,
        )
        iterations += info["iterations"]
        gmres_used = True
        gmres_iterations = info["iterations"]

    info["iterations"] = iterations
    info["gmres_used"] = gmres_used
    info["gmres_iterations"] = gmres_iterations
    return X


class _ShiftedFrozenOperator:
    """``z - P H P`` on a frozen basis's local rows: what ``block_bicgstab``/``block_gmres`` take as an
    array operator with its own distributed matvec (``BiCGSTAB._make_matmat``)."""

    def __init__(self, z, matvec):
        self.z = complex(z)
        self._matvec = matvec

    def matmat(self, V):
        V = np.asarray(V)
        return self.z * V - self._matvec.apply(V)


class _FrozenShiftedSystem:
    r"""The per-frequency resolvent ``(z - P H P) X = Y`` on a frozen support ``P``, for every remaining
    shift of one right-hand side.

    The BiCGSTAB drivers (the RIXS R1 fallback) solve one point at a time
    on a sparse basis rebuilt per point, so every BiCGSTAB matvec applies ``H`` to every row of the
    support. Their right-hand side is the same for every shift of a unit, so once a point's solve
    admits no new determinant (or the cap freezes it), the support is the one the next points will
    reach too, and the frozen ``P H P`` -- built once, the CSR the Lanczos fallback uses -- serves them
    at one SpMV per matvec. Each solution is checked against the full ``H`` by :meth:`boundary`, the
    rows the sparse solve would have admitted; the caller falls back to the sparse solve when that is
    not below its tolerance, so a support the next shift outgrows is caught, not assumed away.

    Collective on ``frozen_basis.comm`` (construction, :meth:`solve`, :meth:`gram`, :meth:`boundary`).
    """

    def __init__(self, frozen_basis, hOp, seeds, n_cols):
        self.basis = frozen_basis
        self.n_cols = int(n_cols)
        self.size = int(frozen_basis.size)
        self.comm = frozen_basis.comm
        self.matvec = FrozenColumnMatvec(build_sparse_matrix(frozen_basis, hOp), self.comm, self.n_cols)
        self.seeds = block_to_local_dense(frozen_basis, ManyBodyState.from_states(list(seeds)), self.n_cols)
        norms2 = np.sum(np.abs(self.seeds) ** 2, axis=0)
        if self.comm is not None:
            self.comm.Allreduce(MPI.IN_PLACE, norms2, op=MPI.SUM)
            # Rank 0's bits everywhere: :meth:`boundary` divides the (broadcast) leak by these, and the verdict
            # on the ratio picks the next collectives, which an Allreduce does not promise to keep identical.
            if self.comm.size > 1:
                self.comm.Bcast(norms2, root=0)
        self.seed_norms = np.sqrt(norms2)

    def to_dense(self, states):
        return block_to_local_dense(self.basis, ManyBodyState.from_states(list(states)), self.n_cols)

    def to_block(self, dense):
        return local_dense_to_block(self.basis, dense)

    def solve(self, z, x0, atol, max_iter, info, rtol=0.0):
        """``X`` (local dense rows) with ``(z - P H P) X = Y``; ``info`` as :func:`solve_shifted_block`'s.
        Bounded like the sparse path, which stops at ``iterations * rank >= |support|`` with ``rank`` the
        deflated rank of the initial residual -- at least 1, so ``|P|`` iterations at most."""
        bound = self.size + 1
        bound = bound if max_iter is None else min(bound, int(max_iter))
        with self.matvec.session():
            return solve_shifted_block(
                _ShiftedFrozenOperator(z, self.matvec),
                x0,
                self.seeds,
                self.basis,
                0.0,
                atol,
                rtol=rtol,
                max_iter=bound,
                info=info,
            )

    def gram(self, X):
        """``G[i, j] = <seed_i | X_j>``, summed over the ranks."""
        gram = np.ascontiguousarray(self.seeds.conj().T @ X)
        if self.comm is not None:
            self.comm.Allreduce(MPI.IN_PLACE, gram, op=MPI.SUM)
        return gram

    def boundary(self, A_op, X_block, slaterWeightMin):
        """Per column, ``||(1 - P) A X||`` relative to ``||Y||``, over the rows the sparse solve would have
        admitted. That solve runs on the normalized system (unit right-hand-side columns), so its
        ``slaterWeightMin`` is relative to ``||Y||``, and so is the cut here: an absolute cut is lax for
        small seeds and strict for large ones (measured: seeds scaled by 1e-3 and 1e3 froze 0 and 9 of
        the same points)."""
        if hasattr(A_op, "set_restrictions"):
            A_op.set_restrictions(self.basis.restrictions)
        if hasattr(A_op, "set_weighted_restrictions"):
            A_op.set_weighted_restrictions(self.basis.weighted_restrictions)
        cutoff = slaterWeightMin * float(np.max(self.seed_norms)) if len(self.seed_norms) else 0.0
        b = boundary_residual(A_op, X_block, self.basis, self.n_cols, cutoff, self.comm)
        return b / np.maximum(self.seed_norms, np.finfo(float).tiny)


def _bicgstab_work_blocks():
    """Dense ``(n_local, width)`` blocks a frozen solve holds: BiCGSTAB's iterates and the restart
    loop's copies (measured 14.1), or, on a GMRES escalation, its Krylov basis of ``GF_GMRES_RESTART``
    blocks plus its own (measured 49.3 at the default 40)."""
    return max(15, config.GF_GMRES_RESTART.get() + 10)


def _freeze_bicgstab_support(tmp_basis, hOp, seeds, n_cols, verbose):
    """Collective: a :class:`_FrozenShiftedSystem` on ``tmp_basis``'s current support, or ``None`` when the
    frozen matrix would not fit its budget or the exchange cannot run it.

    ``tmp_basis`` is cleared either way: the next point either solves frozen or rebuilds it, so its
    copy of the support is dropped before the matrix is sized (and is not held next to the frozen
    basis's)."""
    comm = tmp_basis.comm
    frozen_basis = tmp_basis.clone_from_keys(tmp_basis._keys)
    tmp_basis.clear()
    fits = _frozen_matrix_fits(frozen_basis, hOp, width=n_cols, work_blocks=_bicgstab_work_blocks())
    if verbose and (comm is None or comm.rank == 0):
        verdict = "fits" if fits else "would not fit; the solves stay sparse"
        print(
            f"BiCGSTAB support stalled at {frozen_basis.size:,} determinants: the P H P matrix {verdict}.", flush=True
        )
    if not fits:
        return None
    return _FrozenShiftedSystem(frozen_basis, hOp, seeds, n_cols)
