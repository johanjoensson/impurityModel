"""
Memory sizing helpers for choosing ``truncation_threshold``.

``truncation_threshold`` caps the *global* number of Slater determinants in a
:class:`~impurityModel.ed.manybody_basis.Basis`. This module turns that count into
predicted per-rank peak memory (and back), so drivers can pick a threshold that fits
in RAM instead of guessing.

The prices per determinant are calibrated against the resident memory of the stored workloads (NiO, SrMnO3).

Layering: this module sits at the bottom of the stack (numpy/mpi4py/os only) so both
the basis layer and the solver drivers may import it.

Two per-rank scaling regimes matter (see ``doc/architecture_overview.md``):

* the sparse (hash-distributed) kernels hold ``~n_dets / ranks`` determinants per
  rank, so per-rank memory shrinks with the communicator size;
* the projected matrix of an eigensolve is whole on every rank, and so are the buffers of a product
  with the stored matrix up to a bound (``GS_MATVEC_EXCHANGE_BYTES``).

Only the ground state is sized beforehand. A Green's-function unit grows until it has converged or the memory is
used up (``gf_primitives.SupportDecisions``); a price is put on it only to choose how many units run side by side
(``gf_recurrence.unit_need_bytes``).

What memory there is, and what the ranks hold of it, is measured in :mod:`~impurityModel.ed.node_memory`; this module
only predicts. What a prediction misses is caught by those measurements while a basis grows.
"""

import math
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from math import ceil

from mpi4py import MPI

from impurityModel.ed import config
from impurityModel.ed.node_memory import (
    MemoryLimit,
    current_rss_bytes,
    peak_rss_bytes,
    reset_peak_rss,
    settle_memory_limit,
)

_COMPLEX_BYTES = 16

#: Neighbours per rank the ``graph`` matvec exchange is sized for when the real coupling graph
#: is not in hand (the estimator runs before any Hamiltonian exists). A *measured* input, like
#: ``nnz_per_state``: the maximum source count over ranks on the SrMnO3 double-counting
#: workload at 256 ranks (mean ~28, ``doc/plans/dc_smo_memory.md`` round 5). ``routing_hash``
#: is linear in the occupied orbitals, so the degree is set by the operator's term set, not the
#: basis size, and saturates at ``ranks - 1`` on small communicators. The ``matvec_exchange``
#: trace note reports the real degree of every run; replace this when a workload measures larger.
_MATVEC_EXCHANGE_DEGREE_DEFAULT = 37
#: The most a stored element of a matrix takes (``DistributedSparseMatrix``): its row, the number of its value, and
#: where a product reads the vector for it, 4 B each. A matrix with at most 65,536 different values takes 2 B less, one
#: whose rows are all in its basis 4 B less.
MATRIX_ELEMENT_BYTES = 12
#: What it takes for every column: the diagonal element and where the others begin.
_MATRIX_COLUMN_BYTES = 32
#: What an element takes while a batch of them is built: the determinant and its place, looked up on its owner.
MATRIX_BATCH_ELEMENT_BYTES = 160
#: How many are built at once (30-50 MiB of transient).
MATRIX_BATCH_ELEMENTS = 1 << 19
# Default candidate fan-out per basis determinant during a CIPSI selection round
# (`CIPSISolver.determine_new_Dj`'s `H|psi_ref>` block) -- a *different*, larger quantity than
# `nnz_per_state` above: this is the raw H-connectivity a selection round explores, before the
# pruning that produces the smaller, *stored* nnz. Measured directly on the SrMnO3 workload this
# term exists for (`doc/plans/dc_smo_memory.md`): H applied to single determinants gives a mean raw
# fan-out of 41.1 rows/determinant (max 47); the CIPSI cycles' own `H·psi_ref` row counts ranged
# 16-35 rows/determinant early in the expansion (partial-overlap effects shrink it below the raw
# figure as the basis grows). 40 sits at the conservative (raw-connectivity) end on purpose --
# this term exists because the model was 15-23x *too optimistic* once, and the fix must not
# repeat that in the opposite corner case.
_UNMEASURED_SELECTION_FANOUT = 40
#: Stored Hamiltonian elements per determinant assumed when nothing was measured: a round figure
#: above SrMnO3's measured 6.4 (and raw connectivity 41). Replaced by
#: :func:`impurityModel.ed.gs_connectivity.measure_gs_connectivity` wherever an operator exists.
_UNMEASURED_NNZ_PER_STATE = 100
#: What a CIPSI selection round holds for every determinant it reaches and every reference state it scores at once
#: (``cipsi_solver._STATES_AT_ONCE``, :data:`_SELECTION_STATES`): couplings, energies, the scores before and after.
_SELECTION_BYTES_PER_PAIR = 50
_SELECTION_STATES = 4
#: Putting the columns of a matrix in order holds them twice, and while they are built a batch of elements takes this
#: much each on top. Measured on NiO and SrMnO3 from 4,000 to 100,000 determinants: 140 to 390 and 420 to 2,300 B per
#: determinant in all, of 10 and 15 to 27 elements.
_MATRIX_BUILD_FACTOR = 2
_GS_BATCH_ELEMENT_BYTES = 40

#: Certify every sector solve (:mod:`impurityModel.ed.sector_solver`): split the seed by the hard
#: symmetry labels ``H`` conserves, expand every symmetry class inside the seed window, keep the lowest.
#: A single expansion from the seed's lowest state never leaves that state's class, and on bath-fitted
#: impurities that class is routinely the wrong one (NiO 10-bath: every d5-d9 sector converged on an
#: excited level, up to 0.17 high). False restores the single expansion. Read here (it prices the
#: ranking cap) and by :mod:`impurityModel.ed.groundstate`. Tests patch it.
SECTOR_CERTIFY = True


@dataclass(frozen=True)
class CapPolicy:
    """The determinant caps of one calculation, and whether memory may lower them.

    Resolved once per driver (:func:`resolve_cap_policy`) and passed down unchanged, so every
    solve below knows not just *how large* its basis may grow but *who decided*: a cap the
    user set is final, while a cap derived from memory (``auto``) or no cap at all
    (``unlimited``) may be held lower at run time by the memory limit.

    Attributes
    ----------
    gs : int, float or None
        Ground-state determinant cap. ``None`` means auto and not yet resolved; ``inf`` means
        uncapped.
    gf : int or float
        Cap on every Green's-function unit basis: ``inf``, unless the user has set one. Nothing is sized for it
        beforehand: a unit grows until it has converged or the memory is used up.
    from_memory : bool
        ``False`` only for a finite cap the user set. Everything else -- auto, and
        ``unlimited`` -- lets the memory limit hold a basis below its cap.
    memory : MemoryLimit or None
        The limit the cap was sized to (:func:`resolve_cap_policy`), which the solves under this policy check
        themselves against (:meth:`watch`), so that the cap and the checks go by one and the same memory. ``None``
        until resolved. Not compared.
    """

    gs: object = None
    gf: float = float("inf")
    from_memory: bool = True
    memory: MemoryLimit | None = field(default=None, compare=False)

    @classmethod
    def coerce(cls, value):
        """A ``CapPolicy`` from a legacy ``truncation_threshold`` value (or one passed through).

        ``None`` is auto, ``inf`` is unlimited, and a finite number is a cap the user set.
        """
        if isinstance(value, CapPolicy):
            return value
        if value is None:
            return cls()
        if isinstance(value, bool) or (isinstance(value, float) and math.isnan(value)) or value < 1:
            raise ValueError(f"a determinant cap must be None, inf or a positive number, got {value!r}")
        if not value < float("inf"):
            return cls(gs=value, gf=value, from_memory=True)
        return cls(gs=value, gf=value, from_memory=False)

    @property
    def source(self):
        """``"user"``, ``"unlimited"`` or ``"auto"``, for log lines."""
        if not self.from_memory:
            return "user"
        if self.gs is not None and not self.gs < float("inf"):
            return "unlimited"
        return "auto"

    def watch(self, comm):
        """The :class:`~impurityModel.ed.node_memory.MemoryLimit` a solve under this policy checks itself against as
        its basis grows; ``None`` when the checks are switched off. Only a warning when the user has set the cap.

        **Collective on** ``comm``: a policy whose cap was never resolved (a plain number passed down) has no limit
        yet, and one is settled here."""
        memory = settle_memory_limit(comm) if self.memory is None else self.memory
        return replace(memory, enforced=self.from_memory) if memory.watched else None


class CapLedger:
    """The automatic determinant cap that a call settled on, for its caller: ``resolved``, or ``None`` where the user
    set the cap.

    It is a record and limits nothing: every call sizes its own cap to the memory that is free when it starts. A
    ``ceiling``, the cap of an earlier call, is accepted from callers that pass one and has no effect.
    """

    def __init__(self, ceiling=None):
        self.resolved = None


#: The words a user may write for ``truncation_threshold`` besides a positive integer.
CAP_AUTO_WORDS = ("auto",)
CAP_UNLIMITED_WORDS = ("unlimited", "inf", "none")


def parse_truncation_threshold(value):
    """A user-written ``truncation_threshold`` as the solver takes it: ``None``, ``inf`` or an ``int``.

    One vocabulary for every front-end (CLI, TOML input, RSPt solver line):

    * ``auto`` (or ``None``) -- sized from available memory for the ground state, none for the Green's functions;
    * ``unlimited`` (aliases ``inf``, and ``none`` for older TOML inputs) -- no cap; the memory limit still stops
      growth before an OOM kill;
    * a positive integer, also written ``2e6`` or ``2_000_000`` -- the cap, final.

    Raises ``ValueError`` on anything else, including ``0``, negatives and non-integers.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"truncation_threshold must be 'auto', 'unlimited' or a positive integer, got {value!r}")
    if isinstance(value, str):
        text = value.strip().lower()
        if text in CAP_AUTO_WORDS:
            return None
        if text in CAP_UNLIMITED_WORDS:
            return float("inf")
        try:
            value = float(text.replace("_", ""))
        except ValueError:
            raise ValueError(
                f"truncation_threshold must be 'auto', 'unlimited' or a positive integer, got {value!r}"
            ) from None
    number = float(value)
    if math.isnan(number) or number < 1:  # NaN, -inf, 0 and negatives
        raise ValueError(f"truncation_threshold must be 'auto', 'unlimited' or a positive integer, got {value!r}")
    if number == float("inf"):
        return float("inf")
    if number != int(number):
        raise ValueError(f"truncation_threshold must be a positive integer, got {value!r}")
    return int(number)


def cap_value(value):
    """The ground-state cap a legacy ``truncation_threshold`` or a :class:`CapPolicy` stands for."""
    return value.gs if isinstance(value, CapPolicy) else value


def basis_bytes_per_determinant(n_spin_orbitals):
    """Bytes a rank needs for each determinant it adds to a basis: three copies of its words while they are sorted in,
    and an index. One copy stays (measured with 600,000 determinants of 44 and of 120 spin-orbitals: 40 and 65 B)."""
    return 16 + 24 * ceil(n_spin_orbitals / 64)


#: ``|K_local|`` as a multiple of ``|P_local|`` before the unit has measured it (the NiO estimate: 2.3-2.5).
K_OVER_P_ESTIMATE = 2.5
#: Bytes per K row: the determinant, its place in the index, the ``K -> P`` map and slack.
_K_ROW_BYTES = 36


def stored_columns_bytes(n_columns, n_elements):
    """Upper bound on what the stored columns of a matrix take."""
    return n_columns * _MATRIX_COLUMN_BYTES + n_elements * MATRIX_ELEMENT_BYTES


def _most_neighbours(ranks):
    """How many ranks one rank exchanges rows with in a product. The orbital hash reaches all (240 of 240 measured), the
    nibble hash few of many."""
    others = max(ranks - 1, 0)
    return others if config.ROUTING_HASH.get() == "orbital" else min(others, _MATVEC_EXCHANGE_DEGREE_DEFAULT)


def matrix_need_bytes(n_p_local, n_k_local, fanout, n_global_k, n_ranks, width):
    """Upper bound on the bytes a rank needs for the discovered-key matrix and the recurrence on it: the
    columns of ``P_local`` over the rows of ``K``, the ``K`` store, the dense blocks (``q``, ``q_prev``, the
    next block over ``P`` and the product over ``K``), the exchange buffers, the replicated K -> P table (multi-rank)
    and one ``grow`` batch."""
    # Lazily: this module is below them.
    from impurityModel.ed.mpi_comm import matvec_column_chunk_width

    elements = n_p_local * fanout
    matrix = stored_columns_bytes(n_p_local, elements) + n_k_local * _K_ROW_BYTES
    working = (3 * n_p_local + n_k_local) * width * 16
    if n_ranks > 1:
        neighbours = _most_neighbours(n_ranks)
        send_rows = min(max(n_global_k - n_k_local, 0), neighbours * ceil(n_global_k / n_ranks))
        recv_rows = n_k_local * neighbours
        w_c = matvec_column_chunk_width(max(send_rows, recv_rows), width, config.GS_MATVEC_EXCHANGE_BYTES.get())
        working += 16 * w_c * (send_rows + recv_rows + n_k_local)
    # The K -> P table of every ``rows="P"`` plan (the frozen phase, a refinement's scoring runs) is gathered whole
    # on every rank (int64 per K row of every rank). There is none where K is P.
    ptab = 8 * n_global_k if n_ranks > 1 and n_k_local > n_p_local else 0
    return matrix + working + ptab + min(MATRIX_BATCH_ELEMENTS, elements) * MATRIX_BATCH_ELEMENT_BYTES


#: Krylov depth, in blocks of two vectors, of a solve for the lowest state alone (``eigensolvers.solve_lowest``).
LOWEST_KRYLOV_BLOCKS = 24
_LOWEST_BLOCK = 2
#: The thermal window solve's shape, which the ground state's second phase is priced with. Each mirrors
#: a constant of the solve itself and a test pins the pair: ``cipsi_solver._EIGENSTATE_PAD`` (retention
#: requested beyond the states found), ``_MIN_RANDOM_COLUMNS`` (the fewest columns of a start block) and
#: ``sector_solver._MOST_COPIES`` (the most copies of a level the first start block is made for).
_WINDOW_EIGENSTATE_PAD = 10
_WINDOW_RANDOM_COLUMNS = 4
_WINDOW_COPIES = 31
#: Blocks a solve holds besides its Krylov space (:func:`krylov_bytes`): the last two blocks, the product and the
#: factorization's copies. Measured from the resident set of solves with blocks of 4 to 17, in the first sweep as after
#: a restart: 5 to 7 with the residual, which has its place in the Krylov space.
_KRYLOV_WORK_BLOCKS = 6


def gs_krylov_blocks(n_dets, block_width, num_wanted):
    """Krylov depth, in blocks, of a ground-state window solve that starts by retaining ``num_wanted`` vectors.

    ``k = ceil(num_wanted / p)`` blocks are kept over a restart, and as many again and eight more are built after them,
    bounded by what the basis can hold (``n_dets // p - 1`` blocks, since the sweep needs room for a trailing residual).
    A solve that finds more states in its window keeps this proportion (:func:`~impurityModel.ed.trlm.trlm`).

    Measured on a ground-state matrix of NiO (20,000 determinants, blocks of 4) with 22 and 122 states in the window:
    ``4 k + 20`` blocks, twice the memory, take a tenth fewer products with the matrix and more time; with ``k + 8`` the
    solve for 122 states does not converge.
    """
    p = max(1, block_width)
    k = ceil(max(1, num_wanted) / p)
    return max(k + 1, min(2 * k + 8, max(2, n_dets // p - 1)))


def fewest_krylov_blocks(k_blocks):
    """The least depth, in blocks, at which a window solve that retains ``k_blocks`` blocks is tried.

    What a solve is cut to when the memory has no room for the depth of :func:`gs_krylov_blocks`. On matrices of NiO and
    SrMnO3 with 4 to 122 states in the window it takes 30 to 47% fewer vectors and 3 to 60% more products with the
    matrix; with less, some of the solves stagnated.
    """
    return ceil(1.5 * k_blocks) + 2


def most_retained_blocks(blocks):
    """The most blocks a window solve of a depth of ``blocks`` can retain (:func:`fewest_krylov_blocks`), at least 1."""
    return max(1, 2 * (blocks - 2) // 3)


def krylov_columns_within(n_bytes, n_local, block_width):
    """The most Krylov vectors for which :func:`krylov_bytes` stays within ``n_bytes``."""
    # 2 c^2 + n_local c + (6 p n_local - n_bytes / 16) = 0
    left = n_bytes / _COMPLEX_BYTES - n_local * _KRYLOV_WORK_BLOCKS * block_width
    return int((math.sqrt(n_local**2 + 8 * left) - n_local) / 4) if left > 0 else 0


def krylov_bytes(n_local, columns, block_width):
    """Bytes a rank with ``n_local`` determinants needs for a solve that has room for ``columns`` Krylov vectors.

    Those, the blocks the solve works with (:data:`_KRYLOV_WORK_BLOCKS`), and the projected matrix with its
    eigenvectors, which every rank has whole."""
    return _COMPLEX_BYTES * (n_local * (columns + _KRYLOV_WORK_BLOCKS * block_width) + 2 * columns**2)


def gs_krylov_bytes(n_dets, n_local, block_width, num_wanted, fewest=False):
    """:func:`krylov_bytes` of a window solve on ``n_dets`` determinants that is asked for ``num_wanted`` states;
    ``fewest``: of one that has no more memory than it needs."""
    p = max(1, block_width)
    blocks = gs_krylov_blocks(n_dets, p, num_wanted)
    if fewest:
        blocks = min(blocks, fewest_krylov_blocks(ceil(max(1, num_wanted) / p)))
    return krylov_bytes(n_local, (blocks + 1) * p, p)


def resolve_gs_num_wanted():
    """The number of eigenstates the user expects of the ground state (:data:`config.GS_NUM_WANTED`), or ``None``.

    There is no default: how many states a window holds grows with the basis (44, 87 and about 105 on SrMnO3 at 20,000,
    100,000 and 950,000 determinants), and then the number found on the seed is the only one at hand.
    """
    return config.GS_NUM_WANTED.get()


def estimate_gs_peak_bytes(
    n_dets,
    n_spin_orbitals,
    ranks=1,
    nnz_per_state=_UNMEASURED_NNZ_PER_STATE,
    num_wanted=None,
    selection_fanout=_UNMEASURED_SELECTION_FANOUT,
    window_states=0,
):
    """Predicted peak bytes per rank of a ground state on ``n_dets`` determinants.

    The basis is spread over the ranks and there throughout. On top of it comes the step that takes the most: building
    the Hamiltonian matrix; the solve, which holds the matrix, its Krylov vectors (as many as the smallest depth it is
    tried with needs) and the buffers of the product with the matrix (which are chunked over the columns,
    :class:`~impurityModel.ed.mpi_comm.MatvecExchangePlan`); a selection round, which holds the states it starts from.
    There are two phases: the class expansions, whose solves look for one state, and the thermal window on the union of
    the classes. The dearer one counts.

    This is where a calculation starts from: it sets the size up to which the symmetry classes are ranked, and all
    sectors the same cap. What the steps really take is measured as the basis grows
    (:class:`~impurityModel.ed.cipsi_budget.MemoryGuard`).

    Parameters
    ----------
    n_dets : int
        Global determinant count (the ``truncation_threshold`` being considered).
    n_spin_orbitals : int
        Determinant bit width.
    ranks : int
        MPI ranks sharing the basis.
    nnz_per_state, selection_fanout : float
        Stored elements per determinant, and the determinants a selection round reaches per determinant of the basis,
        before anything is discarded (:class:`~impurityModel.ed.gs_connectivity.GsConnectivity` measures both).
    num_wanted : int, optional
        States the window is expected to hold, if the user has said so.
    window_states : int
        States of the seed's lowest level (:class:`~impurityModel.ed.gs_connectivity.GsConnectivity`): the window holds
        them all, and its start block has one column more. ``0`` and no ``num_wanted`` prices the class expansions
        alone.

    Returns
    -------
    int
        Predicted per-rank peak bytes.
    """
    local = ceil(n_dets / max(1, ranks))
    basis = local * basis_bytes_per_determinant(n_spin_orbitals)
    elements = local * nnz_per_state
    matrix = stored_columns_bytes(local, elements)
    degree = _most_neighbours(ranks)

    def phase(width, vectors, states):
        product = local * width * _COMPLEX_BYTES
        exchange = 2 * min(config.GS_MATVEC_EXCHANGE_BYTES.get(), degree * product)
        selection = local * selection_fanout * min(states, _SELECTION_STATES) * _SELECTION_BYTES_PER_PAIR
        return basis + max(
            _MATRIX_BUILD_FACTOR * matrix + min(MATRIX_BATCH_ELEMENTS, elements) * _GS_BATCH_ELEMENT_BYTES,
            matrix + product + exchange + vectors,
            selection + local * states * _COMPLEX_BYTES,
        )

    lowest_columns = _LOWEST_BLOCK * (LOWEST_KRYLOV_BLOCKS + 1)
    classes = phase(_LOWEST_BLOCK, krylov_bytes(local, lowest_columns, _LOWEST_BLOCK), 1)
    states = max(num_wanted or 0, window_states)
    if states <= 0:
        return classes
    width = max(_WINDOW_RANDOM_COLUMNS, min(window_states, _WINDOW_COPIES) + 1)
    vectors = gs_krylov_bytes(n_dets, local, width, states + _WINDOW_EIGENSTATE_PAD, fewest=True)
    return max(classes, phase(width, vectors, states))


def estimate_seeds_bytes(n_dets, n_spin_orbitals, ranks, connectivity):
    """Predicted bytes per rank of the largest Green's-function unit before it grows, on all ranks together, after a
    ground state on ``n_dets`` determinants; 0 when ``connectivity`` does not know the units.

    A unit starts from the determinants that its operators reach from a state, and none of them can be left out. The
    price is the matrix on them (:func:`matrix_need_bytes`) beside the ground state: the least that the ground state has
    to leave room for. Growing, and the frontier it needs, is not priced. A unit gains from it only when the ground
    state has converged, and then there is memory left; at a cap that binds, the self-energy is as wrong as the ground
    state is, however far the units grow (measured on a cubic d shell, units of 1, 2 and 4 times their seeds).
    """
    if not connectivity.seed_fanout:
        return 0
    ranks = max(1, ranks)
    held = ceil(n_dets / ranks) * (
        basis_bytes_per_determinant(n_spin_orbitals) + connectivity.window_states * _COMPLEX_BYTES
    )
    n_p = ceil(connectivity.seed_fanout * n_dets / ranks)
    return held + matrix_need_bytes(n_p, n_p, connectivity.nnz_per_state, n_p * ranks, ranks, connectivity.seed_width)


def _connectivity_or_unmeasured(connectivity):
    """``connectivity``, or the unmeasured SrMnO3 constants when the caller had no operator to measure."""
    if connectivity is not None:
        return connectivity
    from impurityModel.ed.gs_connectivity import GsConnectivity

    return GsConnectivity.unmeasured()


def _connectivity_inputs(connectivity, nnz_per_state=None):
    """``(nnz_per_state, selection_fanout, window_states)`` for :func:`estimate_gs_peak_bytes`.

    An explicit ``nnz_per_state`` wins.
    """
    nnz = connectivity.nnz_per_state if nnz_per_state is None else nnz_per_state
    return nnz, connectivity.selection_fanout, connectivity.window_states


def log_memory_budget(
    truncation_threshold,
    n_spin_orbitals,
    comm=None,
    nnz_per_state=None,
    verbose=True,
    label="",
    gs_num_wanted=None,
    warn_if_over=True,
    connectivity=None,
    memory=None,
):
    """Predict the ground-state peak for a cap, print it on rank 0, warn if it will not fit.

    .. warning:: **Collective on** ``comm`` (without ``memory`` it asks what is free now).
       Call it unconditionally on every rank; only the printing is gated on
       ``verbose``/rank 0, so per-rank verbosity flags are safe.

    Ground state only: nothing is sized for the Green's-function units, which grow until they have converged or the
    memory is used up.

    Parameters
    ----------
    truncation_threshold : int or float
        The ground-state cap (``inf`` reports "uncapped" and only the availability figure).
    n_spin_orbitals : int
        Determinant bit width.
    comm : MPI communicator, optional
    gs_num_wanted : int, optional
        States the window is expected to hold; ``None`` reads :func:`resolve_gs_num_wanted`, as the sizing itself does.
    nnz_per_state : float, optional
        Stored Hamiltonian elements per basis state; ``None`` takes ``connectivity``'s.
    connectivity : GsConnectivity, optional
        The measured workload inputs (:mod:`impurityModel.ed.gs_connectivity`); ``None`` is the
        unmeasured SrMnO3 constants, and the log line says so.
    verbose : bool
        Gate for the rank-0 print (may safely differ across ranks).
    label : str
        Prefix for the log lines (e.g. the cluster name).
    warn_if_over : bool
        Print (at any verbosity) when the predicted peak exceeds the memory available -- for a
        cap the user set; an auto cap fits by construction.
    memory : MemoryLimit, optional
        The limit the cap was sized to; ``None`` settles one now.

    Returns
    -------
    dict
        ``{"available_per_rank", "gs_peak", "fits"}`` (``gs_peak`` is ``None`` when uncapped).
    """
    if gs_num_wanted is None:
        gs_num_wanted = resolve_gs_num_wanted()
    connectivity = _connectivity_or_unmeasured(connectivity)
    nnz_per_state, selection_fanout, window_states = _connectivity_inputs(connectivity, nnz_per_state)
    ranks = comm.size if comm is not None else 1
    rank = comm.rank if comm is not None else 0
    available = (settle_memory_limit(comm) if memory is None else memory).free
    uncapped = truncation_threshold is None or not (truncation_threshold < float("inf"))
    gs = None
    fits = False
    if not uncapped:
        gs = estimate_gs_peak_bytes(
            int(truncation_threshold),
            n_spin_orbitals,
            ranks,
            nnz_per_state,
            num_wanted=gs_num_wanted,
            selection_fanout=selection_fanout,
            window_states=window_states,
        )
        fits = gs <= available
    prefix = f"{label}: " if label else ""
    if verbose and rank == 0:
        if uncapped:
            print(f"{prefix}ground-state cap unlimited; {format_bytes(available)}/rank available.", flush=True)
        else:
            print(
                f"{prefix}ground-state cap {int(truncation_threshold):,}: predicted per-rank peak "
                f"{format_bytes(gs)}, {format_bytes(available)}/rank available.",
                flush=True,
            )
        if not uncapped:
            print(f"{prefix}{connectivity.describe()}.", flush=True)
    if warn_if_over and not uncapped and not fits and rank == 0:
        print(
            f"{prefix}WARNING determinant cap: the ground-state cap {int(truncation_threshold):,} is predicted to "
            f"need {format_bytes(gs)}/rank against {format_bytes(available)} available; it is kept as set. "
            "(This prediction can be far off at scale; a warning follows if too much is actually used.)",
            flush=True,
        )
    return {"available_per_rank": available, "gs_peak": gs, "fits": fits}


def _largest_fitting(fits):
    """Largest ``n >= 1`` with ``fits(n)``, for ``fits`` non-increasing in ``n``: exponential
    search then bisection. At least 1 even when nothing fits, as every cap here must be."""
    lo, hi = 1, 1024
    while fits(hi) and hi < 10**13:
        lo, hi = hi, hi * 2
    if hi >= 10**13:
        return hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def suggest_gs_truncation_threshold(
    n_spin_orbitals,
    comm=None,
    *,
    gs_num_wanted=None,
    nnz_per_state=None,
    connectivity=None,
    room=None,
):
    """Largest ground-state cap with which the ground state (:func:`estimate_gs_peak_bytes`) and the seeds of the
    Green's functions after it (:func:`estimate_seeds_bytes`) are each expected to need at most ``room``.

    ``room`` is in bytes per rank and the same on all of them (:attr:`node_memory.MemoryLimit.growth`); ``None`` takes
    what is free now, which is **collective on** ``comm``.

    Every driver gets the same cap for the same model, whether Green's functions follow or not: a double-counting search
    must find the ground state that the self-energy after it uses.

    ``gs_num_wanted`` defaults to :func:`resolve_gs_num_wanted`, which is what every driver and the double-counting
    search take, so all of them size the same ground state the same way.
    ``connectivity`` (:class:`~impurityModel.ed.gs_connectivity.GsConnectivity`) carries the two inputs
    that belong to the model: stored elements per determinant and the selection fan-out. ``None`` is
    the SrMnO3 constants, for callers with no operator.
    """
    if gs_num_wanted is None:
        gs_num_wanted = resolve_gs_num_wanted()
    connectivity = _connectivity_or_unmeasured(connectivity)
    nnz_per_state, selection_fanout, window_states = _connectivity_inputs(connectivity, nnz_per_state)
    if room is None:
        room = settle_memory_limit(comm).growth
    ranks = comm.size if comm is not None else 1
    return _largest_fitting(
        lambda n: (
            estimate_gs_peak_bytes(
                n,
                n_spin_orbitals,
                ranks,
                nnz_per_state,
                num_wanted=gs_num_wanted,
                selection_fanout=selection_fanout,
                window_states=window_states,
            )
            <= room
            and estimate_seeds_bytes(n, n_spin_orbitals, ranks, connectivity) <= room
        )
    )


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
    import sys

    if _QUIET_DEPTH[0]:
        return False
    first = note_memory_warning(kind)
    if root and (first or force):
        tail = "" if force else " (More of the same is not printed.)"
        print(message + tail, flush=True)
        print(message + tail, file=sys.__stderr__ or sys.stderr, flush=True)
    return first


def resolve_cap_policy(
    requested,
    n_spin_orbitals,
    comm=None,
    *,
    verbose=True,
    label="",
    log="always",
    connectivity=None,
    ledger=None,
):
    """Resolve a driver's ``truncation_threshold`` into a :class:`CapPolicy`, and log it.

    .. warning:: **Collective on** ``comm``: the provenance is broadcast from rank 0 and the
       memory probe is collective. Call it unconditionally on every rank.

    An auto cap is sized for the ground state (:func:`suggest_gs_truncation_threshold`), identically for every driver;
    the Green's functions get none.

    Parameters
    ----------
    requested : int, float, None or CapPolicy
        The user's value: ``None`` for auto, ``inf`` for unlimited, a number for a fixed cap.
        An already resolved :class:`CapPolicy` is only logged.
    n_spin_orbitals : int
        Determinant bit width.
    comm : MPI communicator, optional
        The communicator the solve runs on.
    verbose : bool
        Gate for the rank-0 budget print (may safely differ across ranks).
    label : str
        Prefix for the log lines.
    log : {"always", "derived", "never"}
        When to run :func:`log_memory_budget`: always, only when the cap was derived here, or
        never.
    connectivity : GsConnectivity or callable, optional
        The model's measured connectivity (:func:`~impurityModel.ed.gs_connectivity.measure_gs_connectivity`;
        a zero-argument callable is called, collectively, only if the cap is sized or logged here),
        which every driver measures on the same solver basis so that the double-counting search and the
        self-energy size the same cap. ``None`` falls back to the SrMnO3 constants and the log says so.
    ledger : CapLedger, optional
        An automatic cap resolved here is stored in ``ledger.resolved``.

    Returns
    -------
    (CapPolicy, dict or None)
        The resolved policy and :func:`log_memory_budget`'s return value (``None`` when
        nothing was logged).
    """
    reset_memory_warnings()
    policy = CapPolicy.coerce(requested)
    unresolved = policy.gs is None
    from_memory = policy.from_memory
    if comm is not None:
        unresolved, from_memory = comm.bcast((unresolved, from_memory), root=0)
    gs = policy.gs
    # One limit for sizing the cap and for the checks while the basis grows. A policy that carries one keeps it.
    settled = policy.memory is not None
    if comm is not None:
        settled = comm.bcast(settled, root=0)
    memory = policy.memory if settled else settle_memory_limit(comm)
    if callable(connectivity) and (unresolved or log == "always"):
        # Lazily, and after the broadcast above: only a cap that is sized or reported needs the model's
        # numbers, and the measurement is collective, so every rank reaches it together.
        connectivity = connectivity()
    elif callable(connectivity):
        connectivity = None
    if unresolved:
        gs = suggest_gs_truncation_threshold(n_spin_orbitals, comm=comm, connectivity=connectivity, room=memory.growth)
        if ledger is not None:
            ledger.resolved = gs
    budget = None
    if log == "always" or (log == "derived" and unresolved):
        budget = log_memory_budget(
            gs,
            n_spin_orbitals,
            comm=comm,
            verbose=verbose,
            label=label,
            warn_if_over=not from_memory,
            connectivity=connectivity,
            memory=memory,
        )
    resolved = CapPolicy(gs=gs, gf=policy.gf, from_memory=from_memory, memory=memory)
    if log != "never" and (comm is None or comm.rank == 0):
        # Whatever the verbosity: the one line that says which cap governs and who set it.
        prefix = f"{label}: " if label else ""
        print(f"{prefix}determinant cap: {describe_gs_cap(resolved)}", flush=True)
    return resolved, budget


def _ranking_sentence(policy):
    """The ranking-cap wording of the ``determinant cap:`` line; empty when certification or ranking is off."""
    if not SECTOR_CERTIFY or not math.isfinite(float(policy.gs)):
        return ""
    try:
        ranking = config.effective_ranking_cap(float(policy.gs))
    except ValueError:
        # Rank 0 alone prints this line: the malformed knob is raised on every rank at the solve itself.
        return ""
    if ranking is None:
        return ""
    return (
        f"; symmetry classes are first ranked at {ranking:,} (cap/8, at least 20,000; GS_RANKING_CAP=auto|off|N) "
        "and the ones that can still win re-solved at the full cap"
    )


def describe_gs_cap(policy):
    """The ground-state half of a :class:`CapPolicy`, in words, for the ``determinant cap:`` line."""
    ranking = _ranking_sentence(policy)
    if policy.source == "user":
        return f"GS {int(policy.gs):,} (set by you; final -- memory checks warn, never lower it){ranking}"
    if policy.source == "unlimited":
        return "GS unlimited (the memory limit may still hold a basis lower)"
    return (
        f"GS {int(policy.gs):,} (auto, sized from the free memory for the ground state and the seeds of the "
        f"Green's functions; the memory limit may hold it lower){ranking}"
    )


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
    from impurityModel.ed import solver_trace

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
    if verbose and (comm is None or comm.rank == 0):
        if record.own_peak:
            per = record.bytes_per_det(ranks)
            detail = f"+{format_bytes(record.increment)} over the {format_bytes(record.resident)} resident"
            if per:
                detail += f", {per / 1024:.1f} kB per local determinant on {record.dets:,}"
        else:
            detail = "peak not isolable on this system (cumulative VmHWM)"
        print(f"memory, {name}: peak {format_bytes(record.peak)} ({detail})", flush=True)


def _phase_reduce(a, b):
    """MAX of peak and resident, AND of ``own``: a tuple reduction for :func:`measured_phase`."""
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]))


def log_peak_vs_predicted(memory_budget, comm=None, verbose=True, label=""):
    """Print the measured per-rank peak RSS next to the predicted peaks, for re-calibration.

    .. warning:: **Collective on** ``comm`` (MAX-allreduce of the per-rank ``VmHWM``).
       Call it unconditionally on every rank; only the printing is gated on
       ``verbose``/rank 0.

    The measured figure includes the Python/import floor (~hundreds of MiB) that the
    byte model deliberately does not count; on production-size runs the determinant
    terms dominate and the comparison says how good the model is.

    Parameters
    ----------
    memory_budget : dict
        The return value of :func:`log_memory_budget` for the run being measured.
    comm : MPI communicator, optional
    verbose : bool
        Gate for the rank-0 print (may safely differ across ranks).
    label : str
        Prefix for the log line (e.g. the cluster name).

    Returns
    -------
    int
        Measured peak RSS in bytes (communicator-wide maximum).
    """
    measured = peak_rss_bytes(0)  # of the whole run
    if comm is not None and comm.size > 1:
        measured = comm.allreduce(measured, op=MPI.MAX)
    if verbose and (comm is None or comm.rank == 0):
        prefix = f"{label}: " if label else ""
        gs = (memory_budget or {}).get("gs_peak")
        predicted = "uncapped" if gs is None else f"{format_bytes(gs)} (ground state)"
        print(
            f"{prefix}measured per-rank peak RSS {format_bytes(measured)} (includes the Python/import floor); "
            f"predicted {predicted}.",
            flush=True,
        )
    return measured


def format_bytes(n):
    """Human-readable bytes (binary units)."""
    x = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if x < 1024 or unit == "TiB":
            return f"{x:.1f} {unit}"
        x /= 1024
    return f"{x:.1f} TiB"


def _main():
    """Interactive sizing probe: ``[mpiexec -n R] python -m impurityModel.ed.memory_estimate``."""
    import argparse

    parser = argparse.ArgumentParser(description="Show what memory each rank may take and the cap it allows.")
    parser.add_argument("--n-spin-orbitals", type=int, default=120, help="determinant bit width (default 120)")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None
    memory = settle_memory_limit(comm)
    if comm is None or comm.rank == 0:
        print(
            f"{format_bytes(memory.free)} free for each rank ({memory.node_ranks} on this node); "
            f"it may take {format_bytes(memory.growth)} of it"
        )
    cap = suggest_gs_truncation_threshold(args.n_spin_orbitals, comm=comm, room=memory.growth)
    log_memory_budget(cap, args.n_spin_orbitals, comm=comm, label="auto", memory=memory)


if __name__ == "__main__":
    _main()
