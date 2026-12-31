"""What a basis of some size is expected to need, in bytes per rank: the prices behind the automatic caps.

The prices per determinant are calibrated against the resident memory of the stored workloads (NiO, SrMnO3).

Two per-rank scaling regimes matter (see ``doc/architecture_overview.md``):

* the sparse (hash-distributed) kernels hold ``~n_dets / ranks`` determinants per
  rank, so per-rank memory shrinks with the communicator size;
* the projected matrix of an eigensolve is whole on every rank, and so are the buffers of a product
  with the stored matrix up to a bound (``GS_MATVEC_EXCHANGE_BYTES``).

What memory there is, and what the ranks hold of it, is measured in :mod:`~impurityModel.ed.node_memory`; which cap
follows from both is decided in :mod:`~impurityModel.ed.cap_policy`. This module only predicts: it prints nothing and
involves no other rank. What a prediction misses is caught by those measurements while a basis grows.
"""

import math
from dataclasses import dataclass
from math import ceil

from impurityModel.ed import config
from impurityModel.ed.mpi_comm import matvec_column_chunk_width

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


@dataclass(frozen=True)
class GsConnectivity:
    """What the ground-state memory model needs to know about the operator.

    ``nnz_per_state`` is the mean number of distinct rows ``H|d>`` reaches, an upper bound on the stored
    elements per determinant at any basis size (restriction and truncation only remove rows).
    ``selection_fanout`` is the de-duplicated rows of one block ``H|psi_ref>`` over the whole probe, per
    determinant: the quantity a selection round's candidate arrays scale with. ``window_states`` is the
    degeneracy of the lowest level of ``H`` on the seed: how many states the window solve holds at least
    (0: not counted, which prices the window phase off). ``seed_fanout`` is how many determinants the largest
    Green's-function unit starts from, per determinant of the ground state, and ``seed_width`` the columns of the widest
    one (0: not known). ``measured`` is False for :meth:`unmeasured`, which carries the constants measured on SrMnO3.
    """

    nnz_per_state: float
    selection_fanout: float
    probe_dets: int = 0
    seed_dets: int = 0
    seconds: float = 0.0
    measured: bool = True
    window_states: int = 0
    seed_fanout: float = 0.0
    seed_width: int = 0

    @classmethod
    def unmeasured(cls):
        """The SrMnO3 constants, for callers with no operator to measure."""
        return cls(_UNMEASURED_NNZ_PER_STATE, _UNMEASURED_SELECTION_FANOUT, measured=False)

    def describe(self):
        """One line for the memory-budget log."""
        if not self.measured:
            return (
                f"UNMEASURED (SrMnO3 constants): raw connectivity {self.nnz_per_state:g} rows/det, "
                f"selection fan-out {self.selection_fanout:g}; no operator was given to measure"
            )
        return (
            f"measured on this model: raw connectivity {self.nnz_per_state:.1f} rows/det, selection fan-out "
            f"{self.selection_fanout:.1f}, {self.window_states} state{'' if self.window_states == 1 else 's'} "
            "in the lowest level "
            f"(probe {self.probe_dets:,} dets from a {self.seed_dets:,}-det seed, {self.seconds:.1f} s)"
        )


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
