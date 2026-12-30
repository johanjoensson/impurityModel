"""Central registry of the environment-variable tuning knobs.

Every runtime-tunable parameter of the solver stack is declared exactly once here: its
environment-variable name, type, default, clamp and the rationale for the default. Call
sites read a knob through its :meth:`Knob.get` accessor instead of reaching into
``os.environ`` themselves, so a default lives in one place and cannot drift between the
module that consumes it and the module that models its cost (``memory_estimate`` used to
re-hardcode two of them).

Knobs are read **lazily**, on every ``get()``: a caller (or a test) may set the variable at
any point and the next read sees it.

A knob whose ``default`` is ``None`` has no static default -- the value is derived at the
call site from information only available there (available memory, communicator size). The
knob then only carries the *override*: ``get()`` returns ``None`` when the variable is unset
and the call site derives as usual.

``dump()`` renders the whole registry as a table; ``doc/configuration.md`` is generated from
it, so a new knob is documented by declaring it here.
"""

import hashlib
import os
from dataclasses import dataclass
from typing import Any, Callable

#: The matrix size below which an eigensolve is dense -- owned here, once per role (P6). ``DEFAULT_DENSE_CUTOFF`` is
#: what a user-facing entry gets when nothing is set (``SolverOptions``, the input schema, which mirrors it as a leaf
#: module -- a test holds them equal); ``GS_DENSE_CUTOFF`` is the library-level fallback of the ground-state functions
#: and of an archive that records none. They differ for historical reasons; changing either changes the bases.
DEFAULT_DENSE_CUTOFF = 500
GS_DENSE_CUTOFF = 1000

#: Largest tolerated error bar, in electrons, on the ensemble-averaged impurity occupation that the solved sectors'
#: residual PT2 energies leave (sum over members of p_s |N_s - <N>| err_s / tau). Above it the charge-sector
#: ensemble is refused (``mixed_valence``: cut at the failing member, or the winner alone, with a warning).
ENSEMBLE_WEIGHT_ERROR_MAX = 0.05

#: A charge-sector ensemble member whose weight is below this gets no Green's function: the self-energy merges
#: the other members, renormalised, and says so at every verbosity. The weight is the plan's (walk energies,
#: degeneracy ignored), the only one known before the member's Green's function would be built. A member at
#: 1e-4 (NiO 10-bath, N = 9) cost a full Green's function, ~3850 s, for a 1e-4 contribution (review PERF-MV-a).
#: The member still enters the ground-state report, ``thermal_rho`` and ``rhos``.
ENSEMBLE_GF_MIN_MEMBER_WEIGHT = 1e-3

__all__ = ["KNOBS", "Knob", "NonUniformKnobError", "assert_uniform", "dump"]


def _parse_bool(raw: str) -> bool:
    """Truthiness of an environment-variable string. Only explicit falsehoods are false."""
    return raw not in ("0", "", "false", "False")


_PARSERS: dict[str, Callable[[str], Any]] = {
    "int": int,
    "float": float,
    "bool": _parse_bool,
    "str": str,
}


@dataclass(frozen=True)
class Knob:
    """One environment-variable-backed tuning parameter.

    Parameters
    ----------
    name : str
        The environment variable, e.g. ``"APPLY_ROW_CHUNKS"``.
    kind : {"int", "float", "bool", "str"}
        How the raw string is parsed.
    default : Any
        Value when the variable is unset. ``None`` means the call site derives the value
        (the knob is an override only).
    doc : str
        What the knob tunes, and why the default is what it is.
    minimum : Any, optional
        Lower clamp applied after parsing (numeric knobs only).
    group : str
        Section heading used by :func:`dump`.
    uniform : bool
        Whether every MPI rank must read the same value (:func:`assert_uniform`). True for
        everything that can steer a collective; False only for a knob that is legitimately
        per-rank, such as a scratch path.
    """

    name: str
    kind: str
    default: Any
    doc: str
    minimum: Any = None
    group: str = "general"
    uniform: bool = True

    def get(self) -> Any:
        """The knob's current value: the parsed environment variable, else the default.

        Read lazily -- every call re-reads ``os.environ``. An empty string counts as unset
        for the non-string knobs, so ``GF_GMRES_RESTART=`` takes the default rather
        than raising.
        """
        raw = os.environ.get(self.name)
        if raw is None or (raw == "" and self.kind != "str"):
            return self.default
        value = _PARSERS[self.kind](raw)
        if self.minimum is not None and value < self.minimum:
            value = self.minimum
        return value


def _register(*knobs: Knob) -> dict[str, Knob]:
    return {knob.name: knob for knob in knobs}


#: Accepted ``SolverOptions.sigma_method`` values: the names of the estimators in
#: :mod:`impurityModel.ed.sigma_estimators`.
SIGMA_METHODS = ("dyson", "improved")


def effective_ranking_cap(cap):
    """The cap pass 1 of a certification ranks under, or ``None`` (rank at the full cap).

    ``GS_RANKING_CAP``: ``off`` (``None``), ``auto`` (``max(cap // 8, 20000)``) or a positive integer; never
    above ``cap``, and ``None`` for an infinite cap. Resolved from the cap in force, so it follows the DC
    ladder. A malformed value raises ``ValueError`` naming the knob.
    """
    import math

    setting = str(GS_RANKING_CAP.get()).strip().lower()
    if setting in ("off", "0", "none", "false") or cap is None or not math.isfinite(cap):
        return None
    if setting == "auto":
        ranking = max(int(cap) // 8, 20_000)
    else:
        try:
            ranking = int(float(setting))
        except ValueError:
            ranking = 0
        if ranking <= 0:
            raise ValueError(f"GS_RANKING_CAP must be 'auto', 'off' or a positive integer, got {setting!r}")
    ranking = min(ranking, int(cap))
    return None if ranking >= int(cap) else ranking


GF_GMRES_RESTART = Knob(
    name="GF_GMRES_RESTART",
    kind="int",
    default=40,
    minimum=1,
    group="bicgstab",
    doc="""Krylov restart length of the GMRES fallback of the RIXS shifted solves (the solver for
    points BiCGSTAB leaves unconverged: its shadow-residual recurrence stagnates near a pole,
    GMRES minimizes the residual and has no such mode). Bounds the fallback's live Krylov
    blocks, so the memory model (memory_estimate) reads the same knob.""",
)

# --- Green's function: work-unit decomposition ---------------------------------------------

APPLY_ROW_CHUNKS = Knob(
    name="APPLY_ROW_CHUNKS",
    kind="int",
    default=4,
    minimum=1,
    group="units",
    doc="""How many row chunks a sparse matvec splits its reference block into before applying `H` and
    redistributing: the block-Lanczos step's `H q` (`_lanczos_step.pxi`) and the CIPSI selection round
    (`CIPSISolver._apply_block_and_redistribute`). `1` applies the whole block at once. With `n` chunks one
    chunk's rows are applied, redistributed and accumulated in turn, so only one chunk's raw apply output,
    packed send buffer and receive buffer are alive at a time (measured on SrMnO3: the one-shot selection
    round holds 6x the owned candidate block, 243 MiB vs 673 at 4 chunks; `doc/plans/dc_smo_memory.md`,
    round 6). The result is exact up to floating-point summation order -- the same class of difference a
    change of MPI rank count makes. The memory model prices the saving (`memory_estimate._gf_chunk_divisor`),
    so changing this changes every cap derived from it. Ignored when the matvec has no redistribute to
    bound (serial). Costs `n` operator walks over the rows in total, not `n` times the work.""",
)


ROUTING_HASH = Knob(
    name="IMPURITYMODEL_ROUTING_HASH",
    kind="str",
    default="nibble",
    group="groundstate",
    doc="""Which hash decides determinant ownership (``routing_hash() % comm.size``): ``nibble`` (default) or
    ``orbital``. ``nibble`` weights each 4-orbital nibble by its popcount, so on an LMO-shaped basis it takes only
    ~1,500 distinct values and the busiest rank holds 2.6x the mean at 240 ranks (logged ``local[min,max]``);
    its communication graph is sparse at ground-state rank counts (57-80 peers of 240). ``orbital`` gives every
    orbital its own 64-bit weight: balanced to within 1.05x at every rank count tried (8-240), same cost per
    determinant, still an additive hash (a hop shifts it by a determinant-independent constant, which is what
    ``MatvecExchangePlan`` relies on), but a denser graph (every peer at 240 ranks, ~7.6 MiB/rank of MPI
    state on arrhenius). At GF colour widths (<= 40 ranks) the nibble graph is already complete.
    Read once per process by ``SlaterDeterminant::routing_hash`` (C++), so set it before Python starts;
    every rank must agree (:func:`assert_uniform`). Any other value aborts the process.""",
)

# --- memory ---------------------------------------------------------------------------------

MEMORY_FRACTION = Knob(
    name="MEMORY_FRACTION",
    kind="float",
    default=0.5,
    minimum=0.0,
    group="memory",
    doc="""How much of the memory that is free when a stage of the calculation starts it may fill, as a fraction. A
    stage is the ground state, the double-counting search or the Green's functions. The memory is divided evenly over
    the ranks on a node. With it an automatic `truncation_threshold` is chosen, and while a basis grows the memory in
    use is measured: the basis stops growing where the next step would go over. A `truncation_threshold` that you have
    set is kept, and only a warning says that the memory runs short. Lower the fraction if other programs on the
    machine need memory as well. `0` switches the checks off: a basis then grows until the system ends the job.""",
)

# --- RIXS: shift-recycling solver tiers -----------------------------------------------------

GF_SECTOR_DENSE_MAX = Knob(
    name="GF_SECTOR_DENSE_MAX",
    kind="int",
    default=None,  # derived: sqrt(0.25 * free per rank / (3 * 16))
    minimum=0,
    group="rixs-solvers",
    doc="""Largest sector the RIXS R1 spectral cache (SectorResolventCache) may densify and
    eigendecompose. The eigendecomposition holds ~3 dense (N, N) complex arrays (H, the
    eigenvector matrix, LAPACK workspace); unset, the cap is derived so that fits in a quarter
    of the memory that is free for each rank. 0 disables the tier.""",
)

GF_SECTOR_CACHE_DIR = Knob(
    name="GF_SECTOR_CACHE_DIR",
    kind="str",
    default="",
    group="rixs-solvers",
    uniform=False,
    doc="""Directory persisting SectorResolventCache eigendecompositions across runs. Empty =
    in-memory only. With it, the dominant one-time `eigh` cost (measured ~450 s at 5565
    determinants; OpenBLAS's Hermitian eigensolvers are bound by their non-parallelizing
    reduction stage, and the measured alternatives are no faster with eigenvectors) is paid
    once per material instead of once per run.""",
)

IMPMOD_MATVEC_PROF = Knob(
    name="IMPMOD_MATVEC_PROF",
    kind="bool",
    default=False,
    group="rixs-solvers",
    uniform=False,
    doc="""Opt-in stage timer of the Green's-function recurrence (seconds, calls and the resident-set
    high-water per stage, printed to stderr every 30 s). A measurement aid: it has no collective inside
    and nothing reads its result back, so ranks may legitimately differ.""",
)

GF_KRYLOV_RECYCLE_MAX_BYTES = Knob(
    name="GF_KRYLOV_RECYCLE_MAX_BYTES",
    kind="int",
    default=None,  # only the memory that is left bounds it
    minimum=0,
    group="rixs-solvers",
    doc="""Most bytes a rank may use for the vectors of one block-Lanczos run that serves all incoming energies
    of a RIXS map at once (KrylovShiftedResolvent). Unset, only the memory that is left bounds them. Where they do not
    fit, each energy is solved by itself, which is slower. `0` does that always.""",
)

# --- RIXS: incoming-energy sampling ---------------------------------------------------------

GF_RIXS_WIN_CHUNK = Knob(
    name="GF_RIXS_WIN_CHUNK",
    kind="int",
    default=None,  # derived from the eigenstate count, mesh size and communicator size
    minimum=1,
    group="rixs-sampling",
    doc="""Incoming-energy points per RIXS work unit. A unit is (eigenstate x contiguous
    wIn-chunk); contiguity preserves the warm-start locality of consecutive points, and a unit
    is atomic (the engine never reorders within one). Unset, the default targets ~3 units per
    rank so the packing has slack to balance without fragmenting the warm-start chains; a
    serial run gets one unit per eigenstate (maximal locality).""",
)

# --- Ground state: block-Lanczos width -------------------------------------------------------

GS_MAX_BLOCK_WIDTH = Knob(
    name="GS_MAX_BLOCK_WIDTH",
    kind="int",
    default=None,  # unset = uncapped
    minimum=1,
    group="groundstate",
    doc="""How many states of the previous solve start the next ground-state window solve; random
    columns come on top. Unset (the default), all of them do. A window that holds many states makes the
    block wide, and with it the memory for the Krylov vectors: on SrMnO3 the block reached 105 columns at
    about 1M determinants. With a cap the lowest states are kept. It changes how the window is found, not
    which states are wanted: the solve still certifies the whole window. `doc/plans/dc_smo_performance.md`
    (phase 4) has the measurements to repeat for a value.""",
)

GS_CERTIFY_MAX_SEED = Knob(
    name="GS_CERTIFY_MAX_SEED",
    kind="int",
    default=1000,
    minimum=0,
    group="groundstate",
    doc="""Largest seed (determinants) a sector solve certifies. The certification plan is built
    from dense seed matrices on rank 0 (``n0^2`` complex, twice), and a search's plan store keeps
    each certified sector's class spans on every rank (up to ``n0^2`` complex per sector); a larger
    seed is solved by a single expansion, uncertified.""",
)

GS_SECTOR_PRUNE = Knob(
    name="GS_SECTOR_PRUNE",
    kind="bool",
    default=True,
    group="groundstate",
    doc="""Stop the occupation walk's solve of a charge sector after the ranking pass when no symmetry class of it
    can come within the thermal window (``energy_cut(tau)``) of the lowest energy found so far: the lowest bound
    of its classes is above that line. Such a sector can neither win nor be a mixed-valence member; the walk table
    marks it ``pruned``. On UO2 this skips the full solves of N=1 and N=3 (127 and 76 mRy above, bounds within
    20 mRy of their pass-1 energies). ``0`` solves every trial sector in full.""",
)

GS_RANKING_CAP = Knob(
    name="GS_RANKING_CAP",
    kind="str",
    default="auto",
    group="groundstate",
    doc="""Determinant cap under which the sector certifier first *ranks* its symmetry classes. Pass 1 stops
    a class once its basis reaches this size, or what memory allows if that is less (nothing is truncated),
    and bounds what it may still fall to; pass 2 continues only the classes that can still win, from their pass-1
    determinants, under the full ``truncation_threshold``. On a cap-bound system (a metal) every class
    otherwise runs to the full cap before any is compared. ``auto`` (default): ``max(cap // 8, 20000)``,
    never above the cap; ``off`` ranks at the full cap (no pass-1 stop); an integer sets it. A class
    inside the ranking tail of the lowest, or tied with a contender within the error bars, is always
    continued, so a degenerate level keeps every member.""",
)

GS_CERTIFY_WINDOW = Knob(
    name="GS_CERTIFY_WINDOW",
    kind="float",
    default=None,
    minimum=0.0,
    group="groundstate",
    doc="""Energy window, above the lowest seed class of a hard label, inside which the sector
    certifier expands a seed symmetry class (Hamiltonian units). Unset, it is
    `GS_CERTIFY_WINDOW_FACTOR` times the largest hybridization spread sqrt(<v|PHQHP|v>) of the
    classes' lowest seed states.""",
)

GS_CERTIFY_WINDOW_FACTOR = Knob(
    name="GS_CERTIFY_WINDOW_FACTOR",
    kind="float",
    default=3.0,
    minimum=0.0,
    group="groundstate",
    doc="""Multiple of the largest seed hybridization spread that sets the certifier's seed-class
    window when `GS_CERTIFY_WINDOW` is unset. Hybridization lowers a seed state by about sigma^2 / Delta,
    which reaches sigma as the charge-transfer gap Delta closes; three times the largest sigma
    covers every crossover that a single hybridization shell can drive, with margin.""",
)

GS_SELECTION_CHUNK = Knob(
    name="GS_SELECTION_CHUNK",
    kind="int",
    default=None,  # unset = unchunked (today's behaviour): the whole (p, n_Dj) score stack at once
    minimum=1,
    group="groundstate",
    doc="""Caps how many reference rows (`p`, `len(psi_ref)` in `CIPSISolver.determine_new_Dj`)
    the CIPSI selection round's Epstein-Nesbet score computation processes at once
    (`cipsi_solver._score_candidates`), instead of materializing the whole `(p, n_Dj)` de2/mask
    temporary stack in one shot. `n_Dj` here is this rank's **local** candidate count, not the
    global one the cycle log reports (that field is an `_allreduce_sum`), so the stack this knob
    bounds is smaller than the log suggests by roughly the rank count over the routing skew: see
    `doc/plans/dc_smo_memory.md`, written against the SrMnO3 double-counting search that was
    OOM-killed with a selection round at p~68-104. **Measured verdict: leave it unset -- it is a
    no-op at production rank counts.** At 1 rank, once the CIPSI candidate energies became exact
    and this site started setting the peak, the knob moved a full solve 1306.3 -> 1109.6 MiB at
    chunk 8 (-15%) with `e0` bit-identical. That did not survive contact with the cluster: on the
    128-rank SrMnO3 gap-DC run, a chunk-8 job and an unchunked one hit the *identical* memory-guard
    message (a 2.9 GiB round transient over a 1.9 GiB resident set) and tightened to the *same*
    3,630,778 determinants.

    **The reason is not that the score stack is small, and the verdict is conditional on
    `GS_APPLY_ROW_CHUNKS`.** A 128-rank site ledger on the N-1 sector (`p` around 320) measures
    `_score_candidates` growing by **1,331 MiB**: `n_Dj` is rank-local, but `p` is not, and it
    reaches the hundreds at production, so the `(p, n_Dj)` stack is over a gigabyte. At the
    default `GS_APPLY_ROW_CHUNKS=4` bounding it still buys nothing, because it is not the
    peak-setter -- `_apply_block_and_redistribute` reaches **5,508 MiB** absolute against
    `_score_candidates`' 4,747. **At `GS_APPLY_ROW_CHUNKS=8` that inverts**: the apply drops to
    4,323 MiB and `_score_candidates` becomes the high-water mark at 4,778, with
    `_candidates_of` next at 4,114. So on a workload whose `p` is in the
    hundreds, set the apply chunking first; this knob is then the one acting on the peak, and
    its remaining headroom is the ~660 MiB between those two sites. Measured at 128 ranks, cap
    2,745,510 (`doc/plans/dc_smo_memory.md`, round 9 step 7). Chunking happens on
    group boundaries only
    (`degeneracy.degenerate_groups`) -- a degenerate manifold is never split across a chunk -- which is what
    keeps the result exact: the manifold-summed score is `max over independent groups of
    (group-summed de2)`, and an elementwise running max over already-processed groups equals
    stacking every group and maxing once at the end. Unset (the default) processes every group in
    one chunk, i.e. today's behaviour, bit-for-bit; a chosen chunk size should come from the same
    width sweep that sets `GS_MAX_BLOCK_WIDTH`, not from a guess.""",
)


GS_MATVEC_EXCHANGE_BYTES = Knob(
    name="GS_MATVEC_EXCHANGE_BYTES",
    kind="int",
    default=64 * 2**20,
    minimum=16,
    group="groundstate",
    doc="""Per-buffer byte bound on one round of the sparse graph matvec exchange.
    The send buffer holds one row block per destination neighbour and the receive buffer one
    `(local rows x columns)` block per source neighbour, so both scale with the graph *degree*; the
    exchange is chunked over the block's columns so that neither exceeds this bound (peak 2x, both
    are alive at once). This is a correctness guard, not a tuning: on a complete graph (every small
    rank count, or a Hamiltonian whose terms reach every rank) an unchunked send buffer would be the
    whole `(global rows - local rows) x width` product -- the several-GiB-per-rank buffer the
    row-chunked reduce-scatter was introduced to remove (`doc/plans/dc_smo_performance.md`). 64 MiB
    is at most +128 MiB per rank, 2.5% of the 5.2 GiB/rank the SrMnO3 double-counting job runs at;
    the production exchange (`GS_MAX_BLOCK_WIDTH=5`, 28 neighbours) is ~3 MiB and runs in one round,
    and the exchange is bandwidth-bound so extra rounds cost little down to a few MiB. Clamped at
    1 GiB at the call site so `Neighbor_alltoallv`'s C-int element counts cannot overflow.""",
)


MATVEC_DIRECT_READS = Knob(
    name="MATVEC_DIRECT_READS",
    kind="bool",
    default=True,
    group="groundstate",
    doc="""Compute the stored-matrix product on a fixed basis by reading the other ranks' vectors instead of sending
    partial sums. The stored `P H P` is Hermitian, so a rank gets its own rows from the columns it already stores
    once it can read the whole input vector, and the ranks of a node keep one copy of that together in `/dev/shm`
    (rows from other nodes are sent once per node). Measured on Dardel, two groups of 64 ranks on a node, four
    vectors: CrI3 455 to 73 ms per product, UO2 100 to 8.9 ms, SrMnO3 81 to 9.0 ms. It applies to the ground-state
    eigensolvers and to every Green's-function recurrence on a finished basis; while a basis grows the product is
    unchanged. The copy is bounded by `GS_MATVEC_EXCHANGE_BYTES` per rank of the node. Without shared memory, or when
    the stored matrix turns out not to be Hermitian, the product falls back to sending. `0` always sends: the results
    differ by rounding (another order of summation), and with a communicator over tens of nodes sending can be the
    cheaper one, because every node receives the whole vector.""",
)


MATVEC_APPLY_PLAN = Knob(
    name="MATVEC_APPLY_PLAN",
    kind="bool",
    default=True,
    group="groundstate",
    doc="""Work out what the operator does to many determinants at once: which rows it connects, with which sign and
    coefficient, and which rank owns each. Three things use such a plan. The columns of the stored matrix, of the ground
    state and of the Green's functions, are built from one, where otherwise the operator is applied to one determinant
    after the other. A round of the ground state's selection finds its candidates with one, in about half the memory.
    And while the basis of a Green's function grows, `H x` is computed from the plan instead of from the stored matrix:
    a product only adds up amplitudes, and sends each row of the result once, where the stored matrix sends partial sums
    for every row of the whole space. The matrix is not stored at all until the basis is final: the plan takes its place
    in memory. Measured on Dardel, groups of 64 ranks, four vectors: such a product 1450 to 243 ms for CrI3, 4145 to 218
    ms for UO2, and 310 and 206 ms per growth step to make the plan. The operator's occupation restrictions hold. `0`
    applies the operator to one determinant after the other and computes the products from the stored matrix. So does an
    operator plans do not work for: an interaction beyond the first 64 orbitals, more than 256 orbitals in all, more
    than 65,535 different hopping amplitudes, or as many different occupations of the interacting orbitals on one rank.
    The results of the two differ by rounding (another order of summation). The buffers of a product are bounded by
    8 MiB, or `GS_MATVEC_EXCHANGE_BYTES` if that is less.""",
)


GS_NUM_WANTED = Knob(
    name="GS_NUM_WANTED",
    kind="int",
    default=None,
    minimum=1,
    group="groundstate",
    doc="""How many eigenstates the ground-state solve is expected to keep. It only helps to choose an automatic
    `truncation_threshold`, since the eigensolver needs memory for each of them; what is computed does not depend on
    it. Unset, the number found on the starting basis is taken. That can be too small: for SrMnO3 the solve kept 44
    states with 20,000 determinants, 87 with 100,000 and about 105 with 950,000. If the cap then turns out too large for
    the memory, the basis stops growing before it reaches the cap, and the log says so.""",
)


# --- Double counting: search diagnostics -----------------------------------------------------

DC_DIAGNOSTICS = Knob(
    name="DC_DIAGNOSTICS",
    kind="bool",
    default=False,
    group="double-counting",
    doc="""Everything about a double-counting calculation beyond its one-block result record.
    Every criterion emits that record unconditionally (:mod:`impurityModel.ed.dc_record`); this
    knob adds the two things too bulky to print every time. **Where the time went:** a search
    evaluates its observable dozens of times and each evaluation runs a whole ground-state
    occupation walk underneath, so the record's ``walltime`` says nothing about which of build /
    CIPSI expansion / diagonalization dominates, nor how many sector solves were redundant --
    with this set the search runs inside a ``solver_trace.tracing()`` block and prints a
    per-trial-``mu`` table plus per-kind aggregates on rank 0. **What the dc matrix looks like:**
    the full ``dc_guess`` and ``dc`` matrices, which the record can only summarise by their
    per-orbital level, and which matter for a scheme whose ``dc`` is not a uniform shift
    (``sigma_inf``, or a ``dc_guess`` arriving from RSPt). Off by default: the accounting is free
    (one ``is None`` test per hook) but the report is several lines per ``mu`` and two complex
    matrices per call.""",
)


# --- Double counting --------------------------------------------------------------------------


DC_GAP_LEVER_MIN = Knob(
    name="DC_GAP_LEVER_MIN",
    kind="float",
    default=0.1,
    minimum=0.0,
    group="double-counting",
    doc="""Smallest response of the gap centre to the double-counting shift the `gap` criterion
    searches on: ``(delta_+ + delta_-) / 2``, the electrons the two gap edges move onto the
    impurity, measured at the guess from solves the search has already paid for. Below it, and with
    the guess not already converged, the criterion raises `DoubleCountingUnreachable` at once,
    with the measured edges, instead of searching: the centre is then a property of the bath, not
    of the impurity, and the shift it asks for is far outside what the solves at the guess say
    anything about. On the NiO 10-bath archive the lever is 0.02 (impurity-like edges give 0.5-1),
    and the search ran 22 evaluations without converging. `0` searches anyway.""",
)

KNOBS: dict[str, Knob] = _register(
    GF_GMRES_RESTART,
    ROUTING_HASH,
    MEMORY_FRACTION,
    GF_SECTOR_DENSE_MAX,
    GF_SECTOR_CACHE_DIR,
    IMPMOD_MATVEC_PROF,
    GF_KRYLOV_RECYCLE_MAX_BYTES,
    GF_RIXS_WIN_CHUNK,
    GS_MAX_BLOCK_WIDTH,
    GS_CERTIFY_MAX_SEED,
    GS_RANKING_CAP,
    GS_SECTOR_PRUNE,
    GS_CERTIFY_WINDOW,
    GS_CERTIFY_WINDOW_FACTOR,
    GS_SELECTION_CHUNK,
    GS_MATVEC_EXCHANGE_BYTES,
    MATVEC_DIRECT_READS,
    MATVEC_APPLY_PLAN,
    APPLY_ROW_CHUNKS,
    GS_NUM_WANTED,
    DC_GAP_LEVER_MIN,
    DC_DIAGNOSTICS,
)

GROUP_TITLES = {
    "memory": "Memory",
    "bicgstab": "Shifted linear solvers (BiCGSTAB with GMRES fallback; RIXS)",
    "units": "Green's-function work-unit decomposition",
    "rixs-solvers": "RIXS shift-recycling solver tiers",
    "rixs-sampling": "RIXS incoming-energy sampling",
    "groundstate": "Ground-state block-Lanczos width, matvec exchange and CIPSI selection sizing",
    "double-counting": "Double-counting search",
}


def _summary(knob: Knob) -> str:
    """The knob's docstring collapsed to a single whitespace-normalized line."""
    return " ".join(knob.doc.split())


def dump() -> str:
    """Render the registry as a Markdown table, grouped by section.

    The source of ``doc/configuration.md``; a knob declared here is documented by construction.
    """
    lines = []
    for group, title in GROUP_TITLES.items():
        knobs = [k for k in KNOBS.values() if k.group == group]
        if not knobs:
            continue
        lines.append(f"## {title}\n")
        lines.append("| Variable | Type | Default | Description |")
        lines.append("| --- | --- | --- | --- |")
        for knob in knobs:
            default = "*derived*" if knob.default is None else f"`{knob.default!r}`"
            lines.append(f"| `{knob.name}` | {knob.kind} | {default} | {_summary(knob)} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - developer convenience
    print(dump())


class NonUniformKnobError(RuntimeError):
    """Raised on every rank by :func:`assert_uniform` when a knob reads differently on some of them."""


def _raw_knob_values() -> dict[str, str | None]:
    """This rank's raw value of every uniform knob, normalised the way :meth:`Knob.get` reads it:
    unset, or empty for a non-string knob, is ``None``."""
    values: dict[str, str | None] = {}
    for name in sorted(KNOBS):
        knob = KNOBS[name]
        if not knob.uniform:
            continue
        raw = os.environ.get(name)
        values[name] = None if raw is None or (raw == "" and knob.kind != "str") else raw
    return values


def _digest(values: dict[str, str | None]) -> str:
    # blake2b, not hash(): str hashing is salted per process, so ranks would never agree.
    return hashlib.blake2b(repr(sorted(values.items())).encode(), digest_size=8).hexdigest()


def assert_uniform(comm) -> None:
    """Raise :class:`NonUniformKnobError` on **every** rank if a uniform knob differs between ranks.

    Collective on ``comm`` (one 8-byte allgather when the ranks agree). Knobs are re-read from
    each rank's own environment on every :meth:`Knob.get`, and many of them decide which
    collectives a rank runs, so a value that differs between ranks is a deadlock at some later
    point. Call this at the top of every public entry, on the communicator that entry's
    collectives run on. Not cached: harnesses change the environment between calls.

    ``comm`` is anything with ``size`` and ``allgather`` (this module imports no mpi4py);
    ``None`` and one-rank communicators return immediately.
    """
    if comm is None or comm.size == 1:
        return
    values = _raw_knob_values()
    digests = comm.allgather(_digest(values))
    if all(d == digests[0] for d in digests):
        return
    # Every rank saw the same digests, so every rank takes this branch together.
    everyone = comm.allgather(values)
    lines = []
    for name in sorted(values):
        by_value: dict[str | None, list[int]] = {}
        for rank, vals in enumerate(everyone):
            by_value.setdefault(vals[name], []).append(rank)
        if len(by_value) > 1:
            parts = []
            for value, ranks in by_value.items():
                shown = ",".join(map(str, ranks[:8])) + (",..." if len(ranks) > 8 else "")
                parts.append(f"{'<unset>' if value is None else repr(value)} on rank(s) {shown}")
            lines.append(f"  {name}: " + "; ".join(parts))
    raise NonUniformKnobError(
        "environment knobs differ between MPI ranks (each rank re-reads them, and they steer collectives):\n"
        + "\n".join(lines)
        + "\nSet them identically on every rank."
    )
