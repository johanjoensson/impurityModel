"""
Memory sizing helpers for choosing ``truncation_threshold``.

``truncation_threshold`` caps the *global* number of Slater determinants in a
:class:`~impurityModel.ed.manybody_basis.Basis`. This module turns that count into
predicted per-rank peak memory (and back), so drivers can pick a threshold that fits
in RAM instead of guessing.

The byte formulas mirror the authoritative ``memory_bytes()`` estimators in
``src/cython/ManyBodyUtils.pyx`` (``ManyBodyState``, ``ManyBodyState`` and
``SparseKrylovDense``); the pure-Python overhead constants are rough and are
calibrated against measured RSS in ``doc/plans/truncation_reliability.md``.

Layering: this module sits at the bottom of the stack (numpy/mpi4py/os only) so both
the basis layer and the solver drivers may import it.

Two per-rank scaling regimes matter (see ``doc/architecture_overview.md``):

* the sparse (hash-distributed) kernels hold ``~n_dets / ranks`` determinants per
  rank, so per-rank memory shrinks with the communicator size;
* the array block-Lanczos kernel's matvec (``BlockLanczosCore.pyx`` / ``_block_ops.pxi``'s
  ``block_apply``) used to replicate the full ``(global_N, block_width)`` product on every
  rank; since the row-chunked reduce-scatter fix (``doc/plans/dc_smo_performance.md``) it
  is bounded by ``max(counts, over ranks) * block_width`` instead, so this term now shrinks
  with rank count like the others. ``block_width`` itself is bounded at every call site via
  :func:`resolve_gs_block_width` when ``GS_MAX_BLOCK_WIDTH`` (Phase 4) is set; unset, it falls
  back to a placeholder (see :func:`estimate_gs_peak_bytes`'s docstring) and, at production
  widths, the retained dense Krylov term dominates instead.

Under ``run_units_distributed`` the communicator is split into colors and every unit
basis inherits the same numeric ``truncation_threshold``, so each rank's share of a
unit basis is ``threshold / (ranks / n_colors)`` — parallel units multiply per-rank
memory accordingly. The split site enforces this: ``gf_units._colors_affording`` cuts the
color count until every color's real rank count affords the unit cap
(:func:`max_unit_dets_within_budget`).

The available-memory probe respects the enforced cgroup memory limit (SLURM ``--mem``
and shared-node allocations), taking the minimum of ``MemAvailable`` and the cgroup
headroom. Unmodeled at-scale overheads (MPI library buffers, transient redistribution
buffers) are absorbed by ``DEFAULT_MEMORY_SAFETY``.
"""

import math
import os
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import pairwise
from math import ceil, exp, log, log2

from mpi4py import MPI

from impurityModel.ed import config

# sizeof(pair<SlaterDeterminant, complex<double>>) in the flat_map entry array:
# a std::vector<uint64_t> header (24 B) + complex<double> (16 B).
_FLAT_MAP_ENTRY_BYTES = 40
# sizeof(std::vector<uint64_t>): the in-line key header stored per ManyBodyState row.
_SD_STRUCT_BYTES = 24
# SparseKrylovDense support-map node overhead per registered row (ManyBodyUtils.pyx).
_KRYLOV_NODE_BYTES = 72
_COMPLEX_BYTES = 16

#: Neighbours per rank the ``graph`` matvec exchange is sized for when the real coupling graph
#: is not in hand (the estimator runs before any Hamiltonian exists). A *measured* input, like
#: ``nnz_per_state``: the maximum source count over ranks on the SrMnO3 double-counting
#: workload at 256 ranks (mean ~28, ``doc/plans/dc_smo_memory.md`` round 5). ``routing_hash``
#: is linear in the occupied orbitals, so the degree is set by the operator's term set, not the
#: basis size, and saturates at ``ranks - 1`` on small communicators. The ``matvec_exchange``
#: trace note reports the real degree of every run; replace this when a workload measures larger.
_MATVEC_EXCHANGE_DEGREE_DEFAULT = 37
# scipy CSC complex128: 16 B value + index/indptr (int32 or int64) per stored element.
_CSR_BYTES_PER_NNZ = 24
# Default candidate fan-out per basis determinant during a CIPSI selection round
# (`CIPSISolver.determine_new_Dj`'s `H|psi_ref>` block) -- a *different*, larger quantity than
# `nnz_per_state` above: this is the raw H-connectivity a selection round explores, before the
# pruning that produces the smaller, *stored* nnz. Measured directly on the SrMnO3 workload this
# term exists for (`doc/plans/dc_smo_memory.md`): `build_local_operator_list` gives a mean raw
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
# WHOLE-STEP dedup'd ROW fanout of one GF block-Lanczos matvec (`h_op.apply_block(q_curr, ...)`
# inside `_lanczos_step.pxi`'s `lanczos_step`) before `redistribute_block` routes rows to
# their owners and the truncation cap prunes. `ManyBodyOperator::apply` returns a fully
# materialized `ManyBodyBlockState` BY VALUE, keyed one row per REACHED determinant -- a
# different, SMALLER quantity than `_UNMEASURED_SELECTION_FANOUT` above, which counts
# source-determinant/candidate PAIRS before CIPSI's own dedup. Multiple source rows in `q_curr`
# reaching the same target determinant collapse into one row here; they do not in a pair count.
#
# "WHOLE-STEP" is load-bearing and is what the first shipped version of this constant got wrong.
# Fanout is measured per determinant of the block it is applied to, and it FALLS as that block
# grows, because a larger block's reachable set overlaps itself more. Measuring it on quarter-
# blocks and then applying the result to a whole step over-counts by exactly that dedup. The
# first version shipped 20 from a four-chunk probe; the whole-block value on the same basis is
# 13.30. Measure the block you are modelling.
#
# Measured on the real SrMnO3 crash archive (NOT the WORKLOADS["smo"] key -- a different archive,
# see arrhenius-smo-crash-archive-is-not-the-workloads-key) via `h_op.apply_block(q, 0)` on a
# width-1 block spanning the whole of its own converged ground-state basis
# (`doc/plans/dc_smo_memory.md`, round 8):
#
#     basis size      5,000    20,000   100,000
#     whole fanout    13.30    10.68      8.06
#
# monotone decreasing, log-log slope -0.167. Production caps are >= 100x the largest basis
# measured, so extrapolating would put this near 3.7 -- but this module does not extrapolate past
# its measured range (see `_routing_skew_factor`, which clamps for the same reason), and clamping
# at the largest measured anchor OVER-predicts relative to the trend, which is the safe direction.
# 8.1 is that anchor, rounded up.
#
# A block spanning the entire basis at unit amplitude is deliberate: it is the largest support the
# recurrence can reach, and this is a PEAK model. Two residual assumptions, neither measured: the
# production `q_curr` lives on the *excited* basis rather than the ground-state basis (same H and
# restrictions, similar occupation character, but not identical), and it is a Krylov superposition
# whose support early in a recurrence is smaller than the full basis (which makes this an upper
# bound there, not a lower one).
_GF_MATVEC_ROW_FANOUT_DEFAULT = 8.1

#: Measured saving from the row-chunked apply (`config.APPLY_ROW_CHUNKS`), as
#: ``whole_step_rows / max_over_chunks(chunk_rows)``. The chunked branch of
#: `lanczos_step` applies H to one `row_slice` at a time and frees each raw result before
#: the next (`del _raw`), so the PEAK unpartitioned transient over a step is the largest single
#: chunk's, not the whole step's -- chunking genuinely bounds the term this module models.
#:
#: It does NOT bound it by the chunk count, because chunks reach overlapping sets: measured on the
#: same archive and bases as the fanout above, at the 100,000-determinant basis (the largest, and
#: the lowest divisors of the three), ``whole/max`` was 1.35 / 1.96 / 3.49 at 2 / 4 / 8 chunks
#: against the ideal 2 / 4 / 8. Rounded down here, both because the divisors themselves decline
#: mildly with basis size (2.41 -> 2.15 -> 1.96 at 4 chunks over 5k -> 20k -> 100k, i.e. production
#: is likely lower still) and because under-crediting the saving over-predicts memory, which is the
#: safe direction for this term.
#:
#: Two earlier positions on this were both wrong and both unmeasured: that chunking saves nothing
#: here (it saves ~2x at the default), and that it saves the full chunk count (it does not, by
#: roughly half). The knob is a supported escape hatch -- `APPLY_ROW_CHUNKS=1` recovers the
#: one-shot path bit-for-bit -- so the model reads it rather than assuming the default.
_GF_CHUNK_DIVISOR_ANCHORS = ((1, 1.0), (2, 1.3), (4, 1.9), (8, 3.4))
# Per (determinant, reference-column) pair, the CIPSI selection round's own temporaries
# (`CIPSISolver._apply_block_and_redistribute`, `_candidate_overlaps_and_energies`,
# `_score_candidates`) hold at once, summed from the arrays that survive Phase 2's rewrite
# (`doc/plans/dc_smo_memory.md`): the redistributed H|psi_ref> block and the derived coupling
# matrix `overlaps` (complex128, 16 B each -- roughly equal-sized and briefly coexistent, so
# counted as 2x16), the Epstein-Nesbet denominator `de` (float64, 8 B) and numerator `de2`
# (float64, 8 B -- was complex128 before the dtype fix Phase 2 also made) and the `>1e-12` mask
# (bool, 1 B). `_score_candidates` chunks this last group over `GS_SELECTION_CHUNK`, but this
# constant does not assume the knob is set (its default, unchunked, is what every call site gets
# unless someone opts in) -- see `estimate_gs_peak_bytes`'s `selection_bytes` term.
#
# 50 is derived from these array sizes, not fitted to a VmHWM measurement: the pre-Phase-2
# round trip this replaced measured 80-170 B/pair end to end (see the growth-cycle fit in
# `doc/plans/dc_smo_memory.md`), and summing what Phase 2 actually removed --
# `ManyBodyState.to_states`/`from_states`'s ~72 B/pair key-copy round trip, `de2_abs`'s 8 B/pair,
# the group-stack's up to 8 B/pair, and the 8 B/pair the complex-to-float `de2` fix recovers --
# against that range lands close to 50, not further out at the sweep's own uncertainty. A clean
# controlled sweep (isolating this term the way `doc/plans/truncation_reliability.md`'s VmHWM
# sweep isolated `_PY_BASIS_OVERHEAD_BYTES`) should replace this once cluster time allows it.
_SELECTION_BYTES_PER_PAIR = 50
# Per-local-determinant cost of a ``Basis`` over and above ``bytes_per_determinant``, so that
# ``bytes_per_determinant(nso) + _PY_BASIS_OVERHEAD_BYTES`` is the whole basis term.
#
# Recalibrated (2026-09-18) after the determinant store moved into a C++ key block. The number
# it replaced, 260, described a representation that no longer exists: a Python list of
# ``SlaterDeterminant`` wrapper objects plus an ``_index_dict`` mapping each to an ``int``.
#
# Measured the same way the old constant was -- VmHWM, because that is what OOM-kills, not the
# retained set -- on a synthetic ``Basis`` of N distinct determinants at nso=124, **one cold
# process per point** (three points in one process is history-dependent: pymalloc returns an
# arena only when it is wholly empty, so a later point measures a heap the earlier one warmed,
# and the same sweep re-run drifts by 20% with physically impossible negative intercepts).
# Marginal slope over N = 200k -> 400k:
#
#     before (list + _index_dict)   250.5 B/det peak    172.8 B/det retained
#     after  (C++ key block)        233.1 B/det peak     52.3 B/det retained
#
# With bytes_per_determinant(124) = 72 that leaves 233.1 - 72 = 161.
#
# **The two columns differ by ~180 B/det and that gap is now the story.** Retained cost fell
# 3.3x; peak barely moved, because the peak is set by the transients ``add_states`` builds while
# constructing the block (the converted list, the ``set``, the sorted copy), not by what the
# basis ends up holding. Anything that wants the peak down has to attack those, and the first
# attempt at this store made the peak *worse* (284.4 B/det) by building the block through a
# throwaway ``dict.fromkeys`` -- which is why ``ManyBodyState.from_keys`` exists.
#
# Direction of risk, stated because it is the unsafe direction: lowering this constant makes
# ``suggest_gs_truncation_threshold`` return *larger* caps. The measured-RSS trip-wire
# (``GS_MEMORY_BUDGET_SAFETY``) and ``DEFAULT_MEMORY_SAFETY`` are what stand between a wrong
# value here and an OOM; this constant is not a safety margin and should not be used as one.
_PY_BASIS_OVERHEAD_BYTES = 161

#: Fallback cap used by drivers when no memory probe is possible (matches the historical
#: ``groundstate.calc_gs`` default).
DEFAULT_TRUNCATION_THRESHOLD = 1_000_000

#: Fraction of the available per-rank RAM the sizing helpers budget by default; the rest
#: absorbs transient matvec fanout, allocator slack, unmodeled overheads (MPI buffers), and
#: hash-partition skew: ``estimate_gs_peak_bytes``'s ``replicated_bytes`` term approximates
#: the Phase 1 chunked matvec transient's true bound, ``max(counts)`` over *all* ranks, with
#: *this* rank's own ``local`` share (``doc/plans/dc_smo_performance.md``) -- exact only for a
#: perfectly balanced hash partition. A rank computing its own estimate cannot see another
#: rank's share, so no closed-form correction is possible without measuring the real partition
#: at plan time; this margin is what stands in for it.
DEFAULT_MEMORY_SAFETY = 0.5

#: Certify every sector solve (:mod:`impurityModel.ed.sector_solver`): split the seed by the hard
#: symmetry labels ``H`` conserves, expand every symmetry class inside the seed window, keep the lowest.
#: A single expansion from the seed's lowest state never leaves that state's class, and on bath-fitted
#: impurities that class is routinely the wrong one (NiO 10-bath: every d5-d9 sector converged on an
#: excited level, up to 0.17 high). False restores the single expansion. Read here (it prices the
#: ranking cap) and by :mod:`impurityModel.ed.groundstate`. Tests patch it.
SECTOR_CERTIFY = True


def backstop_fraction(safety):
    """The share of the free memory the RSS backstop allows: halfway between the cap model's ``safety`` and all of it.

    The cap is sized so that the model's predicted growth fits ``safety * available``. The backstop has to sit above
    that, or the guard trips on a basis the model sized as fitting (UO2, 2026-12: the guard's old
    ``safety * (available + resident)`` gave half the model's growth room and cut the cap from 258k to 170k), and
    below all of ``available``, which is the kernel's limit. Halfway leaves the model a 1/safety - 1 (100% at the
    default) under-prediction margin before the backstop fires, and the rest of the free memory still unused.
    """
    return 0.5 * (1.0 + float(safety))


@dataclass(frozen=True)
class MemoryBudget:
    """One collective memory sample, taken when a calculation's cap is resolved: per rank, in bytes.

    ``available`` is the free memory (MIN over ranks), ``resident`` this process's resident set (MAX over ranks, with
    shared memory charged per node as the guard does). ``growth`` is what the cap model sizes the ground state to;
    ``backstop(safety)`` is the absolute RSS ceiling of the ground state's guard, an emergency stop above it.
    Replicated.
    """

    available: float
    resident: float
    safety: float = DEFAULT_MEMORY_SAFETY

    @property
    def growth(self):
        return self.safety * self.available

    def backstop(self, safety=None):
        return self.resident + backstop_fraction(self.safety if safety is None else safety) * self.available


def sample_memory_budget(comm, safety=DEFAULT_MEMORY_SAFETY):
    """A :class:`MemoryBudget` of this moment. Collective on ``comm``: every rank, unconditionally."""
    with shared_memory_accounting(ranks_per_node(comm)):
        available = available_bytes_per_rank(comm)
        resident = resident_bytes_per_rank(comm)
    return MemoryBudget(float(available), float(resident), float(safety))


@dataclass(frozen=True)
class CapPolicy:
    """The determinant caps of one calculation, and whether memory may lower them.

    Resolved once per driver (:func:`resolve_cap_policy`) and passed down unchanged, so every
    solve below knows not just *how large* its basis may grow but *who decided*: a cap the
    user set is final, while a cap derived from memory (``auto``) or no cap at all
    (``unlimited``) may be held lower at run time by the measured-RSS guards.

    Attributes
    ----------
    gs : int, float or None
        Ground-state determinant cap. ``None`` means auto and not yet resolved; ``inf`` means
        uncapped.
    gf : int, float or None
        Cap on every Green's-function unit basis. ``None`` means auto and sized at GF entry.
    from_memory : bool
        ``False`` only for a finite cap the user set. Everything else -- auto, and
        ``unlimited`` -- lets the memory guards hold a basis below its cap.
    budget : MemoryBudget or None
        The memory sample the cap was resolved against (:func:`resolve_cap_policy`), which the
        ground state's RSS guard reads its backstop from (``groundstate.expand_memory_budget``), so the
        cap and the guard price one and the same memory. ``None`` until resolved. Not compared.
    """

    gs: object = None
    gf: object = None
    from_memory: bool = True
    budget: object = field(default=None, compare=False)

    @classmethod
    def coerce(cls, value):
        """A ``CapPolicy`` from a legacy ``truncation_threshold`` value (or one passed through).

        ``None`` is auto, ``inf`` is unlimited, and a finite number is a cap the user set.
        """
        if isinstance(value, CapPolicy):
            return value
        if value is None:
            return cls(gs=None, gf=None, from_memory=True)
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


class CapLedger:
    """Carries one resolved auto cap between the calls of a calculation (P10).

    An auto cap is sized from free memory *now*, so the double-counting search, the self-energy it
    feeds and each DMFT iteration used to run at different caps. The caller keeps one ledger per
    calculation: ``ceiling`` is what an earlier call resolved (it can only lower a later auto cap), and
    ``resolved`` is what this call resolved, to be stored and replayed as the next call's ceiling.
    Neither touches a cap the user set.
    """

    def __init__(self, ceiling=None):
        self.ceiling = ceiling
        self.resolved = None


#: The words a user may write for ``truncation_threshold`` besides a positive integer.
CAP_AUTO_WORDS = ("auto",)
CAP_UNLIMITED_WORDS = ("unlimited", "inf", "none")


def parse_truncation_threshold(value):
    """A user-written ``truncation_threshold`` as the solver takes it: ``None``, ``inf`` or an ``int``.

    One vocabulary for every front-end (CLI, TOML input, RSPt solver line):

    * ``auto`` (or ``None``) -- sized from available memory, separately per path;
    * ``unlimited`` (aliases ``inf``, and ``none`` for older TOML inputs) -- no cap; the
      measured-RSS guards (ground state and the sparse Green's-function solvers) still stop growth
      before an OOM kill;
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


# cgroup v1 reports "no limit" as a huge number (PAGE_COUNTER_MAX); anything this large
# is unlimited in practice.
_CGROUP_UNLIMITED = 1 << 60

#: Communicator attribute holding this communicator's ranks-per-node count.
#:
#: Not a module-level ``dict`` keyed by ``comm.py2f()``, which is what this used to be. That
#: handle is an MPI *Fortran handle*, and MPI is free to **reuse it once the communicator is
#: freed** -- which this stack does in several places (``manybody_basis.Basis.__del__``'s explicit
#: free, ``mpi_comm``'s evictions, and ``available_bytes_per_rank``'s own ``shared.Free()``). A
#: recycled handle would then read back the previous communicator's count, scaling every memory
#: budget derived from it by the ratio of their ranks-per-node. Never observed in a log, but the
#: budget is exactly what round 9 was about, so a latent factor-of-anything under it is not worth
#: keeping.
#:
#: An MPI attribute is destroyed with the communicator it is attached to, so staleness is
#: impossible by construction. No copy function is registered, so a ``Dup`` re-derives its own
#: value rather than inheriting one -- correct either way here, and the cheaper assumption to
#: defend.
try:
    _RANKS_PER_NODE_KEYVAL = MPI.Comm.Create_keyval()
except Exception:  # pragma: no cover - an MPI without attribute caching
    _RANKS_PER_NODE_KEYVAL = None


def _retains_krylov(reort):
    """Whether a reort setting (``True``/``False``; ``None`` counts as ``False``) retains the Krylov store."""
    return bool(reort)


def _krylov_itemsize(reort, krylov_dtype):
    """Bytes per stored Krylov coefficient for a (reort mode, dtype) pair.

    ``complex64`` halves the store (``reort`` is kept for the call signature; every mode that
    stores a Krylov basis may use it).
    """
    if krylov_dtype is None:
        return _COMPLEX_BYTES
    import numpy as _np

    if _np.dtype(krylov_dtype) != _np.dtype(_np.complex64):
        return _COMPLEX_BYTES
    return _COMPLEX_BYTES // 2


def _key_heap_bytes(n_spin_orbitals):
    """Heap bytes of one determinant key allocation (16-byte glibc classes, min 32 B).

    .. warning:: **Stale by design since the flat key store landed, and deliberately not
       corrected here.** ``ManyBodyBlockState`` keeps its keys in one ``N x n_chunks``
       buffer, so there is no per-key heap block any more: the true cost is ``8 * n_chunks``
       (16 B at nso <= 128) against the 32 B this returns.

       It is left alone because it feeds ``estimate_gf_peak_bytes`` and
       ``bytes_per_determinant``, which derive RAM-fitted ``truncation_threshold`` defaults
       -- so correcting it *raises* the caps, which changes **which determinants are
       admitted** on a capped run, which changes energies. That is a tier-3 effect and wants
       its own commit with before/after numbers through the Phase-3 error-budget harness,
       exactly as the `Basis` store's recalibration did (`doc/plans/memory_footprint_audit.md`).

       The direction is the safe one: over-stating the cost yields *smaller* caps.
    """
    n_chunks = max(1, ceil(n_spin_orbitals / 64))
    key_heap = (8 * n_chunks + 8 + 15) & ~15
    return max(key_heap, 32)


def bytes_per_determinant(n_spin_orbitals):
    """Heap bytes per (determinant, coefficient) entry in a flat_map ``ManyBodyState``.

    Mirrors ``ManyBodyState.memory_bytes``: the contiguous entry array element plus one
    heap block per key vector. 72 B for up to 192 spin-orbitals.

    Parameters
    ----------
    n_spin_orbitals : int
        Total number of spin-orbitals (determinant bit width).

    Returns
    -------
    int
        Bytes per stored determinant.
    """
    return _FLAT_MAP_ENTRY_BYTES + _key_heap_bytes(n_spin_orbitals)


# `SlaterDeterminant::routing_hash` is deliberately locality-preserving, not dispersing (see
# its own comment): a fixed-electron-number charge sector lives on a restricted popcount
# lattice, so `hash % ranks` is not uniform and the skew GROWS with rank count. Measured
# directly (not fitted) on 20,000 real determinants from the SrMnO3 workload against a
# uniform-null Monte-Carlo baseline, cross-validated against two independent GS solves'
# reported `local[min,max]` (doc/plans/dc_smo_memory.md, "routing_hash is deliberately
# non-uniform"): the busiest rank's share over the mean share, at rank count:
_ROUTING_SKEW_ANCHORS = (
    (2, 1.002),
    (4, 1.077),
    (8, 1.092),
    (16, 1.378),
    (64, 1.808),
    (128, 1.901),
    (256, 2.790),
)

# The same measurement for ``IMPURITYMODEL_ROUTING_HASH=orbital`` (one weight per orbital), made on a
# synthetic LMO-shaped basis (10 impurity + 22 bath orbitals, <= 4 valence holes, 439,275 determinants;
# `test_routing_hash.py`): measured 1.0 / 1.002 / 1.003 / 1.003 / 1.006 / 1.031 / 1.044. The upper ranks
# carry margin for the Poisson noise of a smaller per-rank count, so they are rounded up, not copied.
_ROUTING_SKEW_ANCHORS_ORBITAL = (
    (2, 1.005),
    (4, 1.01),
    (8, 1.01),
    (16, 1.02),
    (64, 1.03),
    (128, 1.05),
    (256, 1.08),
)


def _routing_skew_factor(ranks):
    """Measured max/mean local-determinant-count ratio at ``ranks`` (:data:`_ROUTING_SKEW_ANCHORS`).

    Mode-aware: under ``IMPURITYMODEL_ROUTING_HASH=orbital`` the anchors are
    :data:`_ROUTING_SKEW_ANCHORS_ORBITAL` (balanced hash, <= 1.08), so the automatic caps rise accordingly.

    Log-log interpolated between the measured anchors (the skew is a measurement at each
    rank count, not a fitted curve -- ``doc/plans/dc_smo_memory.md`` explicitly found no
    power law that survives extrapolation for the *related* local-count-response exponent,
    so this deliberately does not extrapolate either): outside ``[2, 256]`` it clamps to the
    nearest anchor rather than guess beyond the measured range. ``ranks <= 1`` is not a
    partition at all, so the ratio is exactly 1 by definition.
    """
    ranks = int(ranks)
    if ranks <= 1:
        return 1.0
    anchors = _ROUTING_SKEW_ANCHORS_ORBITAL if config.ROUTING_HASH.get() == "orbital" else _ROUTING_SKEW_ANCHORS
    lo_r, lo_s = anchors[0]
    hi_r, hi_s = anchors[-1]
    if ranks <= lo_r:
        return lo_s
    if ranks >= hi_r:
        return hi_s
    x = log2(ranks)
    for (r0, s0), (r1, s1) in pairwise(anchors):
        x0, x1 = log2(r0), log2(r1)
        if x0 <= x <= x1:
            t = (x - x0) / (x1 - x0)
            return exp(log(s0) + t * (log(s1) - log(s0)))
    return hi_s  # unreachable given the clamps above


def _gf_chunk_divisor(n_chunks):
    """Measured bound the row-chunked apply puts on the matvec fanout transient at
    ``n_chunks`` chunks (:data:`_GF_CHUNK_DIVISOR_ANCHORS`).

    Same anchor-and-clamp shape as :func:`_routing_skew_factor`, and for the same reason: these
    are measurements at each chunk count, not a fitted curve, so outside the measured ``[1, 8]``
    this clamps to the nearest anchor rather than guess. ``None`` or ``<= 1`` means the one-shot
    path (``APPLY_ROW_CHUNKS=1``), which bounds nothing, so the divisor is exactly 1.
    """
    if n_chunks is None:
        return 1.0
    n_chunks = int(n_chunks)
    if n_chunks <= 1:
        return 1.0
    hi_c, hi_d = _GF_CHUNK_DIVISOR_ANCHORS[-1]
    if n_chunks >= hi_c:
        return hi_d
    for (c0, d0), (c1, d1) in pairwise(_GF_CHUNK_DIVISOR_ANCHORS):
        if c0 <= n_chunks <= c1:
            t = (log2(n_chunks) - log2(c0)) / (log2(c1) - log2(c0))
            return exp(log(d0) + t * (log(d1) - log(d0)))
    return hi_d  # unreachable given the clamps above


def estimate_gf_peak_bytes(
    n_dets,
    n_spin_orbitals,
    block_width,
    reort=False,
    ranks=1,
    n_blocks=None,
    krylov_dtype=None,
    row_fanout=None,
):
    """Predicted per-rank peak bytes of the sparse (MBS-kernel) Green's-function path.

    Peak ``~ C * (s_live + itemsize * p * n_blocks)`` per rank, where ``C`` is the local
    determinant count. **Both** reort modes pay ``s_live`` — the excited ``Basis`` bookkeeping
    (measured ~330 B/det VmHWM, see :data:`_PY_BASIS_OVERHEAD_BYTES`) plus the ~3 live
    ``ManyBodyState`` blocks of the recurrence (``q_prev``, ``q_curr``, ``wp``, ~216 B/det
    at block width 1). So ``s_live ~ 450-550 B/det`` and ``reort=False`` is not free, but it
    is *bounded* — not the multi-kB/det figure an earlier miscalibration claimed. At
    ``reort on`` the ``SparseKrylovDense`` store adds ``itemsize * p * n_blocks`` bytes
    per retained determinant *on top* (rows bounded by the retained set, columns by the Lanczos
    block count) — it cannot be compressed away, see ``doc/plans/blocklanczos_reort_memory.md``.

    Which term leads depends on the run: the store scales with ``n_blocks`` (``m``), so at
    width 1 it overtakes ``s_live`` once ``m`` passes ~30, but at ``reort=False`` (the
    production self-energy path) ``s_live`` is the whole cost -- **plus** the recurrence's
    transient matvec fanout (below), which at ``reort=False`` is comparable to it. Neither
    ``s_live`` nor the store universally dominates the *other* -- the earlier "the store
    dominates against ~450 for everything else" framing was only half right (the ~450 is real;
    the store does not always win).

    The fanout term (:data:`_GF_MATVEC_ROW_FANOUT_DEFAULT`, divided by
    :data:`_GF_CHUNK_DIVISOR_ANCHORS`) closes a gap this docstring previously conceded: the
    matvec's raw output is materialized whole, unpartitioned, before routing and pruning. It was
    added in round 8 (``doc/plans/dc_smo_memory.md``) on the strength of being a real, code-
    verified allocation -- **not**, as a retracted first draft of that round claimed, because it
    was needed to explain an OOM. It was not: round 7's resident-adjusted budget already refuses
    that crash's configuration without it. Sizing it wrongly has a real cost in the other
    direction -- an over-priced version of this term cut the affordable color count 25 -> 5 on
    the same geometry, i.e. most of the GF phase's concurrency -- so it is sized on measurement,
    at the largest basis measured, with the chunking credit the chunked apply actually earns.

    Since the reort projection now streams the store chunk by chunk, the old
    ``(n_rows x n_cols)`` gather transient (which peaked at ~1.85x the store) is gone and
    is no longer modelled.

    Parameters
    ----------
    n_dets : int
        Global determinant count (the ``truncation_threshold`` being considered).
    n_spin_orbitals : int
        Determinant bit width.
    block_width : int
        Block width ``p`` of the GF block Lanczos (number of seed vectors of the unit).
    reort : bool
        Whether the run fully reorthogonalizes; ``True`` retains the Krylov store.
    ranks : int
        MPI ranks sharing this basis (the unit's sub-communicator size under
        ``run_units_distributed``). Peak bytes scale with the *binding* rank, not the
        mean: ``local_rows`` is the mean local determinant count times
        :func:`_routing_skew_factor`, ``routing_hash``'s measured max/mean skew at this
        rank count -- the OOM killer fires on the heaviest rank's share of a hash-
        distributed basis, not the average one. This is why a color split into few ranks
        (a small unit under ``run_units_distributed``) is not simply "mean x safety
        margin": the skew is small at few ranks (1.08x at 4) and large at many (2.79x at
        256), so it must be evaluated at the unit's own rank count, not the job's.
        :func:`estimate_gs_peak_bytes` deliberately does **not** apply this factor: the
        ground-state solve spans the full communicator, its measured skew there (1.62x
        on the SrMnO3 archive's own final cycle) sits inside ``DEFAULT_MEMORY_SAFETY``,
        and the cap it produces is what the whole double-counting search is calibrated
        against -- moving it would change ``dc_search.resolve_cap_at_max``'s behaviour on
        every DC iteration, a much larger change than this function's docstring should
        decide by itself.
    n_blocks : int, optional
        Krylov blocks retained at ``reort on``. Defaults to the invariant-subspace
        bound ``ceil(n_dets / block_width)`` (worst case).
    krylov_dtype : optional
        Storage dtype of the Krylov basis. ``complex64`` halves the store and is legal
        only for ``FULL`` (see :func:`_krylov_itemsize`).
    row_fanout : float, optional
        The workload's whole-step de-duplicated row fan-out of one matvec, measured at GF entry
        (``gf_units.measure_gf_row_fanout``, the same measurement that produced the default).
        ``None`` uses :data:`_GF_MATVEC_ROW_FANOUT_DEFAULT`, measured on SrMnO3: on CrI3 (spin-orbit,
        raw image 51-87 against SrMnO3's 19) that default under-predicted the sparse path ~2x.

    Returns
    -------
    int
        Predicted per-rank peak bytes.
    """
    local_rows = ceil(n_dets / max(1, ranks) * _routing_skew_factor(ranks))
    key_heap = _key_heap_bytes(n_spin_orbitals)
    basis_bytes = local_rows * (bytes_per_determinant(n_spin_orbitals) + _PY_BASIS_OVERHEAD_BYTES)
    row_bytes = _COMPLEX_BYTES * block_width + key_heap + _SD_STRUCT_BYTES
    fanout = _GF_MATVEC_ROW_FANOUT_DEFAULT if row_fanout is None else float(row_fanout)
    live_bytes = 3 * local_rows * row_bytes
    # The recurrence's transient matvec fanout: `wp_raw = h_op.apply_block(q_curr, ...)` inside
    # `lanczos_step` is NOT hash-partitioned -- it is everything this rank's rows reach
    # under H, before `redistribute_block` routes rows to their eventual owners and the cap
    # prunes admissions (see `_GF_MATVEC_ROW_FANOUT_DEFAULT`'s derivation). Priced at the same
    # `row_bytes` per row as the other live blocks, and divided by the measured saving the
    # row-chunked apply actually delivers at the configured chunk count
    # (`_GF_CHUNK_DIVISOR_ANCHORS` -- ~1.9x at the default of 4, NOT the full chunk count, since
    # chunks reach overlapping sets). Reading the knob matters: `APPLY_ROW_CHUNKS=1` is the
    # supported escape hatch for a bit-identical run, and on that path the divisor is 1.
    #
    # Chunking always applies wherever this estimate is used: `_lanczos_step.pxi` chunks whenever
    # the step has a redistribute to bound, which is true for any basis under a finite
    # `truncation_threshold` (a `_CappedBasisProxy` sets `caps_growth`, serial or not), and a
    # finite cap is exactly the case this function is called to size.
    #
    fanout_bytes = ceil(local_rows * fanout / _gf_chunk_divisor(config.APPLY_ROW_CHUNKS.get())) * row_bytes
    store_bytes = 0
    if _retains_krylov(reort):
        if n_blocks is None:
            n_blocks = ceil(n_dets / max(1, block_width))
        itemsize = _krylov_itemsize(reort, krylov_dtype)
        store_bytes = local_rows * (itemsize * block_width * n_blocks + 2 * key_heap + _KRYLOV_NODE_BYTES)
    return basis_bytes + live_bytes + fanout_bytes + store_bytes


#: The pre-Phase-4 coupled-regime assumption ``num_wanted ~= _GS_COUPLED_NUM_WANTED_RATIO *
#: block_width`` (``cipsi_solver.expand``'s ``num_wanted = 2 * len(psi_refs)`` against
#: ``block_width = len(psi_refs) + 1``, true only while ``GS_MAX_BLOCK_WIDTH`` is unset). A
#: single source of truth for both :func:`_gs_krylov_columns`'s default and
#: :func:`log_memory_budget`'s warning message, so the two cannot silently drift apart.
_GS_COUPLED_NUM_WANTED_RATIO = 2


#: The thermal window solve's shape, which the ground state's second phase is priced with. Each mirrors
#: a constant of the solve itself and a test pins the pair: ``cipsi_solver._EIGENSTATE_PAD`` (retention
#: requested beyond the states found) and ``_MIN_RANDOM_COLUMNS`` (generic columns in the start block).
_WINDOW_EIGENSTATE_PAD = 10
_WINDOW_RANDOM_COLUMNS = 4
#: Copies of the Krylov basis alive in the window solve. Measured on NiO linked-chain iteration 1
#: (``solver_trace`` ``gs_phase_memory``; ``KrylovColumnStore`` capacity): the restart store holds the
#: ``gs_krylov_blocks`` columns (196 at a block of 7 and 13 retained) and the initial sweep's own basis
#: holds the same again while the store is filled, so the phase costs 9.4 kB per determinant against
#: 3.1 kB per copy.
_WINDOW_KRYLOV_COPIES = 2


def gs_krylov_blocks(n_dets, block_width, num_wanted):
    """Krylov depth, in blocks, of a ground-state window solve that starts by retaining ``num_wanted`` vectors.

    The single definition: :func:`impurityModel.ed.eigensolvers.solve_window` sizes its subspace with it
    and :func:`_gs_krylov_columns` prices the retained store with it, so the estimate cannot drift from
    the solve. ``k = ceil(num_wanted / p)`` blocks are retained across a restart and ``3k + 20`` more are
    built after them, bounded by what the basis can hold (``n_dets // p - 1`` blocks, since the sweep
    needs room for a trailing residual). A window wider than ``num_wanted`` grows the retained set at a
    restart head; that growth is not priced here.
    """
    p = max(1, block_width)
    k = ceil(max(1, num_wanted) / p)
    return max(k + 1, min(4 * k + 20, max(2, n_dets // p - 1)))


def _gs_krylov_columns(n_dets, block_width, num_wanted=None):
    """Peak column count of the retained dense Krylov store, at the ground-state default ``reort=True``.

    ``p * gs_krylov_blocks(...)``. ``num_wanted`` is the initial retention the solve is asked for;
    ``None`` assumes ``2 * block_width``, the relationship that holds while it tracks the block width 1:1
    (``GS_MAX_BLOCK_WIDTH`` unset).
    """
    p = max(1, block_width)
    nw = _GS_COUPLED_NUM_WANTED_RATIO * p if num_wanted is None else num_wanted
    return p * gs_krylov_blocks(n_dets, p, nw)


def resolve_gs_block_width(default=4):
    """The ground-state Lanczos block width to size a memory estimate with.

    Returns the configured :data:`config.GS_MAX_BLOCK_WIDTH` cap when set (Phase 4,
    ``doc/plans/dc_smo_performance.md``); otherwise ``default``, a placeholder -- the real,
    uncapped width grows with the warm-start manifold (``cipsi_solver.get_eigenvectors``) and
    has no static bound this function can report honestly. :func:`log_memory_budget` prints a
    warning on that unset path rather than letting the fallback look like a measured number.

    Parameters
    ----------
    default : int
        Value to return when the knob is unset (the historical ``block_width=4``).

    Returns
    -------
    int
        Block width to feed :func:`estimate_gs_peak_bytes` / :func:`suggest_gs_truncation_threshold`.
    """
    configured = config.GS_MAX_BLOCK_WIDTH.get()
    return default if configured is None else configured


def resolve_gs_num_wanted():
    """Eigenstate count to size a ground-state memory estimate with, or ``None`` when unset.

    The twin of :func:`resolve_gs_block_width`, and deliberately shaped the same way: it reports
    the configured :data:`config.GS_NUM_WANTED` and otherwise ``None``, letting
    :func:`estimate_gs_peak_bytes` fall back to its ``2 * block_width`` assumption and
    :func:`log_memory_budget` warn that the number is a guess.

    No default is invented here. The kept manifold grows with basis size and saturates at a
    workload-specific value (measured 44 / 87 / ~105 at 20,000 / 100,000 / 949,834 determinants on
    SrMnO3), so any constant would silently mis-size every cap it touched; an honest warning beats
    a confident wrong number. See ``doc/plans/dc_smo_memory.md``.

    Returns
    -------
    int or None
        ``num_wanted`` for :func:`estimate_gs_peak_bytes` / :func:`suggest_gs_truncation_threshold`.
    """
    return config.GS_NUM_WANTED.get()


def estimate_gs_peak_bytes(
    n_dets,
    n_spin_orbitals,
    block_width=4,
    ranks=1,
    nnz_per_state=_UNMEASURED_NNZ_PER_STATE,
    num_wanted=None,
    selection_fanout=_UNMEASURED_SELECTION_FANOUT,
    window_states=0,
):
    """Predicted per-rank peak bytes of the ground-state (CIPSI + array-kernel) path.

    Counts the ``Basis`` bookkeeping and the CSR Hamiltonian snapshot (both hash
    distributed, ~1/ranks per rank), the array kernel's chunked reduce-scatter matvec
    transient (``_block_ops.pxi``'s ``block_apply``, post row-chunking: bounded by
    ``max(counts)`` -- the largest single rank's local row/column count under the hash
    partition, approximated here as ``local`` since a materially skewed partition, not
    ``global_N``, is now the risk this term misses -- see :data:`DEFAULT_MEMORY_SAFETY`,
    which is what absorbs it: this function has no way to see another rank's share), the
    retained dense Krylov blocks at the ground-state default ``reort=True``, and the
    CIPSI selection round's own transient (``selection_bytes`` below).

    The selection term is what this function was missing until
    ``doc/plans/dc_smo_memory.md``: a production SrMnO3 double-counting search was
    OOM-killed at a basis this function (pre-fix) predicted needed 2.5 GiB/rank, of a
    5 GiB/rank budget -- 15-23x too optimistic across every plausible choice of its other
    inputs, because nothing here charged for ``CIPSISolver.determine_new_Dj``'s own
    per-cycle arrays (``_apply_block_and_redistribute``'s redistributed ``H|psi_ref>``
    block, ``_candidate_overlaps_and_energies``'s coupling matrix, ``_score_candidates``'s
    Epstein-Nesbet temporaries), which scale with the *raw* candidate connectivity, not
    with the basis or the stored Hamiltonian this function already counted.

    Parameters
    ----------
    n_dets : int
        Global determinant count (the ``truncation_threshold`` being considered).
    n_spin_orbitals : int
        Determinant bit width.
    block_width : int
        Lanczos block width (number of sought eigenvectors). Every production call site now
        resolves this via :func:`resolve_gs_block_width`, which reads the configured
        ``GS_MAX_BLOCK_WIDTH`` cap (Phase 4) when set. The default ``4`` here is only reached
        when that knob is unset, in which case it is a placeholder, not a measurement: Phase 0
        found the real width growing with the determinant cap itself (2-16 at cap 2000,
        105-315 at the ~1M production cap that crashed), so it has no honest static bound until
        the knob is set. :func:`log_memory_budget` warns on that path. Also the width
        ``selection_bytes`` sizes: the selection round's own block width is
        ``len(psi_ref)``, which tracks this same quantity (see
        ``cipsi_solver.CIPSISolver.expand``'s warm-start feedback loop).
    ranks : int
        MPI ranks sharing the basis.
    nnz_per_state : int
        Stored Hamiltonian elements per basis state (measure on a small run; grows with
        the number of one-/two-body terms). Not the same quantity as ``selection_fanout``
        below -- this is the *pruned, stored* matrix; measured 6.4 on SrMnO3 against a raw
        connectivity of ~41 (``doc/plans/dc_smo_memory.md``), so conflating the two would
        undercount the selection term by an order of magnitude.
    num_wanted : int, optional
        Forwarded to :func:`_gs_krylov_columns`; ``None`` assumes ``2 * block_width`` (the
        pre-Phase-4 coupled regime -- still the best available default even when
        ``GS_MAX_BLOCK_WIDTH`` caps ``block_width``, since ``num_wanted`` is *not* capped by that
        knob and has no static bound tighter than ``n_dets`` itself; substituting ``n_dets`` here
        turns this term quadratic in ``n_dets`` and makes the estimate useless rather than safe
        (found by review -- do not reintroduce it). The honest fix is a measured value from the
        same width sweep that sets ``GS_MAX_BLOCK_WIDTH`` (Phase 0 recorded the real ratio
        growing to ~30x this default at production scale); pass it here once measured, the same
        way ``nnz_per_state`` is a measured, not derived, input.
    selection_fanout : int
        Candidate determinants a CIPSI selection round connects to, per basis determinant,
        *before* pruning (see :data:`_UNMEASURED_SELECTION_FANOUT`). Deliberately not threaded
        through :func:`suggest_gs_truncation_threshold`/:func:`log_memory_budget` yet -- unlike
        ``nnz_per_state`` and ``num_wanted``, no measured value from a real width sweep exists
        for it (that sweep needs the multi-rank run ``doc/plans/dc_smo_memory.md`` Phase 1
        describes); every production call site therefore gets this conservative default,
        which is deliberately biased toward *over*-predicting the peak -- the failure mode
        this term exists to close was the model being too optimistic, not too pessimistic.

    window_states : int
        States the thermal window solve is expected to hold (``GsConnectivity.window_states``). When
        positive the estimate is the larger of two phases -- the class expansions (everything above) and
        the window solve, whose start block is those states plus :data:`_WINDOW_RANDOM_COLUMNS` generic
        columns (the warm block capped at ``GS_MAX_BLOCK_WIDTH`` when set), retaining
        ``GS_NUM_WANTED`` or the states plus :data:`_WINDOW_EIGENSTATE_PAD`, with the Krylov basis held
        :data:`_WINDOW_KRYLOV_COPIES` times. ``0`` prices the class expansions alone.

    Returns
    -------
    int
        Predicted per-rank peak bytes.
    """
    local = ceil(n_dets / max(1, ranks))
    basis_bytes = local * (bytes_per_determinant(n_spin_orbitals) + _PY_BASIS_OVERHEAD_BYTES)
    csr_bytes = local * nnz_per_state * _CSR_BYTES_PER_NNZ
    # The matvec's reduce-scatter transient, plus the (local, w) result. The send and receive
    # buffers each hold one row block per neighbour -- degree x local x w complex, both alive at
    # once -- chunked over columns so neither exceeds GS_MATVEC_EXCHANGE_BYTES
    # (mpi_comm.MatvecExchangePlan).
    # The orbital hash reaches every peer (240 of 240 measured); only the nibble hash's graph is sparse.
    degree_cap = ranks - 1 if config.ROUTING_HASH.get() == "orbital" else _MATVEC_EXCHANGE_DEGREE_DEFAULT
    degree = min(max(ranks - 1, 0), degree_cap)
    per_buffer = min(config.GS_MATVEC_EXCHANGE_BYTES.get(), degree * local * block_width * _COMPLEX_BYTES)
    exchange_bytes = 2 * per_buffer
    replicated_bytes = local * block_width * _COMPLEX_BYTES + exchange_bytes
    krylov_bytes = local * _gs_krylov_columns(n_dets, block_width, num_wanted) * _COMPLEX_BYTES
    # CIPSI selection round transient (doc/plans/dc_smo_memory.md): `local * selection_fanout`
    # approximates this rank's local candidate-row count the same way `local * nnz_per_state`
    # approximates the stored CSR nnz above -- a different, larger quantity (raw connectivity
    # before pruning), times `block_width` reference columns, times the per-pair cost that
    # survives Phase 2's rewrite of `_apply_block_and_redistribute` /
    # `_candidate_overlaps_and_energies` / `_score_candidates`.
    # Calibrated against the one-shot apply; the row-chunked default (APPLY_ROW_CHUNKS=4)
    # holds ~1/2.8 of that on the step that set the constant, so this is now an upper bound
    # (deliberately: the model's failure mode was optimism, see GS_MEMORY_BUDGET_SAFETY).
    selection_bytes = local * selection_fanout * block_width * _SELECTION_BYTES_PER_PAIR
    class_phase = basis_bytes + csr_bytes + replicated_bytes + krylov_bytes + selection_bytes
    if window_states <= 0:
        return class_phase
    # The thermal window solve: the same basis and operator, a start block of the window's states plus
    # generic columns, and the Krylov basis it builds around them.
    warm = window_states
    width_cap = config.GS_MAX_BLOCK_WIDTH.get()
    if width_cap is not None:
        warm = min(warm, width_cap)
    p_win = warm + _WINDOW_RANDOM_COLUMNS
    wanted = num_wanted if num_wanted is not None else window_states + _WINDOW_EIGENSTATE_PAD
    per_buffer = min(config.GS_MATVEC_EXCHANGE_BYTES.get(), degree * local * p_win * _COMPLEX_BYTES)
    window_replicated = local * p_win * _COMPLEX_BYTES + 2 * per_buffer
    window_krylov = _WINDOW_KRYLOV_COPIES * local * _gs_krylov_columns(n_dets, p_win, wanted) * _COMPLEX_BYTES
    # The selection round's reference block is the kept manifold, not the Lanczos block: as wide as the
    # states the caller says it converges (`GS_NUM_WANTED`) or, failing that, the states found on the seed.
    selection_width = max(window_states, num_wanted or 0)
    window_selection = local * selection_fanout * selection_width * _SELECTION_BYTES_PER_PAIR
    window_phase = basis_bytes + csr_bytes + window_replicated + window_krylov + window_selection
    return max(class_phase, window_phase)


def _read_cgroup_int(path):
    """Integer content of a cgroup file; ``None`` on missing file or non-numeric (``max``)."""
    try:
        with open(path) as f:
            text = f.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _cgroup_available_bytes(proc_path="/proc/self/cgroup", v2_root="/sys/fs/cgroup", v1_root="/sys/fs/cgroup/memory"):
    """Tightest memory headroom (limit - current usage) over this process's cgroup ancestors.

    Job schedulers (SLURM) enforce ``--mem`` through cgroup limits, which can sit far
    below the node's ``MemAvailable`` on shared allocations. Handles cgroup v2
    (``memory.max``/``memory.current``) and v1 (``memory.limit_in_bytes``/
    ``memory.usage_in_bytes``); returns ``None`` when no limit applies (unlimited,
    non-Linux, or unreadable hierarchy).
    """
    try:
        with open(proc_path) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    headroom = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy_id, controllers, cgroup_path = parts
        if hierarchy_id == "0" and not controllers:
            base, limit_name, usage_name = v2_root, "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            base, limit_name, usage_name = v1_root, "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        stop = os.path.normpath(base)
        node = os.path.normpath(os.path.join(base, cgroup_path.lstrip("/")))
        while node.startswith(stop):
            limit = _read_cgroup_int(os.path.join(node, limit_name))
            if limit is not None and limit < _CGROUP_UNLIMITED:
                usage = _read_cgroup_int(os.path.join(node, usage_name)) or 0
                headroom = min(headroom, max(0, limit - usage)) if headroom is not None else max(0, limit - usage)
            if node == stop:
                break
            node = os.path.dirname(node)
    return headroom


def _node_available_bytes():
    """Available bytes on this node, respecting the enforced cgroup limit.

    The minimum of ``MemAvailable`` from /proc/meminfo (sysconf fallback) and the
    cgroup memory headroom (:func:`_cgroup_available_bytes`) — the latter is what the
    kernel OOM-kills against under a scheduler-constrained allocation.
    """
    available = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    if available is None:
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    cgroup = _cgroup_available_bytes()
    return available if cgroup is None else min(available, cgroup)


def available_bytes_per_rank(comm=None):
    """Available RAM per MPI rank, consistent across the communicator.

    .. warning:: **Collective on** ``comm``: every rank must call this (it splits a
       shared-memory sub-communicator to count ranks per node and min-reduces the
       result). Never gate the call on rank-local state.

    The node's ``MemAvailable`` is divided by the number of ranks on that node
    (``MPI.COMM_TYPE_SHARED`` split, freed immediately at this synchronized point; the
    ranks-per-node count is cached **on the communicator**, as an MPI attribute, so it cannot
    outlive it -- see :data:`_RANKS_PER_NODE_KEYVAL`). The global minimum is returned so all ranks
    agree on one budget.

    Parameters
    ----------
    comm : MPI communicator, optional
        ``None`` means serial: the node's available bytes are returned directly.

    Returns
    -------
    int
        Available bytes per rank (communicator-wide minimum).
    """
    node_bytes = _node_available_bytes()
    if comm is None or comm.size == 1:
        return node_bytes
    return comm.allreduce(node_bytes // max(1, ranks_per_node(comm)), op=MPI.MIN)


def ranks_per_node(comm):
    """Ranks of ``comm`` sharing this rank's node (1 for ``None``), cached on the communicator.

    .. warning:: **Collective on** ``comm`` the first time (a ``COMM_TYPE_SHARED`` split, freed at
       once); afterwards it reads the cached attribute. A sub-communicator counts only its own
       ranks on the node -- a GF colour's count is not the node's -- so callers that divide the
       node's memory take it from the full communicator.
    """
    if comm is None or comm.size == 1:
        return 1
    ranks_on_node = None if _RANKS_PER_NODE_KEYVAL is None else comm.Get_attr(_RANKS_PER_NODE_KEYVAL)
    if ranks_on_node is None:
        shared = comm.Split_type(MPI.COMM_TYPE_SHARED)
        ranks_on_node = shared.size
        shared.Free()
        if _RANKS_PER_NODE_KEYVAL is not None:
            comm.Set_attr(_RANKS_PER_NODE_KEYVAL, ranks_on_node)
    return int(ranks_on_node)


def absolute_rss_budget(safety, available, resident_bytes):
    """The rank's share of node RAM as an **absolute** RSS ceiling: ``safety * (available +
    resident)``.

    ``available_bytes_per_rank`` is ``MemAvailable / ranks_on_node`` -- memory that is *free*,
    already net of what this process holds. ``safety * available`` is therefore an *increment*
    allowance, and comparing it against a process's *absolute* RSS mixes two quantities. Adding
    ``resident`` back before applying ``safety`` recovers the rank's whole share, which is what
    an absolute RSS reading may be measured against.

    That confusion is not hypothetical: it pinned the SrMnO3 cubic gap-DC search at its seed
    basis in every sector after the first, because the process sat at 2.5 GiB resident against a
    ``0.5 * 4.9 = 2.45 GiB`` budget and the guard read negative headroom before doing any work
    (``doc/plans/dc_smo_memory.md``, round 9).

    ``resident_bytes`` of ``None`` or ``0`` degrades to ``safety * available``, the pre-2026-09
    behaviour, so a caller that cannot measure its own RSS is no worse off than before.

    **On the reduction directions**: production callers pass a MIN-reduced ``available``
    (:func:`available_bytes_per_rank`) and a MAX-reduced ``resident``
    (:func:`resident_bytes_per_rank`). That is deliberately the worst case on both terms, and it
    means the sum is *not* any single rank's quantity -- do not reason about it as one.
    """
    resident = 0.0 if resident_bytes is None else max(0.0, float(resident_bytes))
    return safety * (float(available) + resident)


def _resident_adjusted_budget(safety, available, resident_bytes):
    """The head*room* form of :func:`absolute_rss_budget`: how much more this process may add.

    ``safety * available`` by default, tightened to ``absolute_rss_budget(...) - resident`` when
    ``resident_bytes`` is given (see :func:`max_unit_dets_within_budget`'s ``resident_bytes``
    parameter for the derivation), and floored at ``(1 - safety) * safety * available``.

    **The floor, and why not the old fallback.** The headroom ``safety * available - (1 - safety)
    * resident`` falls linearly with the resident set and reaches zero at ``resident =
    safety * available / (1 - safety)``. It used to fall back to the full ``safety * available``
    past that point, so a process that was *heavier* got the *loosest* budget -- a 40x jump
    across the zero crossing, and the regime a ground-state guard event leaves behind. It also
    must not shrink to zero: that caps a Green's-function unit at one determinant, which is
    garbage physics rather than safety, and the resident reading counts MPI shared memory that
    is over-counted per rank. The floor is the part of the free-memory allowance the resident
    set cannot have consumed; the budget is continuous and never increases with ``resident``.
    What is actually allocated is policed at run time by the measured guards, not by this.

    Callers that compare against an *absolute* RSS reading want :func:`absolute_rss_budget`
    instead; the two differ by exactly ``resident``, and picking the wrong one is the defect
    described there.
    """
    budget = safety * available
    if resident_bytes is not None and resident_bytes > 0:
        headroom = absolute_rss_budget(safety, available, resident_bytes) - float(resident_bytes)
        budget = max(headroom, max(0.0, 1.0 - safety) * safety * available)
    return budget


def resident_bytes_per_rank(comm=None):
    """This process's resident set (:func:`resident_set_bytes`), MAX-reduced over ``comm``.

    .. warning:: **Collective on** ``comm``. Every rank must reach it; never gate the call on
       rank-local state (CLAUDE.md's MPI rules). The lowercase ``allreduce`` is safe here only
       because the payload is a plain Python ``int`` -- an ndarray payload deadlocks
       (see the ``mpi4py`` lowercase-allreduce note).

    MAX rather than mean: the budget has to hold on the heaviest rank, and ``routing_hash`` is
    deliberately locality-preserving, so the busiest rank owns ~2.79x the mean at 256 ranks.
    """
    resident = resident_set_bytes()
    if comm is None or comm.size == 1:
        return resident
    return comm.allreduce(resident, op=MPI.MAX)


def max_unit_dets_within_budget(
    n_spin_orbitals,
    block_width,
    reort,
    ranks,
    comm,
    safety=DEFAULT_MEMORY_SAFETY,
    krylov_dtype=None,
    resident_bytes=None,
    row_fanout=None,
):
    """Largest per-unit ``truncation_threshold`` whose predicted GF peak fits ``ranks`` ranks.

    .. warning:: **Collective on** ``comm`` (calls :func:`available_bytes_per_rank`).

    The unit-level inversion of :func:`estimate_gf_peak_bytes` (which is where
    :func:`_routing_skew_factor` lives): given the rank count of the color a unit actually
    landed on, the largest cap that basis can fill. ``gf_units`` uses it both ways round -- to
    size an auto GF cap for the colors it has, and to cut the color count until every color can
    afford a given cap (``_colors_affording``).

    ``resident_bytes`` is what the process already holds at GF entry; with it the budget is the
    resident-adjusted headroom (:func:`_resident_adjusted_budget`), the one the GF memory guard
    then polices.

    Exponential search then bisection (:func:`_largest_fitting`).

    Parameters
    ----------
    n_spin_orbitals : int
        Determinant bit width.
    block_width : int
        Widest unit's seed count (GF block width) about to run on this color.
    reort : bool or None
        GF reorthogonalization mode.
    ranks : int
        Ranks in this unit's color -- the color's own ``split_basis.comm.size`` at the split
        site, **not** ``comm.size`` and **not** the mean ``comm.size // n_colors``
        (``_pack_units`` apportions ranks proportionally to bin mass, so colors differ).
    comm : MPI communicator
        The full communicator (``available_bytes_per_rank`` reads the per-node memory
        budget from it; the search itself is rank-local once the budget is known).
    safety : float
        Fraction of available RAM to budget (default ``DEFAULT_MEMORY_SAFETY``).
    krylov_dtype : optional
        Krylov store dtype; ``complex64`` halves the store and so raises the cap.
    row_fanout : float, optional
        See :func:`estimate_gf_peak_bytes`.
    resident_bytes : int, optional
        What this rank already holds when the GF phase starts (``current_rss_bytes()``,
        MAX-reduced over the communicator by the caller). ``None`` (default) reproduces the
        pre-2026-09-14 budget, ``safety * available``, and with it this function cannot bind
        (see above).

        Given it, the budget becomes ``safety * (available + resident) - resident``: the
        process may occupy at most ``safety`` of its total per-rank share, it already holds
        ``resident``, so the GF phase may *add* only the difference. This is a strictly
        tighter bound than ``safety * available`` (by ``resident * (1 - safety)``) and it is
        the constraint the color inversion structurally cannot express -- that inversion runs
        against *remaining* headroom, which is a snapshot taken before every rank on the node
        grows its unit basis at once.

        ``available`` is node ``MemAvailable`` divided by ranks-per-node, so it is already
        net of what this process holds; adding ``resident`` back reconstructs the rank's total
        share before applying ``safety`` to it. If the process is already over its safety
        share the difference is non-positive, which would cap the GF at the 1-determinant
        floor and silently destroy the physics; the headroom is therefore floored at
        ``(1 - safety) * safety * available`` (see :func:`_resident_adjusted_budget`).

    Returns
    -------
    int
        Largest determinant count (at least 1) whose predicted per-rank GF peak, at
        ``ranks``, fits the budget described above.
    """
    budget = _resident_adjusted_budget(safety, available_bytes_per_rank(comm), resident_bytes)

    def fits(n):
        return (
            estimate_gf_peak_bytes(
                n,
                n_spin_orbitals,
                block_width,
                reort,
                ranks=ranks,
                krylov_dtype=krylov_dtype,
                row_fanout=row_fanout,
            )
            <= budget
        )

    return _largest_fitting(fits)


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
    block_width=None,
    nnz_per_state=None,
    verbose=True,
    label="",
    gs_num_wanted=None,
    warn_if_over=True,
    connectivity=None,
):
    """Predict the ground-state peak for a cap, print it on rank 0, warn if it will not fit.

    .. warning:: **Collective on** ``comm`` (calls :func:`available_bytes_per_rank`).
       Call it unconditionally on every rank; only the printing is gated on
       ``verbose``/rank 0, so per-rank verbosity flags are safe.

    Ground state only: the Green's-function units are sized separately, at GF entry, for their
    own path (``gf_units``), so a GF figure here -- priced at the GS cap on the whole
    communicator -- would describe a solve that never runs.

    Parameters
    ----------
    truncation_threshold : int or float
        The ground-state cap (``inf`` reports "uncapped" and only the availability figure).
    n_spin_orbitals : int
        Determinant bit width.
    comm : MPI communicator, optional
    block_width, gs_num_wanted : int, optional
        GS sizing inputs; ``None`` reads :func:`resolve_gs_block_width` /
        :func:`resolve_gs_num_wanted`, as the sizing itself does.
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

    Returns
    -------
    dict
        ``{"available_per_rank", "gs_peak", "fits"}`` (``gs_peak`` is ``None`` when uncapped).
    """
    if block_width is None:
        block_width = resolve_gs_block_width()
    if gs_num_wanted is None:
        gs_num_wanted = resolve_gs_num_wanted()
    connectivity = _connectivity_or_unmeasured(connectivity)
    nnz_per_state, selection_fanout, window_states = _connectivity_inputs(connectivity, nnz_per_state)
    ranks = comm.size if comm is not None else 1
    rank = comm.rank if comm is not None else 0
    available = available_bytes_per_rank(comm)
    uncapped = truncation_threshold is None or not (truncation_threshold < float("inf"))
    gs = None
    fits = False
    if not uncapped:
        gs = estimate_gs_peak_bytes(
            int(truncation_threshold),
            n_spin_orbitals,
            block_width,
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
        if config.GS_MAX_BLOCK_WIDTH.get() is not None and gs_num_wanted is None and not uncapped:
            print(
                f"{prefix}GS_MAX_BLOCK_WIDTH is set but gs_num_wanted was not supplied (GS_NUM_WANTED): the "
                f"ground-state Krylov term assumes {_GS_COUPLED_NUM_WANTED_RATIO}*block_width eigenstates, which "
                "under-counts the manifold at production scale.",
                flush=True,
            )
    if warn_if_over and not uncapped and not fits and rank == 0:
        print(
            f"{prefix}WARNING determinant cap: the ground-state cap {int(truncation_threshold):,} is predicted to "
            f"need {format_bytes(gs)}/rank against {format_bytes(available)} available; it is kept as set. "
            "(The model can be far off at scale; the memory guard reports what is actually used.)",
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
    block_width=None,
    gs_num_wanted=None,
    nnz_per_state=None,
    safety=DEFAULT_MEMORY_SAFETY,
    connectivity=None,
    available=None,
):
    """Largest ground-state cap whose predicted peak (:func:`estimate_gs_peak_bytes`) fits in RAM.

    ``available`` (bytes per rank, replicated) is a sample already taken (:class:`MemoryBudget`); ``None`` samples
    one here.

    .. warning:: **Collective on** ``comm`` (calls :func:`available_bytes_per_rank`).

    Sized on the ground-state path alone. The Green's-function units are sized separately, at GF
    entry, from the memory actually available then (``gf_units.run_units_distributed``), so their
    block width must not shrink the ground state's cap -- charging the GF width to the GS terms
    (the old ``max(gs, gf)`` sizing) cost the self-energy driver 1.5-2.9x of its cap against the
    double-counting search, which never builds a GF, for the same model.

    ``block_width`` and ``gs_num_wanted`` default to the configured
    :func:`resolve_gs_block_width` / :func:`resolve_gs_num_wanted`, exactly what every driver and
    the double-counting search pass, so all of them size the same ground state the same way.
    ``connectivity`` (:class:`~impurityModel.ed.gs_connectivity.GsConnectivity`) carries the two inputs
    that belong to the model: stored elements per determinant and the selection fan-out. ``None`` is
    the SrMnO3 constants, for callers with no operator.
    """
    if block_width is None:
        block_width = resolve_gs_block_width()
    if gs_num_wanted is None:
        gs_num_wanted = resolve_gs_num_wanted()
    nnz_per_state, selection_fanout, window_states = _connectivity_inputs(
        _connectivity_or_unmeasured(connectivity), nnz_per_state
    )
    budget = safety * (available_bytes_per_rank(comm) if available is None else float(available))
    ranks = comm.size if comm is not None else 1
    return _largest_fitting(
        lambda n: (
            estimate_gs_peak_bytes(
                n,
                n_spin_orbitals,
                block_width,
                ranks,
                nnz_per_state,
                num_wanted=gs_num_wanted,
                selection_fanout=selection_fanout,
                window_states=window_states,
            )
            <= budget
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
        tail = "" if force else " (Printed once per calculation.)"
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
    safety=DEFAULT_MEMORY_SAFETY,
    connectivity=None,
    ledger=None,
):
    """Resolve a driver's ``truncation_threshold`` into a :class:`CapPolicy`, and log it.

    .. warning:: **Collective on** ``comm``: the provenance is broadcast from rank 0 and the
       memory probe is collective. Call it unconditionally on every rank.

    An auto cap is sized on the ground-state path alone
    (:func:`suggest_gs_truncation_threshold`), identically for every driver; the GF cap of an
    auto policy is left unset for the GF stage to size (``gf_units``).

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
    safety : float
        Fraction of available RAM an auto cap is sized to.
    connectivity : GsConnectivity or callable, optional
        The model's measured connectivity (:func:`~impurityModel.ed.gs_connectivity.measure_gs_connectivity`;
        a zero-argument callable is called, collectively, only if the cap is sized or logged here),
        which every driver measures on the same solver basis so that the double-counting search and the
        self-energy size the same cap. ``None`` falls back to the SrMnO3 constants and the log says so.
    ledger : CapLedger, optional
        Only an auto cap is affected: it is lowered to ``ledger.ceiling`` when that is smaller (the ceiling is
        rank 0's, broadcast), and the cap resolved here is stored in ``ledger.resolved``.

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
    # One memory sample for the cap and the ground state's RSS guard (D1): the guard's backstop is priced from the
    # memory the cap was sized against, not re-sampled per sector. A policy that already carries one keeps it.
    sampled = policy.budget is not None
    if comm is not None:
        sampled = comm.bcast(sampled, root=0)
    budget_sample = policy.budget if sampled else sample_memory_budget(comm, safety)
    if callable(connectivity) and (unresolved or log == "always"):
        # Lazily, and after the broadcast above: only a cap that is sized or reported needs the model's
        # numbers, and the measurement is collective, so every rank reaches it together.
        connectivity = connectivity()
    elif callable(connectivity):
        connectivity = None
    held_by_ceiling = None
    if unresolved:
        gs = suggest_gs_truncation_threshold(
            n_spin_orbitals, comm=comm, safety=safety, connectivity=connectivity, available=budget_sample.available
        )
        if ledger is not None:
            ceiling = ledger.ceiling if comm is None else comm.bcast(ledger.ceiling, root=0)
            if ceiling is not None:
                if int(ceiling) < gs:
                    held_by_ceiling = (int(gs), int(ceiling))
                gs = min(gs, int(ceiling))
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
        )
    # An auto policy leaves the GF cap unset: the Green's-function stage sizes it from its own
    # path's memory at GF entry (gf_units), independently of the ground state's.
    resolved = CapPolicy(gs=gs, gf=policy.gf, from_memory=from_memory, budget=budget_sample)
    if log != "never" and (comm is None or comm.rank == 0):
        # Whatever the verbosity: the one line that says which cap governs and who set it.
        prefix = f"{label}: " if label else ""
        print(f"{prefix}determinant cap: {describe_gs_cap(resolved, held_by_ceiling)}", flush=True)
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


def describe_gs_cap(policy, held_by_ceiling=None):
    """The ground-state half of a :class:`CapPolicy`, in words, for the ``determinant cap:`` line.

    ``held_by_ceiling`` is ``(sized, ceiling)`` when an earlier call's :class:`CapLedger` ceiling lowered this
    auto cap below what the memory probe alone would have allowed; the line then says so.
    """
    ranking = _ranking_sentence(policy)
    if policy.source == "user":
        return f"GS {int(policy.gs):,} (set by you; final -- memory checks warn, never lower it){ranking}"
    if policy.source == "unlimited":
        return "GS unlimited (the measured-memory guard may still hold a basis lower)"
    held = (
        ""
        if held_by_ceiling is None
        else (
            f"; held to {held_by_ceiling[1]:,} by an earlier solve's ceiling "
            f"(memory alone allowed {held_by_ceiling[0]:,})"
        )
    )
    return (
        f"GS {int(policy.gs):,} (auto, sized from available memory for the ground state alone{held}; "
        f"the measured-memory guard may hold it lower){ranking}"
    )


def _proc_status_bytes(key):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def release_freed_heap():
    """Return freed heap to the OS (glibc ``malloc_trim(0)``); rank-local, a no-op elsewhere.

    Called between Green's-function units. The GF memory guard compares *absolute* RSS against its
    budget, and glibc keeps a finished unit's freed arenas mapped (measured ~230 MiB per Lanczos
    solve at 4 ranks), so without this one unit that ran near the budget would leave the next unit
    on the same color over it from its first step -- frozen at its seeds by memory it never used.
    Returns whether a trim was attempted.
    """
    try:
        import ctypes

        return bool(ctypes.CDLL("libc.so.6").malloc_trim(0) >= 0)
    except (OSError, AttributeError):
        return False


def peak_rss_bytes():
    """This process's high-water-mark RSS (``VmHWM`` from /proc/self/status); 0 if unreadable."""
    return _proc_status_bytes("VmHWM:")


def current_rss_bytes():
    """This process's resident set right now (``VmRSS`` from /proc/self/status); 0 if unreadable."""
    return _proc_status_bytes("VmRSS:")


def rss_breakdown():
    """This process's resident set split into ``anon``, ``file`` and ``shmem`` bytes.

    ``VmRSS`` -- what :func:`current_rss_bytes` returns, and what both CIPSI memory guards measure
    -- is the **sum** of these three, and they behave completely differently under MPI:

    ``anon``
        ``RssAnon``: this process's own heap and stacks. What a determinant basis, a Krylov store
        or a selection round's temporaries actually cost, and the only part a code change moves.
    ``shmem``
        ``RssShmem``: pages of shared-memory segments this rank has *touched*. Under an MPI that
        uses shared memory for intra-node transport these are one node-wide pool, so every rank
        counts the same physical pages and a per-rank sum over-reports the node by the
        ranks-per-node factor -- measured at 19.0 GiB summed against 0.39 GiB physically present
        (``doc/plans/dc_smo_memory.md``, round 6). They also do not move ``MemAvailable``.
    ``file``
        ``RssFile``: mapped executables and libraries. Effectively a constant floor.

    Conflating them is how round 5 concluded the ratchet was the solver's own allocations and
    round 9 initially called the crashed run's 2.5 GiB "retained heap": it was largely ``shmem``,
    which no allocator tuning can return (``malloc_trim`` measured 0% at 256 ranks). Any
    attribution of a memory cost to a *site* has to look at ``anon``.

    Returns a dict; values are 0 where ``/proc/self/status`` cannot be read.
    """
    return {
        "anon": _proc_status_bytes("RssAnon:"),
        "file": _proc_status_bytes("RssFile:"),
        "shmem": _proc_status_bytes("RssShmem:"),
    }


def node_shmem_bytes():
    """The node's shared memory in use (``Shmem`` from /proc/meminfo: tmpfs and shared-memory segments, each page
    once); 0 if unreadable."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("Shmem:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


#: ``[n]``: the ranks of the whole calculation on this rank's node while a ground-state sector solve or a
#: Green's-function stage charges shared memory per node (:func:`shared_memory_accounting`); ``[None]``: the guards
#: measure ``VmRSS``. A one-element holder, set and restored only by that context manager.
_SHARED_MEMORY_RANKS = [None]


#: The live :class:`~impurityModel.ed.node_shared.NodeSharedMemory` of this process.
_NODE_SHARED: weakref.WeakSet = weakref.WeakSet()


def charge_once_per_node(memory):
    """Have the memory guards charge this rank its share of ``memory`` (``touched`` bytes over ``ranks`` ranks) from now
    until it is freed. Every rank of the node maps all of it, so ``VmRSS`` holds the whole of it on each of them."""
    _NODE_SHARED.add(memory)


def _others_share_bytes():
    """The part of this rank's ``VmRSS`` that is the other ranks' share of our own node-shared memory."""
    excess = sum(memory.touched - memory.touched // memory.ranks for memory in _NODE_SHARED)
    return min(excess, _proc_status_bytes("RssShmem:")) if excess else 0


def resident_set_bytes():
    """The resident set the memory guards measure: the ground-state (CIPSI) guards and the Green's-function guard
    and fit checks. Rank-local; no collective.

    ``VmRSS`` (:func:`current_rss_bytes`) with our own node-shared memory charged once per node
    (:func:`charge_once_per_node`), unless a :func:`shared_memory_accounting` block is active
    (``GF_SHARED_MEMORY_PER_NODE``): then ``RssAnon + RssFile`` plus the node's ``Shmem`` over the ranks on the node,
    so the node's ranks together are charged its shared pool once instead of once each. Falls back to ``VmRSS``
    where ``/proc/self/status`` has no breakdown.
    """
    ranks = _SHARED_MEMORY_RANKS[0]
    if ranks is None:
        return current_rss_bytes() - _others_share_bytes()
    parts = rss_breakdown()
    if not (parts["anon"] or parts["file"] or parts["shmem"]):
        return current_rss_bytes()
    return parts["anon"] + parts["file"] + node_shmem_bytes() // max(1, int(ranks))


def peak_resident_set_bytes():
    """The high-water mark in the measure of :func:`resident_set_bytes`. Rank-local; no collective.

    ``VmHWM`` (:func:`peak_rss_bytes`) outside a :func:`shared_memory_accounting` block, less the other ranks' share
    of our own node-shared memory while it is alive (never below the peak from before it existed). Inside one,
    ``VmHWM`` has no anon/shmem split, so the shared pages this rank holds *now* (``RssShmem``) are taken out of it
    and the node's share put back: ``VmHWM - RssShmem + Shmem / ranks``, and never below :func:`resident_set_bytes`.
    Shared pages are not handed back while the MPI library keeps its transport pool mapped, so ``RssShmem`` now is
    at least what the peak held; where it grew after the peak, the estimate is low by that growth, and the floor
    at the current resident set bounds the error.
    """
    ranks = _SHARED_MEMORY_RANKS[0]
    if ranks is None:
        excess = _others_share_bytes()
        if not excess:
            return peak_rss_bytes()
        before = max((memory.peak_before for memory in _NODE_SHARED), default=0)
        return max(peak_rss_bytes() - excess, before, resident_set_bytes())
    parts = rss_breakdown()
    if not (parts["anon"] or parts["file"] or parts["shmem"]):
        return peak_rss_bytes()
    own_peak = max(0, peak_rss_bytes() - parts["shmem"])
    return max(own_peak + node_shmem_bytes() // max(1, int(ranks)), resident_set_bytes())


def resident_set_note():
    """How :func:`resident_set_bytes` measures right now, in words for a memory warning."""
    ranks = _SHARED_MEMORY_RANKS[0]
    if ranks is None:
        return "VmRSS, which counts the node's shared memory once per rank"
    return f"own memory plus the node's shared memory divided over its {ranks} ranks"


@contextmanager
def shared_memory_accounting(node_ranks):
    """Within the block, :func:`resident_set_bytes` and :func:`peak_resident_set_bytes` charge shared memory per
    node (``node_ranks``: the whole calculation's ranks on this node, :func:`ranks_per_node` of the full
    communicator; a smaller count only over-charges), when
    ``GF_SHARED_MEMORY_PER_NODE`` is on; otherwise it is a no-op. Rank-local; the knob is uniform (``assert_uniform``),
    so every rank measures the same way. Restores the previous setting on exit."""
    previous = _SHARED_MEMORY_RANKS[0]
    if config.GF_SHARED_MEMORY_PER_NODE.get():
        _SHARED_MEMORY_RANKS[0] = max(1, int(node_ranks))
    try:
        yield
    finally:
        _SHARED_MEMORY_RANKS[0] = previous


def reset_peak_rss():
    """Reset this process's ``VmHWM`` to its current RSS, so the next :func:`peak_rss_bytes` reads
    the peak of what runs *after* this call rather than of the whole process lifetime.

    Writes ``5`` to ``/proc/self/clear_refs`` (Linux >= 4.0; needs no privilege). Returns whether
    it worked -- a caller that cannot reset must treat the peak as cumulative, not as its own.

    Why it exists: ``VmHWM`` never decreases, so once one solve has set a high mark every later
    step's own peak is invisible behind it. The SrMnO3 double-counting crash log shows exactly
    that -- three CIPSI cycles whose selection rounds grew 10x each all reported the previous
    sector's "2.0 GiB" (``doc/plans/dc_smo_memory.md``, round 6).
    """
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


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
    own = reset_peak_rss()
    resident = current_rss_bytes()
    yield record
    peak = peak_rss_bytes()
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
    terms dominate and the comparison calibrates ``_PY_BASIS_OVERHEAD_BYTES`` and
    ``nnz_per_state`` (see ``doc/plans/truncation_reliability.md``).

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
    measured = peak_rss_bytes()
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

    parser = argparse.ArgumentParser(description="Probe per-rank memory and suggest an auto ground-state cap.")
    parser.add_argument("--n-spin-orbitals", type=int, default=120, help="determinant bit width (default 120)")
    parser.add_argument("--safety", type=float, default=DEFAULT_MEMORY_SAFETY, help="fraction of available RAM")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None
    suggestion = suggest_gs_truncation_threshold(args.n_spin_orbitals, comm=comm, safety=args.safety)
    if comm is None or comm.rank == 0:
        cgroup = _cgroup_available_bytes()
        print(f"node available (min of MemAvailable and cgroup headroom): {format_bytes(_node_available_bytes())}")
        print(f"cgroup memory headroom: {format_bytes(cgroup) if cgroup is not None else 'unlimited'}")
    log_memory_budget(suggestion, args.n_spin_orbitals, comm=comm, label=f"auto (safety {args.safety})")


if __name__ == "__main__":
    _main()
