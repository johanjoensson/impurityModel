"""The determinant caps of a calculation: what a user may write, how an automatic cap is sized, what is printed of it.

A cap (``truncation_threshold``) limits the *global* number of Slater determinants of a
:class:`~impurityModel.ed.manybody_basis.Basis`. :func:`resolve_cap_policy` settles it once per calculation, from what
the user asked for, the memory that is free (:mod:`~impurityModel.ed.node_memory`) and the prices of the steps
(:mod:`~impurityModel.ed.memory_estimate`). Only the ground state is sized beforehand; a Green's-function unit grows
until it has converged or the memory is used up (``gf_primitives.SupportDecisions``).
"""

import math
from dataclasses import dataclass, field, replace

from mpi4py import MPI

from impurityModel.ed import config
from impurityModel.ed.memory_estimate import (
    GsConnectivity,
    estimate_gs_peak_bytes,
    estimate_seeds_bytes,
    resolve_gs_num_wanted,
)
from impurityModel.ed.node_memory import (
    MemoryLimit,
    format_bytes,
    peak_rss_bytes,
    reset_memory_warnings,
    settle_memory_limit,
)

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
    if connectivity is None:
        connectivity = GsConnectivity.unmeasured()
    if nnz_per_state is None:
        nnz_per_state = connectivity.nnz_per_state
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
            selection_fanout=connectivity.selection_fanout,
            window_states=connectivity.window_states,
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
    if connectivity is None:
        connectivity = GsConnectivity.unmeasured()
    if nnz_per_state is None:
        nnz_per_state = connectivity.nnz_per_state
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
                selection_fanout=connectivity.selection_fanout,
                window_states=connectivity.window_states,
            )
            <= room
            and estimate_seeds_bytes(n, n_spin_orbitals, ranks, connectivity) <= room
        )
    )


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


def _main():
    """Interactive sizing probe: ``[mpiexec -n R] python -m impurityModel.ed.cap_policy``."""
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
