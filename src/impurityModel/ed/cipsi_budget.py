"""Resource policy of :meth:`CIPSISolver.expand`: the memory guard and the fixed-budget refinement.

* :class:`MemoryGuard` -- the determinant cap (a user cap, one derived from memory, or none) and the two
  measured-RSS mechanisms that may tighten it: a look-ahead bound on each selection round's admission, and
  a trip-wire on the process high-water mark.
* :class:`CapRefiner` -- under a binding cap, keeps the best basis seen across refinement cycles and
  decides when to stop.

Both are driven by replicated inputs only (global sizes, ``MAX``-reduced RSS), so every rank takes the same
decision without a collective of its own.
"""

import numpy as np

from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.memory_estimate import emit_memory_warning, format_bytes, resident_set_note


class MemoryGuard:
    """The determinant cap of one expansion and the memory measurements that may tighten it.

    Parameters
    ----------
    basis : Basis
        The basis being expanded; ``basis.truncation_threshold`` is written back whenever the cap
        tightens, so a caller inspecting it afterwards sees the cap that actually governed the run.
    budget_bytes : int or None
        Per-rank RSS budget. ``None`` disables both mechanisms.
    tighten : bool
        ``True``: the mechanisms may lower the cap (a cap derived from memory, or none). ``False`` (policy
        ``"warn"``): the user's cap is final; the first time the budget is exceeded a warning is recorded in
        :attr:`warning` and printed, nothing is limited.
    memory_cap : int or None
        A cap that memory has already set, in an earlier expansion of this basis: in force from the start.

    Attributes
    ----------
    threshold, capped
        The cap in force (``inf`` when none) and whether it is finite.
    bound
        A look-ahead bound became a *permanent* cap (two consecutive binding rounds, or zero affordable
        growth).
    observed
        A look-ahead bound clamped some round's admission.
    withheld
        Memory actually kept something out of the basis, accumulated over the expansion: a clamped round
        (:attr:`observed`), or a cap cycle / final truncation that the cap this expansion *started* with
        would not have triggered. This is what the truncation report keys off. The trip-wire alone does
        not set it: it can fire on a basis that was never going to grow, which withheld nothing.
    """

    def __init__(self, basis: Basis, budget_bytes, tighten: bool, memory_cap=None):
        self.basis = basis
        self.budget_bytes = budget_bytes
        self.tighten = tighten
        self.threshold = basis.truncation_threshold
        self.capped = bool(np.isfinite(self.threshold))
        self.bound = False
        self.observed = False
        self.withheld = False
        self.initial_threshold = self.threshold
        self.warning = None
        self._tripped = False
        self._streak = 0
        if memory_cap is not None:
            self._lower(memory_cap)

    @property
    def _root(self):
        return self.basis.comm is None or self.basis.comm.rank == 0

    def _lower(self, to):
        """Tighten the cap to ``to`` (never loosen an existing one); returns ``(previous cap, lowered)``.

        ``lowered`` is whether the cap strictly dropped: a cap already at or below ``to`` is only confirmed.
        """
        previous = self.threshold
        self.threshold = min(float(self.threshold), float(to))
        self.capped = True
        self.basis.truncation_threshold = self.threshold
        return previous, bool(self.threshold < previous)

    @property
    def tightened(self):
        """Whether the cap in force is one that memory has set, below the one this expansion started with."""
        return self.threshold < self.initial_threshold

    def note_truncation(self, size_before_truncation):
        """Record a truncation: memory withheld something if it truncates to a cap below the starting one."""
        if self.tightened:
            self.withheld = True

    @staticmethod
    def _was(previous):
        return "no cap (unlimited)" if not np.isfinite(previous) else f"the auto cap of {int(previous):,}"

    def admission_target(self):
        """Cap one cycle's selection so it turns over at most ~10% of the basis, or fills the remaining budget."""
        if not self.capped:
            return None
        return max(int(self.threshold) - self.basis.size, -(-int(self.threshold) // 10))

    def after_selection(self, sel, old_size, admit_target):
        """Account for a selection round whose look-ahead cap was ``sel["memory_admit_cap"]``.

        The memory bound decided the admission only if it was the tightest of the limits in force
        (candidates above ``de2_min``, ``admit_target``, itself). One binding round already limited *that*
        round's admission; a permanent tightening needs two in a row, so one noisy transient cannot freeze
        the basis. A cap of zero affordable growth locks in at once: that round admitted nothing, so the
        expansion ends before a second could confirm it. A bound predicted from the eigensolves is never permanent:
        the next solve, closer to the limit, measures what it predicts, and :meth:`after_cycle` goes by that. It
        withheld something only where it left nothing to admit, which ends the expansion.
        """
        memory_cap = sel.get("memory_admit_cap")
        bound = (
            self.tighten
            and memory_cap is not None
            and memory_cap < sel.get("n_candidates", 0)
            and (admit_target is None or memory_cap < admit_target)
        )
        round_bound = bound and sel.get("memory_cap_reason") != "eigensolve"
        self._streak = self._streak + 1 if round_bound else 0
        self.observed = self.observed or round_bound
        self.withheld = self.withheld or round_bound or (bound and sel["n_admitted"] == 0)
        if self.bound or not round_bound or not (memory_cap == 0 or self._streak >= 2):
            return
        self.bound = True
        previous, lowered = self._lower(old_size + memory_cap)
        if not lowered:
            return
        rss_now = sel.get("round_rss_bytes", 0)
        budget = self.budget_bytes
        if sel.get("memory_cap_reason") == "budget":
            why = (
                f"the resident set alone is over the {format_bytes(budget)} budget by "
                f"{format_bytes(rss_now - budget)}, so the round's own cost did not enter into it"
            )
        else:
            why = (
                f"that leaves {format_bytes(budget - rss_now)} under the {format_bytes(budget)} budget, "
                "which this round's cost does not fit a larger basis into"
            )
        streak_note = "no growth at all is affordable" if memory_cap == 0 else "for the second round running"
        emit_memory_warning(
            f"WARNING determinant cap: the selection round on {old_size:,} determinants peaked "
            f"{format_bytes(sel.get('round_transient_bytes', 0))} above its {format_bytes(rss_now)} resident "
            f"set ({streak_note}); {why}. The next round can afford {memory_cap:,} of the "
            f"{sel.get('n_candidates', 0):,} candidates. Tightening {self._was(previous)} to "
            f"{int(self.threshold):,}.",
            root=self._root,
            kind="gs-memory",
            force=self.basis.verbose,
        )

    def after_cycle(self, peak_rss, anon_rss, shmem_rss):
        """The after-the-fact trip-wire: the first cycle whose measured peak reaches the budget.

        Arguments are the ``MAX`` over ranks, so every rank evaluates the same condition. In ``"warn"`` mode
        the user's cap is kept and a warning is recorded; otherwise the cap tightens to the current basis
        size (never loosening an existing one) and the expansion is reported memory-bound.
        """
        budget = self.budget_bytes
        if budget is None or self._tripped or peak_rss < budget:
            return
        self._tripped = True
        if not self.tighten:
            self.warning = {
                "peak_rss_bytes": int(peak_rss),
                "anon_rss_bytes": int(anon_rss),
                "shmem_rss_bytes": int(shmem_rss),
                "budget_bytes": int(budget),
                "basis_size": int(self.basis.size),
                "cap": float(self.threshold),
            }
            cap_text = f"{int(self.threshold):,}" if np.isfinite(self.threshold) else "unlimited"
            emit_memory_warning(
                f"WARNING determinant cap: GS basis at {self.basis.size:,} determinants uses "
                f"{format_bytes(peak_rss)}/rank (anon {format_bytes(anon_rss)} + shm {format_bytes(shmem_rss)}, "
                f"max over ranks) >= the {format_bytes(budget)} memory budget. Your "
                f"truncation_threshold={cap_text} is kept as set; if the job is killed, set "
                f"truncation_threshold <= {self.basis.size:,}, use 'auto', or run fewer ranks per node. "
                f"(Measured as {resident_set_note()}.)",
                root=self._root,
                kind="gs-memory",
            )
            return
        # Neither `bound` (whether a look-ahead may still adopt a tighter cap later is unaffected by this
        # backstop having fired) nor `withheld` (that is decided when something is actually truncated, see
        # `note_truncation`).
        previous, lowered = self._lower(self.basis.size)
        if not lowered:
            return
        emit_memory_warning(
            f"WARNING determinant cap: measured per-rank RSS {format_bytes(peak_rss)} ({resident_set_note()}) "
            f"reached the {format_bytes(budget)} memory budget mid-expansion; tightening {self._was(previous)} to a "
            f"fixed-budget cap at the current basis ({self.basis.size:,} determinants) rather than risk an "
            "uncatchable OOM kill.",
            root=self._root,
            kind="gs-memory",
            force=self.basis.verbose,
        )

    @property
    def limited(self):
        """Whether memory kept something out of the basis."""
        return self.withheld


class SolveMemory:
    """What the sparse eigensolves so far have taken, and how large a basis the next one may have.

    A solve takes so many bytes per determinant on top of what the process holds when the expansion starts. How many
    varies by a factor of two between solves on the same basis: with 22,331 determinants of CrI3 one took 38 MiB and
    another 79, depending on how long it iterates. So the next one is priced at the most that any solve has taken on a
    basis at least a third as large. (On a much smaller one, what does not grow with the basis would count as well.)

    The expansions of one sector share an object. One that continues a class starts on a large basis and has only a
    first solve of its own to go by.

    What a solve took only shows if freed memory was handed back to the system before it. Otherwise the solve refills
    that first, and seems to take nothing.

    The Krylov store is left out of what was measured and priced on its own: it follows the number of states asked
    for, which may multiply from one cycle to the next, and the matrix does not.

    Every argument is the same on all ranks, and so is the answer.
    """

    def __init__(self):
        self._held = 0
        self._budget = np.inf
        self._solves = []

    def start(self, held_bytes, budget_bytes):
        """An expansion starts, in a process that holds ``held_bytes`` and may take ``budget_bytes``."""
        self._held, self._budget = held_bytes, budget_bytes

    def note(self, n_dets, peak_bytes, krylov_bytes):
        """Record a solve on ``n_dets`` determinants: the resident set it peaked at, and its Krylov store."""
        self._solves.append((n_dets, (peak_bytes - krylov_bytes - self._held) / n_dets))

    def largest_basis(self, n_dets, krylov_per_det):
        """The largest basis whose solve is expected to stay inside the budget, seen from one of ``n_dets``
        determinants and with a Krylov store of ``krylov_per_det`` bytes per determinant; ``inf`` when that cannot
        be told."""
        taken = [per_det for n, per_det in self._solves if 3 * n >= n_dets]
        # A solve that did not need its whole store may have taken less than the store's price: count the store alone.
        per_det = max(0.0, *taken) + krylov_per_det if taken else 0.0
        return (self._budget - self._held) / per_det if per_det > 0 else np.inf


class CapRefiner:
    """Fixed-budget refinement: the best capped basis seen so far, and when to stop cycling.

    Under a binding cap each cycle drops the least important determinants and admits the best candidates;
    the energy can ping-pong, so the best basis (and its eigenvectors) is snapshotted and restored when the
    last cycle left a worse one. The snapshot is the packed key array (9.8 B/determinant, against 80 for a
    list of determinants), since it is retained across every later cycle alongside the live basis.
    """

    def __init__(self, e_tol, max_cycles, patience=2):
        self.e_tol = e_tol
        self.max_cycles = max_cycles
        #: Non-improving cycles in a row that end the refinement.
        self.patience = int(patience)
        self.best_e0 = None
        self._keys = None
        self._psis = None
        self._e_ref = None
        self._cap_bound = False
        self.restored_cap_bound = False
        self._snapshot_this_cycle = False
        self._no_improve = 0

    def observe(self, basis: Basis, e0, psi_refs, e_ref, cycles, cap_bound=False):
        """Record this cycle's lowest energy; True when refinement should stop (``patience`` cycles in a row without a
        gain above ``e_tol``, or out of cycles)."""
        improved = self.best_e0 is None or e0 < self.best_e0 - self.e_tol
        self._snapshot_this_cycle = False
        if self.best_e0 is None or e0 < self.best_e0:
            self._snapshot_this_cycle = True
            self.best_e0 = e0
            keys = np.empty((len(basis.local_basis), basis.n_bytes), dtype=np.uint8)
            for row, state in enumerate(basis.local_basis):
                keys[row] = np.frombuffer(bytes(state.to_bytearray()[: basis.n_bytes]), dtype=np.uint8)
            self._keys, self._psis, self._e_ref = keys, psi_refs, e_ref
            self._cap_bound = bool(cap_bound)
        self._no_improve = 0 if improved else self._no_improve + 1
        return self._no_improve >= self.patience or cycles >= self.max_cycles

    def note_selection_on_snapshot(self, cap_bound):
        """Fold in what the selection of this cycle found *on the basis just snapshotted*.

        The snapshot is taken before the cycle's selection runs, so the flag it carries is the previous cycle's.
        A selection that shows the cap refusing candidates the snapshotted basis needs belongs to that basis:
        without this, restoring it would report a basis the cap was measured to hold as not cap-bound.
        """
        if self._snapshot_this_cycle and cap_bound:
            self._cap_bound = True

    def restore_if_worse(self, basis: Basis, e0):
        """Put the best basis back when the last cycle left a worse one: ``(psi_refs, e_ref)``, else ``None``.

        ``cap_bound`` then describes the restored basis (the flag recorded with its snapshot), not the last cycle.
        """
        if self._keys is None or not e0 > self.best_e0:
            return None
        basis.clear()
        basis.add_states(self._keys[row].tobytes() for row in range(self._keys.shape[0]))
        psis = self._psis
        psi_refs = basis.redistribute_block(
            psis if isinstance(psis, ManyBodyState) else ManyBodyState.from_states(list(psis))
        )
        psi_refs.prune_rows(0.0)
        self.restored_cap_bound = self._cap_bound
        return psi_refs, self._e_ref
