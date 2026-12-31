"""Resource policy of :meth:`CIPSISolver.expand`: the memory guard and the fixed-budget refinement.

* :class:`MemoryGuard` -- the determinant cap (a user cap, one derived from memory, or none) and the two
  measurements that may tighten it: a look-ahead bound on each selection round's admission, and the peak of
  the cycle that has just run.
* :class:`CapRefiner` -- under a binding cap, keeps the best basis seen across refinement cycles and
  decides when to stop.

Both are driven by replicated inputs only (global sizes, the room that is left in memory), so every rank takes the
same decision without a collective of its own.
"""

import numpy as np

from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.memory_estimate import emit_memory_warning, format_bytes
from impurityModel.ed.node_memory import PricePerDeterminant


class MemoryGuard:
    """The determinant cap of one expansion and the memory measurements that may tighten it.

    Parameters
    ----------
    basis : Basis
        The basis being expanded; ``basis.truncation_threshold`` is written back whenever the cap
        tightens, so a caller inspecting it afterwards sees the cap that actually governed the run.
    memory : MemoryLimit or None
        What the ranks may hold. ``None`` disables both measurements. A limit that is not ``enforced`` belongs to a cap
        the user has set, which is final: the first time more is held a warning is recorded in :attr:`warning` and
        printed, and nothing is limited.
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

    def __init__(self, basis: Basis, memory, memory_cap=None):
        self.basis = basis
        self.memory = memory
        #: Whether memory may lower the cap: not one that the user has set.
        self.tighten = memory is None or memory.enforced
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

    def note_truncation(self):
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
        left = sel.get("round_room_bytes", 0)
        why = (
            "each rank already holds as much as it may"
            if sel.get("memory_cap_reason") == "full"
            else f"the search for more determinants took {format_bytes(sel.get('round_transient_bytes', 0))} for each "
            f"rank, which could take {format_bytes(left)} more"
        )
        emit_memory_warning(
            f"WARNING determinant cap: with {old_size:,} determinants in the ground-state basis {why}. There is room "
            f"for {memory_cap:,} more of {sel.get('n_candidates', 0):,}. Tightening {self._was(previous)} to "
            f"{int(self.threshold):,}.",
            root=self._root,
            kind="gs-memory",
            force=self.basis.verbose,
        )

    def after_cycle(self, room):
        """What the cycle that has just run shows: ``room`` is what its peak left of the limit
        (:class:`~impurityModel.ed.node_memory.Room`, the same on all ranks; ``None`` when nothing is measured).

        The first cycle that leaves nothing tightens the cap to the current basis size (never loosening an existing
        one), and the expansion is reported memory-bound. A cap the user has set is kept, with a warning.
        """
        if room is None or self._tripped or room.left > 0:
            return
        self._tripped = True
        if not self.tighten:
            self.warning = {
                "peak_bytes": int(room.held),
                "limit_bytes": int(room.limit),
                "basis_size": int(self.basis.size),
                "cap": float(self.threshold),
            }
            cap_text = f"{int(self.threshold):,}" if np.isfinite(self.threshold) else "unlimited"
            emit_memory_warning(
                f"WARNING determinant cap: with {self.basis.size:,} determinants in the ground-state basis each rank "
                f"has used {format_bytes(room.held)} of memory, more than the {format_bytes(room.limit)} it should. "
                f"Your truncation_threshold={cap_text} is kept as set; if the job is killed, set "
                f"truncation_threshold <= {self.basis.size:,}, use 'auto', or run fewer ranks per node.",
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
            f"WARNING determinant cap: the ground-state basis stops growing at {self.basis.size:,} determinants, where "
            f"each rank has used {format_bytes(room.held)} of memory and may use {format_bytes(room.limit)}. "
            f"Tightening {self._was(previous)} to that size.",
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
    another 79, depending on how long it iterates. The next one is priced by
    :class:`~impurityModel.ed.node_memory.PricePerDeterminant`.

    The expansions of one sector share an object. One that continues a class starts on a large basis and has only a
    first solve of its own to go by.

    What a solve took only shows if freed memory was handed back to the system before it. Otherwise the solve refills
    that first, and seems to take nothing.

    The Krylov store is left out of what was measured and priced on its own: it follows the number of states asked
    for, which may multiply from one cycle to the next, and the matrix does not.

    Every argument is the same on all ranks, and so is the answer.
    """

    def __init__(self):
        self._room = np.inf
        self._price = PricePerDeterminant()

    def start(self, room):
        """An expansion starts, and each rank may take ``room`` bytes more than it holds."""
        self._room = room

    def note(self, n_dets, taken):
        """Record a solve on ``n_dets`` determinants that took ``taken`` bytes of each rank, its Krylov store apart."""
        self._price.note(n_dets, taken)

    def largest_basis(self, n_dets, krylov_per_det):
        """The largest basis whose solve is expected to stay inside the room, seen from one of ``n_dets``
        determinants and with a Krylov store of ``krylov_per_det`` bytes per determinant; ``inf`` when that cannot
        be told."""
        # A solve that did not need its whole store may have taken less than the store's price: the price is then zero,
        # and the store alone counts.
        price = self._price.at(n_dets)
        per_det = 0.0 if price is None else price + krylov_per_det
        return self._room / per_det if per_det > 0 else np.inf


class CapRefiner:
    """Fixed-budget refinement: the best capped basis seen so far, and when to stop cycling.

    Under a binding cap each cycle drops the least important determinants and admits the best candidates;
    the energy can ping-pong, so the best basis is snapshotted and restored when the last cycle left a worse one.
    The snapshot is held through every later cycle beside the basis: its determinants are packed, and it has states only
    where they start the next solve (:class:`~impurityModel.ed.eigensolvers.Lowest`).
    """

    def __init__(self, e_tol, max_cycles, patience=2):
        self.e_tol = e_tol
        self.max_cycles = max_cycles
        #: Non-improving cycles in a row that end the refinement.
        self.patience = int(patience)
        self.best_e0 = None
        self._keys = None
        self._size = 0
        self._psis = None
        self._e_ref = None
        self._cap_bound = False
        self.restored_cap_bound = False
        self._snapshot_this_cycle = False
        self._no_improve = 0

    def observe(self, basis: Basis, e0, psi_refs, e_ref, cycles, cap_bound=False):
        """Record this cycle's lowest energy; True when refinement should stop (``patience`` cycles in a row without a
        gain above ``e_tol``, or out of cycles). ``psi_refs`` is ``None`` when its states are not to be kept."""
        improved = self.best_e0 is None or e0 < self.best_e0 - self.e_tol
        self._snapshot_this_cycle = False
        if self.best_e0 is None or e0 < self.best_e0:
            self._snapshot_this_cycle = True
            self.best_e0 = e0
            self._keys, self._size, self._psis, self._e_ref = basis.packed_keys(), basis.size, psi_refs, e_ref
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
        ``psi_refs`` is ``None`` when the snapshot has no states.

        ``cap_bound`` then describes the restored basis (the flag recorded with its snapshot), not the last cycle.
        A basis larger than the cap that has been lowered since is not put back.
        """
        if self._keys is None or not e0 > self.best_e0 or self._size > basis.truncation_threshold:
            return None
        basis.clear()
        basis.add_states(self._keys)
        self.restored_cap_bound = self._cap_bound
        psis = self._psis
        if psis is not None:
            psis = basis.redistribute_block(
                psis if isinstance(psis, ManyBodyState) else ManyBodyState.from_states(list(psis))
            )
            psis.prune_rows(0.0)
        return psis, self._e_ref
