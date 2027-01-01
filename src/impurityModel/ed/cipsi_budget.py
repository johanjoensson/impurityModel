"""Resource policy of :meth:`CIPSISolver.expand`: the memory guard and the fixed-budget refinement.

* :class:`MemoryGuard` -- the determinant cap (a user cap, one derived from memory, or none), and what the steps of the
  expansion are measured to take, which may tighten it.
* :class:`CapRefiner` -- under a binding cap, keeps the best basis seen across refinement cycles and
  decides when to stop.

Every rank takes the same decisions: they go by global sizes and by measurements that are reduced over the ranks.
"""

import numpy as np
from mpi4py import MPI

from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.memory_estimate import gs_krylov_bytes, krylov_columns_within
from impurityModel.ed.node_memory import (
    emit_memory_warning,
    format_bytes,
    heaviest_node,
    release_freed_heap,
    reset_peak_rss,
)
from impurityModel.ed.utils import V_DETAIL

#: How much dearer a determinant is taken to be in a larger basis than it has been so far: the part of the growth that
#: is left out for it. From one size to the next the price has changed by up to 1.4 times, mostly by a few percent.
_PRICE_MARGIN = 0.25

#: A basis that may not even grow by this factor has reached its final size.
_WORTH_GROWING = 1.1


class StepPrices:
    """What the steps of an expansion have taken of each rank for every determinant, beyond what it held at the start.

    The steps are the building of the ``matrix``, the ``solve`` without its Krylov vectors, and the ``selection`` round
    without the states it starts from. The vectors and the states are priced by what they are: their number may multiply
    from one cycle to the next, and nothing else follows it.

    The latest measurement counts, unless there was ever one on a basis more than three times as large: on a small basis
    what does not grow with it counts as well. The expansions of one sector share an object, so that one knows more than
    its own first cycle.

    Every argument is the same on all ranks, and so is the answer.
    """

    def __init__(self):
        self._seen = {}
        self._largest = {}  # the largest basis every step was measured on, whether that still counts or not

    def note(self, step, n_dets, taken):
        """On ``n_dets`` determinants ``step`` has taken ``taken`` bytes of each rank."""
        largest = self._largest.get(step, 0)
        if n_dets > 0 and 3 * n_dets >= largest:
            self._seen[step] = (n_dets, max(0.0, taken) / n_dets)
            self._largest[step] = max(n_dets, largest)

    def solve(self, n_dets):
        """Bytes per rank a solve on ``n_dets`` determinants is expected to take beside its vectors; 0 if unknown."""
        return self._seen.get("solve", (0, 0.0))[1] * n_dets

    def dearest(self, vectors=0.0, states=0.0):
        """Bytes per determinant of the step that takes the most, for a solve with ``vectors`` bytes of Krylov vectors
        and a round with ``states`` bytes of states for each determinant; ``None`` when nothing has been measured."""
        beside = {"matrix": 0.0, "solve": vectors, "selection": states}
        return max((price + beside[step] for step, (_n, price) in self._seen.items()), default=None)


def window_cap(basis, memory, prices, states, copies, blocks=0):
    """The most determinants on which the memory that is free now allows a thermal window of ``states`` states, of which
    ``copies`` share a level; ``inf`` when memory has no say or nothing has been measured. Collective on the basis.

    ``prices`` (:class:`StepPrices`) are those of the class expansions, which solve for one state. A window has its
    vectors on top of that and starts a selection round from all its states. ``blocks``: the window is solved in so many
    parts, whose bases and states are held until the last is done.
    """
    if memory is None or not memory.enforced or prices is None:
        return np.inf
    comm = basis.comm if basis.is_distributed else None
    release_freed_heap()
    ranks = 1 if comm is None else comm.size
    n = 1 << 40  # the vectors of a large basis: what does not grow with it is left out
    vectors = gs_krylov_bytes(n, n // ranks, copies + 1, states, fewest=True) / n
    held = np.dtype(complex).itemsize * states / ranks
    price = prices.dearest(vectors, held)
    if not price:
        return np.inf
    if blocks:
        price += held + 8 * basis.chunks_per_state * blocks / ranks
    return max(0.0, memory.room(comm).left) / ((1.0 + _PRICE_MARGIN) * price)


class MemoryGuard:
    """The determinant cap of one expansion, and the memory that may tighten it.

    Each cycle builds the matrix, solves and selects. The peak of every one of these steps is measured, and from what
    they have taken for each determinant (:class:`StepPrices`) follows how large a basis the next cycle has room for.
    That limits what the round admits. Once it is hardly more than the basis there is (:data:`_WORTH_GROWING`), it
    becomes the cap, and the expansion goes on at that size as it does under any other cap.

    Parameters
    ----------
    basis : Basis
        The basis being expanded; ``basis.truncation_threshold`` is written back whenever the cap
        tightens, so a caller inspecting it afterwards sees the cap that actually governed the run.
    memory : MemoryLimit or None
        What the ranks may hold. ``None``: nothing is measured. A limit that is not ``enforced`` belongs to a cap
        the user has set, which is final: the first time more is held a warning is recorded in :attr:`warning` and
        printed, and nothing is limited.
    memory_cap : int or None
        A cap that memory has already set, in an earlier expansion of this basis: in force from the start.
    prices : StepPrices or None
        Shared with the other expansions of the sector.
    dense_cutoff : int
        From this size on the solves are sparse. Below it, matrix and solve are not measured, and the cap is never
        lowered to less.
    swaps : bool
        Whether the expansion goes on at its cap, with better determinants for the least important ones. A class that is
        only ranked stops there.

    Attributes
    ----------
    threshold, capped
        The cap in force (``inf`` when none) and whether it is finite.
    withheld
        Memory actually kept something out of the basis: a round that could not admit anything, or a truncation that
        the cap this expansion *started* with would not have triggered. This is what the truncation report keys off. A
        lowered cap alone does not set it: the basis may never have been going to grow, which withheld nothing.
    """

    def __init__(self, basis: Basis, memory, memory_cap=None, prices=None, dense_cutoff=1000, swaps=True):
        self.basis = basis
        self.memory = memory
        #: Whether memory may lower the cap: not one that the user has set.
        self.tighten = memory is None or memory.enforced
        self.threshold = basis.truncation_threshold
        self.capped = bool(np.isfinite(self.threshold))
        self.withheld = False
        self.initial_threshold = self.threshold
        self.warning = None
        self._stopped = False
        self._swaps = swaps
        self._dense_cutoff = dense_cutoff
        if memory_cap is not None:
            self._lower(memory_cap)
        self._prices = StepPrices() if prices is None else prices
        self._sparse = False
        self._step = None  # the reset of the high-water mark at the start of the present step
        self._largest = 0.0  # the most that a step of this cycle has taken
        self._measures = memory is not None and memory.enforced
        if self._measures:
            release_freed_heap()
            self._measures = self._on_every_rank(reset_peak_rss() is not None)
            self._held = memory.held()
            #: What each rank may take on top of that.
            self._room = memory.room(self._comm).left

    @property
    def _comm(self):
        return self.basis.comm if self.basis.is_distributed else None

    @property
    def _root(self):
        return self._comm is None or self._comm.rank == 0

    def _on_every_rank(self, ok):
        return bool(ok) if self._comm is None else bool(self._comm.allreduce(bool(ok), op=MPI.LAND))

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

    @property
    def limited(self):
        """Whether memory kept something out of the basis."""
        return self.withheld

    def note_truncation(self):
        """Record a truncation: memory withheld something if it truncates to a cap below the starting one."""
        if self.tightened:
            self.withheld = True

    @staticmethod
    def _was(previous):
        return "no cap (unlimited)" if not np.isfinite(previous) else f"the auto cap of {int(previous):,}"

    def admission_target(self):
        """The most a selection round admits under the cap: what the basis has room for, or a tenth of it to swap."""
        if not self.capped:
            return None
        cap = int(self.threshold)
        return max(cap - self.basis.size, -(-cap // 10) if self._swaps else 1)

    # --- the steps of a cycle ----------------------------------------------------------------------------------------

    def start_cycle(self):
        """The matrix is about to be built. Returns what :func:`~impurityModel.ed.node_memory.reset_peak_rss` does, for
        the peak of the whole cycle; ``None`` without a limit."""
        if self.memory is None:
            return None
        self._sparse = self.basis.size >= self._dense_cutoff
        self._largest = 0.0
        if self._sparse:
            release_freed_heap()  # a step that refills what others have freed seems to take nothing
        self._step = reset_peak_rss()
        return self._step

    def matrix_built(self):
        """The solve is about to start. Rank-local."""
        if self._measures and self._sparse:
            self._matrix_peak = self.memory.peak(self._step) - self._held
            release_freed_heap()
            self._step = reset_peak_rss()
            self._before_solve = self.memory.held() - self._held

    def columns_for_solve(self, n_local, block_width):
        """The most Krylov vectors the solve about to start has room for beside the matrix; ``None`` when memory has no
        say. **Collective**; the answer is the same on all ranks."""
        if not (self._measures and self._sparse):
            return None
        held = heaviest_node(self._comm, self._before_solve)
        left = self._room - max(held, self._prices.solve(self.basis.size))
        return krylov_columns_within(left, n_local, block_width)

    def cut_for_window(self, n_local, block_width, states):
        """The window holds more states than the solve had room for, at least ``states``: lower the cap to a size at
        which twice as many fit, and return it. At least a fifth of the basis goes, so this ends."""
        n = self.basis.size
        vectors = gs_krylov_bytes(n, n_local, block_width, 2 * states, fewest=True)
        held = heaviest_node(self._comm, self._before_solve)
        fits = n * self._room / max(1.0, vectors + max(held, self._prices.solve(n)))
        # From `dense_cutoff` on a solve has Krylov vectors; one determinant less, and it has none.
        self._largest = max(self._largest, vectors + held)
        self._set_cap(max(min(fits, 0.8 * n), min(self._dense_cutoff, n) - 1, 1))
        return int(self.threshold)

    def solved(self, vectors):
        """The solve has ended. It had room for ``vectors`` bytes of Krylov vectors on each rank. Collective."""
        if self._measures and self._sparse:
            peak = self.memory.peak(self._step) - self._held
            beside = max(self._before_solve, peak - vectors)
            matrix, solve, largest = heaviest_node(self._comm, self._matrix_peak, beside, max(self._matrix_peak, peak))
            self._largest = max(self._largest, largest)
            self._prices.note("matrix", self.basis.size, matrix)
            self._prices.note("solve", self.basis.size, solve)

    def start_round(self):
        """A selection round is about to start. Rank-local."""
        if self._measures:
            self._step = reset_peak_rss()

    def limit_admission(self, states, vectors_to_come, states_to_come, widening=1.0):
        """How many of the candidates it has found the present round may admit; ``None`` when memory has no say.

        The round has started from ``states`` bytes of states on each rank. For the next cycle, on a basis of this size,
        ``vectors_to_come`` and ``states_to_come`` bytes are expected, and all else that a round takes to grow by
        ``widening``. **Collective**; the answer is the same on all ranks.
        """
        if not self._measures:
            return None
        n = self.basis.size
        peak = self.memory.peak(self._step) - self._held
        beside, largest = heaviest_node(self._comm, peak - states, peak)
        self._largest = max(self._largest, largest)
        self._prices.note("selection", n, widening * beside)
        price = self._prices.dearest(vectors_to_come / n, states_to_come / n)
        if self._room <= 0 or (self._largest > self._room and not self._sparse):
            self._stop_here(self._largest)
        elif price is not None and price > 0:
            room_for = self._room / price
            if self._largest > self._room:
                self._set_cap(min(n, max(room_for, n / 2, self._dense_cutoff)))
            else:
                target = max(n, int((room_for + _PRICE_MARGIN * n) / (1.0 + _PRICE_MARGIN)))
                if target >= _WORTH_GROWING * n:
                    return target - n
                self._set_cap(target)
        return self.admission_target() if self.tightened else None

    def after_selection(self, sel, admit_target):
        """Account for a round (its ``last_selection``) that admitted at most ``admit_target`` for other reasons.

        A round that was only held back has withheld nothing yet: the next one may admit the rest. One that memory has
        left nothing to admit ends the expansion."""
        cap = sel.get("memory_admit_cap")
        held_back = cap is not None and cap < sel["n_candidates"] and (admit_target is None or cap <= admit_target)
        self.withheld = self.withheld or (held_back and sel["n_admitted"] == 0)

    def after_cycle(self, room):
        """The cycle as a whole has left ``room`` of the limit at its peak
        (:class:`~impurityModel.ed.node_memory.Room`, the same on all ranks; ``None`` when nothing is measured).

        This sees what the steps do not: the dense solves, and a process whose peaks cannot be told apart. The first
        cycle that leaves nothing makes the current basis size the cap. One the user has set is kept, with a warning.
        """
        if room is None or room.left > 0 or self._stopped:
            return
        if self.tighten:
            if not self.tightened:
                self._stop_here(room.held, whole=True)
            return
        self._stopped = True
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

    def _stop_here(self, taken, whole=False):
        """The basis there is is the largest there will be. Once: a basis that is swapped at its cap may be a little
        smaller than that in some cycle, which is no reason to lower the cap again."""
        if not self._stopped:
            self._stopped = True
            self._set_cap(self.basis.size, taken, whole)

    def _set_cap(self, cap, taken=None, whole=False):
        n = self.basis.size
        previous, lowered = self._lower(int(cap))
        if not lowered:
            return
        taken = self._largest if taken is None else taken
        used = (
            f"each rank has used {format_bytes(taken)} of memory"
            if whole
            else f"each rank has needed {format_bytes(taken)} of memory and has {format_bytes(max(0.0, self._room))}"
        )
        emit_memory_warning(
            f"WARNING determinant cap: the ground-state basis can have {int(self.threshold):,} determinants in the "
            f"memory there is: with {n:,} of them {used}. Tightening {self._was(previous)} to that size.",
            root=self._root,
            kind="gs-memory",
            force=self.basis.say.enabled(V_DETAIL),
        )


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

    def forget(self):
        """The cap has been lowered: the best basis so far is too large, and none at the new cap is as good."""
        self.best_e0 = self._keys = self._psis = self._e_ref = None
        self._size = self._no_improve = 0
        self._snapshot_this_cycle = False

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
