"""One expansion of a ground-state basis: the cycles of :meth:`cipsi_solver.CIPSISolver.expand`.

Each cycle solves for the reference states, selects the determinants that matter most to them, makes room when the
size limit is reached, and admits them. :class:`Expansion` holds what one call carries from cycle to cycle and writes
the reports; the solving and the selection are the solver's.
"""

import numpy as np
from mpi4py import MPI

from impurityModel.ed.basis_transcription import build_state
from impurityModel.ed.cipsi_budget import CapRefiner
from impurityModel.ed.eigensolvers import Lowest
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.memory_estimate import gs_krylov_bytes
from impurityModel.ed.node_memory import (
    emit_memory_warning,
    format_bytes,
    memory_warnings_quiet,
    peak_rss_bytes,
    rss_breakdown,
)
from impurityModel.ed.solver_trace import note as _trace_note
from impurityModel.ed.solver_trace import timed as _trace_timed
from impurityModel.ed.utils import Heartbeat


def _discard_weight_tol(slaterWeightMin):
    """Relative eigenvector weight a truncation may discard before the basis counts as cap-bound.

    The eigenvectors were built at amplitude cutoff ``slaterWeightMin``, so weight below its square is below
    what they resolve; a floor keeps a zero cutoff from turning roundoff into a "cut".
    """
    return max(float(slaterWeightMin) ** 2, 1e-12)


def _psi_ref_width(psi_refs):
    """Number of reference columns, whether ``psi_refs`` is a block or a legacy list.

    ``len()`` on a :class:`ManyBodyState` is its **rank-local row count**, not its width, so
    every ``len(psi_refs)`` that meant "how many reference states" has to come through here.
    One of them sizes an MPI collective (the memory guard -> ``max_new`` -> ``_admit_top``'s
    rank-dependent branch), and a rank-local value there is the deadlock class this repo has hit
    twice. ``.width`` is rank-invariant by construction: ``build_state`` takes it from the dense
    array's row count, which is replicated, and it survives a rank owning zero determinants.
    """
    return psi_refs.width if isinstance(psi_refs, ManyBodyState) else len(psi_refs)


class WindowNeedsMoreMemory(Exception):
    """A window solve found more states than there is memory to solve for on this basis; ``eig`` is what it had by then.
    Every rank raises it."""

    def __init__(self, eig):
        super().__init__(f"the thermal window holds more than the {eig.n_in} states there was memory for")
        self.eig = eig


class Expansion:
    """The state of one expansion. :meth:`run` is collective on the communicator of the basis."""

    def __init__(
        self,
        solver,
        H,
        manifold,
        guard,
        *,
        de2_min,
        e_pt2_tol,
        dense_cutoff,
        slater_weight_min,
        cap_e_tol,
        max_cap_cycles,
    ):
        self.solver, self.basis, self.H, self.manifold, self.guard = solver, solver.basis, H, manifold, guard
        self.de2_min, self.e_pt2_tol = de2_min, e_pt2_tol
        self.dense_cutoff, self.slater_weight_min = dense_cutoff, slater_weight_min
        self.lowest = isinstance(manifold, Lowest)
        self.on_root = self.basis.comm is None or self.basis.comm.rank == 0
        self.prints = self.basis.verbose and self.on_root
        # A cycle at the cap must gain the accuracy asked for to count as progress; below it, one is enough to stop.
        settle_tol = max(float(cap_e_tol), float(e_pt2_tol or 0.0))
        self.refiner = CapRefiner(settle_tol, max_cap_cycles, patience=1 if settle_tol > float(cap_e_tol) else 2)
        self.heartbeat = Heartbeat()

        self.cycle = 0
        #: Cycles that made room at the cap.
        self.cap_cycles = 0
        # The next solve starts from these; a window solve starts from none, and has better use for the memory.
        self.psi_refs = solver.psi_refs if self.lowest else None
        self.e_ref = None
        #: The lowest energy on the basis as it now stands; infinite from the moment the basis changes.
        self.e0 = np.inf
        #: PT2 importance left out, summed over every selection round.
        self.discarded_total = 0.0
        #: A round found candidates of which not one whole symmetry orbit fitted.
        self.orbit_stalled = False
        #: Whether the last round's ``residual_pt2`` describes the basis as it now stands: true only after a round that
        #: neither grew the basis nor was followed by a truncation.
        self.residual_current = False
        #: Whether the basis as it now stands is cap-bound (final state, see `truncation_flags`): the last cycle
        #: truncated away weight above tolerance, or its selection left out PT2 mass above `e_pt2_tol`, or
        #: memory limited it. It describes the basis the cycle PRODUCED, so a snapshot taken after the next solve
        #: carries the flag of the basis it stores.
        self.cap_bound = False

    def _from_root(self, value):
        """Rank 0's value on every rank. What the ranks compute here is bitwise the same only in the `safe` build, and
        it decides which collectives they run next."""
        return self.basis.comm.bcast(value, root=0) if self.basis.is_distributed else value

    def run(self):
        """Go on until a cycle changes nothing or something ends it; leave the states and the reports on the solver."""
        while self._run_cycle():
            pass
        self._finish()

    def _run_cycle(self):
        """One cycle. Returns whether there is to be another one."""
        cycle_start = self.guard.start_cycle()
        if not self._solve():
            return True  # on the smaller basis
        if len(self.e_ref) == 0 or self._is_settled():
            return False

        old_size, old_cap = self.basis.size, self.guard.threshold
        new_dets, n_new, no_orbit_fits = self._select()
        peak_room = self._report_cycle(cycle_start, old_size, n_new)
        self.cycle += 1
        self.guard.after_cycle(peak_room)
        if self.guard.threshold < old_cap:
            self.refiner.forget()

        solver, guard = self.solver, self.guard
        too_many = self.basis.size + n_new > guard.threshold
        if solver.stop_at_cap and guard.tightened and too_many:
            # Memory holds this class below its ranking cap. Nothing is swapped at a cap while a class is only
            # ranked, so this is as far as it gets, and what the round has just picked stays out.
            self.discarded_total += self._refuse_admission()
            guard.note_truncation()
            self.residual_current = True
            return False

        cut_weight = 0.0
        truncated = guard.capped and not solver.stop_at_cap and too_many
        if truncated:
            cut_weight = self._make_room(n_new)
        # What this cycle's selection says about the basis it was run ON (the one the refiner may have just
        # snapshotted), separately from the truncation that produces the NEXT basis.
        left_out = float((solver.last_selection or {}).get("discarded_de2_mass", 0.0))
        refused = left_out > (self.e_pt2_tol or 0.0) or no_orbit_fits
        self.refiner.note_selection_on_snapshot(refused)
        self.cap_bound = bool(cut_weight > _discard_weight_tol(self.slater_weight_min) or refused or guard.limited)
        self.basis.add_states(new_dets)
        self.residual_current = not truncated and self.basis.size == old_size
        if self.cap_cycles == 0 and self.basis.size == old_size:
            return False
        self.e0 = np.inf
        if not self.lowest:
            self.psi_refs = None
        return True

    def _solve(self):
        """Solve for the reference states. Returns ``False`` when there was no memory for the whole window; the basis
        has then been cut to a size at which there is."""
        too_wide = None
        try:
            self.e_ref, self.psi_refs = self.solver.get_eigenvectors(
                self.H,
                self.manifold,
                dense_cutoff=self.dense_cutoff,
                slaterWeightMin=self.slater_weight_min,
                psi_refs=self.psi_refs,
            )
        except WindowNeedsMoreMemory as error:  # on every rank
            too_wide = error.eig
        if too_wide is not None:
            self._cut_basis_for_window(too_wide)
            self.refiner.forget()
            self.residual_current = False
            return False
        if len(self.e_ref):
            self.guard.solved(self.solver._krylov_held)
            self.e0 = self._from_root(float(np.min(self.e_ref)))
            _trace_note(
                "cipsi_energy",
                cycle=self.cycle,
                e0=self.e0,
                n=int(self.basis.size),
                residual_pt2=(self.solver.last_selection or {}).get("residual_pt2"),
                cap_cycles=self.cap_cycles,
            )
        return True

    def _is_settled(self):
        """Whether the cycles at the cap have stopped paying, or the cycle hook ends the expansion here."""
        solver = self.solver
        if self.cap_cycles > 0:
            kept = self.psi_refs if self.lowest else None
            settled = self.refiner.observe(
                self.basis, self.e0, kept, self.e_ref, self.cap_cycles, cap_bound=self.cap_bound
            )
            if self._from_root(bool(settled)):
                solver.refiner_stopped = True  # the cycle hook never voted on this cycle
                return True
        if solver.cycle_hook is not None:
            solver.stopped_early = self._from_root(bool(solver.cycle_hook(solver, self.e_ref, self.psi_refs)))
        return solver.stopped_early

    def _select(self):
        """One selection round: ``(new determinants of this rank, how many on all ranks, whether candidates remain of
        which no whole orbit fits)``."""
        solver, guard = self.solver, self.guard
        admit_target = guard.admission_target()
        basis_size = int(self.basis.size)
        states_to_come, vectors_to_come = 1, solver._krylov_held
        if not self.lowest:
            states_to_come = solver._window_request()
            vectors_to_come = gs_krylov_bytes(
                basis_size, solver._n_local_mean, solver.n_random, states_to_come, fewest=True
            )
        with _trace_timed("cipsi_selection", cycle=self.cycle) as event:
            new_dets = solver.determine_new_Dj(
                self.e_ref,
                self.psi_refs,
                self.H,
                self.de2_min,
                slater_cutoff=self.slater_weight_min,
                max_new=admit_target,
                e_pt2_tol=self.e_pt2_tol,
                guard=guard if solver._memory is not None else None,
                states_to_come=states_to_come,
                vectors_to_come=vectors_to_come,
            )
            n_new = solver._allreduce_sum(len(new_dets))
            sel = solver.last_selection or {}
            # The cap stopped the expansion then, which must not read as converged.
            no_orbit_fits = (
                solver.orbits is not None and n_new == 0 and admit_target is not None and sel.get("n_candidates", 0) > 0
            )
            self.orbit_stalled |= no_orbit_fits
            guard.after_selection(sel, admit_target)
            self.discarded_total += float(sel.get("discarded_de2_mass", 0.0))
            event.update(
                basis_size=basis_size,
                p=_psi_ref_width(self.psi_refs),
                hpsi_rows=int(sel.get("hpsi_rows", 0)),
                n_candidates=int(sel.get("n_candidates", 0)),
                n_admitted=int(sel.get("n_admitted", 0)),
                n_new=int(n_new),
                subthreshold_de2_mass=float(sel.get("subthreshold_de2_mass", 0.0)),
                residual_pt2=float(sel.get("residual_pt2", 0.0)),
            )
        return new_dets, n_new, no_orbit_fits

    def _make_room(self, n_new):
        """A cycle at the cap: drop the determinants that matter least now (by eigenvector amplitude), so that the
        ``n_new`` selected ones fit. Returns the weight that went with them."""
        self.cap_cycles += 1
        self.guard.note_truncation()
        cap = int(self.guard.threshold)
        self._truncate(max(cap - n_new, cap // 2, 1))
        if self.prints:
            print(
                f"------> Basis truncated! (cycle {self.cap_cycles}: kept "
                f"{self.solver.last_truncation['retained']:,} determinants, admitting {n_new:,} candidates)"
            )
        return self.solver.last_truncation["discarded_weight"]

    def _truncate(self, target=None):
        self.psi_refs = self.solver.truncate(
            self.psi_refs,
            self.e_ref,
            target=target,
            slaterWeightMin=self.slater_weight_min,
            return_states=self.lowest,
        )

    def _finish(self):
        """Go back to the best basis at the cap, keep to the cap, and write the reports."""
        solver, guard = self.solver, self.guard
        restored = self.refiner.restore_if_worse(self.basis, self.e0)
        if restored is not None:
            self.psi_refs, self.e_ref = restored
            self.residual_current = False
            self.cap_bound = self.refiner.restored_cap_bound
        solver.memory_warning = guard.warning
        if guard.capped and not solver.stop_at_cap and self.basis.size > guard.threshold and self.psi_refs is not None:
            guard.note_truncation()
            self._truncate()
            self.residual_current = False
            self.cap_bound |= solver.last_truncation["discarded_weight"] > _discard_weight_tol(self.slater_weight_min)
        solver.psi_refs = self.psi_refs
        self.cap_bound = self._from_root(bool(self.cap_bound or guard.limited))
        if self.cap_cycles > 0 or guard.limited or self.orbit_stalled:
            self._record_truncation()
        self._report_convergence()
        if self.prints:
            print(f"After expansion, the basis contains {self.basis.size} elements.", flush=True)

    def _report_cycle(self, cycle_start, old_size, n_new):
        """Say what the cycle did, and return what its peak left of the memory limit (see :meth:`_cycle_memory`)."""
        peak_room, peak_rss, anon_rss, shmem_rss, local_min, local_max = self._cycle_memory(cycle_start)
        sel = self.solver.last_selection or {}
        if self.on_root:
            self.heartbeat.beat(
                f"GS expansion cycle {self.cycle}: {old_size:,} -> {old_size + n_new:,} determinants, "
                f"residual_pt2={sel.get('residual_pt2', 0.0):.2e}"
            )
        if self.prints:
            print(
                f"  cycle {self.cycle}: basis={old_size:,} p={_psi_ref_width(self.psi_refs):,} "
                f"Hpsi_rows={sel.get('hpsi_rows', 0):,} candidates={sel.get('n_candidates', 0):,} "
                f"admitted={sel.get('n_admitted', 0):,} new={n_new:,} "
                f"subthreshold_de2_mass={sel.get('subthreshold_de2_mass', 0.0):.3e} "
                f"residual_pt2={sel.get('residual_pt2', 0.0):.3e} "
                f"local[min,max]=[{local_min:,},{local_max:,}] VmHWM={format_bytes(peak_rss)} "
                f"(anon={format_bytes(anon_rss)} shm={format_bytes(shmem_rss)})",
                flush=True,
            )
        return peak_room

    def _cut_basis_for_window(self, eig):
        """Drop determinants until a window solve fits the memory. ``eig`` is what the one that did not has found: not
        converged, but good enough to say which determinants matter least."""
        solver = self.solver
        found = max(1, len(eig.e))
        cap = self.guard.cut_for_window(solver._n_local_mean, solver.n_random, found)
        states = build_state(self.basis, eig.vecs.T, slaterWeightMin=self.slater_weight_min)
        eig.vecs = None
        solver._h_matrix = None  # of a basis that is gone; what it takes is needed now
        self.guard.note_truncation()
        solver._window_sizes = []
        solver._expected_states = found
        solver.truncate(states, eig.e, target=cap, slaterWeightMin=self.slater_weight_min)

    def _refuse_admission(self):
        """The last round's admission does not take place after all: correct its record, and return the importance of
        what now stays out as well."""
        sel = self.solver.last_selection
        refused = sel["scored_pt2"] - sel["residual_pt2"]
        sel.update(n_admitted=0, discarded_de2_mass=sel["discarded_de2_mass"] + refused, residual_pt2=sel["scored_pt2"])
        return refused

    def _cycle_memory(self, cycle_start):
        """``(peak_room, peak_rss, anon_rss, shmem_rss, local_min, local_max)`` for the cycle just run, and its
        trace note. ``cycle_start`` is what the reset of the high-water mark at the cycle's start returned.

        ``peak_room`` is what the cycle's peak left of the limit (:class:`~impurityModel.ed.node_memory.Room`), which
        the guard goes by; ``None`` without a limit. The others are for the report: ``VmHWM`` alone cannot be
        attributed -- under an MPI that uses shared memory the ``shmem`` part is a node-wide pool every rank
        counts -- so ``anon``, the part a code change can move, is reported beside it. Collective on every rank,
        whatever its verbosity.
        """
        local_count = len(self.basis.local_basis)
        peak_room = None
        if self.solver._memory is not None:
            peak_room = self.solver._memory.room_beside(self.solver._comm, self.solver._memory.peak(cycle_start))
        peak_rss = peak_rss_bytes(cycle_start)
        rss_parts = rss_breakdown()
        anon_rss, shmem_rss = rss_parts["anon"], rss_parts["shmem"]
        if self.basis.is_distributed:
            comm = self.basis.comm
            local_max = comm.allreduce(local_count, op=MPI.MAX)
            local_min = comm.allreduce(local_count, op=MPI.MIN)
            peak_rss = comm.allreduce(peak_rss, op=MPI.MAX)
            anon_rss = comm.allreduce(anon_rss, op=MPI.MAX)
            shmem_rss = comm.allreduce(shmem_rss, op=MPI.MAX)
        else:
            local_max = local_min = local_count
        _trace_note(
            "cipsi_cycle",
            cycle=self.cycle,
            local_max=int(local_max),
            local_min=int(local_min),
            vm_hwm_bytes=int(peak_rss),
            charged_peak_bytes=None if peak_room is None else int(peak_room.held),
            anon_rss_bytes=int(anon_rss),
            shmem_rss_bytes=int(shmem_rss),
        )
        return peak_room, peak_rss, anon_rss, shmem_rss, local_min, local_max

    def _record_truncation(self):
        """Write ``truncation_report`` (and warn): a cap or the memory guard limited this expansion.

        Written when a refinement cycle ran or memory limited the expansion even without one, so a
        memory-limited expansion never reads as converged. The report's existence is the *history* flag
        (:func:`~impurityModel.ed.truncation_flags.cap_ever_hit`, which ``dc_search.resolve_cap_at_max`` takes);
        its ``cap_bound`` key is the final state (:func:`~impurityModel.ed.truncation_flags.is_cap_bound`).
        """
        sel = self.solver.last_selection or {}
        threshold = self.guard.threshold
        self.solver.truncation_report = {
            "cap_hit": True,
            # Final state (see `truncation_flags`): False for a transient that re-admitted everything it cut.
            "cap_bound": self.cap_bound,
            "cycles": self.cap_cycles,
            "retained": int(self.basis.size),
            # Still `inf` when only an observed round limited the expansion; report where it stopped.
            "threshold": int(threshold) if np.isfinite(threshold) else int(self.basis.size),
            "discarded_de2_mass": float(sel.get("discarded_de2_mass", 0.0)),
            # Summed over every selection round: a cap that binds in several rounds hides more than the last.
            "discarded_de2_mass_total": float(self.discarded_total),
            "n_candidates_last": int(sel.get("n_candidates", 0)),
            "memory_bound": bool(self.guard.limited),
            "residual_pt2": float(sel.get("residual_pt2", 0.0)),
        }
        rep = self.solver.truncation_report
        # discarded_de2_mass bounds the ground-state error, so this is said at any verbosity: once per
        # calculation (a double-counting search runs dozens of expansions), every time at -vv.
        why = "the memory limit" if rep["memory_bound"] else f"the cap of {rep['threshold']:,}"
        if rep["cap_bound"]:
            emit_memory_warning(
                f"WARNING determinant cap: GS basis stopped at {rep['retained']:,} determinants "
                f"({why}); discarded candidates carry {rep['discarded_de2_mass']:.3e} of PT2 importance.",
                root=self.on_root,
                kind="gs-cap",
                force=self.basis.verbose,
            )
        elif self.on_root and self.basis.verbose:
            print(
                f"  (the cap of {rep['threshold']:,} was reached and the last cycle re-admitted what it cut; "
                "the final basis is not cap-bound, but its residual was not re-measured on the kept basis)",
                flush=True,
            )
        if self.on_root and self.basis.verbose:
            print(
                f"  ({rep['cycles']} refinement cycle(s); {rep['n_candidates_last']:,} "
                "candidates considered in the last cycle)",
                flush=True,
            )

    def _report_convergence(self):
        """Record (and warn about) how far the expansion is from PT2 convergence.

        ``residual_pt2`` is the last selection round's. When that round left the basis as it is
        (``residual_current``) it is exactly the PT2 correction of the final references. Otherwise
        -- a capped cycle truncated after scoring, or the best capped basis was restored -- it
        describes an earlier basis, ``residual_is_current`` is False, and the expansion is not
        reported converged whatever the number says. ``None`` when no round ran at all.
        Every input is replicated (allreduced selection stats, replicated arguments and flags),
        so every rank records the same report; only the print is rank-0. An expansion its cycle hook ended on
        purpose is not "not converged": nothing is said about it.
        """
        e_pt2_tol, de2_min, residual_current = self.e_pt2_tol, self.de2_min, self.residual_current
        selection = self.solver.last_selection
        residual = None if selection is None else float(selection.get("residual_pt2", 0.0))
        converged = None if e_pt2_tol is None or residual is None else residual_current and residual <= e_pt2_tol
        limited_by = None
        if converged is False:
            if self.guard.limited:
                limited_by = "memory"
            elif self.cap_bound:
                limited_by = "cap"
            elif de2_min > 0:
                limited_by = "de2_min"
        self.solver.convergence_report = {
            "residual_pt2": residual,
            "residual_is_current": bool(residual_current),
            "e_pt2_tol": e_pt2_tol,
            "converged": converged,
            "limited_by": limited_by,
        }
        if converged is False and self.on_root and not self.solver.stopped_early and not memory_warnings_quiet():
            reason = {
                "memory": "the memory limit held the basis",
                "cap": "the truncation_threshold cap held the basis",
                "de2_min": f"the de2_min={de2_min:.1e} floor refused the remaining candidates",
            }.get(limited_by, "the expansion stopped")
            if not residual_current and residual <= e_pt2_tol:
                # Below tolerance, but on a basis the final truncation has since changed: unverified, not
                # large. Saying "not converged ... 3e-9 against 1e-8" read as a contradiction.
                print(
                    f"WARNING: CIPSI ground state not certified converged: {reason}; its residual PT2 energy "
                    f"{residual:.3e} was within e_pt2_tol={e_pt2_tol:.1e} before the final truncation, but the "
                    f"kept basis was not re-measured and may carry more.",
                    flush=True,
                )
                return
            when = "" if residual_current else " (measured before the last truncation; the kept basis may carry more)"
            print(
                f"WARNING: CIPSI ground state not converged: {reason} with a residual PT2 energy of "
                f"{residual:.3e}{when} against e_pt2_tol={e_pt2_tol:.1e}. The reference energies are "
                f"variational upper bounds; the residual estimates how far above the converged "
                f"energies they lie.",
                flush=True,
            )
