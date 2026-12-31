"""The search for the charge sector of the ground state.

:func:`find_ground_state_sector` starts at the impurity occupation of a Hartree-Fock solve and descends on the sector
energy ``E(N)`` one electron at a time. It returns numbers only (:class:`SectorSearch`); the thermal ground state is
solved afterwards, from scratch, at the sectors that hold it (:mod:`~impurityModel.ed.gs_ensemble`).
"""

import dataclasses
from typing import NamedTuple

import numpy as np

from impurityModel.ed import config, solver_trace
from impurityModel.ed.basis_generation import SeedWindow, SpinOrbitals
from impurityModel.ed.cap_policy import CapPolicy, resolve_cap_policy
from impurityModel.ed.groundstate import calc_energy
from impurityModel.ed.gs_connectivity import measure_gs_connectivity
from impurityModel.ed.hartree_fock import hartree_fock_occupation
from impurityModel.ed.utils import V_DETAIL, V_SUMMARY


class SectorRecord(NamedTuple):
    """One charge sector the walk solved: ``(trial_N0, energy, residual_pt2, certified, cap_bound,
    truncation_report)``.

    ``trial_N0`` is the occupation the sector was first reached by (only its total is determined, see
    :func:`~impurityModel.ed.groundstate.sector_key`); the rest is that sector's
    :class:`~impurityModel.ed.groundstate.SectorEnergy`.
    """

    trial_N0: dict
    energy: float
    residual_pt2: float | None
    certified: bool | None
    cap_bound: bool
    truncation_report: dict | None
    #: Stopped after pass 1, out of the walk's window (:class:`SectorEnergy`): ``energy`` is an upper bound.
    pruned: bool = False

    @property
    def total(self):
        """The whole-impurity occupation of the sector."""
        return sum(self.trial_N0.values())


class SectorDiagnostics(NamedTuple):
    """How firmly the walk's winner beats the sectors next to it (review P11). Recorded, never acted on.

    ``margin`` is the smallest, over the solved neighbours ``N +- 1``, of ``(E_nbr - E_win) / (err_win +
    err_nbr)``, the gap in units of the two energies' error bars (``residual_pt2``): ``inf`` where both are exact,
    negative where a neighbour is *lower*. Below 1 the order of the two is not established by the solves.
    ``second_difference`` is ``E(N+1) - 2 E(N) + E(N-1)`` (``None`` unless both neighbours were solved); a negative
    one means ``E(N)`` is not convex there, and the +-1 descent has no guarantee. ``unknown_error`` is set when a
    sector involved reported no residual, so ``margin`` took its error as 0.
    """

    winner_total: int
    neighbour_totals: tuple
    margin: float | None
    second_difference: float | None
    unknown_error: bool

    @property
    def undecided(self):
        """The neighbour is not separated from the winner beyond the truncation error."""
        return self.margin is not None and self.margin < 1.0


def sector_diagnostics(solved, winner_total):
    """The :class:`SectorDiagnostics` of the winner among the ``solved`` :class:`SectorRecord`s (pure).

    Only sectors of total ``winner_total +- 1`` are neighbours. Where none was solved, ``margin`` is ``None``.
    """
    by_total = {rec.total: rec for rec in solved}
    winner = by_total.get(winner_total)
    if winner is None:
        return SectorDiagnostics(winner_total, (), None, None, False)
    margins, totals, unknown = [], [], winner.residual_pt2 is None
    for total in (winner_total - 1, winner_total + 1):
        rec = by_total.get(total)
        if rec is None or not np.isfinite(rec.energy):
            continue
        totals.append(total)
        unknown = unknown or rec.residual_pt2 is None
        error = (winner.residual_pt2 or 0.0) + (rec.residual_pt2 or 0.0)
        gap = rec.energy - winner.energy
        margins.append(np.inf if error <= 0.0 and gap >= 0.0 else (gap / error if error > 0.0 else -np.inf))
    second = None
    below, above = by_total.get(winner_total - 1), by_total.get(winner_total + 1)
    if below is not None and above is not None and np.isfinite(below.energy) and np.isfinite(above.energy):
        second = float(above.energy - 2.0 * winner.energy + below.energy)
    return SectorDiagnostics(winner_total, tuple(totals), min(margins) if margins else None, second, bool(unknown))


class SectorSearch(NamedTuple):
    """The result of the charge-sector walk.

    ``occupation`` is the winning nominal impurity occupation (per orbital set; only its total is
    determined, see :func:`sector_key`), ``energy`` its ground-state energy, ``truncation_report``
    the winning expansion's report (``None`` if the cap never bound it), ``cap_policy`` the resolved
    cap the walk ran under. ``solved`` is every sector the walk solved, as :class:`SectorRecord`s in solve order
    (replicated: every walk decision comes from broadcast energies), and ``diagnostics`` how firmly the winner beats
    its ``N +- 1`` neighbours (:class:`SectorDiagnostics`). The walk's bases and solvers are discarded.
    """

    occupation: dict
    energy: float
    truncation_report: dict | None
    cap_policy: CapPolicy
    solved: tuple = ()
    diagnostics: SectorDiagnostics | None = None


def _report_margin(diagnostics, winner, verbose, always=True):
    """Print how firmly the winner beats its neighbours: one ``V_SUMMARY`` line, and at every verbosity when the
    order is not established (``margin < 1``) - unless `always` is False (a double-counting search, which walks once per
    trial shift and sits at a crossover by construction), when that too waits for `V_SUMMARY`. Rank 0 only; nothing
    collective depends on it."""
    if diagnostics.margin is None:
        return
    nbrs = "/".join(str(t) for t in diagnostics.neighbour_totals)
    error = "" if diagnostics.unknown_error else f", winner residual PT2 {winner.residual_pt2:.2e}"
    curv = "" if diagnostics.second_difference is None else f", second difference {diagnostics.second_difference:.4f}"
    if diagnostics.undecided and (always or verbose >= V_SUMMARY):
        lower = diagnostics.margin < 0
        print(
            f"WARNING: sector N_imp = {diagnostics.winner_total} is "
            + (
                "not the lowest solved: a neighbour is lower"
                if lower
                else "not separated from its neighbour beyond the truncation error"
            )
            + f" (margin {diagnostics.margin:.2f} over N_imp = {nbrs}{error}{curv}). The comparison is not "
            "established by the solves; raising the cap or tightening e_pt2_tol would decide it.",
            flush=True,
        )
    elif verbose >= V_SUMMARY and not diagnostics.undecided:
        print(f"  margin to N_imp = {nbrs}: {diagnostics.margin:.3g}{error}{curv}", flush=True)


def neighbour_gaps(solved, winner_total, tau):
    """``{N: (E_N - E_win) / tau}`` for the solved sectors ``N = winner_total +- 1`` (pure; review P9).

    The Boltzmann weight a fixed-N thermal state silently drops is ``exp(-gap)`` of the neighbour's lowest level,
    so a gap below :data:`NEIGHBOUR_GAP_WARN` is thermal weight the ground state does not hold. Empty without a
    positive ``tau`` or a solved winner.
    """
    by_total = {rec.total: rec for rec in solved}
    winner = by_total.get(winner_total)
    if winner is None or not tau > 0.0:
        return {}
    return {
        total: float((by_total[total].energy - winner.energy) / tau)
        for total in (winner_total - 1, winner_total + 1)
        if total in by_total and np.isfinite(by_total[total].energy)
    }


#: ``ln(1e4)``: a neighbour sector whose lowest level carries a Boltzmann weight above 1e-4 of the winner's.
NEIGHBOUR_GAP_WARN = float(np.log(1e4))


def canonical_split(occupation, sizes, frozen_occupations=None):
    """The per-group split of an occupation total, clipped to ``[0, size]``: a new dict.

    The walk decides the *total* (:func:`~impurityModel.ed.groundstate.sector_key`); how it is split over the
    unfrozen groups does not
    change the determinant set, so a walk can end on a split such as ``{0: -1, 1: 1}`` or one
    with a group over-full. This moves such a group to the nearest bound, in key order, and puts the
    surplus or deficit on the other unfrozen groups that have room (also in key order). The total and the
    frozen groups are untouched, and an already valid split is returned unchanged.
    """
    frozen = set(frozen_occupations or ())
    out = dict(occupation)
    free = [i for i in sorted(out) if i not in frozen]
    surplus = 0
    for i in free:
        clipped = min(max(out[i], 0), sizes[i])
        surplus += out[i] - clipped
        out[i] = clipped
    for i in free:
        if surplus == 0:
            break
        step = min(surplus, sizes[i] - out[i]) if surplus > 0 else max(surplus, -out[i])
        out[i] += step
        surplus -= step
    return out


def hartree_fock_seed_occupation(model, N0, *, verbose=False):
    """``(occupation, converged)`` of the impurity in an unrestricted Hartree-Fock solve of ``model``.

    The lowest single determinant at mean-field level, from a handful of small dense diagonalizations: quick, and
    bounded in memory however long the bath chains are. ``N0`` sets the total electron number (these impurity
    electrons and full valence baths); groups that are really frozen keep their occupation. Rank 0 solves, and
    broadcasts: every rank starts at the same occupation.

    It can miss the true sector by one electron in strongly correlated, nearly degenerate cases (by 2-3 on some
    random models); the descent that follows absorbs that when ``E(N)`` is convex. A solve that did not converge is
    **not** an occupation, only the last iterate, and must not be used. On the NiO L edge such a seed was ``{1: 4, 2:
    10}``, a 3d10 impurity paid for by emptying the 2p core. With the core restored that is a closed shell with a
    single determinant, and every core-level spectrum came out zero.
    """
    occupation, energy, converged = hartree_fock_occupation(
        model.h_op, model.impurity_orbitals, model.bath_states, N0, frozen_occupations=model.frozen
    )
    if verbose and model.on_root:
        status = "converged" if converged else "NOT converged"
        per_group = ", ".join(f"group {i} = {occupation[i]}" for i in sorted(occupation))
        print(f"HF seed: impurity occupation {sum(occupation.values())} ({per_group}), E_HF = {energy:.3f}, {status}")
    return (occupation, converged) if model.comm is None else model.comm.bcast((occupation, converged), root=0)


def find_ground_state_sector(
    model, N0, *, verbose=0, sector_energy=None, more_totals=None, prune_window=None, handoff=None
):
    """Find the charge sector with the lowest energy, starting from a Hartree-Fock solve: :class:`SectorSearch`.

    Every trial sector is solved for its lowest energy alone (:func:`~impurityModel.ed.groundstate.calc_energy`),
    certified, at the accuracy of ``model``. That is not looser than the final solve, because the order of the
    sectors is the answer: on NiO with 10 bath sites the d6 class that holds the ground state stopped 0.17 too high
    in a looser search, which reorders the sectors. The cost is real on large sectors, so a search that visits a
    sector at many shifts passes ``sector_energy``. Collective.

    Parameters
    ----------
    model : SectorModel
        A ``truncation_threshold`` that no driver has resolved yet (a number or ``None``) is resolved here.
    N0 : dict
        The nominal impurity occupation by orbital group: the starting point when Hartree-Fock gives none.
    verbose : int or bool
        The table of the sectors and the result are printed from ``V_SUMMARY`` on (``True`` counts as that), the
        details of every trial from ``V_DETAIL``.
    sector_energy : callable, optional
        ``occupation -> SectorEnergy`` (replicated) in place of ``calc_energy``: the double-counting search passes
        its own stored sector solves, so that no sector is solved twice at one shift.
    more_totals : callable, optional
        ``records -> impurity occupations`` that shall be solved as well, asked again until it names no new one.
        It must depend on the replicated records only.
    prune_window : float, optional
        An energy window (the thermal one). A trial sector is then solved only until it is clear that it lies above
        the lowest energy found so far plus this window; its record says ``pruned``. ``None``: every trial sector is
        solved in full.
    handoff : GsHandoff, optional
        Every certified trial sector is also certified for ``handoff.window``, and its certificate filed there. Only
        those of sectors that can be inside the window of the lowest are kept at the end, for the thermal solves.
    """
    config.assert_uniform(model.comm)  # public entry (review H-GS3)
    search = _Search(_with_resolved_cap(model, N0, verbose), N0, verbose, sector_energy, prune_window, handoff)
    winner = search.descend(*search.start())
    return search.result(winner, more_totals)


def _with_resolved_cap(model, N0, verbose):
    """``model`` with a resolved determinant cap. Collective.

    A :class:`~impurityModel.ed.cap_policy.CapPolicy` arrives resolved and announced: resolving it again would print
    the cap line and restart the warning counts on every trial of a double-counting search."""
    policy = model.truncation_threshold
    if isinstance(policy, CapPolicy) and policy.gs is not None:
        return model
    policy, _ = resolve_cap_policy(
        policy,
        SpinOrbitals(model.impurity_orbitals, model.bath_states).total,
        comm=model.comm,
        verbose=verbose,
        label="ground-state basis",
        log="derived",
        connectivity=lambda: measure_gs_connectivity(
            model.h_op,
            model.impurity_orbitals,
            model.bath_states,
            N0,
            model.comm,
            frozen_occupations=model.frozen_occupations,
        ),
    )
    return dataclasses.replace(model, truncation_threshold=policy)


class _Search:
    """The sectors solved so far, and the steps of the search. Everything it stores and decides is replicated."""

    def __init__(self, model, N0, verbose, sector_energy=None, prune_window=None, handoff=None):
        self.model, self.N0, self.verbose = model, dict(N0), verbose
        self.sector_energy, self.prune_window, self.handoff = sector_energy, prune_window, handoff
        #: ``{sector key: SectorRecord}`` in solve order. Numbers only, no basis is kept.
        self.records = {}
        self.prints = verbose >= V_SUMMARY and model.on_root
        self._printed = set()
        self._moving = [i for i in N0 if i not in (model.frozen_occupations or ())]
        self._frozen_keys = sorted(i for i in N0 if i in model.frozen)

    def energy(self, occupation):
        """The energy of the sector ``occupation`` selects, solved once; infinite when no such sector exists.

        Whether it exists is asked before the records are looked at, because their key is the total alone: a record
        must never answer for an impossible occupation."""
        model = self.model
        if not model.attainable(occupation):
            return np.inf
        key = model.key(occupation)
        if key in self.records:
            solver_trace.note("sector_cache_hit", n0=key)
            return self.records[key].energy
        if self.sector_energy is not None:
            solved = self.sector_energy(occupation)
        else:
            lowest = min((r.energy for r in self.records.values()), default=np.inf)
            solved = calc_energy(
                model,
                occupation,
                verbose=self.verbose >= V_DETAIL,
                prune_above=(
                    None if self.prune_window is None or not np.isfinite(lowest) else lowest + self.prune_window
                ),
                handoff=self.handoff,
            )
        self.records[key] = SectorRecord(
            dict(occupation),
            solved.energy,
            solved.residual_pt2,
            solved.certified,
            solved.cap_bound,
            solved.truncation_report,
            bool(getattr(solved, "pruned", False)),
        )
        return solved.energy

    def start(self):
        """``(occupation, energy)`` the descent starts from: Hartree-Fock's, or the nominal one when that is of no use.

        Two things make it useless, and either is fatal if missed: Hartree-Fock did not converge, or it moved
        electrons through a frozen shell, so that restoring the shell changes the electron count. Both happened on
        the NiO L edge before Hartree-Fock itself kept the frozen shells: 2p4 3d10 became 2p6 3d10, two electrons
        from nowhere, 8.7 eV above the true d8 ground state."""
        model, N0 = self.model, self.N0
        seed, converged = hartree_fock_seed_occupation(model, N0, verbose=self.verbose)
        start = {i: N0[i] if i in model.frozen else seed[i] for i in N0}
        moved = sum(start.values()) - sum(seed.values())
        if model.on_root:
            self._warn_about_seed(seed, start, converged, moved)
        note = "HF seed"
        if not converged or moved:
            start, note = dict(N0), "nominal (HF seed rejected)"
        energy = self.energy(start)
        self.report(start, energy, note)
        return start, energy

    def _warn_about_seed(self, seed, start, converged, moved):
        """At every verbosity: a rejected seed changes where the search starts, and a seed window is centred on what
        Hartree-Fock puts in it, which nothing later corrects."""
        model, N0 = self.model, self.N0
        if isinstance(model.frozen_occupations, SeedWindow):
            found = sum(seed[i] for i in model.frozen_occupations)
            nominal = sum(N0[i] for i in model.frozen_occupations)
            if found != nominal:
                print(
                    f"WARNING: Hartree-Fock fills the bath-less shell(s) {sorted(model.frozen_occupations)} with "
                    f"{found} electrons, not the nominal {nominal}: the ground-state seed window is "
                    "centred on the HF count. Check the nominal occupation and the double counting.",
                    flush=True,
                )
        if converged and not moved:
            return
        why = "HF did not converge"
        if converged:
            why = (
                f"re-freezing {sorted(model.frozen)} changed the impurity count "
                f"{sum(seed.values())} -> {sum(start.values())}"
            )
        print(
            f"HF seed rejected ({why}); walking +-1 from the nominal occupation {sum(N0.values())} instead.",
            flush=True,
        )

    def descend(self, occupation, energy):
        """Step to the lowest neighbour of one electron more or less until none is lower: the occupation there.

        Moves of electrons between groups are not tried: at a fixed total they lead to the same sector."""
        sizes = self.model.group_sizes
        while True:
            best, best_energy = None, energy
            for i in self._moving:
                for step in (-1, 1):
                    trial = {**occupation, i: occupation[i] + step}
                    if 0 <= trial[i] <= sizes[i]:
                        trial_energy = self.energy(trial)
                        self.report(trial, trial_energy)
                        if trial_energy < best_energy:
                            best, best_energy = trial, trial_energy
            if best is None:
                return occupation
            occupation, energy = best, best_energy

    def solve_totals(self, winner, more_totals):
        """Solve the totals that ``more_totals`` asks for, which depends on replicated records only: every rank asks
        for the same ones and the collective solves stay matched. No total is asked for twice, so it ends."""
        tried = {r.total for r in self.records.values()}
        while self._moving:
            wanted = [n for n in more_totals(tuple(self.records.values())) if n not in tried]
            if not wanted:
                return
            for n in wanted:
                tried.add(n)
                trial = dict(winner)
                trial[self._moving[0]] += n - sum(trial.values())
                self.energy(self._valid_split(trial))

    def _valid_split(self, occupation):
        return canonical_split(occupation, self.model.group_sizes, self.model.frozen_occupations)

    def result(self, winner, more_totals=None):
        """The :class:`SectorSearch` that ends at the occupation ``winner``."""
        model = self.model
        winner = self._valid_split(winner)
        won = self.records.get(model.key(winner))
        if won is None:
            raise ValueError(
                f"no charge sector could be solved near the nominal impurity occupation {self.N0}: it does not fit "
                f"the impurity's {model.group_sizes} orbitals per group."
            )
        if self.prints:
            # Only the total: the split over the groups is where the search came from, not a measurement.
            frozen = ", ".join(f"group {i} = {winner[i]}" for i in self._frozen_keys)
            print(
                f"Ground state: impurity occupation {won.total}{f'  (frozen: {frozen})' if frozen else ''}, "
                f"E_GS = {won.energy:.4f}"
            )
            print("  per-group filling is not determined here -- see the impurity density matrix below")
            print("=" * 80)
        if more_totals is not None:
            self.solve_totals(winner, more_totals)
        solved = tuple(self.records.values())
        if self.handoff is not None:  # only a sector that can be a member keeps its certificate
            lowest, window = min(r.energy for r in solved), self.handoff.window
            self.handoff.keep_only(
                {k for k, r in self.records.items() if r.energy - (r.residual_pt2 or 0.0) - lowest < window}
            )
        # Decided on rank 0 and broadcast: every input is replicated, but the verdict steers a print, and two ranks
        # disagreeing on it would be a bug that only shows as a missing line.
        diagnostics = sector_diagnostics(solved, won.total)
        if model.comm is not None:
            diagnostics = model.comm.bcast(diagnostics, root=0)
        if model.on_root:
            _report_margin(diagnostics, won, self.verbose, always=self.sector_energy is None)
        return SectorSearch(
            winner,
            won.energy,
            won.truncation_report,
            CapPolicy.coerce(model.truncation_threshold),
            solved,
            diagnostics,
        )

    def report(self, occupation, energy, note=""):
        """One row of the table of sectors, once per sector.

        It shows the total and the frozen groups, which is what the solve depends on. How the total is split over
        the other groups is where the search came from; printed, it reads like an orbital polarization, which it is
        not (the impurity density matrix of the report is)."""
        key = self.model.key(occupation)
        if not self.prints or key in self._printed:
            return
        if not self._printed:
            print("Impurity occupation search:")
            print(f"  {'N_imp':>5}" + "".join(f"  {f'grp {i}':>7}" for i in self._frozen_keys) + f"  {'E':>14}")
        self._printed.add(key)
        record = self.records.get(key)
        if record is not None and record.pruned:
            bound = record.energy - (record.residual_pt2 or 0.0)
            note = f"{note}  pruned: lowest bound {bound:.6f}, not solved past ranking".strip()
        row = f"  {sum(occupation.values()):>5d}" + "".join(f"  {occupation[i]:>7d}" for i in self._frozen_keys)
        row += f"  {energy:>14.6f}" if np.isfinite(energy) else f"  {'out of range':>14}"
        print(f"{row}  {note}".rstrip(), flush=True)
