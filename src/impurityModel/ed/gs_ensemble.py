"""The charge-sector ensemble: one ground-state search, then every member sector the plan keeps.

:func:`solve_charge_sector_ensemble` walks the charge sectors (via
:func:`~impurityModel.ed.sector_search.find_ground_state_sector`), plans the members, solves each,
and hands every finished member to a visitor. The per-member state
(:class:`MemberState`), the refusal rule (:func:`member_refusal`) and the
truncation roll-up live here; the ground-state stage (:mod:`~impurityModel.ed.gs_stage`) and the double-counting
criteria drive it.
"""

import dataclasses
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from impurityModel.ed import config
from impurityModel.ed.average import energy_cut
from impurityModel.ed.basis_restrictions import excitation_bound_restrictions, get_effective_excitation_bounds
from impurityModel.ed.cipsi_solver import CIPSISolver
from impurityModel.ed.eigensolvers import Within
from impurityModel.ed.groundstate import solve_sector
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.sector_ensemble import (
    ENSEMBLE_RESIDUAL_FACTOR,
    plan_ensemble,
    sector_weights,
    weight_interval,
    winner_plan,
)
from impurityModel.ed.sector_search import NEIGHBOUR_GAP_WARN, find_ground_state_sector, neighbour_gaps
from impurityModel.ed.sector_solver import GsHandoff, SectorPlanStore
from impurityModel.ed.symmetries import PARITY_TERM_TOL
from impurityModel.ed.truncation_flags import is_cap_bound
from impurityModel.ed.utils import V_DETAIL


def _agree_on_switch(mixed_valence, comm):
    """Raise on every rank if the resolved ``mixed_valence`` differs between ranks (env knobs are checked elsewhere)."""
    if comm is not None and comm.size > 1:
        modes = comm.allgather(bool(mixed_valence))
        if len(set(modes)) != 1:
            raise RuntimeError(f"mixed_valence resolved differently on different ranks: {modes}")


def member_refusal(member, truncation, convergence, comm):
    """The reason a member's thermal solve may not enter a merge; ``None`` when it may.

    Admission is by energy (review S4): a cap-bound basis or a residual above ``e_pt2_tol`` no longer refuses a
    member, it widens the weight interval (:func:`~impurityModel.ed.sector_ensemble.weight_interval`) and is
    warned about. Only the memory limit refuses: it held the basis below what any cap would, so the
    member's energy and weight are unreliable in a way the interval does not cover. ``truncation`` is the solver's
    raw ``truncation_report`` (``None`` when not capped), ``convergence`` its ``convergence_report``. The verdict
    is taken from rank 0's reports and broadcast; the broadcast is unconditional on every rank of ``comm``.
    """
    memory_bound = bool(truncation and truncation.get("memory_bound"))
    convergence = convergence or {}
    verdict = (
        memory_bound,
        convergence.get("converged") is False,
        convergence.get("residual_pt2"),
        convergence.get("limited_by"),
    )
    if comm is not None:
        verdict = comm.bcast(verdict, root=0)
    memory_bound, unconverged, residual, limited_by = verdict
    if memory_bound:
        return f"the N_imp = {member.total} member's thermal solve is held by the memory limit"
    if unconverged and (comm is None or comm.rank == 0):
        detail = f"residual PT2 {residual:.2e}" if residual is not None else "no residual"
        if limited_by:
            detail += f", limited by {limited_by}"
        print(
            f"WARNING: the N_imp = {member.total} ensemble member's thermal solve is not converged ({detail}); "
            "it is merged, and the occupation weights carry the corresponding interval.",
            flush=True,
        )
    return None


def worst_truncation(reports):
    """The truncation report that describes an ensemble: a memory-bound member's, else a cap-bound one's.

    The dominant member (``reports[0]``) may be uncapped while a lighter member is cap- or memory-bound; the
    report that ``gs_info`` carries must not hide that (review MV7). One member: its own report, unchanged.
    """
    present = [r for r in reports if r is not None]
    if not present:
        return None
    memory = [r for r in present if r.get("memory_bound")]
    if memory:
        return memory[0]
    bound = [r for r in present if is_cap_bound(r)]
    return bound[0] if bound else present[0]


def refined_truncation_report(solver, walk_report):
    """The truncation report that describes the ground state.

    The production solve's own when it has one. Otherwise the occupation walk's (``walk_report``),
    which still says whether the *cap* bound the search -- but not its memory verdict: the production
    solve ran from the resolved cap, so a walk the memory guard held is no longer a memory-bound
    ground state once the solve ran unbound. Carrying ``memory_bound`` through would raise a false
    ``gs_memory`` warning in the self-energy and a spurious refusal in the double-counting search.
    The walk's verdict is kept as ``walk_memory_bound``, for the record.
    """
    report = getattr(solver, "truncation_report", None)
    if report is not None:
        return report
    if walk_report is None:
        return None
    return {**walk_report, "memory_bound": False, "walk_memory_bound": bool(walk_report.get("memory_bound", False))}


@dataclass
class MemberState:
    """One ensemble member as a visitor sees it: no solver, no Krylov store (they are dropped before the visit).

    ``truncation`` is :func:`refined_truncation_report` (the solve's own report, else the walk's) and
    ``convergence`` the solver's ``convergence_report``; both are rank-local solver state, read from the solver
    before it went. ``psis`` is the raw thermal block as the eigensolver returned it; :meth:`take_psis` hands it
    to its one consumer and clears the field, so the member does not keep a second reference to it.
    """

    basis: Basis
    es: np.ndarray
    psis: object
    occupation: dict
    truncation: dict | None
    convergence: dict | None

    def take_psis(self):
        """The raw thermal block; this member no longer references it afterwards."""
        psis, self.psis = self.psis, None
        return psis


def release(ground_state):
    """``(MemberState, raw_truncation)`` of a :class:`GroundState`; the caller then drops it (and so the solver).

    ``raw_truncation`` is the solver's own ``truncation_report`` (``None`` when it was not capped), which
    :func:`member_refusal` needs unmixed with the walk's.
    """
    solver = ground_state.solver
    raw = getattr(solver, "truncation_report", None)
    state = MemberState(
        ground_state.basis,
        ground_state.es,
        ground_state.psis,
        ground_state.occupation,
        refined_truncation_report(solver, ground_state.walk_report),
        getattr(solver, "convergence_report", None),
    )
    return state, raw


class GroundState(NamedTuple):
    """The thermal states of one charge sector: ``basis``, ``solver`` (``truncation_report``, ``convergence_report``,
    ``psi_refs``), the energies ``es`` and eigenstates ``psis`` within the thermal window,
    the winning ``occupation`` and ``walk_report`` (the sector walk's truncation report at the winner)."""

    basis: Basis
    solver: CIPSISolver
    es: np.ndarray
    psis: object
    occupation: dict
    walk_report: dict | None


def frozen_shell_leak(h_op, impurity_orbitals, frozen_occupations):
    """``(largest, total)`` ``|coefficient|`` of the terms of ``h_op`` that change a frozen shell's electron count.

    A freeze pins only the **seed** (:func:`basis_generation.generate_initial_basis` and
    :func:`~impurityModel.ed.groundstate.sector_key`); the restrictions bound the total impurity charge, not a
    shell's. So a frozen shell is held exactly only when ``H`` conserves its electron count, as the spectra
    Hamiltonian does for the X-ray core by construction (review P1b: ``slater_condon_Uop`` builds F_cc, F_cv and G_cv
    only). A term whose creators and annihilators on the frozen orbitals differ in number is ``[H, N_core]``; each is
    reported by its coefficient. Pure: ``h_op`` is replicated.
    """
    frozen = {orb for i in frozen_occupations or () for block in impurity_orbitals[i] for orb in block}
    largest = total = 0.0
    if not frozen:
        return largest, total
    for term, coeff in h_op.items():
        moved = sum(1 if action == "c" else -1 for orb, action in term if orb in frozen)
        if moved:
            largest = max(largest, abs(coeff))
            total += abs(coeff)
    return largest, total


def _warn_frozen_leak(model):
    """Say once, on rank 0, when ``H`` does not conserve a frozen shell (the freeze then pins only the seed)."""
    if model.frozen and model.on_root:
        # A freeze is only ever the user's (review O5), and it is exact only where H conserves the shell. Where it
        # does not (RSPt h_dft with a one-body core-valence element, say), say so once, at every verbosity. Rank 0
        # alone: a print, nothing collective depends on it.
        largest, total = frozen_shell_leak(model.h_op, model.impurity_orbitals, model.frozen)
        scale = max((abs(c) for c in model.h_op.values()), default=0.0)
        if largest > PARITY_TERM_TOL * scale:
            print(
                f"WARNING: H does not conserve the electron count of the frozen shell(s) {sorted(model.frozen)}: "
                f"terms moving charge in or out of them reach {largest:.2e} (sum {total:.2e}). The freeze pins only "
                "the seed, so the solve can leak charge out of the shell. Freeze only a shell H conserves (the X-ray "
                "core of a spectra Hamiltonian), or leave it unfrozen.",
                flush=True,
            )


def _announce_uncertified(model, occupation):
    """One rank-0 WARNING, at every verbosity, when the thermal ground state's sector was never certified.

    A seed above ``GS_CERTIFY_MAX_SEED`` is solved by a single expansion, which can close in an excited symmetry
    class. The sector walk says so only under ``verbose``. For the sector the calculation then rests on, it is
    said always, once per sector and store. The store's sets are replicated, so the condition is too; nothing
    collective depends on it.
    """
    plan_store, key = model.plan_store, model.key(occupation)
    if plan_store is None or key in plan_store.announced_uncertified:
        return
    if not any(isinstance(k, tuple) and k[0] == key for k in plan_store.uncertified):
        return
    plan_store.announced_uncertified.add(key)
    if model.on_root:
        print(
            f"WARNING: the ground-state sector {key} was solved by a single expansion, not certified: its seed is "
            "above GS_CERTIFY_MAX_SEED, so the expansion may have closed in an excited symmetry class. Raise "
            "GS_CERTIFY_MAX_SEED to certify it.",
            flush=True,
        )


def solve_member(model, search, *, verbose, warn_neighbours, handoff=None):
    """The thermal manifold of the sector ``search.occupation``: one member of a charge-sector ensemble.

    The sector is solved afresh from its seed basis for :meth:`Within.thermal`: every state within
    ``energy_cut(tau)`` of the lowest, certified complete (or reported not to be). The walk's own basis is not
    continued: it was refined for the lowest level alone, so any other low-lying state is at seed quality in it.
    For a member other than the walk's winner, ``search`` carries that member's ``occupation`` and
    ``truncation_report``. ``handoff`` holds the walk's window certificates
    (:class:`~impurityModel.ed.sector_solver.GsHandoff`): the member's is taken, not redone.
    """
    # The resolved policy, not what the caller passed: the walk announced it once.
    model = dataclasses.replace(model, truncation_threshold=search.cap_policy)
    es, psis, basis, solver = solve_sector(
        model, search.occupation, Within.thermal(model.tau), verbose=verbose >= V_DETAIL, handoff=handoff
    )
    # The sector this search settled on. It cannot be recovered from the basis: the CIPSI expansion
    # widened the impurity occupation window (build_excited_restrictions is called with
    # imp_change=None, i.e. unconstrained), so its determinants span several impurity occupations --
    # measured {1, 2, 3} on a split-block toy whose winning sector is 2.
    basis.ground_state_occupation = dict(search.occupation)
    _announce_uncertified(model, search.occupation)
    # The resolved cap policy, read-only and immutable, for the Green's-function stage to size its
    # unit bases from (gf_units.gf_cap). Deliberately not `basis.truncation_threshold`: the memory
    # guard may lower that one for the ground state, and a GF unit must not inherit it.
    basis.cap_policy = search.cap_policy
    # The bath-excitation bounds this ground state needed (valence holes, conduction electrons, total): an
    # output of the solve, so the excited bases (Green's function, spectra, RIXS, susceptibility) run under them
    # through the one inheritance step, `widen(floor(basis.weighted_restrictions))` (+1 on each). Collective
    # (one Allreduce) and unconditional on every rank. (The occupation search of `dc_occupation` also passes
    # through here, so it pays one basis scan per trial on a basis it then discards.)
    bounds = get_effective_excitation_bounds(basis, cap_bound=is_cap_bound(solver.truncation_report))
    basis.excitation_bounds = bounds
    if bounds is not None:
        basis.window = basis.window.with_weighted(
            [*(basis.weighted_restrictions or []), *excitation_bound_restrictions(model.bath_states, bounds)]
        )

    # The residual in `solver.convergence_report` covers the reference states `expand` carried: the
    # states the last selection round scored, not `solver.psi_refs` -- a capped expansion returns the
    # block of an eigensolve that ran after that round and may be wider.
    n_references = int((solver.last_selection or {}).get("n_references", 0))
    widened = len(es) > n_references
    if basis.is_distributed:
        widened = basis.comm.bcast(widened, root=0)
    report = getattr(solver, "convergence_report", None)
    if widened and report is not None and report.get("converged"):
        report["converged"] = False
        report["limited_by"] = "manifold_widened"
        if model.on_root:
            print(
                f"WARNING: the thermal manifold ({len(es)} states) is wider than the {n_references} "
                "reference states the CIPSI expansion converged; the residual PT2 energy does not "
                "cover the rest.",
                flush=True,
            )
    if report is not None and search.diagnostics is not None:
        # How firmly the winning sector beat its N +- 1 neighbours (MV 3): in the convergence record, so the
        # ground-state JSON and the self-energy's info carry it next to the WARNING. Replicated (broadcast above).
        d = search.diagnostics
        report["sector_diagnostics"] = {
            "winner_total": d.winner_total,
            "neighbour_totals": list(d.neighbour_totals),
            # null where the comparison is exact (inf) or a neighbour is lower at zero error (-inf): strict JSON.
            "margin": d.margin if d.margin is not None and np.isfinite(d.margin) else None,
            "second_difference": d.second_difference,
            "undecided": bool(d.undecided),
        }
        gaps = neighbour_gaps(search.solved, d.winner_total, model.tau)
        report["sector_diagnostics"]["neighbour_gaps_tau"] = {str(n): g for n, g in gaps.items()}
        if warn_neighbours:
            _warn_near_neighbours(model, search)
    return GroundState(basis, solver, es, psis, search.occupation, search.truncation_report)


_SINGLE_SECTOR_WHY = (
    "this run keeps a single charge sector (mixed_valence = off / RSPt no_mv / --mixed_valence off, "
    "or the neighbour was not admitted to the ensemble)"
)


def _warn_near_neighbours(model, search, kept_totals=None, why=None):
    """Warn (rank 0) when a neighbour of the walk's winner lies inside the thermal window but is not kept.

    ``kept_totals`` are the sectors the ground state holds: the winner alone by default, or the members an
    ensemble kept when it was cut after a member's thermal solve failed (review 7c). The gaps come from the
    walk's records, which are replicated, so this needs no state and no collective. ``why`` names the reason the
    sector is out (a refused member's reason); by default the run keeps one sector because mixed valence is off.
    """
    d, tau = search.diagnostics, model.tau
    if d is None:
        return
    kept = {d.winner_total} if kept_totals is None else set(kept_totals)
    gaps = neighbour_gaps(search.solved, d.winner_total, tau)
    near = {n: g for n, g in gaps.items() if g < NEIGHBOUR_GAP_WARN and n not in kept}
    if not near or not model.on_root:
        return
    where = ", ".join(
        f"N_imp = {n}: {abs(g):.2f} tau {'above' if g >= 0 else 'BELOW'}" for n, g in sorted(near.items())
    )
    held = f"N_imp = {d.winner_total}" if len(kept) == 1 else f"N_imp = {sorted(kept)}"
    print(
        f"WARNING: the thermal state is taken at {held}, but a neighbouring sector lies "
        f"within the thermal window ({where} N_imp = {d.winner_total}, tau = {tau:.4g}); its Boltzmann "
        f"weight (> 1e-4) is not in the ground state: {why or _SINGLE_SECTOR_WHY}.",
        flush=True,
    )


class EnsembleResult(NamedTuple):
    """What :func:`solve_charge_sector_ensemble` returns. One order: the realised-lowest member first.

    ``members``, ``weights`` (``c_s``, summing to 1), ``realised`` (each member's lowest thermal energy) and
    ``visited`` (the visitor's return per member) are parallel. ``truncation`` is :func:`worst_truncation` over the
    members; ``convergence`` the dominant member's, demoted when another member is unconverged. For K >= 2 the
    members' ``basis`` objects are not kept: a visitor that needs one reads it in ``visit``.
    """

    members: tuple
    weights: np.ndarray
    realised: list
    visited: list
    refused_reason: str | None
    error_bar: float
    truncation: dict | None
    convergence: dict | None
    search: object
    #: ``(lo, hi)`` of ``<N_imp>`` over the members' energy uncertainty (``None`` for one member).
    n_imp_interval: tuple | None = None
    #: Per member (realised order), the position at which it was visited (plan order): ``visit_index[k]`` is when
    #: ``members[k]`` was solved and handed to the visitor. Replicated (the plan is).
    visit_index: tuple = ()
    #: Per member (realised order), its thermal partition function ``sum exp(-(e - e0_s)/tau)``, rank 0's.
    z: tuple = ()


def _ensemble_interval(members, realised, z, residuals, tau, comm):
    """The ``(lo, hi)`` interval of ``<N_imp>`` over the members' energy uncertainty; ``None`` for one member.

    Each member's true energy may lie below the realised one by ``ENSEMBLE_RESIDUAL_FACTOR`` times its residual
    PT2 (a calibrated factor, not a bound); an uncertified member is no better. The residuals are rank 0's,
    broadcast, so every rank returns the same interval.
    """
    if len(members) < 2:
        return None
    shifts = [ENSEMBLE_RESIDUAL_FACTOR * r for r in residuals]
    if comm is not None:
        shifts = comm.bcast(shifts, root=0)
    n = [m.total for m in members]
    return weight_interval(n, realised, z, tau, shifts)


def solve_charge_sector_ensemble(
    model, N0, *, mixed_valence, visitor, verbose=False, announce_refusal=True, warn_neighbours=True
):
    """The thermal ground state: which charge sectors, then each member solved and visited, one at a time.

    **The single definition of "the ground state of this model".** The ground-state stage and the double-counting
    criteria both go through here, because a ``dc`` measured on a different state than the one ``calc_selfenergy`` later
    finds locks the downstream calculation onto the wrong charge state. Anything that decides *which* state is
    found belongs in ``model`` (:class:`~impurityModel.ed.groundstate.SectorModel`) so the callers cannot disagree
    about it.

    Level 1 of three: this function decides the members (the sector walk, then
    :func:`~impurityModel.ed.sector_ensemble.plan_ensemble` when ``mixed_valence`` is on, else
    :func:`~impurityModel.ed.sector_ensemble.winner_plan`: the winner alone, through the same loop);
    :func:`solve_member` (level 2) solves each member's thermal manifold; ``visitor.visit(member, state)``
    (level 3) consumes it. The member's solver and Krylov store are dropped before the visit, so the peak is one
    member plus whatever the visitor keeps.

    When the plan is refused (a member is cap-bound, uncertified, or the weights are not fixed to
    ``ENSEMBLE_WEIGHT_ERROR_MAX``) the ensemble is the winner alone: a warning is printed (``announce_refusal``)
    and the run goes on. The same holds when a member's own thermal solve, checked before the visitor sees it,
    is cap-bound or unconverged, except that the ensemble is cut at that member rather than to the winner: the
    members before it, already visited, are kept. ``refused_reason`` says so.

    Returns
    -------
    EnsembleResult
    """
    comm, tau = model.comm, model.tau
    config.assert_uniform(model.comm)  # collective: a rank-divergent env knob is an error, not a deadlock
    mixed_valence = bool(mixed_valence)
    _agree_on_switch(mixed_valence, comm)
    _warn_frozen_leak(model)
    if model.plan_store is None:
        model = dataclasses.replace(model, plan_store=SectorPlanStore())

    def needs_of(solved):
        walked = solved[0].trial_N0 if solved else N0
        return plan_ensemble(solved, tau, attainable=lambda n: model.attainable_total(n, walked)).needs

    # The walk's window certificates, for the members' thermal solves (B2); dropped when the members are done.
    handoff = GsHandoff(energy_cut(tau))
    search = find_ground_state_sector(
        model,
        N0,
        verbose=verbose,
        more_totals=needs_of if mixed_valence else None,
        prune_window=energy_cut(tau) if config.GS_SECTOR_PRUNE.get() else None,
        handoff=handoff,
    )
    winner_total = sum(search.occupation.values())
    if mixed_valence:
        plan = plan_ensemble(search.solved, tau, attainable=lambda n: model.attainable_total(n, search.occupation))
        if plan.needs and plan.refused_reason is None:
            # An edge that could not be solved leaves the plan provisional, and a provisional plan has skipped the
            # cap / certification / error-bar checks: refuse rather than merge unchecked. (The winner is the lowest
            # sector, so it is always admitted; should it ever not be, keep the dominant member rather than an
            # empty plan, which would crash every rank in the loop below.)
            plan = dataclasses.replace(
                plan,
                members=tuple(m for m in plan.members if m.total == winner_total) or plan.members[:1],
                refused_reason=f"the edge sector(s) {list(plan.needs)} could not be solved",
                needs=(),
            )
        if plan.refused_reason is not None and announce_refusal and (comm is None or comm.rank == 0):
            print(
                f"WARNING: mixed_valence: keeps the single N_imp = {plan.members[0].total} "
                f"sector: {plan.refused_reason}.",
                flush=True,
            )
    else:
        plan = winner_plan(search.solved, winner_total, tau)
    records = {r.total: r for r in search.solved}
    members = plan.members
    refused_reason = plan.refused_reason
    visited, realised, z, truncations, convergences = [], [], [], [], []
    single = len(plan.members) == 1
    for index, member in enumerate(plan.members):
        if member.total == winner_total:
            member_search = search
        else:
            member_search = search._replace(
                occupation=dict(member.trial_N0),
                truncation_report=records[member.total].truncation_report,
                diagnostics=None,
            )
        ground_state = solve_member(
            model, member_search, verbose=verbose, warn_neighbours=single and warn_neighbours, handoff=handoff
        )
        state, raw_truncation = release(ground_state)
        del ground_state  # the solver and its Krylov store go before the visitor's own workspace is built
        bad = None if single else member_refusal(member, raw_truncation, state.convergence, comm)
        if bad is not None:
            # The walk certified the plan; the member's own thermal solve did not hold up (review H-MV11). Decided
            # on rank 0's reports and broadcast, so every rank takes the same branch. The ensemble is cut at this
            # member: the members before it (the lower sectors, already visited) stay, so no consumer's work is
            # thrown away (review 7b, owner decision); this one and those after it go. A failing winner is still a
            # valid one-member ensemble, so it is visited alone.
            reason = bad
            kept_members = plan.members[: max(index, 1)]
            if announce_refusal and (comm is None or comm.rank == 0):
                held = (
                    f"the single N_imp = {kept_members[0].total} sector"
                    if len(kept_members) == 1
                    else f"the N_imp = {[m.total for m in kept_members]} members solved before it"
                )
                print(f"WARNING: mixed_valence: keeps {held}: {reason}.", flush=True)
            if warn_neighbours:
                # The kept members were solved as ensemble members, without the single-sector note (review 7c).
                _warn_near_neighbours(model, search, kept_totals=[m.total for m in kept_members], why=reason)
            members, refused_reason = kept_members, reason
            if visited:
                del state
                break
        es = np.asarray(state.es)
        realised.append(float(es.min()))
        z.append(float(np.exp(-(es - es.min()) / tau).sum()))
        truncations.append(state.truncation)
        convergences.append(state.convergence)
        visited.append(visitor.visit(member, state))
        del state, es
        if bad is not None:
            break  # the winner, kept alone
    handoff.clear()
    # The realised energies and partition functions are the eigensolver's, rank-local: a near tie must not order
    # (or weight) the members differently on different ranks. One broadcast, unconditional on every rank.
    if comm is not None:
        realised, z = comm.bcast((realised, z), root=0)
    # The walk ranked the sectors by a lowest level solved with the walk's own (looser) basis. The thermal solves
    # may find another member lowest; the dominant member is the realised lowest (review H-MV6), so this is a
    # note, not an error. Computed before the sort.
    if int(np.argmin(realised)) != 0 and (comm is None or comm.rank == 0):
        print(
            "NOTE: the thermal solves rank the charge sectors differently from the walk (realised lowest "
            f"energies {['%.6f' % e for e in realised]} for totals {[m.total for m in members]}); "
            "the dominant member is the realised lowest.",
            flush=True,
        )
    order = [int(k) for k in np.argsort(np.asarray(realised), kind="stable")]  # stable: one order everywhere
    members = tuple(members[k] for k in order)
    realised = [realised[k] for k in order]
    z = [z[k] for k in order]
    visited = [visited[k] for k in order]
    truncations = [truncations[k] for k in order]
    convergences = [convergences[k] for k in order]
    weights = sector_weights(np.array(realised), np.array(z), tau)
    converged = [(c or {}).get("converged") is not False for c in convergences]
    truncations_residuals = [float((c or {}).get("residual_pt2") or 0.0) for c in convergences]
    convergence = dict(convergences[0]) if convergences[0] is not None else None
    if convergence is not None and len(members) > 1 and not all(converged):
        convergence["converged"] = False
        convergence.setdefault("limited_by", None)
        if convergence["limited_by"] is None:
            bad_totals = [m.total for m, ok in zip(members, converged) if not ok]
            convergence["limited_by"] = f"ensemble member N_imp = {bad_totals[0]}"
    interval = _ensemble_interval(members, realised, z, truncations_residuals, tau, comm)
    n_avg = float(weights @ np.array([m.total for m in members], dtype=float))
    wide = interval is not None and interval[1] - interval[0] > config.ENSEMBLE_WEIGHT_ERROR_MAX
    if wide and announce_refusal and (comm is None or comm.rank == 0):
        print(
            f"WARNING: the occupation <N_imp> = {n_avg:.3f} is fixed only to [{interval[0]:.3f}, "
            f"{interval[1]:.3f}] e: the members' energies carry truncation error (residual PT2 times "
            f"{ENSEMBLE_RESIDUAL_FACTOR:g}, calibrated, not a bound; tau = {tau:.3g}). Raise the determinant "
            "cap (truncation_threshold) to narrow it.",
            flush=True,
        )
    return EnsembleResult(
        members,
        weights,
        realised,
        visited,
        refused_reason,
        plan.error_bar,
        worst_truncation(truncations),
        convergence,
        search,
        interval,
        tuple(order),
        tuple(z),
    )
