"""The occupation criterion: :func:`fixed_occupation_dc` pins the impurity occupation (default: the DFT reference).

Its own context (:class:`_OccupationContext`) is built on :mod:`~impurityModel.ed.dc_sector_context`.
"""

from dataclasses import dataclass

import numpy as np

from impurityModel.ed import config, dc_record, solver_trace
from impurityModel.ed.average import thermal_average_scale_indep
from impurityModel.ed.basis_restrictions import build_weighted_restrictions
from impurityModel.ed.cap_policy import CapPolicy, resolve_cap_policy
from impurityModel.ed.dc_reference import (
    _SATURATION_ADVICE,
    _noninteracting_impurity_occupation,
    _warn_if_not_fermi_referenced,
    _warn_if_reference_far_from_nominal,
    _warn_if_reference_saturated,
)
from impurityModel.ed.dc_search import (
    DoubleCountingUnreachable,
    _dc_chi,
    _dc_search_trace,
    _solve_dc_shift,
    bracket_width_tol,
)
from impurityModel.ed.dc_sector_context import (
    _active_nominal,
    _active_shift,
    _calibrate_cap,
    _check_active_shells,
    _ctx_model,
    _dump_dc_matrices,
    _mu_tol_effective,
    _reject_if_memory_bound,
    _resolve_dc_de2_min,
    _resolve_dc_e_pt2_tol,
)
from impurityModel.ed.dc_static import with_bathless_shells_at_nominal_fll
from impurityModel.ed.density_matrices import occupation_moments
from impurityModel.ed.gs_connectivity import solver_basis_connectivity
from impurityModel.ed.lie_algebra import extract_tensors, tensors_to_operator
from impurityModel.ed.sector_ensemble import resolve_mixed_valence
from impurityModel.ed.sector_solver import SectorPlanStore
from impurityModel.ed.solver_basis import solver_basis_for
from impurityModel.ed.truncation_flags import cap_ever_hit


@dataclass
class _OccupationContext:
    """The mu-independent setup a fixed-occupation evaluation needs, shared between
    :func:`fixed_occupation_dc`'s search and the tests' evaluation at one ``mu``
    (``test/support/dc_diagnostics.py``): the solver-basis layout, the derived determinant cap,
    and the weighted restrictions. Building this once
    and evaluating many ``mu`` against it (the search) or one ``mu`` (the diagnostic) keeps both
    on the identical code path -- the diagnostic is not a reimplementation of the search's setup.
    """

    h0_op: object
    h_op_i: object
    impurity_orbitals: dict
    bath_states: dict
    N0: dict
    nominal_active: float
    tau: float
    chain_restrict: bool
    dense_cutoff: int
    slater_weight_min: float
    truncation_threshold: int
    #: As :class:`_SectorContext`: only a cap that defaulted may be recalibrated against the
    #: search's tolerance, and the memory-derived value is kept as the parity reference.
    memory_cap: object
    cap_from_memory: bool
    weighted_restrictions: object
    #: Orbitals whose occupation is measured and shifted (the active shells; every impurity orbital on one shell).
    impurity_indices: list
    shift_input: np.ndarray
    shift_solver: np.ndarray
    total_impurity_orbitals: int
    n0: float
    #: Residual PT2 energy the ground-state determinations converge to: the solver's own
    #: ``BasisOptions.e_pt2_tol`` (else :data:`groundstate.GS_E_PT2_TOL`) and nothing else. This
    #: criterion solves on the production ground-state path, so it takes the self-energy run's
    #: tolerance rather than an override -- the double-counting line
    #: does not reach it, for the same reason ``de2_min`` does not.
    e_pt2_tol: float
    #: The per-determinant PT2 floor of the same solves, from ``BasisOptions.de2_min`` (else
    #: :data:`groundstate.GS_DE2_MIN`) and nothing else, for the same parity reason.
    de2_min: float
    #: The communicator every collective of the evaluation runs on (set by :func:`_prepare_occupation_context`).
    comm: object
    #: ``mu -> bool``: did ``truncation_threshold`` bind the ground-state determination at that
    #: shift? Filled by :func:`_evaluate_occupation_and_energy_at_mu`, and **broadcast** there, so
    #: this holds a rank-replicated fact rather than one rank's view of its own solver -- the same
    #: contract :class:`_SectorContext` states for ``sector_at``.
    #:
    #: Recorded on the context rather than returned: it is not part of the answer, it qualifies it.
    #: The resolved ``mixed_valence``: off measures the winning charge sector alone, on the grand-canonical
    #: ensemble of the sectors inside the thermal window.
    mixed_valence: bool = False
    #: ``mu -> (intra, inter)``: the variance of the impurity occupation inside the members and between them.
    ensemble_variance_at: dict | None = None
    #: The :class:`~impurityModel.ed.node_memory.MemoryLimit` the cap was sized to: every sector solve keeps to it.
    memory: object = None
    #: ``mu -> reason``: trial points whose ensemble was refused (replicated). Such a point carries the winning
    #: sector alone and is flagged through ``cap_bound_at``; it is reported once per search, not per trial.
    refused_at: dict | None = None
    #: ``mu -> K``: how many members the ensemble had at each trial point (replicated; 1 when off).
    members_at: dict | None = None
    #: ``mu -> (lo, hi)``: the interval of the ensemble's <N_imp> at each trial point (replicated; absent when off).
    interval_at: dict | None = None
    cap_bound_at: dict | None = None
    memory_bound_at: dict | None = None
    #: Each sector's certification, shared by every ground state this search solves
    #: (:class:`sector_solver.SectorPlanStore`).
    plan_store: object = None
    #: The (dn, up) pairing of the solver basis, as on :class:`_SectorContext`.
    spin_layout: object = None
    #: As :class:`_SectorContext`.
    seed_window: object = None
    #: As :class:`_SectorContext`.
    cap_ledger: object = None

    def __post_init__(self):
        if self.cap_bound_at is None:
            self.cap_bound_at = {}
        if self.refused_at is None:
            self.refused_at = {}
        if self.members_at is None:
            self.members_at = {}
        if self.interval_at is None:
            self.interval_at = {}
        if self.memory_bound_at is None:
            self.memory_bound_at = {}
        if self.plan_store is None:
            self.plan_store = SectorPlanStore()


def _prepare_occupation_context(model, basis, solver, *, comm, verbosity=0, cap_ledger=None):
    """Build the :class:`_OccupationContext` for a fixed-occupation evaluation.

    The solver basis and the determinant cap are derived as for the ground state of a self-energy, so an
    evaluation at one ``mu`` runs on the variational space the search itself would use there.

    **Collective on** ``comm`` (required), as :func:`dc_sector_context._prepare_sector_context`: every
    evaluation against the returned context runs its collectives on ``ctx.comm``.
    """
    h0_op = model.h0
    n_imp = len(model.impurity_indices)
    N0 = basis.nominal_occ
    mixed_valence, _mv_note = resolve_mixed_valence(basis.mixed_valence, driver_default="on")
    tau = basis.tau
    chain_restrict = basis.chain_restrict
    dense_cutoff = solver.dense_cutoff
    verbose = verbosity > 0

    # Derive the same solver-basis layout calc_selfenergy uses (the DC search must measure its
    # observable on the same sector/basis the downstream selfenergy solve will use, or "fixed"
    # does not mean what it says). The mu shift is a uniform impurity shift (-mu * P, the projector onto the
    # hybridising shells; the identity on a single shell), which commutes with the impurity block, so the layout
    # derived once here at the guess dc is valid for every trial mu.
    sb = solver_basis_for(model, basis, comm=comm, verbosity=verbosity)
    _check_active_shells(sb, comm.rank, verbosity, comm)
    impurity_orbitals = sb.impurity_orbitals
    bath_states = sb.bath_states
    shift_input, shift_solver, active_indices = _active_shift(model, sb, n_imp)
    N0 = sb.nominal_occ
    h_op_i = sb.h

    total_impurity_orbitals = sum(len(block) for blocks in impurity_orbitals.values() for block in blocks)
    impurity_indices = [orb for orb_blocks in impurity_orbitals.values() for block in orb_blocks for orb in block]
    if active_indices is not None:
        impurity_indices = list(active_indices)
        total_impurity_orbitals = len(impurity_indices)

    # Nothing is frozen: calc_selfenergy freezes nothing, and the dc must be measured on the state it
    # solves (review J1; see the module warning).

    truncation_threshold = basis.truncation_threshold
    # As in `_prepare_sector_context`: only a cap left to memory is calibrated; `unlimited` and a set number
    # are instructions. Broadcast, though derived from a replicated input.
    cap_from_memory = comm.bcast(CapPolicy.coerce(truncation_threshold).source == "auto", root=0)
    # The one resolver every driver uses: the same ground-state-only sizing, safety and
    # GS_NUM_WANTED as calc_selfenergy, so the dc is found at the determinant budget the
    # self-energy then solves with; it prints the `determinant cap:` line and starts a new
    # calculation's memory-warning count. Collective on ``comm``, unconditional.
    policy, _ = resolve_cap_policy(
        truncation_threshold,
        model.n_spin_orbitals,
        comm=comm,
        verbose=verbose,
        label="fixed-occupation dc",
        log="derived",
        connectivity=solver_basis_connectivity(sb, comm),
        ledger=cap_ledger,
    )
    truncation_threshold = policy.gs
    memory_cap = policy.gs

    # DFT reference occupation: Fermi filling of the raw h0 (the KS Hamiltonian of the
    # h0 - dc + U contract; no double counting subtracted before filling), independent of
    # dc_guess and of the trial shift, and of the solver-basis rotation (h0's raw filling is
    # evaluated in the model's input basis).
    # h0_op is in the input basis, so the active orbitals are counted by their input-basis indices (the diagonal
    # of ``shift_input``): the solver-basis labels in ``impurity_indices`` can be permuted against them (review MS3).
    n0_indices = impurity_indices
    if active_indices is not None:
        n0_indices = [orb for orb, on in zip(sorted(model.impurity_indices), np.diag(shift_input)) if on]
    n0 = _noninteracting_impurity_occupation(h0_op, n0_indices, model.n_spin_orbitals, tau)

    return _OccupationContext(
        h0_op=h0_op,
        h_op_i=h_op_i,
        impurity_orbitals=impurity_orbitals,
        bath_states=bath_states,
        N0=N0,
        nominal_active=_active_nominal(sb),
        tau=tau,
        chain_restrict=chain_restrict,
        dense_cutoff=dense_cutoff,
        slater_weight_min=basis.slater_weight_min,
        truncation_threshold=truncation_threshold,
        memory_cap=memory_cap,
        cap_from_memory=cap_from_memory,
        memory=policy.memory,
        cap_ledger=cap_ledger,
        spin_layout=sb.spin_layout,
        plan_store=SectorPlanStore(active_orbitals=sb.active_impurity_indices),
        seed_window=sb.seed_window,
        weighted_restrictions=build_weighted_restrictions(
            bath_states,
            cost_budget=basis.cost_budget,
            h_op=h_op_i,
            impurity_orbitals=impurity_orbitals,
            slater_weight_min=basis.slater_weight_min,
        ),
        impurity_indices=impurity_indices,
        shift_input=shift_input,
        shift_solver=shift_solver,
        total_impurity_orbitals=total_impurity_orbitals,
        n0=n0,
        e_pt2_tol=_resolve_dc_e_pt2_tol(None, basis.e_pt2_tol),
        de2_min=_resolve_dc_de2_min(None, basis.de2_min),
        comm=comm,
        mixed_valence=mixed_valence,
    )


class _OccupationVisitor:
    """Level 3 of ``solve_charge_sector_ensemble`` for the occupation search: one member's moments and verdicts."""

    def __init__(self, ctx):
        self.ctx = ctx

    def visit(self, member, state):
        ctx = self.ctx
        occ, occ2 = occupation_moments(state.basis, state.psis, ctx.impurity_indices)
        es = np.asarray(state.es)
        return (
            float(thermal_average_scale_indep(es, occ, ctx.tau)),
            float(es.min()),
            float(np.exp(-(es - es.min()) / ctx.tau).sum()),
            float(thermal_average_scale_indep(es, occ2, ctx.tau)),
            # The final refinement's report or the walk's: either says the cap bound this determination.
            cap_ever_hit(state.truncation),
            bool((state.truncation or {}).get("memory_bound", False)),
        )


def _evaluate_occupation_and_energy_at_mu(ctx, mu, verbose):
    """Evaluate the true, re-expanding occupation observable at one ``mu``: the identical
    HF-seed-then-walk :func:`sector_search.find_ground_state_sector` search, refinement, and thermal
    average :func:`fixed_occupation_dc` performs per trial shift -- not a cheaper approximation.
    Returns ``(n, E0, sector)``: the achieved thermal impurity occupation, the lowest eigenvalue
    found, and the *walk's* winning sector total (``sum(mb_basis.ground_state_occupation.values())``
    -- the integer charge state the search settled on, which need not equal ``round(n)`` when the
    thermal average mixes competing sectors near a crossing).

    Collective on ``ctx.comm``.
    """
    from impurityModel.ed.gs_ensemble import solve_charge_sector_ensemble

    h_op = ctx.h_op_i - tensors_to_operator(np.asarray(mu * ctx.shift_solver, dtype=complex))
    # One evaluation for both settings of `mixed_valence`: with it off the entry's ensemble is the walk's
    # winner alone, so the thermal average is the single sector's, exactly what `calc_selfenergy` will find.
    # N0 stays the *original* nominal occupation on every call (never a carried-forward sector from the
    # previous mu): feeding the walk its own last answer would make the result path-dependent on the
    # bracket's evaluation order.
    with solver_trace.timed("expand", stage="dc_refine"):
        result = solve_charge_sector_ensemble(
            _ctx_model(ctx, h_op, mu),
            ctx.N0,
            # A trial point whose ensemble is refused is a flagged point (a re-ranked one is only printed),
            # not a failed search. The refusal reason is replicated, so every rank flags the point alike.
            mixed_valence=ctx.mixed_valence,
            visitor=_OccupationVisitor(ctx),
            verbose=verbose,
            announce_refusal=False,
            warn_neighbours=False,
        )
    n_s, _e0_s, _z_s, n2_s, bound, memory = (np.array(col) for col in zip(*result.visited))
    c = result.weights
    n_avg = float(c @ n_s)
    if ctx.mixed_valence:
        if ctx.ensemble_variance_at is None:
            ctx.ensemble_variance_at = {}
        ctx.ensemble_variance_at[mu] = (float(c @ (n2_s - n_s**2)), float(c @ (n_s - n_avg) ** 2))
    # Broadcast before it is stored: the verdicts are rank-local solver state, and the cap strategy branches on
    # them to decide whether to run a second, collective evaluation.
    ctx.cap_bound_at[mu] = ctx.comm.bcast(bool(bound.any()), root=0)
    ctx.members_at[mu] = len(result.members)
    if result.n_imp_interval is not None:
        ctx.interval_at[mu] = (float(result.n_imp_interval[0]), float(result.n_imp_interval[1]))
    if result.refused_reason is not None:
        ctx.refused_at[mu] = result.refused_reason
    else:
        ctx.refused_at.pop(mu, None)
    ctx.memory_bound_at[mu] = ctx.comm.bcast(bool(memory.any()), root=0)
    # The sector of the point is the member that realised the lowest energy (review H-MV6): the result's first.
    return n_avg, float(min(result.realised)), result.members[0].total


def _member_flip_collapse(ctx, bracket):
    """Whether a collapsed bracket of the sector-first occupation search lies between two formed ensembles.

    Then the step is a re-ranking of the members, not a charge-sector step: both endpoints carry the
    grand-canonical average over at least two members, so ``n(mu)`` is continuous between them and a
    continuous search can reach a target inside the step (review H-MV12). A refused endpoint carries the
    winning sector alone, so its step is a real one, and a retry would only repeat the miss at a finer
    resolution.
    """
    if not ctx.mixed_valence or bracket is None or not ctx.members_at:
        return False
    # The search reports the bracket's raw endpoints; the observable ran at their snapped shifts, the nearest
    # evaluated points.
    ends = [min(ctx.members_at, key=lambda trial: abs(trial - mu)) for mu in bracket]
    return all(ctx.members_at[mu] >= 2 and mu not in ctx.refused_at for mu in ends)


def _target_occupation(ctx, occupation, n_spin_orbitals, occ_tol):
    """The occupation to reach: the requested one, or the DFT reference when it is ``None``, which is then checked."""
    if occupation is None:
        rank = ctx.comm.rank
        # The E_F = 0 convention underpins both the reference filling below and every sector
        # comparison the occupation walk makes; it is asserted throughout and was never checked.
        _warn_if_not_fermi_referenced(ctx.h0_op, n_spin_orbitals, rank=rank)
        # Saturation is the more specific diagnosis, so it wins when both would fire; the
        # nominal-gap check catches the reference that is grossly wrong *without* being pinned at
        # a shell edge, which the saturation test alone lets through (a runaway CSC iterate
        # reporting n0 = 1.54 against a nominal 8 converged silently to a 43 eV shift).
        advice = _SATURATION_ADVICE["search"]
        if not _warn_if_reference_saturated(ctx.n0, ctx.total_impurity_orbitals, advice, occ_tol=occ_tol, rank=rank):
            _warn_if_reference_far_from_nominal(ctx.n0, ctx.nominal_active, advice, rank=rank)
        occupation = ctx.n0
    # The margin absorbs the roundoff of a target that is itself a sum of Fermi occupations.
    if not -1e-9 <= occupation <= ctx.total_impurity_orbitals + 1e-9:
        raise ValueError(f"Requested impurity occupation {occupation} outside [0, {ctx.total_impurity_orbitals}].")
    return occupation


def _unreachable_occupation(ctx, self_consistent, max_shift):
    """The message of a failed search; ``{target}``, ``{value}`` and ``{mu}`` are filled in by the search."""
    if self_consistent:
        wanted = f"Could not reach the DFT reference occupation N0 = {ctx.n0:.4f} with |mu| <= {max_shift}: "
    else:
        wanted = "Could not bracket the requested impurity occupation {target} with " + f"|mu| <= {max_shift}: "
    if ctx.mixed_valence:
        advice = (
            " mixed_valence already averages over the charge sectors it could weight; where it refused "
            "the ensemble (see the refusal note) the occupation steps with the winning sector."
        )
    else:
        advice = (
            " mixed_valence = true measures the thermal ensemble over charge sectors, where the occupation "
            "can vary continuously with the shift."
        )
    reached = "the occupation reached {value:.4f} at mu = {mu:.3f}. "
    return wanted + reached + "The target may be unreachable with the available bath states." + advice


class _OccupationSearch:
    """The impurity occupation at each shift of one :func:`fixed_occupation_dc` search, and its record.

    All methods that solve are collective on the context's communicator; every value stored is the same on all ranks.
    """

    def __init__(self, ctx, target, unreachable, record, *, occ_tol, initial_step, max_shift, verbose):
        self.ctx, self.target, self.unreachable, self.record = ctx, target, unreachable, record
        self.occ_tol, self.initial_step, self.max_shift, self.verbose = occ_tol, initial_step, max_shift, verbose
        self.rank = ctx.comm.rank
        self.width_tol = bracket_width_tol(ctx.tau)
        #: Whether ``n(mu)`` is searched as one continuous function instead of inside one charge state.
        self.continuous = False
        #: ``{mu: occupation}`` and ``{mu: total of the sector with the lowest energy}``.
        self.occupation_at = {}
        self.sector_at = {}

    def observable(self, mu):
        """The thermal impurity occupation at the shift ``mu``."""
        with solver_trace.labelled(mu=mu), solver_trace.timed("dc_evaluation") as evaluation_fields:
            n, _e0, sector = _evaluate_occupation_and_energy_at_mu(self.ctx, mu, self.verbose)
            self.occupation_at[mu], self.sector_at[mu] = n, sector
            if self.verbose and self.rank == 0:
                print(f"mu={mu:.6f} n={n:.6f} n0={self.ctx.n0:.6f}")
            evaluation_fields["n"] = n
            return n

    def _forget(self):
        ctx = self.ctx
        caches = (self.occupation_at, self.sector_at, ctx.plan_store, ctx.refused_at, ctx.members_at)
        for cache in (*caches, ctx.ensemble_variance_at):
            if cache is not None:
                cache.clear()

    def calibrate_cap(self):
        """Choose the determinant cap by the tolerance on the occupation, unless the caller gave one."""
        if self.ctx.cap_from_memory:
            _calibrate_cap(
                self.ctx,
                lambda: _evaluate_occupation_and_energy_at_mu(self.ctx, 0.0, self.verbose)[0],
                self._forget,
                self.occ_tol,
                self.record,
                verbose=self.verbose,
                rank=self.rank,
            )
            self._forget()  # an evaluation stores nothing that could be reused: the search solves mu = 0 itself

    def _solve(self):
        # Inside one charge state, with the nominal one preferred: a root at another sector cannot win by being nearer
        # to mu = 0. Continuous: n(mu) is the grand-canonical average, smooth across a change of sector.
        return _solve_dc_shift(
            self.observable,
            self.target,
            tol=self.occ_tol,
            width_tol=self.width_tol,
            initial_step=max(10 * self.ctx.tau, self.initial_step),
            max_shift=self.max_shift,
            plateau_ok=True,
            unreachable_message=self.unreachable,
            rank=self.rank,
            sector_of=None if self.continuous else self.sector_at.get,
            nominal_sector=None if self.continuous else sum(self.ctx.N0.values()),
            # dn/dmu >= 0: a positive mu lowers the impurity level and raises its occupation.
            # No analytic magnitude here -- chi is precisely what the plateau/gap question is
            # about, and assuming a value for it is how a search talks itself past a flat region.
            slope_sign=1,
            report=self.record.search,
            verbose=self.verbose,
            comm=self.ctx.comm,
        )

    def solve(self):
        """The shift that gives the target occupation. It is always a shift that has been evaluated."""
        try:
            try:
                return self._solve()
            except DoubleCountingUnreachable:
                if not _member_flip_collapse(self.ctx, self.record.search.get("collapsed_bracket")):
                    raise
            return self._solve_continuously()
        except DoubleCountingUnreachable:
            # The likeliest outcome of refused ensembles, where n(mu) steps with the winning sector: say how many.
            self._record_refusals()
            raise

    def _solve_continuously(self):
        """Search again over the step between two formed ensembles.

        The step is another member becoming the dominant one, not a change of charge state, and the grand-canonical
        ``n(mu)`` is continuous across it (review H-MV12). Every rank comes here together: what decides it is
        broadcast."""
        report = self.record.search
        if self.rank == 0:
            lo, hi = report["collapsed_bracket"]
            print(
                f"fixed_occupation_dc: the occupation steps between mu = {lo:.6f} and {hi:.6f} where the "
                "dominant ensemble member changes; searching the grand-canonical n(mu) continuously.",
                flush=True,
            )
        # n(mu) is smooth over ~tau here, so a bracket as wide as tau would read a steep but continuous step as a
        # discontinuity: resolve mu to the accuracy that pins n to occ_tol.
        self.continuous, self.width_tol = True, max(self.width_tol * self.occ_tol, 1e-6)
        # Recorded before the search, so that it is visible also when this one fails too.
        self.record["continuous_fallback"] = True
        report.pop("collapsed_bracket", None)
        report["width_tol"] = self.width_tol
        evaluations = int(report.get("evaluations", 0))
        try:
            return self._solve()
        finally:
            report["evaluations"] = evaluations + int(report.get("evaluations", 0))

    def _record_refusals(self):
        """Record the trial shifts whose ensemble was refused: ``(their number, the reasons)``."""
        refused = self.ctx.refused_at
        reasons = sorted(set(refused.values()))
        if refused:
            self.record.update(ensemble_refused_points=len(refused), ensemble_refusal_reasons=reasons)
        return len(refused), reasons

    def record_answer(self, mu):
        """Record the occupation at the shift found and how firmly it fixes that shift, from solves already made."""
        # The slope is recorded always, not only for a miss: a converged occupation with a small slope still leaves dc
        # essentially undetermined. It is a difference inside one charge state, so that neither a collapsed bracket
        # at a sector boundary nor a step across one is read as a slope (`_dc_chi`).
        in_sector = None if self.continuous else (lambda trial: self.sector_at.get(trial) == self.sector_at.get(mu))
        chi, chi_span = _dc_chi(self.occupation_at, mu, width_tol=self.width_tol, in_sector=in_sector)
        self.record.update(n_gs=self.occupation_at[mu], chi=chi, chi_span=chi_span)
        # `None`: converged in one evaluation. A slope of exactly 0 is a plateau, which is a measurement.
        if chi is not None:
            self.record["mu_tol_effective"] = _mu_tol_effective(self.occ_tol, chi)
        self._warn_about_the_sector(mu)
        self._record_the_ensembles(mu)

    def _warn_about_the_sector(self, mu):
        """The self-energy will find the sector of the returned shift. Following the search into another charge state is
        allowed here (unlike in the peak criterion), and a thermal average need not equal the winner's total."""
        sector, nominal_total = self.sector_at[mu], sum(self.ctx.N0.values())
        if self.rank == 0 and sector != nominal_total and not self.continuous:
            print(
                f"WARNING: fixed_occupation_dc found mu = {mu:.6f} (dc = dc_guess + mu), but the "
                f"walk's winning sector there totals {sector}, not the nominal occupation "
                f"{nominal_total}. calc_selfenergy will find this same sector at the returned dc.",
                flush=True,
            )

    def _record_the_ensembles(self, mu):
        """Record, and warn about, trial shifts at which the weights of the charge sectors are not reliable."""
        ctx, record = self.ctx, self.record
        flagged = [iv for iv in ctx.interval_at.values() if iv[1] - iv[0] > config.ENSEMBLE_WEIGHT_ERROR_MAX]
        if flagged:
            widest = max(flagged, key=lambda iv: iv[1] - iv[0])
            record.update(ensemble_weight_interval=[round(x, 4) for x in widest], ensemble_flagged_points=len(flagged))
        n_refused, reasons = self._record_refusals()
        if n_refused and self.rank == 0:
            print(
                f"WARNING: fixed_occupation_dc: the charge-sector ensemble was refused at {n_refused} of "
                f"{len(self.occupation_at)} trial shifts ({'; '.join(reasons)}). Those points use the winning sector "
                "alone, so n(mu) is not the grand-canonical average there and the result is flagged.",
                flush=True,
            )
        variance = (ctx.ensemble_variance_at or {}).get(mu)
        if variance is None:
            return
        within, between = variance
        record.update(var_n_intra_sector=within, var_n_inter_sector=between)
        if between > within and self.rank == 0:
            print(
                f"WARNING: at the double-counting shift the fluctuation of the impurity occupation is mostly "
                f"between charge sectors (Var N = {between:.3g} between, {within:.3g} within): the bath "
                "lacks states near E_F to screen a charge change, so the occupation is set by the sector "
                "energies' alignment and this dc is only as good as that gap.",
                flush=True,
            )


def fixed_occupation_dc(
    model,
    basis,
    solver,
    *,
    occupation=None,
    comm,
    verbosity=0,
    occ_tol=1e-2,
    initial_step=0.25,
    max_shift=20.0,
    return_sector=False,
    report=None,
    allow_memory_bound=False,
    cap_ledger=None,
):
    r"""
    Calculate the double counting correction using a fixed (or self-consistent) impurity
    occupation criterion.

    With an explicit ``occupation``, choose the double counting so that the interacting thermal
    occupation of the hybridising shells equals the requested value, :math:`\mathrm{Tr}\,\rho_{act} =
    N_{target}` (the whole impurity on a single shell; a deep bath-less shell is not counted, and a target
    outside ``[0, number of active orbitals]`` is refused).

    With ``occupation=None``, pin it to the DFT reference occupation instead: :math:`N(\mu) =
    N_0`, where :math:`N_0` is the Fermi filling of the *raw* non-interacting ``h0`` at
    :math:`\mu_{chem} = 0` (:func:`_noninteracting_impurity_occupation`), computed once before
    the search -- the DFT impurity occupation the CSC DFT+DMFT self-consistency loop targets.
    ``h0`` is the KS/DFT Hamiltonian of the ``h0 - dc + U`` contract, so no double counting is
    subtracted before filling: :math:`N_0` is independent of both ``dc_guess`` and the trial
    shift. Note that :math:`N_0` is a property of the *discretized* bath: a coarse valence-only
    fit may place no impurity spectral weight across the Fermi level at all, saturating
    :math:`N_0` at the full (or empty) shell -- a threshold effect of the discretization, not a
    smooth error. A warning is printed in that case; supply an explicit ``occupation`` target
    instead.

    The double counting is parametrized as a uniform shift of the guess, ``dc(mu) = dc_guess +
    mu * P``, coupling to the occupation of the shifted (hybridising) shells as :math:`-\mu \hat N_{act}`
    (``P`` is the identity on a single shell, so :math:`N_{act} = N_{imp}`), so the
    residual :math:`N(\mu) - N_{target}` is monotone in ``mu`` for either target and is driven
    to zero by the search :func:`_solve_dc_shift`. At low temperature and weak
    hybridization the occupation approaches a staircase in ``mu``; if the requested (fractional)
    occupation falls on a plateau -- the observable steps across the target at a charge-sector
    boundary rather than crossing it -- the search reports the jump, the boundary and the
    distance to it on rank 0, then raises :class:`dc_search.DoubleCountingUnreachable` (B3: a
    target with no solution must be signalled as such to the caller, not merely narrated and
    silently approximated).

    Unlike :func:`fixed_peak_dc`, the sector this search measures the occupation on is **not** fixed at the input
    ``model.impurity_orbitals``/``model.bath_states``: at every trial ``mu`` the search derives the solver-basis layout
    :func:`calc_selfenergy` uses (:func:`solver_basis.prepare_solver_basis`: the impurity/bath grouping and the bath
    valence/conduction split, from ``model.bath_states`` or, when that is ``None``, the filled-bath occupation rule) and
    finds the ground-state sector with :func:`sector_search.find_ground_state_sector`, the search the ground-state stage
    uses, not a cheaper approximation of it. A ``dc`` measured on another sector than the one ``calc_selfenergy`` later
    finds would put the calculation that follows into the wrong charge state, so this search pays for a walk per trial
    shift instead of keeping one Hartree-Fock seed. It follows wherever the walk leads, also across a change of the
    total electron number; the occupations it can reach are limited by the bath, and a tight
    ``BasisOptions.chain_restrict`` can itself make a requested occupation unreachable.

    Parameters other than the following match :func:`fixed_peak_dc` (``model``, ``basis``,
    ``solver``, ``comm``, ``verbosity``); neither function requires ``model.bath_states`` (the
    valence/conduction split used by both is the one derived at solve time, not the hybridization
    fit). Unlike :func:`fixed_peak_dc`, ``basis.truncation_threshold=None`` here derives the cap
    without halving the safety fraction -- this search does not hold an upper and a lower sector
    basis simultaneously.

    Parameters
    ----------
    occupation : float or None
        Requested impurity occupation (may be fractional). ``None`` targets the DFT reference
        occupation :math:`N_0` instead (see above).
    occ_tol : float
        Convergence tolerance on the occupation.
    initial_step : float
        First bracketing step for ``mu``, in the energy units of the
        Hamiltonian (energies here carry no fixed unit, they follow the
        inputs -- e.g. Ry when called from RSPt). A small fraction of the
        bandwidth is a good choice.
    max_shift : float
        Bracketing gives up if ``|mu|`` exceeds this, in the energy units of
        the Hamiltonian (the requested occupation is then unreachable).

    Returns
    -------
    dc : ndarray
        The double counting matrix, ``dc_guess + mu * P``.

    Raises
    ------
    dc_search.DoubleCountingUnreachable
        If the target cannot be bracketed within ``max_shift``, or the requested occupation falls
        on a charge-sector plateau the observable steps across rather than crosses (B3: this is a
        modelling verdict -- "no solution here" -- not a tolerable miss to approximate silently).
    """
    config.assert_uniform(comm)  # collective: a rank-divergent env knob is an error, not a deadlock
    # The search does not shift a bath-less shell: it takes FLL at the nominal occupations (rank-local).
    model = with_bathless_shells_at_nominal_fll(model, basis.nominal_occ, rank=comm.rank)
    with dc_record.recording("occupation", rank=comm.rank, report=report) as dc_rec:
        ctx = _prepare_occupation_context(model, basis, solver, comm=comm, verbosity=verbosity, cap_ledger=cap_ledger)
        target = _target_occupation(ctx, occupation, model.n_spin_orbitals, occ_tol)
        search = _OccupationSearch(
            ctx,
            target,
            _unreachable_occupation(ctx, occupation is None, max_shift),
            dc_rec,
            occ_tol=occ_tol,
            initial_step=initial_step,
            max_shift=max_shift,
            verbose=verbosity > 0,
        )
        # Held by the record, so that its emit can read the search's own verdict after a failure too.
        dc_rec.search = {}
        dc_rec.certification = ctx.plan_store
        dc_rec.update(target=target, tol=occ_tol, n_ref=ctx.n0, de2_min=ctx.de2_min, e_pt2_tol=ctx.e_pt2_tol)
        with _dc_search_trace("fixed-occupation", comm, comm.rank, width_tol=search.width_tol, report=dc_rec.search):
            search.calibrate_cap()
            mu = search.solve()

        search.record_answer(mu)
        dc_guess = extract_tensors(model.dc or {}, n_orb=len(model.impurity_indices), two_body=False)[0]
        dc = dc_guess + mu * ctx.shift_input
        dc_rec["dc_trace"], dc_rec["dc_level"] = dc_record.dc_levels(dc)
        dc_rec["dc_spread"] = dc_record.dc_spread(dc)
        _dump_dc_matrices(dc_guess, dc, comm.rank)
        _reject_if_memory_bound(ctx, dc_rec, rank=comm.rank, allow_memory_bound=allow_memory_bound)
        return (dc, search.sector_at[mu]) if return_sector else dc
