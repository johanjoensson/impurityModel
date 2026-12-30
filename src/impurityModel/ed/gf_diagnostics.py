r"""Convergence and consistency diagnostics for the interacting Green's function.

The exact-diagonalization self-energy pipeline (``selfenergy.calc_selfenergy`` ->
``greens_function.get_Greens_function``) can silently produce a wrong result in two ways
that no longer go unnoticed thanks to this module:

* **Truncated thermal ground-state ensemble.** The eigensolver is asked for a fixed number
  of low-lying states (``num_wanted``) and keeps those within
  :math:`\Delta E_{\mathrm{cut}} = -\tau\ln(\epsilon_{\mathrm{B}})` (:func:`average.energy_cut`,
  :data:`average.BOLTZMANN_DESIGN_WEIGHT`).  A dense / near-degenerate low-energy spectrum can
  hold *more* thermal states than were computed, so the highest retained state still carries a
  non-negligible Boltzmann weight and the thermal average is biased.
* **Under-resolved block Lanczos.** The continued fraction can stop before the spectral
  function is converged, or the real-frequency mesh can fail to cover the spectral support.

Each check returns a :class:`Diagnostic` (``OK`` / ``WARN`` / ``FAIL`` plus a measured value,
threshold, human-readable message, and a concrete suggestion).  A :class:`DiagnosticReport`
collects them per Green's-function block and renders one compact table, and exposes the
aggregate ``needs_more_states`` / ``needs_more_iterations`` flags.

Severity policy: checks are advisory (``WARN``) by default; ``FAIL`` is reserved for results
that are outright unphysical (a violated exact sum rule, a non-causal Green's function).

.. note::
    The KMS detailed-balance relation
    :math:`A^{\mathrm{rem}}(\omega) = e^{-\omega/\tau} A^{\mathrm{add}}(\omega)` holds for a
    grand-canonical (mixed particle number) ensemble, not for a fixed total-N one, so
    :func:`kms_pole_check` applies to merged charge-sector ensembles only and is advisory.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import numpy as np

from impurityModel.ed.causality import find_violation
from impurityModel.ed.truncation_flags import is_cap_bound


class Severity(IntEnum):
    """Ordered severity levels (higher = worse) so ``max`` selects the worst."""

    OK = 0
    WARN = 1
    FAIL = 2


_SEVERITY_TAG = {Severity.OK: "OK  ", Severity.WARN: "WARN", Severity.FAIL: "FAIL"}


@dataclasses.dataclass
class Diagnostic:
    r"""Result of a single convergence/consistency check.

    Args:
        name: Short identifier of the check (column header in the report).
        severity: :class:`Severity` level of the outcome.
        value: The measured quantity the check is based on.
        threshold: The value beyond which the check is no longer ``OK``.
        message: One-line human-readable summary of the outcome.
        suggestion: Concrete, actionable hint shown when ``severity`` is not ``OK``.
        needs_more_states: Hint to the auto-retry that the thermal ensemble is too small.
        needs_more_iterations: Hint to the auto-retry that the Lanczos run was too short.
    """

    name: str
    severity: Severity
    value: float
    threshold: float
    message: str
    suggestion: str = ""
    needs_more_states: bool = False
    needs_more_iterations: bool = False


class DiagnosticReport:
    """Collection of :class:`Diagnostic` entries grouped by Green's-function block."""

    def __init__(self):
        self._by_block: dict[str, list[Diagnostic]] = {}
        #: Per-work-unit records (:class:`UnitRecord`), set by the Green's-function driver on the root rank.
        self.units: list[UnitRecord] = []
        #: Per block the total weight of its Green's function (:func:`total_weight`), set there too.
        self.weights: list[np.ndarray] = []

    def add(self, block_label: str, diagnostic: Diagnostic) -> None:
        """Record ``diagnostic`` under ``block_label`` (creating the group if needed)."""
        self._by_block.setdefault(str(block_label), []).append(diagnostic)

    def extend(self, block_label: str, diagnostics) -> None:
        """Record several diagnostics under ``block_label``."""
        for diagnostic in diagnostics:
            self.add(block_label, diagnostic)

    @property
    def diagnostics(self) -> list[Diagnostic]:
        """All recorded diagnostics, flattened."""
        return [d for group in self._by_block.values() for d in group]

    @property
    def worst_severity(self) -> Severity:
        """The highest :class:`Severity` over all recorded diagnostics."""
        return max((d.severity for d in self.diagnostics), default=Severity.OK)

    @property
    def needs_more_states(self) -> bool:
        """True if any non-OK diagnostic asks for a larger thermal ensemble."""
        return any(d.needs_more_states and d.severity != Severity.OK for d in self.diagnostics)

    @property
    def needs_more_iterations(self) -> bool:
        """True if any non-OK diagnostic asks for more Lanczos iterations."""
        return any(d.needs_more_iterations and d.severity != Severity.OK for d in self.diagnostics)

    def render(self, only_problems: bool = False) -> str:
        """Return a compact aligned table of the recorded diagnostics.

        Args:
            only_problems: If True, omit ``OK`` rows (show only ``WARN`` / ``FAIL``).

        Returns:
            A multi-line string suitable for printing on the root MPI rank.
        """
        rows = []
        for block_label, group in self._by_block.items():
            for d in group:
                if only_problems and d.severity == Severity.OK:
                    continue
                rows.append((block_label, d))
        if not rows:
            return "Green's-function diagnostics: all checks passed."

        name_w = max(len(d.name) for _, d in rows)
        block_w = max(len(b) for b, _ in rows)
        lines = ["Green's-function convergence / consistency diagnostics:"]
        header = f"  {'block':<{block_w}}  {'check':<{name_w}}  stat  {'value':>11}  message"
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for block_label, d in rows:
            lines.append(
                f"  {block_label:<{block_w}}  {d.name:<{name_w}}  "
                f"{_SEVERITY_TAG[d.severity]}  {d.value:>11.3e}  {d.message}"
            )
            if d.severity != Severity.OK and d.suggestion:
                lines.append(f"  {'':<{block_w}}  {'':<{name_w}}        {'':>11}  -> {d.suggestion}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def _seed_weight(r_e) -> float:
    r"""Zeroth spectral moment of one seed block: :math:`\operatorname{tr}(r^\dagger r)`.

    For the addition seed :math:`r` (the QR factor of the block
    :math:`[c_i^\dagger|s\rangle]_i`) this equals
    :math:`\sum_i \lVert c_i^\dagger|s\rangle\rVert^2 = \sum_i(1-n_i)`; for the removal seed
    it equals :math:`\sum_i n_i`.  ``r`` is the small ``(n_ops, n_ops)`` upper-triangular
    factor, so this is cheap and exact.
    """
    r_arr = np.asarray(r_e)
    return float(np.real(np.sum(np.abs(r_arr) ** 2)))


def _thermal_seed_weight(r_list, es, e0, tau) -> float:
    r"""Boltzmann-weighted seed moment :math:`\sum_s e^{-(e_s-e_0)/\tau}\operatorname{tr}(r_s^\dagger r_s)`."""
    return float(sum(np.exp(-(e - e0) / tau) * _seed_weight(r_s) for e, r_s in zip(es, r_list)))


def total_weight(r_add, r_rem, es, e0, tau):
    r"""The matrix :math:`\langle\{X_a, X_b^\dagger\}\rangle` of a family ``X``: what :math:`z G(z)` tends to.

    ``r_add`` and ``r_rem`` hold, for every thermal state, the QR factors of the seeds :math:`X_a^\dagger|s\rangle` and
    :math:`X_a|s\rangle`.
    """
    boltzmann = np.exp(-(np.real(np.asarray(es)) - np.real(e0)) / tau)
    parts = [np.conj(add).T @ add + (np.conj(rem).T @ rem).T for add, rem in zip(r_add, r_rem)]
    return np.tensordot(boltzmann / boltzmann.sum(), np.asarray(parts), axes=1)


# --------------------------------------------------------------------------- #
# Checks                                                                       #
# --------------------------------------------------------------------------- #


def check_spectral_sum_rule(r_IPS_list, r_PS_list, es, e0, tau, block_dim, rtol: float = 1e-6) -> Diagnostic:
    r"""Exact anticommutator sum rule per thermal state: addition + removal weight = orbitals.

    For every thermal state :math:`|s\rangle` and orbital :math:`i` in the block,
    :math:`\langle s|c_i c_i^\dagger|s\rangle + \langle s|c_i^\dagger c_i|s\rangle = 1` (from
    :math:`\{c_i,c_i^\dagger\}=1`).  Summed over the block this is
    :math:`\operatorname{tr}(r^{\mathrm{IPS}\dagger}_s r^{\mathrm{IPS}}_s)
    + \operatorname{tr}(r^{\mathrm{PS}\dagger}_s r^{\mathrm{PS}}_s) = \texttt{block\_dim}`,
    independent of any Lanczos truncation.  A violation means a seed state is not a
    normalized eigenstate (a real bug), hence ``FAIL`` severity.

    Args:
        r_IPS_list, r_PS_list: Per-thermal-state QR seed factors for addition / removal.
        es: Thermal-state energies (only their count/order must match the seed lists).
        e0, tau: Ground energy and temperature scale (unused except for signature symmetry).
        block_dim: Number of orbitals in the block (the expected per-state weight sum).
        rtol: Relative tolerance on the deviation from ``block_dim``.

    Returns:
        Diagnostic: ``OK`` within tolerance, ``FAIL`` otherwise.
    """
    worst = 0.0
    for r_ips, r_ps in zip(r_IPS_list, r_PS_list):
        total = _seed_weight(r_ips) + _seed_weight(r_ps)
        worst = max(worst, abs(total - block_dim))
    threshold = rtol * max(block_dim, 1)
    ok = worst <= threshold
    return Diagnostic(
        name="sum_rule",
        severity=Severity.OK if ok else Severity.FAIL,
        value=worst,
        threshold=threshold,
        message=("addition+removal seed weight = #orbitals" if ok else "anticommutator sum rule violated"),
        suggestion=(
            ""
            if ok
            else "the seeds lost weight: a thermal state is not a normalized eigenstate (check the "
            "eigensolver/basis), or the excited occupation window cut part of a seed c|psi>, c^dag|psi> "
            "(check the window: dN, occ_cutoff, chain restrictions)"
        ),
    )


def _trapezoid_lorentzian_error(mesh, delta) -> float:
    r"""Worst-case relative trapezoidal-quadrature error for a Lorentzian of width ``|delta|``.

    Integrating a Lorentzian of HWHM :math:`\delta` on a uniform mesh of spacing :math:`h`
    has error :math:`\approx 2\,e^{-2\pi|\delta|/h}` (Poisson summation; the Fourier transform
    of a Lorentzian is :math:`e^{-\delta|t|}`).  ``h`` is taken as the largest gap in ``mesh``
    (the binding spacing).  Returns ``0`` when there is no broadening (``delta == 0``).
    """
    mesh = np.real(np.asarray(mesh))
    d = abs(float(delta)) if delta is not None else 0.0
    if d == 0.0 or mesh.size < 2:
        return 0.0
    h = float(np.max(np.diff(np.sort(mesh))))
    return float(2.0 * np.exp(-2.0 * np.pi * d / h)) if h > 0 else 0.0


def check_mesh_density(mesh, delta, rtol: float = 2e-2) -> Diagnostic:
    r"""Is the real-frequency mesh fine enough to integrate the Lorentzian-broadened spectrum?

    The zeroth-moment (sum-rule / weight) checks integrate spectral functions broadened by
    :math:`\delta` with the trapezoidal rule, whose error is
    :math:`\approx 2\,e^{-2\pi|\delta|/h}` for spacing :math:`h`.  Staying below ``rtol`` needs

    .. math:: h \;\lesssim\; \frac{2\pi|\delta|}{\ln(2/\texttt{rtol})}

    i.e. roughly **one to a few mesh points per broadening width** (``h <~ delta`` for ~1%,
    ``h <~ delta/2`` for machine-negligible error).  A coarser mesh makes a *weight deficit a
    quadrature artifact rather than lost spectral weight* — this check reports that cause
    distinctly so the ``weight_*`` checks are not misread.

    Args:
        mesh: Real-frequency grid (any ordering; the largest gap is used as ``h``).
        delta: Lorentzian broadening (HWHM).  ``0`` ⇒ not applicable (e.g. Matsubara).
        rtol: The weight-check tolerance this density must support.

    Returns:
        Diagnostic: ``value``/``threshold`` are ``h/|delta|`` and its maximum; ``WARN`` when
        the mesh is too coarse for ``rtol`` (``OK`` when fine or when ``delta == 0``).
    """
    mesh = np.real(np.asarray(mesh))
    d = abs(float(delta)) if delta is not None else 0.0
    if d == 0.0 or mesh.size < 2:
        return Diagnostic("mesh_density", Severity.OK, 0.0, float("inf"), "broadening 0 / single point: not applicable")
    h = float(np.max(np.diff(np.sort(mesh))))
    h_over_d = h / d
    h_max_over_d = 2.0 * np.pi / np.log(2.0 / rtol)
    ok = h_over_d <= h_max_over_d
    return Diagnostic(
        name="mesh_density",
        severity=Severity.OK if ok else Severity.WARN,
        value=h_over_d,
        threshold=h_max_over_d,
        message=(
            f"mesh resolves the broadening (h/delta={h_over_d:.2f})"
            if ok
            else f"mesh too coarse for the broadening (h/delta={h_over_d:.2f}); weight checks are quadrature-limited"
        ),
        suggestion=(
            "" if ok else f"refine omega_mesh to h/delta <~ {h_max_over_d:.2f} (~2-3 points per broadening delta)"
        ),
    )


def check_integrated_weight(
    G_side, r_list, es, e0, tau, mesh, label: str, delta=None, rtol: float = 2e-2
) -> Diagnostic:
    r"""Spectral-weight (zeroth moment) conservation = real-frequency mesh coverage.

    The continued fraction reproduces the zeroth moment
    :math:`m_0 = \operatorname{tr}(r^\dagger r)` *exactly* for any number of Lanczos blocks,
    so :math:`\int -\operatorname{Im}\operatorname{tr}G(\omega)/\pi\,d\omega` recovered on the
    mesh equals the (Boltzmann-weighted) seed moment **iff the mesh covers the spectral
    support**.  A deficit therefore flags a too-narrow ``omega_mesh`` (poles lie outside it),
    not under-convergence.

    Args:
        G_side: Thermally-averaged (un-normalized, no ``1/Z``) one-sided GF on ``mesh``,
            shape ``(len(mesh), n, n)`` (addition ``G_IPS`` or removal ``G_PS``).
        r_list: Matching per-state QR seed factors.
        es, e0, tau: Thermal-state energies, ground energy, temperature scale.
        mesh: Real-frequency grid the GF was evaluated on (ascending).
        label: ``"add"`` or ``"rem"`` for the message.
        delta: Lorentzian broadening; when given, the threshold is relaxed to the trapezoidal
            quadrature floor ``2*exp(-2*pi*|delta|/h)`` so a coarse mesh does not masquerade as
            lost spectral weight (the cause is reported by :func:`check_mesh_density`).
        rtol: Allowed relative weight deficit (when the mesh is fine enough to resolve it).

    Returns:
        Diagnostic: ``OK`` if the recovered weight matches the seed moment, else ``WARN``.
    """
    mesh = np.real(np.asarray(mesh))
    order = np.argsort(mesh)
    # A one-sided spectral function is sign-definite, but the removal GF (G_PS) is evaluated
    # with -delta, which flips the sign of Im. Take the magnitude of the integral so the same
    # zeroth-moment test works for both the addition (+delta) and removal (-delta) sides.
    spectral = np.imag(np.trace(np.asarray(G_side), axis1=1, axis2=2)) / np.pi
    recovered = abs(float(np.trapezoid(spectral[order], mesh[order])))
    expected = _thermal_seed_weight(r_list, es, e0, tau)
    deficit = (expected - recovered) / max(abs(expected), 1e-30)
    # Do not flag a deficit that is within the trapezoidal-quadrature error of the broadening:
    # that is a mesh-density artifact (see check_mesh_density), not off-mesh weight loss.
    eff = max(rtol, _trapezoid_lorentzian_error(mesh, delta))
    ok = deficit <= eff
    return Diagnostic(
        name=f"weight_{label}",
        severity=Severity.OK if ok else Severity.WARN,
        value=float(deficit),
        threshold=eff,
        message=(f"{label} spectral weight conserved on mesh" if ok else f"{label} spectral weight lost off-mesh"),
        suggestion="" if ok else "widen the real-frequency window (omega_mesh) to cover the full spectral support",
    )


def check_thermal_weight_cutoff(
    es, e0, tau, n_returned: int, num_wanted=None, boltzmann_floor: float = 1e-3
) -> Diagnostic:
    r"""Detect a truncated thermal ensemble from the highest retained state's weight.

    The eigensolver keeps states up to
    :math:`\Delta E_{\mathrm{cut}}=-\tau\ln(\epsilon_{\mathrm{B}})` (design weight
    :math:`\epsilon_{\mathrm{B}}=\texttt{BOLTZMANN\_DESIGN\_WEIGHT}`).  If the window had been
    filled, the highest state would carry weight :math:`\approx\epsilon_{\mathrm{B}}`.  A
    *much larger* highest-state weight together with ``n_returned == num_wanted`` (the
    energy cut never bound — the solver simply ran out of requested states) means thermal
    states beyond what was computed were dropped.

    Args:
        es: Retained thermal-state energies.
        e0: Ground-state energy (``min(es)``).
        tau: Temperature scale.
        n_returned: Number of states the eigensolver actually returned.
        num_wanted: Number of states that were requested.
        boltzmann_floor: Highest-state weight above which truncation is suspected.

    Returns:
        Diagnostic: ``WARN`` + ``needs_more_states`` when truncation is suspected.
    """
    es = np.real(np.asarray(es))
    w_highest = float(np.exp(-(np.max(es) - e0) / tau)) if len(es) else 0.0
    # The energy cut did not bind (the solver returned everything it was asked for, so more
    # states may lie within the window). Only decidable when ``num_wanted`` is known: if the
    # cut had bound, the solver would have returned *fewer* than requested.
    window_unfilled = num_wanted is not None and n_returned >= num_wanted
    truncated = (w_highest > boltzmann_floor) and window_unfilled
    return Diagnostic(
        name="thermal_cut",
        severity=Severity.WARN if truncated else Severity.OK,
        value=w_highest,
        threshold=boltzmann_floor,
        message=(
            "highest thermal state has negligible weight"
            if not truncated
            else "highest thermal state still thermally relevant (ensemble truncated)"
        ),
        suggestion="" if not truncated else "increase num_wanted so the energy window -tau*ln(eps) is fully populated",
        needs_more_states=truncated,
    )


def check_lanczos_convergence(
    converged: bool, d_g: float, n_blocks: int, tol: float, status: Optional[str] = None
) -> Diagnostic:
    r"""Surface the block-Lanczos Green's-function solver's *own* convergence verdict.

    ``converged``/``d_g``/``n_blocks`` come straight from the runtime monitor
    (:func:`gf_convergence._make_gf_convergence_monitor`, threaded out via the ``info`` dict
    of :func:`gf_solvers.block_Green_sparse`/:func:`gf_solvers.block_green_impl`) -- this is
    the actual decision the solver made, tested on the caller's own evaluation mesh
    (``eval_meshes``), not a post-hoc recompute. Neither GF kernel exposes a raisable
    iteration cap: :func:`gf_solvers.block_Green_sparse` only stops unconverged when its
    divergence guard truncates a corrupted tail (``status == "diverged"``), and the dense/array
    kernel (:func:`gf_solvers.block_green_impl`) only by exhausting the entire reachable Krylov
    dimension. So a ``WARN`` here means the recurrence itself gave up, not that some
    configurable budget was too small.

    Args:
        converged: Whether the GF Lanczos reached its convergence tolerance.
        d_g: Last relative-change value reported by the monitor (``nan`` if unavailable).
        n_blocks: Number of Lanczos blocks actually run.
        tol: The relative-change tolerance the monitor was testing against
            (:func:`gf_convergence._gf_rel_tol`).
        status: The recurrence's exit status, when known. ``"exhausted"`` (the Krylov space used up
            without full reorthogonalization: |P| vectors spent, past which only ghosts follow); ``"plateau"`` (stopped
            because ``G`` stopped moving while the change per block stayed above ``tol``) is a converged verdict.

    Returns:
        Diagnostic: ``OK`` if converged, else ``WARN`` + ``needs_more_iterations``.
    """
    value = float(d_g) if d_g is not None and np.isfinite(d_g) else float("nan")
    return Diagnostic(
        name="lanczos",
        severity=Severity.OK if converged else Severity.WARN,
        value=value,
        threshold=float(tol) if tol is not None else float("nan"),
        message=(
            (
                f"converged in {n_blocks} block(s) on a plateau: the change per block stalls above the tolerance, "
                "but G has stopped moving on the evaluation meshes"
                if status == "plateau"
                else f"converged in {n_blocks} block(s)"
            )
            if converged
            else (
                f"Krylov space exhausted after {n_blocks} block(s): the recurrence has spent |P| vectors without "
                "meeting the tolerance (past that, without full reorthogonalization, it only re-finds ghosts)"
                if status == "exhausted"
                else f"not converged after {n_blocks} block(s)"
            )
        ),
        suggestion=(
            ""
            if converged
            else (
                "the recurrence stopped before the monitor's tolerance was met; the warning printed by the unit "
                "names why. Compare the last relative change with gf_tol / gf_real_tol: a looser tolerance that "
                "the recurrence can reach ends the unit earlier"
            )
        ),
        needs_more_iterations=not converged,
    )


def check_lanczos_band_resolution(d_g_band: float, tol: float) -> Diagnostic:
    r"""Surface how well the block-Lanczos recurrence resolves the *whole* Ritz band, beyond
    just the caller's evaluation mesh.

    Complementary to :func:`check_lanczos_convergence`: the runtime monitor (and thus the
    ``lanczos`` check) only pays for -- and only reports on -- the frequencies the caller
    actually evaluates ``G`` at (``eval_meshes``). This check instead measures the post-hoc,
    band-wide relative change (:func:`gf_convergence._lanczos_convergence_summary`, on the full
    resolved Ritz spectrum) so spectral weight sitting outside the caller's mesh -- and so never
    charged to the recurrence -- is still visible somewhere in the report. It is purely
    informational: a solver that converged on its own mesh is not deficient for not having
    resolved spectrum nobody asked it to evaluate, so this never asks for more iterations.

    Args:
        d_g_band: Worst band-wide relative change over the addition/removal sides
            (:func:`gf_convergence._lanczos_convergence_summary`).
        tol: The same relative-change tolerance :func:`check_lanczos_convergence` used.

    Returns:
        Diagnostic: ``OK`` if the band-wide change is below ``tol``, else ``WARN``
        (``needs_more_iterations=False`` -- this is not an iteration shortfall).
    """
    value = float(d_g_band) if d_g_band is not None and np.isfinite(d_g_band) else float("nan")
    ok = np.isfinite(value) and value < tol
    return Diagnostic(
        name="lanczos_band",
        severity=Severity.OK if ok else Severity.WARN,
        value=value,
        threshold=float(tol) if tol is not None else float("nan"),
        message=("spectral band resolved" if ok else "spectral band beyond the evaluation mesh not resolved"),
        suggestion=(
            ""
            if ok
            else "informational: G is converged where it is evaluated; widen omega_mesh to resolve the outlying weight"
        ),
        needs_more_iterations=False,
    )


@dataclass(frozen=True)
class UnitRecord:
    """One Green's-function work unit as the report names it: which operator group it solved, for which
    thermal states, how large its support grew and whether a limit stopped it.

    ``side`` is ``"addition"`` or ``"removal"``; ``states`` the thermal-state indices the unit stacks;
    ``e_minus_e0`` / ``boltzmann`` their energies above the ground state and normalised weights;
    ``seed_weight`` the summed ``|r|^2`` of its seeds (electrons added or removed, weighted); ``retained`` the
    unit's final support (``None`` when untracked); ``n_blocks`` the unit's block count.
    ``cap_hit`` / ``memory_frozen`` mark the lossy freezes; ``closed`` a support that is the whole space ``H``
    reaches (final, and lossless)."""

    unit: int
    block: int
    side: str
    states: tuple
    e_minus_e0: tuple
    boltzmann: tuple
    seed_weight: float
    retained: Optional[int]
    n_blocks: Optional[int]
    cap_hit: bool
    memory_frozen: bool
    closed: bool = False

    def describe(self) -> str:
        """``unit 4, removal, state 1 (E-E0 0.000, weight 0.33, seed 0.22 e)``: what a reader needs to find it."""
        states = ",".join(str(i) for i in self.states)
        gap = ",".join(f"{e:.3f}" for e in self.e_minus_e0)
        weight = ",".join(f"{w:.2f}" for w in self.boltzmann)
        return (
            f"unit {self.unit}, {self.side}, state {states} "
            f"(E-E0 {gap}, weight {weight}, seed {self.seed_weight:.2f} e)"
        )


def check_basis_truncation(
    cap_hit: bool, retained, cap, seed_frozen: bool = False, memory_frozen: bool = False
) -> Diagnostic:
    r"""Surface a Green's-function basis frozen by ``truncation_threshold``.

    When the excited-basis determinant cap is hit, the recurrence continues as an exact
    block Lanczos of the projected operator :math:`PHP` (see
    ``greens_function._CappedBasisProxy``): the result is causal and exact *on the
    retained subspace*, but spectral weight reachable only through the discarded
    determinants is missing.  That is a resource limit, not a solver failure, so this is
    a ``WARN``.  It deliberately does **not** set ``needs_more_states`` — that flag
    triggers the thermal-ensemble eigensolver retry (more eigenstates), which cannot
    widen the retained subspace; the remedy is a larger ``truncation_threshold`` (more
    memory or more ranks).

    Args:
        cap_hit: Whether any of the block's GF solves froze at the cap.
        retained: Global retained determinant count (the largest over the block's solves).
        cap: The ``truncation_threshold`` in effect (``inf`` or ``None`` if uncapped).
        seed_frozen: Whether a solve's seed support alone already filled the cap. One column
            ``c^dagger psi`` has at most ``|supp psi|`` determinants, but a unit's basis is the
            union over its block's operators (and stacked eigenstates), up to ``w * |supp psi|``.
            When that union reaches the cap the recurrence freezes at its first step and ``G`` is
            exact only on the span of the seeds -- the regime of the SrMnO3 acausal Sigma.
        memory_frozen: Whether a solve was frozen by the measured memory guard (an auto cap)
            before reaching its cap.

    Returns:
        Diagnostic: ``OK`` if the cap never bound, else ``WARN``.
    """
    cap_value = float(cap) if cap is not None else float("inf")
    if not cap_hit:
        return Diagnostic(
            name="basis_cap",
            severity=Severity.OK,
            value=float(retained) if retained is not None else float("nan"),
            threshold=cap_value,
            message="determinant cap not reached",
        )
    if memory_frozen and not seed_frozen:
        return Diagnostic(
            name="basis_cap",
            severity=Severity.WARN,
            value=float(retained) if retained is not None else float("nan"),
            threshold=cap_value,
            message=(
                f"GF basis held at {int(retained or 0):,} determinants by the memory guard, below its cap "
                "(measured memory reached the budget)"
            ),
            suggestion="more memory per rank (fewer ranks per node) or more nodes",
        )
    if seed_frozen:
        return Diagnostic(
            name="basis_cap",
            severity=Severity.WARN,
            value=float(retained) if retained is not None else float("nan"),
            threshold=cap_value,
            message=(
                "GF basis frozen at its seed support: the seeds alone fill the determinant cap, so "
                "G is exact only on the span of c^dagger psi / c psi (relaxation and satellite "
                "weight are missing)"
            ),
            suggestion=(
                "with a truncation_threshold you set, raise it well above the ground-state basis size; "
                "with 'auto', give each rank more memory (fewer ranks per node) or add nodes"
            ),
        )
    return Diagnostic(
        name="basis_cap",
        severity=Severity.WARN,
        value=float(retained),
        threshold=cap_value,
        message=f"GF basis frozen at {int(retained):,} determinants (truncation_threshold)",
        suggestion=(
            "result is exact on the retained subspace; raise truncation_threshold "
            "(more memory per rank or more ranks) to recover the missing spectral weight"
        ),
    )


def check_ground_state_truncation(truncation, convergence) -> Diagnostic:
    r"""Surface a truncated ground state in the self-energy report.

    A ground state held below convergence -- by its cap or by the memory guard -- is variationally
    too high by roughly its residual PT2 energy :math:`\delta`, and is not an eigenstate of
    :math:`H`. The Green's-function units are sized for their own path (and are typically larger),
    so this truncation is no longer shared with them and does not cancel: addition poles move down
    and removal poles up by about :math:`\delta`, and the gap shrinks by up to about
    :math:`2\delta`. ``residual_pt2`` is summed over a degenerate ground manifold, so ``2 *
    residual`` is an upper bound, not an estimate; and it is only a measurement of the kept basis
    when ``residual_is_current``. A resource limit, so a ``WARN``; the double-counting search
    refuses a memory-bound answer outright (``allow_memory_bound``) because it differences
    sector energies.

    Args:
        truncation: The ground state's ``truncation_report`` (``None`` if nothing bound it).
        convergence: Its ``convergence_report`` (``residual_pt2``, ``residual_is_current``).

    Returns:
        Diagnostic: ``OK`` unless the cap or the memory guard bound the ground state.
    """
    memory_bound = bool(truncation and truncation.get("memory_bound"))
    cap_bound = is_cap_bound(truncation)
    residual = None
    for source in (convergence, truncation):
        if source and source.get("residual_pt2") is not None:
            residual = abs(float(source["residual_pt2"]))
            break
    current = bool((convergence or {}).get("residual_is_current", True))
    value = float("nan") if residual is None else residual
    if not (memory_bound or cap_bound):
        return Diagnostic(
            name="gs_memory",
            severity=Severity.OK,
            value=value,
            threshold=float("nan"),
            message="ground state not truncated",
        )
    retained = int(truncation.get("retained", 0))
    measured = residual is not None and residual > 0.0 and current
    bias = (
        f"residual PT2 {value:.2e}, so the gap may be too small by at most ~{2 * residual:.2e}"
        if measured and residual is not None
        else "residual PT2 not measured on the kept basis"
    )
    if memory_bound:
        why = "by the memory guard"
        suggestion = (
            "more memory per rank (fewer ranks per node) or more nodes. To make the truncation "
            f"deliberate instead, set truncation_threshold <= {retained:,}; a cap you set is never "
            "lowered and may then be OOM-killed"
        )
    else:
        why = f"at the cap of {int(truncation.get('threshold', retained)):,}"
        suggestion = "raise truncation_threshold (or use 'auto') if memory allows"
    threshold = int(truncation.get("threshold", retained))
    if not memory_bound and retained < threshold:
        # The expansion reached the cap, then the final truncation kept fewer: "held at 115,574 at the
        # cap of 429,032" read as a cap that never bound.
        held = f"ground state expansion reached the cap of {threshold:,}; kept basis {retained:,} determinants"
    else:
        held = f"ground state held at {retained:,} determinants {why}"
    return Diagnostic(
        name="gs_memory",
        severity=Severity.WARN,
        value=value,
        threshold=float("nan"),
        message=f"{held}; {bias}",
        suggestion=suggestion,
    )


def check_causality(G, label: str = "G") -> Diagnostic:
    r"""Causality: the spectral weight of no combination of orbitals may be negative (:func:`causality.find_violation`).

    Args:
        G: Retarded (or Matsubara, at positive frequencies) function of shape ``(len(mesh), n, n)``.
        label: Name used in the message.

    Returns:
        Diagnostic: ``OK`` if causal, ``FAIL`` otherwise.
    """
    violation = find_violation(np.asarray(G))
    causal = violation is None
    return Diagnostic(
        name="causality",
        severity=Severity.OK if causal else Severity.FAIL,
        value=0.0 if causal else violation.ratio,
        threshold=0.0,
        message=f"{label} is causal" if causal else f"{label} has a positive imaginary part",
        suggestion="" if causal else "result is unphysical; check thermal ensemble / Lanczos convergence above",
    )


def kms_pole_check(
    add_poles,
    add_residues,
    rem_poles,
    rem_residues,
    tau,
    *,
    n_members,
    omega_cut=None,
    bin_width=None,
    rtol=0.5,
    residue_floor=1e-6,
):
    r"""Pole-residue KMS (detailed-balance) diagnostic for a charge-sector ensemble.  Warns, never raises.

    For a grand-canonical ensemble the transitions :math:`m \to n` of a creation operator obey
    :math:`A^{\mathrm{rem}}(\omega) = e^{-\omega/\tau} A^{\mathrm{add}}(\omega)` pole by pole, where the
    addition residues carry the initial-state weight :math:`p_m` and the removal residues the final-state weight
    :math:`p_n` of the *same* transition.  A fixed-N ensemble has no such relation (hence the old deferral); the
    merged sector ensemble does, up to the members that were dropped or truncated, so a violation points at a
    wrong ``c_s`` or a missing member.

    The poles are binned (``bin_width``; default :math:`\tau/4`) and, for every bin with :math:`|\omega| <`
    ``omega_cut`` (default :math:`4\tau`) whose addition weight exceeds ``residue_floor``, the removal/addition
    weight ratio is compared with :math:`e^{-\omega_{\mathrm{bin}}/\tau}` at the weighted mean pole position.
    The check only means something when several members contribute, so with ``n_members < 2`` it returns ``OK``
    with a "not applicable" message (a refused ``auto`` ensemble is the one-member case).

    Parameters
    ----------
    add_poles, add_residues, rem_poles, rem_residues : array_like
        Pole positions (relative to the common energy zero) and non-negative residues of one operator.
    tau : float
        :math:`k_B T`.
    n_members : int
        Number of charge sectors in the merged ensemble.

    Returns
    -------
    Diagnostic
        ``OK`` or ``WARN``; ``value`` is the worst deviation of ``log(A_rem/A_add) + omega/tau`` over the bins
        (threshold: ``log(1 + rtol)``).
    """
    if n_members < 2 or not tau > 0:
        return Diagnostic(
            name="kms",
            severity=Severity.OK,
            value=0.0,
            threshold=rtol,
            message="KMS check not applicable (single-sector ensemble or tau <= 0)",
            suggestion="",
        )
    add_poles, add_residues = np.asarray(add_poles, float), np.asarray(add_residues, float)
    rem_poles, rem_residues = np.asarray(rem_poles, float), np.asarray(rem_residues, float)
    omega_cut = 4.0 * tau if omega_cut is None else omega_cut
    bin_width = tau / 4.0 if bin_width is None else bin_width
    edges = np.arange(-omega_cut, omega_cut + bin_width, bin_width)
    a_w, _ = np.histogram(add_poles, edges, weights=add_residues)
    r_w, _ = np.histogram(rem_poles, edges, weights=rem_residues)
    a_x, _ = np.histogram(add_poles, edges, weights=add_residues * add_poles)
    r_x, _ = np.histogram(rem_poles, edges, weights=rem_residues * rem_poles)
    worst, where = 0.0, None
    # Compare log-ratios over every bin carrying weight on EITHER side: a one-sided bin (a dropped sector, a
    # zeroed removal weight) is a violation, and the log keeps the test sensitive for omega > 0 as well.
    for k in np.flatnonzero((a_w > residue_floor) | (r_w > residue_floor)):
        omega = (a_x[k] + r_x[k]) / (a_w[k] + r_w[k])
        dev = abs(np.log(max(r_w[k], residue_floor) / max(a_w[k], residue_floor)) + omega / tau)
        if dev > worst:
            worst, where = dev, omega
    rtol = float(np.log1p(rtol))
    ok = worst <= rtol
    return Diagnostic(
        name="kms",
        severity=Severity.OK if ok else Severity.WARN,
        value=float(worst),
        threshold=rtol,
        message=(
            "addition/removal weights obey detailed balance"
            if ok
            else f"addition/removal weights violate detailed balance (worst near omega = {where:.4g})"
        ),
        suggestion=(
            ""
            if ok
            else "a sector's ensemble weight c_s is off or a thermally relevant sector was dropped; check the members"
        ),
    )


def addition_removal_peak_check(*args, **kwargs):
    r"""Superseded by :func:`kms_pole_check` (kept so the old name fails with a pointer)."""
    raise NotImplementedError("use gf_diagnostics.kms_pole_check (pole-residue form, sector ensembles only)")
