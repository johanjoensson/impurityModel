"""Ground-state observables and the printed report.

Everything the ground-state stage computes *about* a state it has already found: single-particle density
matrices, thermal averages, occupation statistics, entanglement, spin/orbital Casimirs, correlation and
screening diagnostics, static susceptibilities, and the report that prints them. Kept apart from
:mod:`impurityModel.ed.groundstate`, which only decides *which* state is the ground state.
"""

import contextlib
import copy
import io
import os
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from impurityModel.ed.average import thermal_average_scale_indep
from impurityModel.ed.basis_restrictions import get_effective_restrictions
from impurityModel.ed.basis_transcription import comm_support_filter
from impurityModel.ed.block_structure import block_structure_summary, get_equivalent_blocks
from impurityModel.ed.cipsi_solver import _degeneracy_tol
from impurityModel.ed.degeneracy import MANIFOLD_TOL, degenerate_groups
from impurityModel.ed.density_matrices import build_density_matrices
from impurityModel.ed.gs_report_model import OrbitalNaming, assemble_report
from impurityModel.ed.gs_report_render import render_summary
from impurityModel.ed.gs_statistics import (
    _boltzmann_weights,
    assemble_entanglement,
    assemble_gs_statistics,
    channel_indices_of,
    compute_impurity_rdm,
    entanglement_partials,
    gs_statistics_partials,
    print_gs_statistics,
    save_gs_statistics,
)
from impurityModel.ed.lie_algebra import extract_tensors
from impurityModel.ed.mpi_root import on_root
from impurityModel.ed.observable_reports import (
    compute_correlation_diagnostics,
    compute_energy_decomposition,
    compute_magnetic_summary,
    compute_screening_diagnostics,
    compute_state_summary,
    print_correlation_diagnostics,
    print_expectation_values,
    print_impurity_orbital_groups,
    print_screening_diagnostics,
    print_state_summary,
    print_thermal_expectation_values,
)
from impurityModel.ed.observables import (
    block_group_labels,
    casimir_operator,
    casimir_to_quantum_number,
    get_Sz_from_rho_pairs,
    is_j_sharp,
    make_impurity_casimir_operators,
    make_spin_operators,
    manifold_observable_matrices,
    manifold_square_weights,
    manifold_values_from_matrices,
    spin_correlation_operator,
    spin_curie_susceptibility,
    thermal_observable_value,
)
from impurityModel.ed.spin_pairs import spin_layout as resolve_spin_layout
from impurityModel.ed.utils import (
    V_DETAIL,
    V_SUMMARY,
    format_index_ranges,
    matrix_print,
    print_density_matrix_summary,
    report_banner,
    report_rule,
)


@dataclass(frozen=True)
class ReportFiles:
    """Where the ground-state report is persisted: a full text report and the JSON data.

    ``None`` for a path means that file is not written. :meth:`for_label` follows the ``save_Greens_function``
    convention (``<prefix>-<label>.<ext>`` in a directory, the working directory by default).
    """

    text: object = None
    json: object = None
    unit: object = None

    @classmethod
    def for_label(cls, label, directory=None):
        """``ground_state-<label>.txt`` and ``.json`` in ``directory`` (default: the working directory)."""
        base = os.path.join(os.fspath(directory) if directory is not None else "", f"ground_state-{label}")
        return cls(text=base + ".txt", json=base + ".json", unit=str(label))

    @classmethod
    def coerce(cls, files):
        """``files`` as a :class:`ReportFiles`: ``None`` -> nothing written, ``str`` -> a JSON path (legacy)."""
        if isinstance(files, cls):
            return files
        return cls(json=None if files is None else os.fspath(files))


def convergence_summary(convergence):
    """One line on how well the ground state is determined, from a ``convergence_report`` (or ``None``).

    Pure: reads only the replicated report dict, so it is safe on any rank and takes no collective.
    Names the PT2 residual against its tolerance, what limited the expansion, and -- when the sector
    walk recorded one -- the winning sector's margin over its nearest neighbour.
    """
    if not convergence:
        return "convergence: not recorded"
    res = convergence.get("residual_pt2")
    tol = convergence.get("e_pt2_tol")
    parts = ["converged" if convergence.get("converged") else "NOT converged"]
    if res is not None and tol is not None:
        parts.append(f"residual PT2 {res:.2e} (tol {tol:.0e})")
    if convergence.get("limited_by"):
        parts.append(f"limited by {limited_by_words(convergence['limited_by'])}")
    diag = convergence.get("sector_diagnostics")
    if diag and diag.get("winner_total") is not None:
        margin = diag.get("margin")
        tail = "undecided" if diag.get("undecided") else ("margin n/a" if margin is None else f"margin {margin:.2g}")
        parts.append(f"sector N_imp={diag['winner_total']} ({tail})")
    return "convergence: " + "; ".join(parts)


_LIMITED_BY_WORDS = {
    "cap": "the determinant cap (truncation_threshold)",
    "memory": "the memory limit",
    "incomplete_manifold": "missing states of the lowest level",
    "multiplet_split": "a split multiplet",
    "uncertified": "an uncertified selection",
    "de2_min": "the PT2 selection threshold",
}


def limited_by_words(token):
    """A ``limited_by`` token in words for a report line; an unknown token is shown as it is."""
    return _LIMITED_BY_WORDS.get(token, token)


def degraded_warnings(convergence):
    """The reasons a ground state deserves a stderr line, from a ``convergence_report`` (``None``: none).

    Only the events a user must not miss: an unconverged expansion (a determinant cap or the memory guard
    withholding PT2 mass) and an undecided sector choice (margin < 1). Pure and replicated-data only.
    """
    if not convergence:
        return []
    out = []
    if not convergence.get("converged", True):
        res = convergence.get("residual_pt2")
        why = limited_by_words(convergence.get("limited_by") or "unknown")
        extra = f" (residual PT2 {res:.2e})" if res is not None else ""
        out.append(f"ground-state expansion is NOT converged, limited by {why}{extra}")
    diag = convergence.get("sector_diagnostics") or {}
    if diag.get("undecided"):
        out.append(f"the N_imp={diag.get('winner_total')} sector choice is undecided (margin < 1)")
    return out


def _detached(exc):
    """A copy of ``exc`` that references no frame (no traceback, no chained exceptions)."""
    try:
        out = copy.copy(exc)
    except Exception:
        out = RuntimeError(f"{type(exc).__name__}: {exc}")
    out.__traceback__, out.__cause__, out.__context__ = None, None, None
    return out


def manifold_tol(es, slater_weight_min=None):
    """The energy tolerance at which the report groups ``es`` into degenerate manifolds.

    ``max(MANIFOLD_TOL, solver tolerance)``: the report never groups tighter than the solve did, so a manifold the
    solver could not split is never split into separate "states" here. ``slater_weight_min=None`` (the caller does
    not know the solver's cutoff) leaves just the report floor. Pure in the replicated ``es``.
    """
    if slater_weight_min is None:
        return MANIFOLD_TOL
    return max(MANIFOLD_TOL, _degeneracy_tol(es, slater_weight_min))


#: Operator eigenvalues closer than this are one quantum number when the sharpening diagonalises the next label inside
#: a cluster (Sz is a half-integer, S^2 and L^2 differ by whole units: this is far below either and far above rounding).
LABEL_TOL = 1e-3


@dataclass
class ManifoldBasis:
    """How the states of one member were arranged by :func:`sharpen_manifolds`.

    ``groups`` are the degenerate manifolds (ascending energy, index arrays into the state order); ``keys`` the
    labels that were diagonalised inside them, in order (``"Sz"``, ``"S2"``, ``"L2"`` or ``"J2"``); ``values[key]``
    the label's value per state in the arranged basis (``Sz`` itself, the others as Casimir eigenvalues).
    ``rotated`` is whether any manifold was rotated.
    """

    groups: list
    keys: tuple = ()
    values: dict = field(default_factory=dict)
    rotated: bool = False
    tol: float = MANIFOLD_TOL

    @property
    def two_sz(self):
        """``2 S_z`` per state as integers, or ``None`` when ``S_z`` was not measured."""
        sz = self.values.get("Sz")
        return None if sz is None else np.rint(2.0 * np.asarray(sz)).astype(int)


def _joint_diagonalise(mats):
    """Unitary ``U`` that diagonalises the Hermitian ``mats`` in turn: the first fully, each next one inside the
    clusters (eigenvalues within :data:`LABEL_TOL`) the previous ones left degenerate."""
    g = mats[0].shape[0]
    u = np.eye(g, dtype=complex)
    clusters = [list(range(g))]
    for b in mats:
        m = u.conj().T @ b @ u
        m = 0.5 * (m + m.conj().T)
        nxt = []
        for c in clusters:
            if len(c) == 1:
                nxt.append(c)
                continue
            w, v = np.linalg.eigh(m[np.ix_(c, c)])
            u[:, c] = u[:, c] @ v
            start = 0
            for i in range(1, len(c) + 1):
                if i == len(c) or w[i] - w[i - 1] > LABEL_TOL:
                    nxt.append(c[start:i])
                    start = i
        clusters = nxt
    return u


def sharpen_manifolds(blk, es, layout, casimirs, tol, comm=None, redistribute=None, enabled=True):
    """Rotate each degenerate manifold of ``blk`` to the basis that diagonalises its symmetry labels. Collective.

    The solver returns an arbitrary orthonormal basis of a degenerate manifold, so a single returned vector has no
    sharp ``S_z``, ``S^2``, ``L^2``. The labels are diagonalised inside each manifold in turn: ``2 S_z`` (when the
    spin layout conserves it), then ``S^2`` and ``L^2``; when ``2 S_z`` is not conserved (spin-orbit coupling), ``J^2``.
    ``casimirs`` is ``(l_ops, s_ops, j_ops, ...)`` from :func:`impurity_casimirs`. Energies are not touched and a
    sum over a whole manifold is unchanged. Returns ``(blk_rot, ManifoldBasis)``; ``blk_rot`` is ``blk`` itself when
    nothing needed rotating.

    Every input but ``blk`` is replicated, the key matrices are ``Allreduce``-d, and the rotation is broadcast from
    rank 0, so every rank applies the same unitary to its rows. Nothing here depends on rank-local state, and an
    empty rank takes the same collective calls with an empty block.
    """
    es = np.asarray(es, dtype=float)
    n = len(es)
    es_ref = comm.bcast(es, root=0) if comm is not None else es
    order = np.argsort(es_ref, kind="stable")
    groups = [order[b] for b in degenerate_groups(es_ref[order], tol, anchor="first")]
    info = ManifoldBasis(groups=groups, tol=tol)
    if not enabled or n == 0:
        return blk, info
    ops = []
    if layout is not None and layout.labelled and (getattr(layout, "two_sz", ()) or layout.pairs):
        # S_z over the labels: with unequal dn/up bath chains the pairs leave the surplus sites out.
        sz = layout.sz_operator() if hasattr(layout, "sz_operator") else make_spin_operators(layout.pairs)[2]
        ops.append(("Sz", sz, True))
    l_ops, s_ops, j_ops = casimirs[:3] if casimirs is not None else (None, None, None)
    if l_ops is not None:
        if layout is None or layout.labelled:
            ops.append(("S2", casimir_operator(*s_ops), False))
            ops.append(("L2", casimir_operator(*l_ops), False))
        else:
            ops.append(("J2", casimir_operator(*j_ops), False))
    multi = any(len(grp) > 1 for grp in groups)
    ops = [(k, op, cheap) for k, op, cheap in ops if multi or cheap]
    if not ops:
        return blk, info
    keep = comm_support_filter([blk], comm)
    mats = {}
    for key, op, _ in ops:
        _grp, blocks = manifold_observable_matrices(
            blk,
            es_ref,
            lambda b, _op=op: _op.apply_block(b, 0, keep),
            degeneracy_tol=tol,
            comm=comm,
            redistribute=redistribute,
        )
        mats[key] = blocks
    keys = tuple(k for k, _, _ in ops)
    u_full = np.eye(n, dtype=complex)
    if multi:
        for gi, idx in enumerate(groups):
            if len(idx) > 1:
                u_full[np.ix_(idx, idx)] = _joint_diagonalise([mats[k][gi] for k in keys])
        if comm is not None:
            u_full = comm.bcast(u_full, root=0)
    values = {k: np.zeros(n) for k in keys}
    for gi, idx in enumerate(groups):
        ug = u_full[np.ix_(idx, idx)]
        for k in keys:
            values[k][idx] = np.real(np.diag(ug.conj().T @ mats[k][gi] @ ug))
    info = ManifoldBasis(groups=groups, keys=keys, values=values, rotated=multi, tol=tol)
    # width and n are replicated (every rank holds all columns of the block), so this gate is rank-uniform.
    if multi and blk.width == n:
        blk = blk.combine_columns(u_full)
    return blk, info


#: Rotate the degenerate ground manifold to the basis that diagonalises the conserved and the impurity
#: symmetry labels inside it (``2 S_z``, then ``S^2``, ``L^2`` -- or ``J^2`` when ``2 S_z`` is not
#: conserved), so every reported state is one vector with sharp quantum numbers. Energies and observables
#: summed over the manifold are untouched. False returns the solver's own vectors. Tests patch it.
_SHARPEN_MANIFOLDS = True


def sharpen_for_report(
    Hop, ground_state_basis, es, blk, rot_to_spherical, spin_layout=None, shell_ls=None, slater_weight_min=None
):
    """:func:`sharpen_manifolds` for one member, with the layout and Casimirs resolved as the report does. Collective.

    Returns ``(blk, ManifoldBasis)``. Honours :data:`_SHARPEN_MANIFOLDS`; a failure while building the
    operators (replicated inputs, so it raises on every rank alike) leaves the block as the solver returned it.
    """
    comm = ground_state_basis.comm if ground_state_basis.is_distributed else None
    es = np.asarray(es, dtype=float)
    # The tolerance decides whether the rotation broadcast below happens: take it from rank 0's energies.
    tol = manifold_tol(comm.bcast(es, root=0) if comm is not None else es, slater_weight_min)
    enabled = _SHARPEN_MANIFOLDS
    try:
        layout = spin_layout
        if layout is None and enabled:
            layout = resolve_spin_layout(
                Hop,
                ground_state_basis.impurity_orbitals,
                ground_state_basis.bath_states,
                rot_to_spherical,
                ground_state_basis.num_spin_orbitals,
                comm=ground_state_basis.comm,
                shell_ls=shell_ls,
            )
        casimirs = impurity_casimirs(ground_state_basis, rot_to_spherical, shell_ls) if enabled else None
    except Exception:
        # Building the operators uses replicated inputs only, so this raises on every rank alike.
        return blk, ManifoldBasis(groups=[], tol=tol)
    # Outside the guard: a failure inside the collectives must not be swallowed on one rank while the others wait.
    return sharpen_manifolds(
        blk,
        es,
        layout,
        casimirs,
        tol,
        comm=comm,
        redistribute=ground_state_basis.redistribute_block,
        enabled=enabled,
    )


class _LiveSource:
    """Where :func:`_evaluate` gets its per-state results when the states are in hand.

    With ``tape=None`` every request is computed and returned (the tests' reference, which measures all states at
    once). With a ``tape`` dict it *records* one charge-sector member (:func:`measure_member`): the same
    computations run, and each result -- or the exception it raised -- is stored under its key so that
    :class:`_ReplaySource` can hand it back after the states are gone. The keys are call-site names, never
    positions, so a member whose evaluation degraded part-way cannot shift the others' results.
    """

    def __init__(self, basis, es, psis, tau, tape=None, degeneracy_tol=MANIFOLD_TOL, manifold_basis=None):
        self.basis, self.es, self.psis, self.tau = basis, es, psis, tau
        self.manifold_basis = manifold_basis
        self.degeneracy_tol = degeneracy_tol
        self.tape = tape
        self.recording = tape is not None
        self.mov_comm = basis.comm if basis.is_distributed else None
        self.mov_redistribute = basis.redistribute_block if basis.is_distributed else None
        # Every <m|O|n> is read on the eigenstates' own support, so each apply drops the rest of O|n> as it is
        # generated. Built collectively and unconditionally, once for all of them.
        self.support_keep = comm_support_filter([psis], self.mov_comm)
        self.scales = [1.0]
        self.order = None
        self.on_root = basis.comm is None or basis.comm.rank == 0

    def state_labels(self):
        """``(two_sz, sectors)`` per state, ``None`` where unknown."""
        return (None if self.manifold_basis is None else self.manifold_basis.two_sz), None

    def part(self, key, compute):
        """``[compute()]``: the one member's result, taped under ``key`` when recording."""
        if self.tape is None:
            return [compute()]
        try:
            value = compute()
        except Exception as exc:
            # The taped copy carries no traceback: that would pin this frame's `psis` (and the callee's
            # workspace) for as long as the tape lives, i.e. through every driver.
            self.tape[key] = ("err", _detached(exc))
            raise
        self.tape[key] = ("ok", value)
        return [value]

    def once(self, key, compute):
        return self.part(key, compute)[0]

    def stack(self, parts):
        return parts[0]

    def _measure(self, op):
        """``{"diag", "blocks"}`` of ``op``: the per-state values and the manifold matrices they come from."""
        groups, blocks = manifold_observable_matrices(
            self.psis,
            self.es,
            op,
            degeneracy_tol=self.degeneracy_tol,
            comm=self.mov_comm,
            redistribute=self.mov_redistribute,
        )
        diag = manifold_values_from_matrices(self.psis.width, groups, blocks)
        return {"diag": diag, "blocks": (groups, blocks)}

    def curie(self, group):
        """A ``curie(op)`` hook: ``(<n|O|n>, sum_m |<m|O|n>|^2 over n's manifold)`` per state."""
        calls = [0]

        def curie(op):
            key = (group, calls[0])
            calls[0] += 1
            rec = self.part(key, lambda: self._measure(op))[0]
            groups, blocks = rec["blocks"]
            return rec["diag"], manifold_square_weights(groups, blocks, len(rec["diag"]))

        return curie

    def values(self, group):
        """A ``values(op)`` hook for the ``compute_*`` observables: per-state ``<O>`` of ``op`` on the members."""
        calls = [0]

        def values(op):
            key = (group, calls[0])
            calls[0] += 1
            return self.part(key, lambda: self._measure(op))[0]["diag"]

        return values


class _ReplaySource:
    """:class:`_LiveSource`'s counterpart over the members' tapes: no states, no collective.

    ``es`` are the union's energies in ascending order of rank 0's copy (``order``); per-state arrays are
    concatenated in member order and permuted by ``order``. ``scales[k]`` is member ``k``'s share of the
    union's Boltzmann weight (its tape holds member-normalised weights). One member: no permutation and a
    scale of exactly 1, so the replay is bit-identical to the one-shot report.
    """

    recording = False
    tape = None
    psis = None
    support_keep = None

    def __init__(self, members, tau):
        self.members = list(members)
        first = self.members[0]
        # The member that kept its basis (the first visited; after the sort by energy it need not be first).
        self.lead = next(m for m in self.members if m.basis is not None)
        self.basis, self.tau = self.lead.basis, tau
        self.degeneracy_tol = max(m.degeneracy_tol for m in self.members)
        self.mov_comm = self.basis.comm if self.basis.is_distributed else None
        self.on_root = self.basis.comm is None or self.basis.comm.rank == 0
        if len(self.members) == 1:
            self.es, self.order, self.scales = first.es, None, [1.0]
        else:
            es_cat = np.concatenate([np.asarray(m.es, dtype=float) for m in self.members])
            es_ref = np.concatenate([np.asarray(m.es_ref, dtype=float) for m in self.members])
            self.order = np.argsort(es_ref, kind="stable")
            self.es = es_cat[self.order]
            w = _boltzmann_weights(es_cat, tau)
            bounds = np.cumsum([0] + [len(m.es) for m in self.members])
            self.scales = [float(w[bounds[k] : bounds[k + 1]].sum()) for k in range(len(self.members))]

    def state_labels(self):
        """``(two_sz, sectors)`` per state in the union's order, ``None`` where a member did not record them."""
        mbs = [m.manifold_basis for m in self.members]
        two = None
        if all(mb is not None and mb.two_sz is not None for mb in mbs):
            two = np.concatenate([mb.two_sz for mb in mbs])
        sectors = None
        if len(self.members) > 1:
            sectors = np.concatenate([np.full(len(m.es), -1 if m.total is None else m.total) for m in self.members])
        if self.order is not None:
            two = None if two is None else two[self.order]
            sectors = None if sectors is None else sectors[self.order]
        return two, sectors

    def part(self, key, compute=None):
        out = []
        for m in self.members:
            entry = m.tape.get(key)
            if entry is None:
                raise RuntimeError(f"charge-sector member N_imp={m.total} did not record {key!r}")
            kind, value = entry
            if kind == "err":
                raise value
            out.append(value)
        return out

    def once(self, key, compute=None):
        kind, value = self.lead.tape.get(
            key, ("err", RuntimeError(f"member N_imp={self.lead.total} did not record {key!r}"))
        )
        if kind == "err":
            raise value
        return value

    def stack(self, parts):
        if len(parts) == 1:
            return parts[0]
        return np.concatenate([np.asarray(p) for p in parts], axis=0)[self.order]

    def values(self, group):
        calls = [0]

        def values(op):
            key = (group, calls[0])
            calls[0] += 1
            return self.stack([p["diag"] for p in self.part(key)])

        return values

    def curie(self, group):
        calls = [0]

        def curie(op):
            key = (group, calls[0])
            calls[0] += 1
            parts = self.part(key)
            col2 = [manifold_square_weights(*p["blocks"], len(p["diag"])) for p in parts]
            return self.stack([p["diag"] for p in parts]), self.stack(col2)

        return curie


@dataclass
class MemberMeasurement:
    """One charge-sector member's report data, with no state in it.

    ``tape`` holds the member's per-state results (member-normalised weights); ``es`` are its *absolute*
    energies and ``es_ref`` rank 0's copy of them, which fixes the union's order identically on every rank.
    ``basis`` is kept for the first member only (its orbital layout and communicator are all that is read).
    """

    es: np.ndarray
    es_ref: np.ndarray
    total: object
    tape: dict = field(repr=False)
    basis: object = None
    degeneracy_tol: float = MANIFOLD_TOL
    manifold_basis: object = None


def _bounds_records(src, bounds):
    """JSON-ready ``[{n_imp, max_holes, max_electrons, max_total, cap_bound}, ...]``, one per member.

    Plain ``int``/``bool`` only: the statistics write is collective and an unserialisable value once hung MPI.
    Members whose solve observed no bath orbitals (``None``) are skipped.
    """
    members = getattr(src, "members", None)
    if members is not None:
        totals = [m.total for m in members]
    else:
        occ = getattr(src.basis, "ground_state_occupation", None)
        totals = [sum(occ.values()) if occ else None]
    return [
        {
            "n_imp": None if total is None else int(total),
            "max_holes": int(b.max_holes),
            "max_electrons": int(b.max_electrons),
            "max_total": int(b.max_total),
            "cap_bound": bool(b.cap_bound),
        }
        for total, b in zip(totals, bounds)
        if b is not None
    ]


def impurity_casimirs(ground_state_basis, rot_to_spherical, shell_ls=None):
    """``(l_ops, s_ops, j_ops, per_shell_ops)`` of the impurity, or four ``None`` when it has no Casimirs.

    The operators are built in the spherical basis and rotated to the computational one via ``rot_to_spherical``. An
    impurity grouped into orbital-symmetry manifolds (eg / t2g) is aggregated into the whole shell; one that is
    genuinely not a spin-doubled l-shell has none. Replicated inputs, so the answer is the same on every rank.
    """
    impurity_indices = sorted(
        orb
        for impurity_orbital_blocks in ground_state_basis.impurity_orbitals.values()
        for block in impurity_orbital_blocks
        for orb in block
    )
    try:
        return make_impurity_casimir_operators(
            ground_state_basis.impurity_orbitals, rot_to_spherical, per_shell=True, shell_ls=shell_ls
        )
    except ValueError:
        # The impurity is grouped into orbital-symmetry manifolds (e.g. eg / t2g), none of
        # which is individually a full spin-doubled l-shell, so the per-partition build raised.
        # L/S/J are shell-*total* operators, so aggregate the manifolds into the whole shell
        # (the sorted impurity_indices, which match the single rot_to_spherical matrix) and
        # retry. Only meaningful for a single shared rotation; a dict rotation is per-shell
        # (spectroscopy's multi-l case) and is already correct per partition.
        if not isinstance(rot_to_spherical, dict):
            try:
                return make_impurity_casimir_operators(
                    {0: [impurity_indices]}, rot_to_spherical, per_shell=True, shell_ls=shell_ls
                )
            except ValueError:
                # Genuinely not a spin-doubled l-shell: skip the Casimirs
                # (the rho-based <L.S>/<Lz>/<Sz> etc. still print).
                pass
    return None, None, None, None


@dataclass(frozen=True)
class _Casimirs:
    """``S``, ``L``, ``J`` of the states and the thermal ``<S^2>``, ``<L^2>``, ``<J^2>``; ``None`` where not known."""

    s_values: Any = None
    l_values: Any = None
    j_values: Any = None
    s2_thermal: Any = None
    l2_thermal: Any = None
    j2_thermal: Any = None
    #: Whether ``J`` is one number across the ground level (:func:`is_j_sharp`): only then do the term, g_J and mu_eff
    #: mean anything. ``True`` where the values are not known: there is then nothing to gate, and nothing is printed.
    j_sharp: bool = True
    #: Per shell, ``{partition: {"l", "s2_thermal", "l2_thermal", "j2_thermal"}}``; empty for one shell, whose values
    #: are the totals.
    per_shell: dict = field(default_factory=dict)


def _measure_casimirs(src, rot_to_spherical, shell_ls):
    """The impurity's ``S^2``, ``L^2`` and ``J^2``. Collective.

    They are two-body observables, so they need the eigenstates and not only the density matrix. The operators are
    built in the spherical basis and rotated back. Every rank gets the same values, so a failure is raised on all
    ranks together, and catching it here leaves them out of the report without desynchronizing the run."""
    es, tau, keep = src.es, src.tau, src.support_keep
    may_print = src.on_root and not src.recording
    l_ops, s_ops, j_ops, per_shell_ops = impurity_casimirs(src.basis, rot_to_spherical, shell_ls)

    def measured(name, ops):
        op2 = casimir_operator(*ops)
        values = src.values(name)(lambda blk: op2.apply_block(blk, 0, keep))
        return values, thermal_observable_value(values, es, tau)

    totals = {}
    if l_ops is not None:
        try:
            for name, ops in (("S", s_ops), ("L", l_ops), ("J", j_ops)):
                values, thermal = measured("casimir-" + name, ops)
                totals[f"{name.lower()}_values"] = np.array([casimir_to_quantum_number(v) for v in values])
                totals[f"{name.lower()}2_thermal"] = thermal
            totals["j_sharp"] = is_j_sharp(totals["j_values"], es, degeneracy_tol=src.degeneracy_tol)
        except Exception as exc:
            if may_print:
                print(f"S^2/L^2/J^2 not reported: {exc}")
            totals = {}
    # Per-shell values are measured whenever there is a per-shell operator, not only when the totals exist: a
    # partial shell has no L/S/J of its own (and so no total), but its complete neighbours still do.
    multi_shell = shell_ls is not None and len(shell_ls) > 1
    per_shell = {}
    if per_shell_ops and (multi_shell or len(per_shell_ops) > 1):
        try:
            for partition, (shell_l, *shell_ops) in per_shell_ops.items():
                per_shell[partition] = {"l": shell_l}
                for name, ops in zip(("l2", "s2", "j2"), shell_ops):
                    per_shell[partition][f"{name}_thermal"] = measured(f"shell-{partition}-{name}", ops)[1]
        except Exception as exc:
            if may_print:
                print(f"per-shell S^2/L^2/J^2 not reported: {exc}")
            per_shell = {}
    if multi_shell and may_print:
        for a, l_a in enumerate(shell_ls):
            if a not in (per_shell_ops or {}):
                print(f"Shell {a} (l={l_a}): S^2/L^2/J^2 skipped (partial shell: some orbitals are not in the model)")
    return _Casimirs(**totals, per_shell=per_shell)


@dataclass(frozen=True)
class _SpinCorrelation:
    """The Kondo correlation ``<S_imp . S_bath>`` of the states and its thermal value; ``None`` where not known."""

    #: Which orbitals are spin partners, ``None`` if that could not be found out.
    layout: Any = None
    #: The ``(impurity, bath)`` pairs of a layout that names spins; without them nothing below is measured.
    pairs: Any = None
    skip_reason: Any = None
    note: Any = None
    #: The spin partners in the bath are not certain (only ``S_z`` is conserved): the transverse part is then an
    #: estimate, and the exact longitudinal part is measured beside it.
    approximate: bool = False
    #: Whether the layout has been checked against ``H``.
    verified: bool = True
    values: Any = None
    thermal: Any = None
    z_values: Any = None
    z_thermal: Any = None
    #: ``<Sz_imp Sz_bath>`` minus the product of the thermal averages.
    z_connected: Any = None


def _measure_spin_correlation(src, h_op, thermal_rho, rot_to_spherical, shell_ls, layout):
    """``<S_imp . S_bath>``. Collective; every rank gets the same values, or the same error (see the ``skip_reason``).

    The spin pairs are those of the run's spin layout. With no pairing (spin-orbit coupling) there is no value rather
    than a wrong one."""
    es, tau, keep, basis = src.es, src.tau, src.support_keep, src.basis
    found = {}
    try:
        if layout is None:
            layout = src.once(
                "layout",
                lambda: resolve_spin_layout(
                    h_op,
                    basis.impurity_orbitals,
                    basis.bath_states,
                    rot_to_spherical,
                    basis.num_spin_orbitals,
                    comm=src.mov_comm,
                    shell_ls=shell_ls,
                ),
            )
        found = dict(verified=layout.grade in ("su2", "collinear"), note=layout.sisb_note())
        if not layout.labelled:
            why = "no (dn, up) pairing of the impurity and bath makes H conserve S_z"
            why = "; ".join([why, *layout.rejected])
            return _SpinCorrelation(layout, approximate=not layout.su2, skip_reason=why, **found)
        imp_pairs = list(layout.imp_pairs)
        imp_orbs = [o for pair in imp_pairs for o in pair]
        ops_imp = make_spin_operators(imp_pairs)
        # S_z of the bath over every labelled orbital: with unequal dn/up chains the pairs are partial
        # and their S_z would leave out the surplus sites.
        ops_bath = layout.bath_spin_operators(imp_orbs)
        product = spin_correlation_operator(ops_imp, ops_bath)
        raw = src.values("sisb")(lambda blk: product.apply_block(blk, 0, keep))
        measured = dict(values=np.real(raw), thermal=thermal_observable_value(raw, es, tau))
        if not layout.su2:
            z_product = spin_correlation_operator(ops_imp, ops_bath, z_only=True)
            raw = src.values("sisb-z")(lambda blk: z_product.apply_block(blk, 0, keep))
            z_thermal = np.real(thermal_observable_value(raw, es, tau))
            sz_imp = get_Sz_from_rho_pairs(thermal_rho, imp_pairs)
            sz_bath = layout.sz_from_rho(thermal_rho, [o for o, _ in layout.two_sz if o not in set(imp_orbs)])
            measured.update(z_values=np.real(raw), z_thermal=z_thermal, z_connected=z_thermal - sz_imp * sz_bath)
        pairs = (imp_pairs, list(layout.bath_pairs))
        return _SpinCorrelation(layout, pairs, approximate=not layout.su2, **found, **measured)
    except Exception as exc:
        return _SpinCorrelation(layout, skip_reason=f"spin-correlation evaluation failed: {exc}", **found)


def _measure_spin_susceptibility(src, spin):
    """The Curie term of the longitudinal spin susceptibility of the states that are kept; ``None`` without a layout
    in which ``S_z`` commutes with ``H``. Collective.

    From the matrices of ``S_z`` on the degenerate levels, so it is the Curie law and not a variance of single states.
    """
    if spin.pairs is None:
        return None
    try:
        sz_op = make_spin_operators(spin.pairs[0])[2]
        diagonal, square = src.curie("sz-imp")(lambda blk: sz_op.apply_block(blk, 0, src.support_keep))
        return spin_curie_susceptibility(src.es, src.tau, diagonal, square)
    except Exception as exc:
        print(f"WARNING: chi_spin_zz not evaluated ({type(exc).__name__}: {exc})", file=sys.stderr)
        return None


@dataclass(frozen=True)
class _Diagnostics:
    """Correlation strength, screening and the parts of the energy, or why they are missing."""

    correlation: Any = None
    screening: Any = None
    energy_decomposition: Any = None
    skip_reason: Any = None


def _spin_pairs_by_group(imp_pairs, impurity_indices, block_structure, impurity_orbitals):
    """The impurity's spin pairs by group of equivalent blocks, named as in the printed report; ``None`` for a single
    group, which equals the total."""
    equivalent_blocks = get_equivalent_blocks(block_structure)
    labels, _ = block_group_labels(equivalent_blocks, block_structure, impurity_orbitals)
    groups = {}
    for blocks, label in zip(equivalent_blocks, labels):
        # Block orbitals are positions in the sorted impurity list; map them back to spin-orbital indices.
        orbitals = {impurity_indices[orb] for b in blocks for orb in block_structure.blocks[b]}
        in_group = [pair for pair in imp_pairs if orbitals.issuperset(pair)]
        if in_group:
            groups[label] = in_group
    return groups if len(groups) > 1 else None


def _measure_diagnostics(src, h_op, thermal_rho, impurity_indices, spin, block_structure):
    """The :class:`_Diagnostics` of the thermal state. Collective, with the same path on every rank."""
    es, tau, keep, basis, blk = src.es, src.tau, src.support_keep, src.basis, src.psis
    try:
        h1 = src.once("h1", lambda: extract_tensors(h_op, n_orb=basis.num_spin_orbitals, two_body=False)[0])
        energies = compute_energy_decomposition(
            thermal_rho, h1, impurity_indices, thermal_average_scale_indep(es, es, tau)
        )
        if spin.pairs is None:
            why = "no validated spin pairing (see the <S_imp.S_bath> message)"
            return _Diagnostics(energy_decomposition=energies, skip_reason=why)
        imp_pairs, bath_pairs = spin.pairs
        correlation = compute_correlation_diagnostics(
            blk,
            es,
            tau,
            thermal_rho,
            imp_pairs,
            keep=keep,
            values=src.values("correlation"),
            pairing_verified=spin.verified,
        )
        screening = compute_screening_diagnostics(
            blk,
            es,
            tau,
            thermal_rho,
            imp_pairs,
            bath_pairs,
            h1,
            imp_groups=_spin_pairs_by_group(imp_pairs, impurity_indices, block_structure, basis.impurity_orbitals),
            z_only=spin.approximate,
            keep=keep,
            values=src.values("screening"),
        )
        return _Diagnostics(correlation, screening, energies)
    except Exception as exc:
        return _Diagnostics(skip_reason=f"evaluation failed: {exc}")


def _measure_statistics(src, thermal_rho):
    """The occupation-weight statistics of the thermal state: a dict on rank 0, ``None`` elsewhere. Collective."""
    basis, es, tau = src.basis, src.es, src.tau
    partials = src.part("stats", lambda: gs_statistics_partials(basis, src.psis, es, tau))
    if partials[0] is None:
        return None
    return assemble_gs_statistics(
        partials,
        src.scales,
        es,
        tau,
        thermal_rho,
        basis.orbitals.impurity_indices,
        channel_indices_of(basis),
        order=src.order,
    )


def _measure_entanglement(src):
    """The impurity-bath entanglement from the impurity's reduced density matrix, or ``None``. Collective; its memory
    guard may skip it, on every rank alike. The dense blocks of a member are reduced to small numbers at once."""
    basis, es, tau = src.basis, src.es, src.tau
    try:
        partials = src.part(
            "rdm",
            lambda: entanglement_partials(
                compute_impurity_rdm(basis, src.psis), es, tau, degeneracy_tol=src.degeneracy_tol
            ),
        )
        return assemble_entanglement(partials, src.scales, src.order, es, tau)
    except Exception:
        return None


@dataclass
class _Evaluation:
    """Every number the report prints (:func:`_evaluate`)."""

    naming: OrbitalNaming
    n_dets: int
    #: The observed occupation range of each orbital set.
    effective_restrictions: dict
    excitation_bound_records: list
    #: The impurity's spin-orbitals in ascending order, the order of the block structure and of the rotation to the
    #: spherical basis. The groups of ``impurity_orbitals`` are ordered differently (eg, then t2g).
    impurity_indices: list
    e_avg: float
    #: The density matrix of each state and of the thermal average, over all spin-orbitals.
    rhos: np.ndarray
    thermal_rho: np.ndarray
    #: The content of the JSON file (rank 0; ``None`` elsewhere).
    gs_stats: dict | None
    entanglement: dict | None
    casimirs: _Casimirs
    spin: _SpinCorrelation
    chi_spin_zz: dict | None
    diagnostics: _Diagnostics
    state_summary: Any
    #: The :class:`~impurityModel.ed.gs_report_model.GroundStateReport`, set when it is presented.
    report: Any = None

    @property
    def impurity_rho(self):
        """The thermal density matrix of the impurity."""
        return self.thermal_rho[np.ix_(self.impurity_indices, self.impurity_indices)]

    @property
    def impurity_rhos(self):
        """The impurity density matrix of each state."""
        return self.rhos[np.ix_(np.arange(len(self.rhos)), self.impurity_indices, self.impurity_indices)]


def _evaluate(
    src,
    Hop,
    block_structure,
    rot_to_spherical,
    gs_truncation_report,
    gs_convergence_report,
    spin_layout=None,
    shell_ls=None,
    ensemble=None,
):
    """Every number the report prints, from ``src`` (live states, a recording, or a replay of recordings).

    The same code runs in all three, so the sequence of requests cannot drift between a member's recording and
    the union's replay. A recording suppresses the degrade-to-warning prints (the replay repeats them once).
    Collective; no state vector is gathered.
    """
    basis, es, tau = src.basis, src.es, src.tau
    # One validated map of what every spin-orbital index is (replicated inputs: a violation raises on every rank).
    # The rotation and shell checks are input validation (done where the model is read): a mismatch there leaves
    # out the Casimir observables below, it must not abort the report of a finished solve.
    naming = OrbitalNaming.build(basis.impurity_orbitals, basis.bath_states, block_structure, layout=spin_layout)
    block_structure = naming.block_structure
    impurity_indices = sorted(basis.orbitals.impurity_indices)
    effective_restrictions = src.once("restrictions", lambda: get_effective_restrictions(basis))
    # The bath-excitation bounds each member's solve observed (None: no bath orbitals), one per member.
    bounds = _bounds_records(src, src.part("excitation_bounds", lambda: getattr(basis, "excitation_bounds", None)))
    rhos = src.stack(src.part("rhos", lambda: build_density_matrices(basis, src.psis)))
    thermal_rho = thermal_average_scale_indep(es, rhos, tau)

    gs_stats = _measure_statistics(src, thermal_rho)
    entanglement = _measure_entanglement(src)
    casimirs = _measure_casimirs(src, rot_to_spherical, shell_ls)
    spin = _measure_spin_correlation(src, Hop, thermal_rho, rot_to_spherical, shell_ls, spin_layout)
    evaluation = _Evaluation(
        naming=naming,
        n_dets=len(basis),
        effective_restrictions=effective_restrictions,
        excitation_bound_records=bounds,
        impurity_indices=impurity_indices,
        e_avg=thermal_average_scale_indep(es, es, tau),
        rhos=rhos,
        thermal_rho=thermal_rho,
        gs_stats=gs_stats,
        entanglement=entanglement,
        casimirs=casimirs,
        spin=spin,
        chi_spin_zz=_measure_spin_susceptibility(src, spin),
        diagnostics=_measure_diagnostics(src, Hop, thermal_rho, impurity_indices, spin, block_structure),
        state_summary=None,
    )
    if gs_stats is not None:
        gs_stats["truncation"] = gs_truncation_report  # None: the cap did not bind
        gs_stats["convergence"] = gs_convergence_report
        gs_stats["excitation_bounds"] = bounds
        gs_stats["entanglement"] = entanglement
        if ensemble is not None:
            gs_stats["charge_sector_ensemble"] = ensemble
    try:
        evaluation.state_summary = compute_state_summary(
            evaluation.impurity_rhos,
            es,
            rot_to_spherical,
            casimirs.s_values,
            casimirs.l_values,
            casimirs.j_values,
            entanglement,
            impurity_orbitals=basis.impurity_orbitals,
            shell_ls=shell_ls,
        )
    except Exception as exc:
        if src.on_root and not src.recording:
            print(f"per-state summary not reported: {exc}")
    return evaluation


def _assemble(R, src, magnetic, ensemble, gs_convergence_report):
    """The :class:`~impurityModel.ed.gs_report_model.GroundStateReport` of ``R``; ``None`` if it cannot be built.

    Pure and replicated (no collective): a failure is a defect of the model, never of the solve, so it
    degrades to ``None`` and the old report still prints.
    """
    try:
        two_sz, sectors = src.state_labels()
        return assemble_report(
            src.es,
            src.tau,
            R.n_dets,
            degeneracy_tol=src.degeneracy_tol,
            naming=R.naming,
            layout=R.spin.layout,
            two_sz=two_sz,
            sectors=sectors,
            s_values=R.casimirs.s_values,
            l_values=R.casimirs.l_values,
            j_values=R.casimirs.j_values,
            sisb_values=R.spin.values,
            sisb_z_values=R.spin.z_values,
            manifold_entropy=None if R.entanglement is None else R.entanglement.get("manifold_entropy"),
            thermal={
                "e_avg": R.e_avg,
                "s2": R.casimirs.s2_thermal,
                "l2": R.casimirs.l2_thermal,
                "j2": R.casimirs.j2_thermal,
                "sisb": None if R.spin.thermal is None else float(np.real(R.spin.thermal)),
                "sisb_z": R.spin.z_thermal,
                "chi_spin_zz": None if R.chi_spin_zz is None else R.chi_spin_zz["chi_spin_zz"],
            },
            magnetic=magnetic,
            correlation=R.diagnostics.correlation,
            screening=R.diagnostics.screening,
            energy_decomposition=R.diagnostics.energy_decomposition,
            excitation_bounds=R.excitation_bound_records,
            convergence=gs_convergence_report,
            ensemble=ensemble,
            warnings=degraded_warnings(gs_convergence_report),
        )
    except Exception as exc:
        # Not silent: the report model is the record, so say that it is missing (and why).
        print(f"WARNING: ground-state report model not assembled ({type(exc).__name__}: {exc})", file=sys.stderr)
        return None


def _restriction_label(indices, naming):
    """``indices`` named by the orbital group it equals ("group 0 valence bath (84): 82-84"), else as ranges."""
    wanted = sorted(int(i) for i in indices)
    ranges = format_index_ranges(wanted)
    try:
        named = [("impurity", naming.indices("impurity"), None)]
        for key in sorted({o.group_key for o in naming.infos.values()}, key=str):
            for role in ("impurity", "valence", "conduction"):
                named.append((role, naming.indices(role, key), key))
        for role, members, key in named:
            if members and members == wanted:
                what = "impurity" if key is None else f"group {key} {role}" + ("" if role == "impurity" else " bath")
                return f"{what} ({len(wanted)}): {ranges}"
    except Exception:  # a label is a courtesy: never lose the restriction itself
        pass
    return ranges


def _magnetic_summary(R, src, rot_to_spherical, shell_ls):
    """The magnetic moments of the thermal state; ``None``, with a message, when they cannot be computed."""
    try:
        return compute_magnetic_summary(
            R.impurity_rho,
            rot_to_spherical,
            R.casimirs.s2_thermal,
            R.casimirs.l2_thermal,
            R.casimirs.j2_thermal,
            impurity_orbitals=src.basis.impurity_orbitals,
            j_sharp=R.casimirs.j_sharp,
            shell_ls=shell_ls,
        )
    except Exception as exc:
        if src.on_root:
            print(f"magnetic summary not reported: {exc}")
        return None


def _observables_record(R, magnetic):
    """What the JSON file says about the observables."""
    spin = R.spin
    return {
        "magnetic": magnetic,
        "per_state": R.state_summary,
        "sisb": {
            "thermal": None if spin.thermal is None else float(np.real(spin.thermal)),
            "z_thermal": spin.z_thermal,
            "z_connected": spin.z_connected,
            "pairing_approx": spin.approximate,
            "skip_reason": spin.skip_reason,
            "spin_layout": None if spin.layout is None else asdict(spin.layout),
        },
        "correlation": R.diagnostics.correlation,
        "screening": R.diagnostics.screening,
        "energy_decomposition": R.diagnostics.energy_decomposition,
        "chi_spin_zz": R.chi_spin_zz,
    }


def _summary_lines(R, files):
    """The compact summary (``-v``, and the start of the text file)."""
    statistics = R.gs_stats or {}
    rows = statistics.get("thermal_config_weights", {}).get("rows", [])
    try:
        return render_summary(
            R.report,
            diag=np.real(np.diag(R.thermal_rho)),
            configurations=[(tuple(row["config"]), row["fraction"]) for row in rows],
            one_body_entropy=statistics.get("one_body_entropy"),
            unit=files.unit,
            files=(files.text, files.json) if (files.text or files.json) else None,
        )
    except Exception as exc:
        return [f"[warning] ground-state summary incomplete (GS still returned): {exc}"]


def _print_terse_record(R, src, gs_convergence_report, ensemble):
    """The few lines of a run that prints no summary."""
    occupation = getattr(src.basis, "ground_state_occupation", None)
    occupied = f"; ground-state impurity occupation: {sum(occupation.values())}" if occupation else ""
    print(f"E0 = {np.min(src.es):.6f}   retained states = {len(src.es)}   tau = {src.tau:.4g}")
    print(f"{R.n_dets:,} Slater determinants{occupied}")
    for rec in R.excitation_bound_records:
        tag = "" if rec["n_imp"] is None or len(R.excitation_bound_records) == 1 else f"N_imp = {rec['n_imp']}: "
        print(
            f"{tag}effective bath-excitation bounds (max over the GS basis; excited bases run at +1): "
            f"holes <= {rec['max_holes']}, electrons <= {rec['max_electrons']}, total <= {rec['max_total']}"
            + (" [cap-bound]" if rec["cap_bound"] else "")
        )
    print(convergence_summary(gs_convergence_report))
    if ensemble is not None:
        interval = ensemble.get("n_imp_interval")
        print(
            "charge-sector ensemble: "
            + ", ".join(f"N_imp = {m['total']} (weight {m['weight']:.4f})" for m in ensemble["members"])
            + f"; error bar on <N_imp> {ensemble['error_bar']:.3g} e"
            + (f"; <N_imp> in [{interval[0]:.4f}, {interval[1]:.4f}]" if interval else "")
        )


def _print_overview(R, basis):
    """What was solved: the impurity, the occupation ranges the basis reached and the block structure."""
    report_banner("Ground-state report")
    print(f"impurity spin-orbitals: {R.impurity_indices}")
    # Range-compressed: a bath set spans ~90 spin-orbitals, and spelled out in full the
    # index list is all one sees of a line whose point is the occupation window at its end.
    print("Effective GS restrictions (observed electron count per orbital set):")
    for indices, occupations in R.effective_restrictions.items():
        print(f"  {_restriction_label(indices, R.naming)} : {occupations[0]}-{occupations[1]}")
    if R.excitation_bound_records:
        print("Effective bath-excitation bounds (valence holes / conduction electrons / total):")
        for rec in R.excitation_bound_records:
            n_imp = "" if rec["n_imp"] is None else f"N_imp = {rec['n_imp']} : "
            print(
                f"  {n_imp}valence holes {rec['max_holes']} -> {rec['max_holes'] + 1} | "
                f"conduction electrons {rec['max_electrons']} -> {rec['max_electrons'] + 1} | "
                f"total {rec['max_total']} -> {rec['max_total'] + 1}" + ("  [cap-bound]" if rec["cap_bound"] else "")
            )
    block_structure = R.naming.block_structure
    print(f"Block structure: {block_structure_summary(block_structure)}")
    print_impurity_orbital_groups(get_equivalent_blocks(block_structure), block_structure, basis.impurity_orbitals)


def _extra_thermal_groups(R):
    """The rows below the thermal expectation values: the parts of the energy and the spin susceptibility."""
    groups = []
    energies, chi = R.diagnostics.energy_decomposition, R.chi_spin_zz
    if energies is not None:
        rows = [
            ("<H_1body>", energies["e_one_body"], ""),
            ("<H_imp,1b>", energies["e_imp_1b"], ""),
            ("<H_bath>", energies["e_bath"], ""),
            ("<E_hyb>", energies["e_hyb"], ""),
            ("<H_Coulomb>", energies["e_coulomb"], "(= <E> - <H_1body>)"),
        ]
        groups.append(("Energy decomposition", rows))
    if chi is not None:
        note = f"Curie term of the retained manifolds only (no Van Vleck part); tau = {chi['tau']:.4g}"
        rows = [("chi_spin_zz", chi["chi_spin_zz"], "((<Sz^2> - <Sz>^2)/tau)"), ("note", None, note)]
        groups.append(("Spin susceptibility", rows))
    return groups or None


def _print_expectation_sections(R, src, rot_to_spherical, shell_ls):
    """The thermal expectation values, then the eigenstates one by one."""
    casimirs, spin, block_structure = R.casimirs, R.spin, R.naming.block_structure
    impurity_orbitals = src.basis.impurity_orbitals
    report_rule("Thermal expectation values")
    print_thermal_expectation_values(
        R.impurity_rho,
        R.e_avg,
        rot_to_spherical,
        block_structure,
        s_thermal=casimirs.s2_thermal,
        l_thermal=casimirs.l2_thermal,
        j_thermal=casimirs.j2_thermal,
        sisb_thermal=spin.thermal,
        sisb_z_thermal=spin.z_thermal,
        sisb_z_connected=spin.z_connected,
        sisb_pairing_note=spin.note,
        spin_pairing=None if spin.layout is None else spin.layout.pairs_source(),
        extra_groups=_extra_thermal_groups(R),
        impurity_orbitals=impurity_orbitals,
        shell_casimir=casimirs.per_shell,
        j_sharp=casimirs.j_sharp,
        shell_ls=shell_ls,
    )
    report_rule("Eigenstates")
    print_expectation_values(
        R.impurity_rhos,
        src.es,
        rot_to_spherical,
        block_structure,
        s_values=casimirs.s_values,
        l_values=casimirs.l_values,
        j_values=casimirs.j_values,
        sisb_values=spin.values,
        sisb_z_values=spin.z_values,
        impurity_orbitals=impurity_orbitals,
        shell_ls=shell_ls,
    )
    if R.state_summary is not None:
        print_state_summary(R.state_summary)
        print()
    if spin.skip_reason is not None:
        print(f"<S_imp.S_bath> not reported: {spin.skip_reason}")


def _print_diagnostic_sections(R):
    if R.diagnostics.correlation is not None:
        report_rule("Correlation strength")
        print_correlation_diagnostics(R.diagnostics.correlation)
    if R.diagnostics.screening is not None:
        report_rule("Screening")
        print_screening_diagnostics(R.diagnostics.screening)
    if R.diagnostics.skip_reason is not None:
        print(f"correlation/screening diagnostics not reported: {R.diagnostics.skip_reason}")


def _print_density_matrices(thermal_rho, basis, detailed):
    """The thermal density matrix of the impurity and of the bath, one orbital block at a time."""
    report_rule("Density matrices")
    print("Ground state impurity / bath density matrices:")
    valence, conduction = basis.bath_states
    for i, impurity_blocks in basis.impurity_orbitals.items():
        print(f"orbital set {i}:")
        for k, (imp_orbs, val_orbs, con_orbs) in enumerate(zip(impurity_blocks, valence[i], conduction[i])):
            print(
                f"Block {k}: impurity {format_index_ranges(imp_orbs)}, "
                f"valence {format_index_ranges(val_orbs)}, conduction {format_index_ranges(con_orbs)}"
            )
            matrix_print(thermal_rho[np.ix_(imp_orbs, imp_orbs)], "Impurity density matrix:", n_prec=5)
            bath_rho = thermal_rho[np.ix_(val_orbs + con_orbs, val_orbs + con_orbs)]
            if detailed:
                matrix_print(bath_rho, "Bath density matrix:", n_prec=5)
            else:
                print_density_matrix_summary(bath_rho, "Bath density matrix (summary):")
        print("", flush=detailed)
    print()


def _full_report(R, src, rot_to_spherical, verbose, shell_ls):
    """The text of the full report. Rank 0 only, and no collective is called.

    The ground state is finished by now, so an error here cuts the text short, with a warning, and never the run."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        try:
            _print_overview(R, src.basis)
            _print_expectation_sections(R, src, rot_to_spherical, shell_ls)
            _print_diagnostic_sections(R)
            if R.gs_stats is not None:
                report_rule("Configurations & entanglement")
                print_gs_statistics(R.gs_stats, verbose=2 if verbose >= V_DETAIL else 1)
                _print_density_matrices(R.thermal_rho, src.basis, detailed=verbose >= V_DETAIL)
        except Exception as exc:
            print(f"[warning] ground-state observable report incomplete (GS still returned): {exc}")
    return text.getvalue()


def _present(
    R,
    src,
    rot_to_spherical,
    verbose,
    stats_path,
    gs_convergence_report,
    shell_ls=None,
    ensemble=None,
    partial=None,
):
    """Bundle the observables into the statistics, save them, and print the report (rank 0).

    ``partial`` (a header line) marks a report over the members that finished before a failure: it is
    printed first and the statistics JSON is not written, so a partial file is never mistaken for a result.
    """
    files = ReportFiles.coerce(stats_path)
    on_rank0, gs_stats = src.on_root, R.gs_stats
    if partial and on_rank0:
        print(partial, flush=True)
    magnetic = None
    if gs_stats is not None:
        magnetic = _magnetic_summary(R, src, rot_to_spherical, shell_ls)
        gs_stats["observables"] = _observables_record(R, magnetic)
    R.report = _assemble(R, src, magnetic, ensemble, gs_convergence_report)
    if gs_stats is not None and R.report is not None:
        gs_stats["report"] = R.report.to_json()

    want_text = files.text is not None and not partial
    summary_only = verbose == V_SUMMARY and R.report is not None
    in_full = verbose >= V_DETAIL
    summary, full = [], ""
    if on_rank0:
        if R.report is not None and (summary_only or want_text):
            summary = _summary_lines(R, files)
        if summary_only:
            print(*summary, sep="\n")
        else:
            _print_terse_record(R, src, gs_convergence_report, ensemble)
        for reason in degraded_warnings(gs_convergence_report):
            if not summary_only:  # stdout too: RSPt redirects only stdout to the file the user reads
                print(f"WARNING: {reason}", flush=True)
            print(f"WARNING: {reason}", file=sys.stderr, flush=True)
        if not summary_only and not in_full:
            note = f"; saved to {files.text or files.json}" if (files.text or files.json) else ""
            print(f"(full report: -vv{note})")
        if in_full or want_text:
            full = _full_report(R, src, rot_to_spherical, verbose, shell_ls)
        if in_full:
            print(full, end="", flush=True)
    if (files.text is not None or files.json is not None) and not partial:
        # Collective, so gated on replicated state only (the file names): a failed write on rank 0 (an
        # unserialisable value, a full disk, a missing directory) is raised on every rank; a rank-0-only raise
        # left the others in the next collective (the GS8 numpy-bool hang).
        def _write():
            if not on_rank0:
                return False
            if files.text is not None:
                with open(files.text, "w") as fh:
                    fh.write("\n".join(summary) + "\n\n" + full)
            if files.json is not None and gs_stats is not None:
                save_gs_statistics(gs_stats, files.json)
            return True

        on_root(src.basis.comm if src.basis.is_distributed else None, _write)
    return R


def _info(R, gs_truncation_report, gs_convergence_report):
    return {
        "rhos": R.rhos,
        "statistics": R.gs_stats,
        "truncation": gs_truncation_report,
        "convergence": gs_convergence_report,
        "excitation_bounds": R.excitation_bound_records,
        "correlation_diagnostics": R.diagnostics.correlation,
        "screening_diagnostics": R.diagnostics.screening,
        "energy_decomposition": R.diagnostics.energy_decomposition,
        "chi_spin_zz": R.chi_spin_zz,
        "report": getattr(R, "report", None),
    }


def measure_member(
    Hop,
    ground_state_basis,
    es,
    psis_blk,
    tau,
    block_structure,
    rot_to_spherical,
    spin_layout=None,
    shell_ls=None,
    total=None,
    keep_basis=True,
    slater_weight_min=None,
    manifold_basis=None,
):
    """One charge-sector member's per-state report data, taken while its states are alive. Collective.

    ``psis_blk`` is the member's thermal block already redistributed onto ``ground_state_basis`` and pruned
    (the caller owns it and converts it for the driver afterwards). Nothing but small, replicated per-state
    results is kept, so the states can be freed before the next member is solved; :func:`finalize_members`
    turns the members into the report. Prints nothing: a quantity that fails here fails again, once, in the
    replay, which reports it.
    """
    tape = {}
    tol = manifold_tol(
        np.asarray(es, dtype=float), slater_weight_min
    )  # es is rank-uniform here (broadcast by the solver)
    src = _LiveSource(ground_state_basis, es, psis_blk, tau, tape=tape, degeneracy_tol=tol)
    _evaluate(
        src,
        Hop,
        block_structure,
        rot_to_spherical,
        None,
        None,
        spin_layout=spin_layout,
        shell_ls=shell_ls,
    )
    es = np.asarray(es, dtype=float)
    # Rank 0's copy of the energies fixes the union's order the same way on every rank (the eigensolver's
    # energies are rank-local, a degenerate multiplet differs in its last bits). One unconditional broadcast.
    es_ref = ground_state_basis.comm.bcast(es, root=0) if ground_state_basis.is_distributed else es
    return MemberMeasurement(es, es_ref, total, tape, ground_state_basis if keep_basis else None, tol, manifold_basis)


def finalize_members(
    Hop,
    members,
    tau,
    block_structure,
    rot_to_spherical,
    verbose,
    stats_path,
    gs_truncation_report,
    gs_convergence_report,
    spin_layout=None,
    shell_ls=None,
    ensemble=None,
    partial=None,
):
    """The ground-state report over the members' :class:`MemberMeasurement`, printed and saved.

    Returns ``(es, thermal_rho, gs_info)``, ``es`` being the energies of all members' states in ascending order.
    Collective only through the statistics save, which ``partial`` (a header naming the members that finished)
    turns off: a partial report is rank-local pure combination and printing, so it cannot deadlock a run in which
    one rank failed.
    """
    src = _ReplaySource(members, tau)
    R = _evaluate(
        src,
        Hop,
        block_structure,
        rot_to_spherical,
        gs_truncation_report,
        gs_convergence_report,
        spin_layout=spin_layout,
        shell_ls=shell_ls,
        ensemble=ensemble,
    )
    _present(
        R,
        src,
        rot_to_spherical,
        verbose,
        stats_path,
        gs_convergence_report,
        shell_ls=shell_ls,
        ensemble=ensemble,
        partial=partial,
    )
    return src.es, R.thermal_rho, _info(R, gs_truncation_report, gs_convergence_report)
