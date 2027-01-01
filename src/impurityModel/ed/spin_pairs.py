"""
Derivation of impurity/bath spin pairs (the ``(down, up)`` spin-orbital
pairings) consistent with a given one-body Hamiltonian.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from impurityModel.ed.lie_algebra import extract_tensors

# Local imports
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator
from impurityModel.ed.observables import _single_particle_lsj_matrices, make_spin_operators, shell_column_slices
from impurityModel.ed.symmetries import PARITY_TERM_TOL, bath_chains, conserves_sz, two_sz_weights

#: Largest ``max |[H, S_+]|`` coefficient, relative to the largest coefficient of ``H``, for which
#: total spin counts as a symmetry of ``H``. The commutator is exact operator algebra, so a symmetry
#: cancels to roundoff and a broken one at the size of the breaking term.
SPIN_SYMMETRY_TOL = 1e-10


def impurity_spin_pairs(impurity_orbitals):
    r"""Return the ``(dn_index, up_index)`` impurity spin-orbital pairs.

    Within each angular-momentum partition of ``impurity_orbitals`` the first half
    of the spin-orbitals are spin-down and the second half spin-up (the basis
    layout), so orbital ``k`` pairs with orbital ``k + n//2``.

    Parameters
    ----------
    impurity_orbitals : dict
        Mapping ``partition -> list of orbital-index blocks`` (``Basis.impurity_orbitals``).

    Returns
    -------
    list of (int, int)
        ``(dn, up)`` global spin-orbital index pairs, suitable for
        :func:`make_spin_operators`.
    """
    pairs = []
    for orb_blocks in impurity_orbitals.values():
        orbs = [orb for block in orb_blocks for orb in block]
        n = len(orbs)
        for k in range(n // 2):
            pairs.append((orbs[k], orbs[k + n // 2]))
    return pairs


def bath_spin_pairs(bath_states):
    r"""Return the ``(dn_index, up_index)`` bath spin-orbital pairs.

    Same down-then-up convention as :func:`impurity_spin_pairs`, applied to each
    valence and conduction bath block independently (the ``get_CF_hamiltonian`` /
    ``c2i`` layout, where a bath block is ``[down(2l+1), up(2l+1)]``). Odd-sized blocks
    are skipped. A caller must check the pairs against the Hamiltonian before it trusts them
    (:func:`spin_layout` asks :func:`~impurityModel.ed.symmetries.conserves_sz`).

    Parameters
    ----------
    bath_states : tuple of dict
        ``(valence_baths, conduction_baths)`` (``Basis.bath_states``).

    Returns
    -------
    list of (int, int)
    """
    pairs = []
    for baths in bath_states:
        for blocks in baths.values():
            for block in blocks:
                n = len(block)
                if n % 2 != 0:
                    continue
                for k in range(n // 2):
                    pairs.append((block[k], block[k + n // 2]))
    return pairs


def _pairs_from_rotated_splus(orbs, rot):
    r"""``(dn, up)`` global pairs from the spherical ``S_+`` rotated to the computational basis.

    ``orbs`` are the global spin-orbital indices of a complete spin-doubled l-shell, listed in
    the SAME order as the rows/columns of ``rot`` (the spherical -> computational rotation).
    The single non-zero in each column of the rotated ``S_+`` marks a ``(down, up)`` partner.

    Returns ``None`` when ``orbs`` is not a complete l-shell, ``rot`` is not sized to it, or the
    rotated ``S_+`` is not a clean spin-diagonal permutation (e.g. spin-orbit coupling mixes the
    spins) -- so the caller can fall back or skip rather than report a wrong pairing.
    """
    if rot is None:
        return None
    n_so = len(orbs)
    shell_l = (n_so // 2 - 1) // 2
    if 2 * (2 * shell_l + 1) != n_so:
        return None
    rot = np.asarray(rot, dtype=complex)
    if rot.shape[0] != n_so:
        return None
    _, _, _, _, sp_m, _ = _single_particle_lsj_matrices(shell_l)
    return _pairs_from_splus_matrix(orbs, rot @ sp_m @ rot.conj().T)  # S_+ in the computational basis


def _pairs_from_splus_matrix(orbs, sp_comp):
    """``(dn, up)`` global pairs from ``S_+`` in the computational basis (rows/columns ordered as ``orbs``).

    ``None`` unless every column holds at most one entry of modulus 1 and the entries form a perfect
    dn -> up matching of ``orbs``.
    """
    n_so = len(orbs)
    downs = {}  # local down index -> local up index
    for j in range(n_so):
        rows = [i for i in range(n_so) if abs(sp_comp[i, j]) > 0.5]
        if len(rows) > 1 or (len(rows) == 1 and abs(abs(sp_comp[rows[0], j]) - 1.0) > 1e-3):
            return None  # not a clean spin-eigen pairing (e.g. SOC)
        if len(rows) == 1:
            downs[j] = rows[0]
    ups = set(downs.values())
    if len(downs) != n_so // 2 or len(ups) != n_so // 2 or (set(downs) & ups):
        return None
    return [(orbs[j], orbs[i]) for j, i in downs.items()]


def _impurity_pairs_per_partition(impurity_orbitals, rot_to_spherical, tol=1e-6):
    r"""Impurity ``(dn, up)`` pairs when each partition is a complete spin-doubled l-shell.

    Each partition of ``impurity_orbitals`` is paired independently from its own rotation
    (``rot_to_spherical[partition]`` when a dict, else the shared matrix). Returns ``None`` if
    any partition is not a spin-doubled l-shell matching its rotation -- e.g. crystal-field
    sub-manifolds (eg / t2g) under a single whole-impurity rotation, which
    :func:`_impurity_pairs_whole_shell` handles instead.
    """
    imp_pairs = []
    for partition, blocks in impurity_orbitals.items():
        orbs = [orb for block in blocks for orb in block]
        rot = rot_to_spherical.get(partition) if isinstance(rot_to_spherical, dict) else rot_to_spherical
        pairs = _pairs_from_rotated_splus(orbs, rot)
        if pairs is None:
            return None
        imp_pairs.extend(pairs)
    return imp_pairs


def _impurity_pairs_whole_shell(impurity_orbitals, rot_to_spherical, tol=1e-6, shell_ls=None):
    r"""Impurity ``(dn, up)`` pairs when the impurity is a single l-shell split into manifolds.

    The partitions (crystal-field sub-manifolds such as eg / t2g) are not individually l-shells,
    but their union is one complete l-shell described by a single whole-impurity rotation whose
    local indices run over the *sorted* impurity orbitals (the convention of
    :func:`impurity_block_structure` / ``rot_to_spherical``). The full-shell ``S_+`` then yields
    the pairing across all manifolds at once. Returns ``None`` for a per-partition (dict)
    rotation or when the union is not a clean single l-shell.

    With ``shell_ls`` (several consecutive column blocks of an ndarray rotation) the spin ladder is
    ``S_+ = sum_a R_a S_+(l_a) R_a^dagger``; a partial shell breaks the clean pairing and gives ``None``.
    """
    if isinstance(rot_to_spherical, dict):
        return None
    orbs = sorted(orb for blocks in impurity_orbitals.values() for block in blocks for orb in block)
    if shell_ls is not None and len(shell_ls) > 1:
        rot = np.asarray(rot_to_spherical, dtype=complex)
        if rot.shape != (len(orbs), sum(2 * (2 * l + 1) for l in shell_ls)):
            return None
        sp_comp = np.zeros((len(orbs), len(orbs)), dtype=complex)
        for l_a, cols in zip(shell_ls, shell_column_slices(shell_ls)):
            R_a = rot[:, cols]
            sp_comp += R_a @ _single_particle_lsj_matrices(l_a)[4] @ R_a.conj().T
        return _pairs_from_splus_matrix(orbs, sp_comp)
    return _pairs_from_rotated_splus(orbs, rot_to_spherical)


def _bath_pairs_structural(h, imp_pairs, impurity_orbs, n_orb, tol=1e-6):
    r"""Bath ``(dn, up)`` pairs matched by equal hopping and on-site energy, or ``None``.

    Propagated outward along the hopping graph of the one-body ``h`` by a simultaneous breadth-first
    search from each impurity ``(dn, up)`` pair: a spin-down bath orbital is matched with the unique
    spin-up bath orbital of the same hopping magnitude and on-site energy. ``None`` when a match is
    missing or ambiguous (a spin-polarized bath has no equal-energy partner) or a bath orbital is
    disconnected from the impurity.
    """
    h_abs = np.abs(h)
    matched = {}
    for dn, up in imp_pairs:
        matched[dn] = up
        matched[up] = dn

    def bath_neighbors(x):
        return [y for y in range(n_orb) if y != x and y not in impurity_orbs and h_abs[x, y] > tol]

    bath_pairs = []
    queue = deque(imp_pairs)
    while queue:
        dn, up = queue.popleft()
        up_candidates = [y for y in bath_neighbors(up) if y not in matched]
        for ndn in bath_neighbors(dn):
            if ndn in matched:
                continue
            cands = [
                nup
                for nup in up_candidates
                if nup not in matched
                and abs(h_abs[dn, ndn] - h_abs[up, nup]) <= tol
                and abs(h[ndn, ndn] - h[nup, nup]) <= tol
            ]
            if len(cands) != 1:
                return None  # no match or ambiguous
            nup = cands[0]
            matched[ndn] = nup
            matched[nup] = ndn
            bath_pairs.append((ndn, nup))
            queue.append((ndn, nup))

    if any(orb not in matched for orb in set(range(n_orb)) - impurity_orbs):
        return None  # some bath orbital disconnected from the impurity
    return bath_pairs


def _spin_symmetric(h_op, pairs):
    """Whether ``[h_op, S_+] = 0`` for the spin ladder operator built from ``pairs``."""
    if not pairs:
        return False
    s_plus, _s_minus, _s_z = make_spin_operators(pairs)
    scale = max((abs(v) for v in h_op.values()), default=0.0)
    comm = h_op.commutator(s_plus)
    return max((abs(v) for v in comm.values()), default=0.0) <= SPIN_SYMMETRY_TOL * max(scale, 1.0)


_GRADE_TEXT = {"su2": "SU(2)", "collinear": "collinear", "sz_only": "S_z only", "none": "none"}
_SOURCE_TEXT = {
    "index": "index",
    "rotation": "rotation",
    "operators": "supplied S_+",
    "matched_energies": "matched energies",
    "chain_position": "chain position",
    "chain_position_partial": "chain position, partial (dn and up chains differ in length)",
    "labels": "S_z labels only (no dn/up pairing of the bath)",
}


@dataclass(frozen=True)
class SpinLayout:
    r"""The ``(dn, up)`` spin-orbital pairing of the impurity and the bath, and what is verified of it.

    ``grade`` is judged on the full operator, from weakest to strongest:

    - ``"none"``: no pairing makes ``H`` conserve ``2 S_z`` (spin-orbit coupling); the pairs are empty.
    - ``"sz_only"``: ``2 S_z`` is conserved. Nothing else is verified.
    - ``"collinear"``: also the impurity pairing is the physical spin up to a spin-dependent level
      shift (the impurity block's dn and up halves have the same eigenvectors, and the impurity
      interaction commutes with the impurity ``S_+``); ``impurity_split`` is the size of that shift.
      The bath ``S_+`` is a modelling choice.
    - ``"su2"``: also ``[H, S_+] = 0``.

    ``imp_source`` / ``bath_source`` say where the pairs come from: ``"index"`` the dn-then-up
    convention, ``"rotation"`` the rotated spherical ``S_+``, ``"matched_energies"`` equal-energy
    structural matching, ``"chain_position"`` the k-th site of the dn chain with the k-th of the up
    chain. ``rejected`` lists, verbatim, why the other candidates lost.

    ``2 S_z`` needs one sign per orbital, not a pairing, and ``two_sz`` holds those signs. When every bath
    orbital is paired (``bath_paired``) they follow from the pairs. A spin-polarised fit can leave the dn and
    up chains of different lengths, so no pairing of the bath exists while ``H`` still conserves ``S_z``
    exactly; then each bath orbital takes the spin of the impurity orbitals its hopping reaches,
    ``bath_paired`` is ``False``, and ``bath_pairs`` is the partial chain-position pairing of the first
    ``min(n_dn, n_up)`` sites of each chain (``bath_source="chain_position_partial"``), ``unpaired`` listing the
    surplus sites. Everything that needs only ``S_z`` uses ``two_sz``; the bath ``S_+`` built from the partial
    pairing is an unverified modelling choice, and the grade is at most ``"collinear"``.
    """

    imp_pairs: tuple
    bath_pairs: tuple
    grade: str
    imp_source: str
    bath_source: str
    impurity_split: float
    rejected: tuple
    two_sz: tuple = ()
    bath_paired: bool = True
    unpaired: tuple = ()

    def __post_init__(self):
        for name in ("imp_pairs", "bath_pairs"):
            object.__setattr__(self, name, tuple((int(dn), int(up)) for dn, up in getattr(self, name)))
        object.__setattr__(self, "impurity_split", float(self.impurity_split))
        object.__setattr__(self, "rejected", tuple(str(r) for r in self.rejected))
        two_sz = self.two_sz or (() if self.grade == "none" else tuple(two_sz_weights(self.pairs).items()))
        object.__setattr__(self, "two_sz", tuple(sorted((int(o), int(w)) for o, w in two_sz)))
        object.__setattr__(self, "unpaired", tuple(sorted(int(o) for o in self.unpaired)))

    @property
    def sz_weights(self):
        """``{orbital: +-1}``: the ``2 S_z`` sign of every labelled orbital (empty at grade ``"none"``)."""
        return dict(self.two_sz)

    def sz_operator(self, orbitals=None):
        r"""``S_z = \tfrac12 \sum_i w_i n_i`` over the labelled orbitals (only those in ``orbitals`` if given).

        Valid whether or not the bath is paired, unlike the ``S_z`` of :func:`make_spin_operators` on the pairs.
        """
        keep = None if orbitals is None else {int(o) for o in orbitals}
        return ManyBodyOperator({((o, "c"), (o, "a")): 0.5 * w for o, w in self.two_sz if keep is None or o in keep})

    def bath_spin_operators(self, impurity_orbitals):
        """``(S_+, S_-, S_z)`` of the bath: ladders over the (possibly partial) bath pairs, ``S_z`` over every
        labelled bath orbital, so the surplus sites of unequal chains still count in the longitudinal part."""
        s_plus, s_minus, _ = make_spin_operators(self.bath_pairs)
        imp = {int(o) for o in impurity_orbitals}
        return s_plus, s_minus, self.sz_operator([o for o, _ in self.two_sz if o not in imp])

    def sz_from_rho(self, rho, orbitals):
        """``<S_z>`` over the labelled ``orbitals`` from a one-particle density matrix."""
        keep = {int(o) for o in orbitals}
        return float(sum(0.5 * w * np.real(rho[o, o]) for o, w in self.two_sz if o in keep))

    @property
    def paired(self):
        """Whether every labelled orbital has a dn/up partner, so ``S_+`` covers the whole system."""
        return self.labelled and self.bath_paired

    @property
    def su2(self):
        return self.grade == "su2"

    @property
    def labelled(self):
        """Whether ``2 S_z`` is a symmetry of ``H`` under this pairing."""
        return self.grade != "none"

    @property
    def pairs(self):
        return self.imp_pairs + self.bath_pairs

    def pairs_source(self):
        """``"impurity pairs: rotation, bath pairs: chain position"`` -- only the halves that are not ``index``."""
        parts = []
        if self.imp_source != "index":
            parts.append(f"impurity pairs: {_SOURCE_TEXT[self.imp_source]}")
        if self.bath_source != "index":
            parts.append(f"bath pairs: {_SOURCE_TEXT[self.bath_source]}")
        return ", ".join(parts)

    def rejected_note(self):
        return "rejected: " + "; ".join(self.rejected) if self.rejected else None

    def provenance_note(self):
        """The ground-state stage's log note, or ``None`` when the layout is the plain SU(2) index one."""
        if self.grade == "none":
            head = (
                "spin layout: none -- no dn/up pairing of impurity and bath conserves S_z; <S_imp.S_bath>, "
                "screening and the transverse susceptibility are not reported"
            )
        elif self.grade == "su2" and self.imp_source == "index" and self.bath_source == "index":
            return None
        else:
            imp = f"impurity pairs: {_SOURCE_TEXT[self.imp_source]}"
            if self.impurity_split > 0:
                imp += f" (impurity spin split {self.impurity_split:.4g})"
            bath = f"bath pairs: {_SOURCE_TEXT[self.bath_source]}"
            if not self.bath_paired:
                bath = (
                    f"bath: S_z labels from the hopping, {len(self.bath_pairs)} dn/up pairs by chain position, "
                    f"{len(self.unpaired)} surplus site(s) unpaired (transverse bath quantities are approximate)"
                )
            elif self.grade != "su2" and self.bath_pairs:
                bath += " (not verified: transverse bath quantities are flagged)"
            exact = "SU(2) exact" if self.grade == "su2" else "S_z exact"
            head = f"spin layout: {_GRADE_TEXT[self.grade]} -- {exact}; {imp}; {bath}"
        rejected = self.rejected_note()
        return head if rejected is None else head + "\n  " + rejected

    def sisb_note(self):
        """Suffix of the ``<S_imp.S_bath>`` row: which part of it depends on an unverified pairing, or ``None``."""
        if not self.bath_paired and self.labelled:
            return (
                "(transverse part uses a partial bath dn/up pairing by chain position; "
                f"{len(self.unpaired)} surplus bath site(s) unpaired contribute only to the S_z part)"
            )
        if self.grade == "collinear":
            return f"(transverse part depends on the bath dn/up pairing, by {_SOURCE_TEXT[self.bath_source]})"
        if self.grade == "sz_only":
            return (
                "(transverse part depends on the dn/up pairing: "
                f"impurity by {_SOURCE_TEXT[self.imp_source]}, bath by {_SOURCE_TEXT[self.bath_source]})"
            )
        return None


def _invalid_pairs(pairs, orbitals, cover):
    """Why ``pairs`` is not a pairing of ``orbitals`` (``cover``: every orbital must be paired), or ``None``."""
    seen = [o for pair in pairs for o in pair]
    if any(dn == up for dn, up in pairs) or len(set(seen)) != len(seen):
        return "an orbital is paired twice"
    if not set(seen) <= orbitals:
        return "pairs outside the orbital set"
    if cover and set(seen) != orbitals:
        missing = ", ".join(str(o) for o in sorted(orbitals - set(seen)))
        return f"impurity orbitals {missing} unpaired"
    return None


def _pairs_from_operators(impurity_orbitals, operators):
    """Pairs from a supplied (not spherically rebuilt) ``S_+`` over the sorted impurity orbitals, or ``None``."""
    if operators is None or operators.s_plus is None or operators.source == "spherical":
        return None
    orbs = sorted(orb for blocks in impurity_orbitals.values() for block in blocks for orb in block)
    if operators.s_plus.shape[0] != len(orbs):
        return None
    return _pairs_from_splus_matrix(orbs, operators.s_plus)


def _operators_inconsistency(impurity_orbitals, operators):
    """Why a supplied spin operator set cannot be trusted for pairing, or ``None``.

    A transposed ``S_+`` (really ``S_-``) is still a clean dn -> up permutation with the labels swapped, so
    the pairing check alone cannot see it; ``[S_z, S_+] = S_+`` can.
    """
    n = sum(len(block) for blocks in impurity_orbitals.values() for block in blocks)
    if operators.s_plus.shape != (n, n):
        return (
            f"the supplied S_+ is {operators.s_plus.shape[0]}x{operators.s_plus.shape[1]} "
            f"but the impurity has {n} orbitals"
        )
    if operators.sz is not None:
        if operators.sz.shape != (n, n):
            return (
                f"the supplied S_z is {operators.sz.shape[0]}x{operators.sz.shape[1]} but the impurity has {n} orbitals"
            )
        sp, sz = operators.s_plus, operators.sz
        if np.abs(sz @ sp - sp @ sz - sp).max() > 1e-6:
            return (
                "the supplied S_z and S_+ do not satisfy [S_z, S_+] = S_+ "
                "(S_+ transposed, or a different spin convention)"
            )
    return None


def _impurity_candidates(impurity_orbitals, rot_to_spherical, tol, shell_ls=None, operators=None):
    """``[(pairs, source)]`` in order of trust, and the reasons candidates were dropped."""
    imp_orbs = {orb for blocks in impurity_orbitals.values() for block in blocks for orb in block}
    index = impurity_spin_pairs(impurity_orbitals)
    supplied = _pairs_from_operators(impurity_orbitals, operators)
    rejected_first, candidates_first = [], []
    if operators is not None and operators.s_plus is not None and operators.source != "spherical":
        inconsistent = _operators_inconsistency(impurity_orbitals, operators)
        if inconsistent is not None:
            rejected_first.append(f"operators: {inconsistent}")
        elif supplied is None:
            rejected_first.append(
                "operators: the supplied S_+ is not a clean dn -> up permutation (spin-orbit coupling?)"
            )
        else:
            supplied = sorted((int(dn), int(up)) for dn, up in supplied)
            bad = _invalid_pairs(supplied, imp_orbs, True)
            if bad is not None:
                rejected_first.append(f"operators: {bad}")
            else:
                candidates_first.append((supplied, "operators"))
    rotation = _impurity_pairs_per_partition(impurity_orbitals, rot_to_spherical, tol)
    if rotation is None:
        rotation = _impurity_pairs_whole_shell(impurity_orbitals, rot_to_spherical, tol, shell_ls)
    rejected, candidates = rejected_first, candidates_first
    if rotation is None and rot_to_spherical is not None:
        rejected.append(
            "rotation: the spherical S_+ rotated to the solver basis is not a clean dn -> up permutation "
            "(spin-orbit coupling, an impurity that is not one complete spin-doubled shell, or a spin-polarised "
            "impurity whose spins were rotated differently)"
        )
    index_bad = _invalid_pairs(index, imp_orbs, True)
    if rotation is not None:
        rotation = sorted((int(dn), int(up)) for dn, up in rotation)
        rot_bad = _invalid_pairs(rotation, imp_orbs, True)
        if rot_bad is not None:
            rejected.append(f"rotation: {rot_bad}")
            rotation = None
    if rotation is not None:
        same = sorted(index) == rotation
        if index_bad is not None:
            rejected.append(f"index: {index_bad}")
        elif not same:
            rejected.append("index: contradicts the rotation pairing")
        candidates.append((rotation, "index" if same else "rotation"))
    if index_bad is None and (rotation is None or sorted(index) != rotation):
        candidates.append((index, "index"))
    elif index_bad is not None and rotation is None:
        rejected.append(f"index: {index_bad}")
    return candidates, rejected


def _bath_pairs_positional(h, imp_pairs, impurity, n_orb, cut):
    """Bath pairs from the k-th site of each dn chain with the k-th of its up chain, or ``(None, reason)``."""
    chains = bath_chains(h, impurity, n_orb, cut)
    up_of, dn_of = {}, {}
    for dn, up in imp_pairs:
        if len(chains[dn]) != len(chains[up]):
            return None, f"chains of {dn} and {up} differ in length ({len(chains[dn])} vs {len(chains[up])})"
        for x, y in zip(chains[dn], chains[up]):
            if up_of.setdefault(x, y) != y or dn_of.setdefault(y, x) != x:
                return None, f"overlapping chains pair bath orbital {x} inconsistently"
    return sorted(up_of.items()), None


def spin_layout(
    h_op, impurity_orbitals, bath_states, rot_to_spherical, n_orb, tol=1e-6, *, comm=None, shell_ls=None, operators=None
):
    r"""Resolve the ``(dn, up)`` pairing of impurity and bath and grade how much of it ``H`` verifies.

    Total: always returns a :class:`SpinLayout`. With a ``comm`` the layout is resolved on rank 0
    and broadcast (one collective, unconditional), so every rank holds the same copy whatever
    roundoff its own ``H`` carries; without one it is rank-local and deterministic.

    The impurity pairs come from the rotated spherical ``S_+`` (``rot_to_spherical``) whenever it
    yields a clean pairing, and from the dn-then-up index convention otherwise: a pairing read off
    ``H`` cannot tell which dn orbital belongs with which up orbital once ``h`` is diagonal in the
    solver basis and ``U`` is density-density, but the rotation can. The bath pairs, seeded by the
    impurity pairs, are the first of the index convention, equal-energy structural matching and
    chain position (:func:`~impurityModel.ed.symmetries.bath_chains`) under which ``H`` conserves
    ``2 S_z``. The grade is then judged on the full operator, see :class:`SpinLayout`.

    Parameters
    ----------
    h_op : ManyBodyOperator or dict
        The Hamiltonian.
    impurity_orbitals : dict
        ``partition -> list of orbital-index blocks`` (``Basis.impurity_orbitals``).
    bath_states : tuple
        ``(valence_baths, conduction_baths)`` (``Basis.bath_states``).
    rot_to_spherical : np.ndarray or dict or None
        The spherical -> computational rotation; ``None`` leaves the index convention.
    n_orb : int
        Total number of spin-orbitals.
    tol : float, optional
        Tolerance of the structural matching and of the impurity commutation test.
    comm : MPI communicator, optional
        Resolve on its rank 0 and broadcast.
    shell_ls : tuple of int, optional
        ``l`` of each column block of an ndarray ``rot_to_spherical`` holding several shells.
    operators : LocalOperators, optional
        A supplied operator set (RSPt, ``.h0`` file); its ``S_+`` is the first impurity-pair candidate, ahead of
        the spherical rebuild, which an operator set with ``source="spherical"`` merely repeats.

    Returns
    -------
    SpinLayout
    """
    layout = (
        _spin_layout(h_op, impurity_orbitals, bath_states, rot_to_spherical, n_orb, tol, shell_ls, operators)
        if comm is None or comm.rank == 0
        else None
    )
    return layout if comm is None else comm.bcast(layout, root=0)


def _spin_layout(h_op, impurity_orbitals, bath_states, rot_to_spherical, n_orb, tol, shell_ls=None, operators=None):
    if not hasattr(h_op, "commutator"):
        h_op = ManyBodyOperator(dict(h_op))
    h = extract_tensors(h_op, n_orb=n_orb, two_body=False)[0]
    impurity_orbs = {orb for blocks in impurity_orbitals.values() for block in blocks for orb in block}
    impurity = sorted(impurity_orbs)
    scale = max((abs(v) for v in h_op.values()), default=0.0)
    cut = PARITY_TERM_TOL * scale
    candidates, rejected = _impurity_candidates(impurity_orbitals, rot_to_spherical, tol, shell_ls, operators)
    for imp_pairs, imp_source in candidates:
        if not imp_pairs:
            continue
        bath_options = [("index", bath_spin_pairs(bath_states))]
        structural = _bath_pairs_structural(h, imp_pairs, impurity_orbs, n_orb, tol)
        if structural is None:
            rejected.append("matched_energies: no equal-energy partner (spin-polarized bath)")
        else:
            bath_options.append(("matched_energies", structural))
        for bath_source, candidate in bath_options + [("chain_position", None)]:
            bath_pairs = candidate
            if bath_pairs is None:
                bath_pairs, why = _bath_pairs_positional(h, imp_pairs, impurity, n_orb, cut)
                if bath_pairs is None:
                    rejected.append(f"chain_position: {why}")
                    continue
            bad = _invalid_pairs(bath_pairs, set(range(n_orb)) - impurity_orbs, False)
            if bad is not None:
                rejected.append(f"{bath_source}: {bad}")
                continue
            if not conserves_sz(h_op, list(imp_pairs) + list(bath_pairs), PARITY_TERM_TOL):
                rejected.append(f"{bath_source}: does not conserve S_z")
                continue
            grade, split = _grade(h_op, h, imp_pairs, bath_pairs, tol)
            return SpinLayout(imp_pairs, bath_pairs, grade, imp_source, bath_source, split, rejected)
    # No complete pairing of the bath. S_z may still be exact: label every bath orbital with the spin of the
    # impurity orbitals its hopping reaches, and pair what can be paired (second pass, so a complete pairing
    # under any impurity candidate always wins).
    for imp_pairs, imp_source in candidates:
        if not imp_pairs:
            continue
        layout, why = _labelled_layout(h_op, h, imp_pairs, imp_source, impurity, n_orb, cut, tol, rejected)
        if layout is not None:
            return layout
        rejected.append(f"labels: {why}")
    return SpinLayout((), (), "none", "index", "index", 0.0, rejected)


def _labelled_layout(h_op, h, imp_pairs, imp_source, impurity, n_orb, cut, tol, rejected):
    """A :class:`SpinLayout` with ``S_z`` labels and a partial bath pairing, or ``(None, reason)``."""
    weights = two_sz_weights(imp_pairs)
    chains = bath_chains(h, impurity, n_orb, cut)
    for i, chain in chains.items():
        w = weights.get(i)
        if w is None:
            continue
        for b in chain:
            if weights.setdefault(b, w) != w:
                return None, f"bath orbital {b} is reached by hopping from both a dn and an up impurity orbital"
    if not conserves_sz(h_op, weights, PARITY_TERM_TOL):
        return None, "the impurity pairing with spin labels from the hopping does not conserve S_z"
    up_of, dn_of = {}, {}
    for dn, up in imp_pairs:
        for x, y in zip(chains[dn], chains[up]):
            if up_of.setdefault(x, y) != y or dn_of.setdefault(y, x) != x:
                up_of, dn_of = {}, {}
                break
        else:
            continue
        break
    bath_pairs = sorted(up_of.items())
    bath = {b for b in weights if b not in set(impurity)}
    paired = {o for pair in bath_pairs for o in pair}
    grade, split = _grade(h_op, h, imp_pairs, bath_pairs, tol)
    if grade == "su2":  # unreachable with surplus sites (their hopping breaks [H, S_+] = 0); kept explicit
        grade = "collinear"
    return (
        SpinLayout(
            imp_pairs,
            bath_pairs,
            grade,
            imp_source,
            "chain_position_partial" if bath_pairs else "labels",
            split,
            rejected,
            two_sz=tuple(weights.items()),
            bath_paired=False,
            unpaired=tuple(bath - paired),
        ),
        None,
    )


def _grade(h_op, h, imp_pairs, bath_pairs, tol):
    """``("su2" | "collinear" | "sz_only", impurity_split)`` of a pairing under which ``H`` conserves ``2 S_z``."""
    dn = [d for d, _ in imp_pairs]
    up = [u for _, u in imp_pairs]
    h_dn, h_up = h[np.ix_(dn, dn)], h[np.ix_(up, up)]
    if np.max(np.abs(h[np.ix_(dn, up)]), initial=0.0) > tol:
        return "sz_only", 0.0
    if np.max(np.abs(h_up @ h_dn - h_dn @ h_up), initial=0.0) > tol:
        return "sz_only", 0.0
    imp = set(dn) | set(up)
    interaction = ManyBodyOperator({t: a for t, a in h_op.items() if len(t) == 4 and all(o in imp for o, _ in t)})
    s_plus = make_spin_operators(imp_pairs)[0]
    scale = max((abs(v) for v in h_op.values()), default=0.0)
    comm = interaction.commutator(s_plus)
    if max((abs(v) for v in comm.values()), default=0.0) > SPIN_SYMMETRY_TOL * max(scale, 1.0):
        return "sz_only", 0.0
    if _spin_symmetric(h_op, list(imp_pairs) + list(bath_pairs)):
        return "su2", 0.0
    return "collinear", float(np.max(np.abs(np.linalg.eigvalsh(h_up - h_dn)), initial=0.0))
