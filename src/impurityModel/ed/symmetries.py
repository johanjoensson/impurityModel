r"""Conserved charges, occupation restrictions, and Green's-function block structure.

This module turns the discovered one-body symmetry algebra (see
:mod:`impurityModel.ed.lie_algebra`) into the objects the solvers consume: conserved
subset charges, occupation-window restrictions (including the ``S_z``-weighted and
frozen-shell flavors), impurity/bath occupation classification, and the impurity and
Green's-function block structures used to deduplicate and sectorize the GF/RIXS solves.

The coefficient tensors of an operator and the one-body symmetry algebra live in
:mod:`impurityModel.ed.lie_algebra`.
"""

import numpy as np
from mpi4py import MPI

import impurityModel.ed.product_state_representation as psr
from impurityModel.ed.block_structure import build_block_structure, get_equivalent_orbs
from impurityModel.ed.lie_algebra import extract_tensors


def _one_body_matrix(op, n_orb=None, h0_matrix=None, must_span=None):
    """One-body matrix of ``op``, guaranteed large enough to index by ``must_span``.

    :func:`lie_algebra.extract_tensors` sizes ``h`` from the operator's own extent
    (``1 + max index``) when ``n_orb`` is ``None``. Every caller below then slices that
    matrix with a *caller-supplied* orbital list, so an operator that simply does not
    touch its highest-numbered orbital — a genuinely decoupled orbital at zero on-site
    energy, which carries no term at all — yields a matrix too small to index. Widen the
    inferred extent to cover the orbitals the caller intends to address.

    Parameters
    ----------
    op : ManyBodyOperator or dict
        The operator to extract from (ignored when ``h0_matrix`` is given).
    n_orb : int, optional
        Explicit spin-orbital count; inferred (and widened) when ``None``.
    h0_matrix : ndarray, optional
        Pre-extracted one-body matrix; returned as-is.
    must_span : sequence of int, optional
        Orbital indices the returned matrix must be indexable by.

    Returns
    -------
    ndarray
    """
    if h0_matrix is not None:
        return h0_matrix
    if n_orb is None and must_span is not None:
        span = list(must_span)
        if span:
            terms = op.to_dict() if hasattr(op, "to_dict") else dict(op)
            op_extent = 1 + max((idx for factors in terms for (idx, _) in factors), default=-1)
            n_orb = max(op_extent, 1 + max(span))
    return extract_tensors(op, n_orb=n_orb, two_body=False)[0]


def check_kramers_degeneracy(h_dense, rtol=None):
    """Find eigenvalue clusters of ``h_dense`` with odd multiplicity.

    Time-reversal symmetry pairs every eigenstate of a spin-orbital one-body Hamiltonian with
    its Kramers partner at the same energy, so every eigenvalue cluster of a TR-symmetric ``h``
    has even size. An odd-sized cluster is a direct, basis-independent witness that ``h`` breaks
    time-reversal symmetry -- most often, for an ``.h0`` file, a bath fit that landed two
    TR-partner blocks in different local minima (see ``doc/h0_file_format.md``, Basis and spin
    ordering). It is not itself proof of a bug: a genuinely spin-polarised or field-dressed
    Hamiltonian breaks Kramers degeneracy on purpose.

    Parameters
    ----------
    h_dense : ndarray
        Dense, Hermitian one-body matrix (e.g. ``H0File.to_matrix()``).
    rtol : float, optional
        Eigenvalues within ``rtol * max(abs(eigenvalues))`` of each other are one cluster.
        Defaults to :data:`h0_format.DEFAULT_DROP_TOLERANCE`, the format's own noise floor
        (the same 1e-12 relative scale used to drop matrix elements).

    Returns
    -------
    list of dict
        One entry per odd-multiplicity cluster, each ``{"energy": float, "multiplicity": int}``,
        sorted by energy. Empty if ``h_dense`` is Kramers-degenerate to within ``rtol``.
    """
    if rtol is None:
        from impurityModel.ed.h0_format import DEFAULT_DROP_TOLERANCE as rtol

    w = np.linalg.eigvalsh(h_dense)
    if w.size == 0:
        return []
    scale = np.abs(w).max()
    atol = rtol * scale if scale > 0 else rtol

    clusters = [[w[0]]]
    for x in w[1:]:
        if x - clusters[-1][-1] <= atol:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    return [
        {"energy": float(np.mean(cluster)), "multiplicity": len(cluster)} for cluster in clusters if len(cluster) % 2
    ]


def conserved_subset_charges(op, n_orb=None, tol=1e-9):
    r"""Find the orbital subsets whose total occupation is conserved by the **full** ``op``.

    A subset charge :math:`N_S = \sum_{i\in S} n_i` commutes with ``H`` iff every term
    is *block-balanced* in ``S`` — i.e. each term creates as many electrons in ``S`` as
    it annihilates. This returns the **finest** partition of the orbitals for which
    every block is conserved, found by union-find:

    - a one-body term ``c†_i c_j`` (``i≠j``) forces ``i`` and ``j`` into one block
      (otherwise it moves one electron across the boundary);
    - a two-body term is scanned for per-block imbalance; any blocks it imbalances are
      merged, iterated to a fixed point.

    Unlike the one-body commutant (Phase 2, which sees only ``h``), this accounts for
    the two-body interaction, so the returned charges are conserved by the interacting
    Hamiltonian. Each is a ``{0,1}``-weight (subset-occupation) charge directly mappable
    to a ``Basis`` restriction (Phase 3).

    Parameters
    ----------
    op : ManyBodyOperator or dict
        The Hamiltonian (1- and 2-body, number-conserving).
    n_orb : int, optional
        Number of spin-orbitals (inferred from ``op`` if ``None``).
    tol : float, optional
        Terms with ``|amp| <= tol`` are ignored.

    Returns
    -------
    list of frozenset of int
        The conserved orbital subsets (a partition of ``range(n_orb)``), sorted by
        smallest orbital.
    """
    from collections import Counter

    terms = op.to_dict() if hasattr(op, "to_dict") else dict(op)
    if n_orb is None:
        n_orb = 1 + max((idx for factors in terms for (idx, _) in factors), default=-1)

    parent = list(range(n_orb))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            return True
        return False

    parsed = []
    for factors, amp in terms.items():
        if abs(amp) <= tol:
            continue
        ladder = tuple(c for (_, c) in factors)
        idx = [i for (i, _) in factors]
        if ladder == ("c", "a") and idx[0] != idx[1]:
            union(idx[0], idx[1])
        elif ladder == ("c", "c", "a", "a"):
            parsed.append((idx[:2], idx[2:]))  # (creators, annihilators)

    changed = True
    while changed:
        changed = False
        for creators, annihilators in parsed:
            balance = Counter()
            for orb in creators:
                balance[find(orb)] += 1
            for orb in annihilators:
                balance[find(orb)] -= 1
            imbalanced = [block for block, net in balance.items() if net != 0]
            for block in imbalanced[1:]:
                if union(block, imbalanced[0]):
                    changed = True

    components = {}
    for orb in range(n_orb):
        components.setdefault(find(orb), []).append(orb)
    return sorted((frozenset(orbs) for orbs in components.values()), key=min)


def restrictions_from_charges(charges, occupations, slack=0):
    r"""Map conserved subset charges + target occupations to a ``Basis`` restriction dict.

    Parameters
    ----------
    charges : sequence of frozenset of int
        Conserved orbital subsets (e.g. from :func:`conserved_subset_charges`).
    occupations : sequence of int
        Target electron count in each subset (e.g. counted on the ground state from the
        Phase 3.0 pre-scan).
    slack : int, optional
        Allow ``occ ± slack`` electrons (default 0 = a strict sector). Use ``slack=1``
        to also admit the immediate neighbour sectors (``N ± 1`` etc.).

    Returns
    -------
    dict of frozenset of int to (int, int)
        ``Basis.restrictions``-format mapping ``subset -> (min, max)``. Subsets of size
        1 whose occupation is fully pinned still produce a valid bound.
    """
    restrictions = {}
    for subset, occ in zip(charges, occupations):
        lo = max(0, occ - slack)
        hi = min(len(subset), occ + slack)
        restrictions[frozenset(subset)] = (lo, hi)
    return restrictions


def impurity_two_body_tensor(op, impurity_orbitals):
    """Antisymmetrized two-body tensor of ``op`` on the impurity orbitals, in local indices.

    ``A[a, b, c, d]`` over the sorted ``impurity_orbitals`` (local ``0 .. n_imp-1``), antisymmetric
    in ``(a, b)`` and in ``(c, d)``, from every term ``c+_a c+_b c_c c_d`` of ``op`` whose four
    orbitals are all impurity orbitals. The antisymmetrization makes it a property of the
    operator rather than of how its terms happen to be stored, so norms taken from it are
    basis-covariant. ``O(n_imp^4)``, never ``O(n_orb^4)``.
    """
    imp = sorted(impurity_orbitals)
    local = {o: i for i, o in enumerate(imp)}
    n = len(imp)
    x = np.zeros((n, n, n, n), dtype=complex)
    for process, value in op.items():
        if len(process) != 4:
            continue
        orbs = [o for o, _ in process]
        actions = "".join(a for _, a in process)
        if actions != "ccaa" or any(o not in local for o in orbs):
            continue
        a, b, c, d = (local[o] for o in orbs)
        x[a, b, c, d] += value
    return x - x.transpose(1, 0, 2, 3) - x.transpose(0, 1, 3, 2) + x.transpose(1, 0, 3, 2)


def _interaction_probes(two_body, m):
    r"""Single-particle matrices built from the interaction that every joint symmetry of ``M`` and
    ``U`` leaves invariant.

    For a unitary ``W`` commuting with both the dressed one-body matrix ``M`` and the interaction,
    each probe ``P`` satisfies ``W^\dagger P W = P``: the mean fields
    ``X_rho[i, j] = sum_kl A[i, k, j, l] rho[l, k]`` for ``rho`` a function of ``M`` (``1``, ``M``,
    ``M^2``), and the Gram matrices of the tensor's creator and annihilator sides. By Schur's lemma a
    probe therefore cannot couple orbitals that such a symmetry separates, nor tell apart orbitals
    it maps onto one another -- which is exactly what the one-body block structure asserts.
    """
    n = m.shape[0]
    scale = float(np.max(np.abs(m), initial=0.0)) or 1.0
    mn = m / scale
    probes = [np.einsum("ikjl,lk->ij", two_body, rho) for rho in (np.eye(n), mn, mn @ mn)]
    probes.append(np.einsum("iklm,jklm->ij", two_body, two_body.conj()))
    probes.append(np.einsum("klim,kljm->ij", two_body, two_body.conj()))
    return probes


def reconcile_block_structure_with_interaction(block_structure, two_body, m, tol=1e-8, merge=True, report=None):
    r"""Make a one-body-derived GF block structure correct for a two-body interaction too.

    :func:`impurity_block_structure` reads the blocks and their equivalences off the dressed
    one-body matrix ``M`` alone, on the premise that the interaction has at least the symmetry of
    ``M``. A Slater-Condon interaction does. A user-supplied one need not, and two things then go
    wrong silently: a term couples blocks (``G`` has elements between them that the block
    structure drops), or it distinguishes blocks ``M`` calls equivalent (their Green's functions
    are copied from one another although they differ).

    The test uses :func:`_interaction_probes`, which any symmetry shared by ``M`` and the
    interaction leaves invariant. Conserved charges would be the wrong test: a Slater-Condon
    tensor breaks every per-orbital charge and parity in every basis, and ``e_g`` / ``t_2g`` stay
    apart by point-group symmetry alone.

    * **Merging.** Two blocks are merged when a probe has an element between them.
    * **Equivalences.** An identical (transposed) relation survives only between blocks the
      merging left alone whose probe restrictions are equal (transposed); a particle-hole relation
      only when the Gram diagonals agree, since particle-hole conjugation turns ``U`` into ``U``
      plus one-body terms that the mean-field probes would see.

    The test is necessary, not sufficient -- a probe can vanish between blocks by accident -- and
    it errs in the safe direction for equivalences: dropping one costs a Green's function,
    keeping a false one gives a wrong one.

    Parameters
    ----------
    block_structure : BlockStructure
        Blocks in local ``0 .. n_imp-1`` indices, from :func:`impurity_block_structure`.
    two_body : numpy.ndarray, shape (n_imp, n_imp, n_imp, n_imp)
        :func:`impurity_two_body_tensor` of the Hamiltonian, in the same (solver) basis.
    m : numpy.ndarray, shape (n_imp, n_imp)
        The dressed one-body matrix the block structure was derived from.
    tol : float, optional
        Relative tolerance on the probe elements.
    merge : bool, optional
        ``False`` takes the one-body blocks as authoritative: no merging happens, so a probe
        element between two blocks is *neglected* instead of joining them (the approximation a
        caller asks for when it deliberately truncated weak one-body couplings). The
        equivalence checks still run.
    report : callable, optional
        Called with a one-line message when ``merge=False`` neglects a coupling, naming the
        largest one relative to the probe maximum.

    Returns
    -------
    block_structure : BlockStructure
        The same object when the interaction respects it.
    changed : bool
    """
    from impurityModel.ed.block_structure import BlockStructure, get_inequivalent_blocks

    if float(np.max(np.abs(two_body), initial=0.0)) == 0.0:
        return block_structure, False
    blocks = [list(b) for b in block_structure.blocks]
    probes = _interaction_probes(two_body, np.asarray(m))
    cutoffs = [tol * max(float(np.max(np.abs(p))), 1e-300) for p in probes]
    orb_block = {o: bi for bi, b in enumerate(blocks) for o in b}

    # --- merging, union-find over the original blocks
    parent = list(range(len(blocks)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    neglected = (0.0, None)
    for probe, cutoff in zip(probes, cutoffs):
        pmax = max(float(np.max(np.abs(probe))), 1e-300)
        for i, j in zip(*np.nonzero(np.abs(probe) > cutoff)):
            bi, bj = find(orb_block[int(i)]), find(orb_block[int(j)])
            if bi == bj:
                continue
            if merge:
                parent[bj] = bi
            else:
                rel = float(np.abs(probe[i, j])) / pmax
                if rel > neglected[0]:
                    neglected = (rel, (int(i), int(j)))
    if neglected[1] is not None and report is not None:
        report(
            f"Interaction couples impurity orbitals {neglected[1][0]} and {neglected[1][1]} in different blocks "
            f"(probe element {neglected[0]:.2e} of the probe maximum); neglected, the blocks are kept apart."
        )
    groups = {}
    for bi in range(len(blocks)):
        groups.setdefault(find(bi), []).append(bi)
    merged = {bi for members in groups.values() if len(members) > 1 for bi in members}

    def restricted(x, y, probe):
        return probe[np.ix_(blocks[x], blocks[y])]

    def agree(x, y, transpose=False, gram_only=False):
        if x == y:
            return True
        if x in merged or y in merged or len(blocks[x]) != len(blocks[y]):
            return False
        chosen = list(zip(probes, cutoffs))
        if gram_only:
            chosen = chosen[3:]
        for probe, cutoff in chosen:
            px, py = restricted(x, x, probe), restricted(y, y, probe)
            if gram_only:
                px, py = np.diag(px), np.diag(py)
            elif transpose:
                py = py.T
            if np.max(np.abs(px - py), initial=0.0) > cutoff:
                return False
        return True

    kinds = (
        ("identical_blocks", {}),
        ("transposed_blocks", {"transpose": True}),
        ("particle_hole_blocks", {"gram_only": True}),
        ("particle_hole_transposed_blocks", {"gram_only": True}),
    )
    relations = {name: getattr(block_structure, name) for name, _ in kinds}
    dropped = any(
        not agree(x, y, **kw) for name, kw in kinds for x, members in enumerate(relations[name]) for y in members
    )
    if not merged and not dropped:
        return block_structure, False

    # --- rebuild: merged groups become single inequivalent blocks, the rest keep what survives
    order = sorted(groups.values(), key=lambda members: min(o for bi in members for o in blocks[bi]))
    new_index = {}
    new_blocks = []
    for members in order:
        for bi in members:
            new_index[bi] = len(new_blocks)
        new_blocks.append(sorted(o for bi in members for o in blocks[bi]))
    n_new = len(new_blocks)

    # Each original identical class is re-partitioned, not just pruned: members the leader no
    # longer matches may still match one another (both spins of a second orbital).
    identical = [[] for _ in range(n_new)]
    covered = set()
    for x, members in enumerate(relations["identical_blocks"]):
        if not members:
            continue
        classes = []
        for y in [x] + [y for y in members if y != x]:
            if y in merged:
                continue
            home = next((cls for cls in classes if agree(cls[0], y)), None)
            if home is None:
                classes.append([y])
            else:
                home.append(y)
        for cls in classes:
            identical[new_index[cls[0]]] = [new_index[y] for y in cls]
            covered.update(new_index[y] for y in cls)
    for nb in range(n_new):
        if nb not in covered and not identical[nb]:
            identical[nb] = [nb]
    others = []
    for name, kw in kinds[1:]:
        new_rel = [[] for _ in range(n_new)]
        for x, members in enumerate(relations[name]):
            if x not in merged:
                new_rel[new_index[x]] = [new_index[y] for y in members if agree(x, y, **kw)]
        others.append(new_rel)
    inequivalent = get_inequivalent_blocks(identical, *others)
    return BlockStructure(new_blocks, identical, *others, inequivalent), True


def bath_anchors(h, impurity_orbitals, bath_orbitals):
    """``{bath orbital: impurity orbital}``: the impurity orbital each bath orbital belongs with.

    The impurity orbital it couples to most strongly (largest ``|h[b, o]| + |h[o, b]|``); with no direct
    coupling, the one nearest to it through the hopping graph (:func:`_nearest_impurity_orbital`); a site no
    impurity orbital reaches, the first impurity orbital. :func:`group_orbitals_by_blocks` puts each bath orbital
    in its anchor's group, and the double counting reads from the same rule which shells have a bath
    (:func:`impurityModel.ed.dc_static.shells_with_bath`), so the two cannot disagree.
    """
    imp = list(impurity_orbitals)
    nearest = _nearest_impurity_orbital(h, imp, list(bath_orbitals))
    anchors = {}
    for b in bath_orbitals:
        couplings = [abs(h[b, o]) + abs(h[o, b]) for o in imp]
        if b in nearest and max(couplings) <= _NO_DIRECT_COUPLING:
            anchors[b] = nearest[b]
        else:
            anchors[b] = imp[int(np.argmax(couplings))]
    return anchors


def group_orbitals_by_blocks(
    op,
    impurity_orbitals,
    valence_orbitals,
    conduction_orbitals,
    block_structure,
    n_orb=None,
    h0_matrix=None,
    merged=None,
):
    r"""Group flat impurity / valence / conduction orbital lists into orbital-symmetry blocks.

    The many-body ``Basis`` is built from ``{group: [orbital-block, ...]}`` dictionaries that
    pair each impurity block with its valence and conduction baths. This variant derives the
    grouping from the **impurity block structure** (:func:`impurity_block_structure`) rather
    than the conserved charges of the full Hamiltonian: each inequivalent block (with all its
    equivalent partners, e.g. both spins of an ``eg`` / ``t2g`` manifold) becomes one group.

    Crucially, because :func:`block_structure.get_equivalent_orbs` folds the spin-degenerate
    (``identical``) partners into one block, **each group holds both spins of its manifold**.
    Grouping this way therefore does *not* pin ``S_z``; one group per spin with a fixed
    occupation would confine the basis to one ``S_z`` sector and destroy the degeneracy of
    the spin multiplets. The occupation window that ties the groups together is applied to
    the impurity *as a whole* by the restriction machinery, not per group, so the manifolds
    ``eg``/``t2g`` are free to redistribute charge without leaking it.

    Each bath orbital is placed in the group of the impurity orbital it couples to most
    strongly (largest ``|h[b, o]| + |h[o, b]|``). A bath orbital with **no** direct impurity
    coupling -- the interior of a chain geometry, where only the head hybridizes -- is placed in the group
    of the impurity orbital nearest to it through the hopping graph (:func:`_nearest_impurity_orbital`), so
    a chain stays whole with the impurity orbital it hangs from. (It used to take ``argmax`` of an all-zero
    row, i.e. the first impurity orbital, which put 76 of the 96 bath sites of a 10-bath NiO chain model in
    the eg group and left the t2g chains' interiors to be windowed as if they were eg.) A site that no
    impurity orbital reaches at all keeps that first-orbital fallback.

    A bath component (bath orbitals joined by hoppings, :func:`_bath_components`) that couples directly to the
    impurity orbitals of more than one group joins those groups into one: the groups are the blocks the basis
    windows are set per, and a bath reachable from two of them carries charge between them, so no per-group
    window can hold. The merged group's impurity orbitals are one block.
    ``merged`` (when a list is passed) receives each merge as the sorted list of the original groups' impurity
    orbitals.

    Parameters
    ----------
    op : ManyBodyOperator or dict
        The full Hamiltonian (1- and 2-body); only its one-body part is used here.
    impurity_orbitals, valence_orbitals, conduction_orbitals : sequence of int
        Flat spin-orbital index lists.
    block_structure : BlockStructure
        The impurity block structure (blocks in the **local** ``0 .. n_imp-1`` convention over
        the sorted ``impurity_orbitals``), e.g. from :func:`impurity_block_structure`.
    n_orb : int, optional
        Number of spin-orbitals (inferred if ``None``).
    h0_matrix : ndarray, optional
        Pre-extracted one-body matrix of ``op`` (``extract_tensors(op, two_body=False)[0]``);
        pass it to avoid re-walking the operator and re-allocating the dense matrix.
    merged : list, optional
        Receives one ``[[orbitals of group a], [orbitals of group b], ...]`` entry per merge (for the caller's
        report).

    Returns
    -------
    impurity_orbitals : dict[int, list[list[int]]]
        ``{group: [impurity orbital block]}``.
    bath_states : tuple(dict, dict)
        ``(valence_baths, conduction_baths)``, each ``{group: [bath orbital block]}`` with the
        same keys as ``impurity_orbitals``.
    """
    imp = sorted(impurity_orbitals)
    val_set = set(valence_orbitals)
    con_set = set(conduction_orbitals)
    h = _one_body_matrix(op, n_orb=n_orb, h0_matrix=h0_matrix, must_span=imp)

    # get_equivalent_orbs returns local (0..n_imp-1) indices per inequivalent block; map back
    # to global spin-orbital indices via the sorted impurity list.
    manifolds = [sorted(imp[o] for o in local_orbs) for local_orbs in get_equivalent_orbs(block_structure)]
    manifolds = sorted(manifolds, key=min)
    manifolds = _merge_bath_linked(h, manifolds, sorted(val_set | con_set), merged)
    imp_to_group = {orb: g for g, orbs in enumerate(manifolds) for orb in orbs}

    impurity_dict = {g: [list(orbs)] for g, orbs in enumerate(manifolds)}
    valence_dict = {g: [] for g in range(len(manifolds))}
    conduction_dict = {g: [] for g in range(len(manifolds))}
    for b, anchor in bath_anchors(h, imp, sorted(val_set | con_set)).items():
        (valence_dict if b in val_set else conduction_dict)[imp_to_group[anchor]].append(b)
    valence_dict = {g: [sorted(v)] for g, v in valence_dict.items()}
    conduction_dict = {g: [sorted(c)] for g, c in conduction_dict.items()}
    return impurity_dict, (valence_dict, conduction_dict)


#: A hopping at or below this is no coupling: no edge in the hopping graph, and a bath orbital whose largest hopping to
#: any impurity orbital is at or below it has no direct coupling.
_NO_DIRECT_COUPLING = 1e-8


def coupling_edge_weights(hop):
    r"""The hopping graph's edge weights: ``-log(|h_ij| / h_max) + 1e-3`` on every edge above the coupling floor.

    ``hop`` is the matrix of ``|h_ij|`` with a zero diagonal; ``h_max`` its largest entry. The weighted shortest path
    accumulates ``-log`` of the product of the hoppings along it, so ``exp(-dist)`` is the effective coupling
    strength. The offset keeps the strongest edges (weight 0) from being read as "no edge" by ``csgraph`` (which
    drops values below ~1e-8); it takes thousands of hops to matter. All zeros when there is no hopping. The one
    metric of the grouping (:func:`_nearest_impurity_orbital`) and the chain windows
    (:func:`basis_restrictions._impurity_coupling_distance`).
    """
    weights = np.zeros_like(hop, dtype=float)
    h_max = float(hop.max()) if hop.size else 0.0
    if h_max > 0.0:
        mask = hop > _NO_DIRECT_COUPLING
        weights[mask] = -np.log(hop[mask] / h_max) + 1e-3
    return weights


def _bath_components(hop, bath):
    """The bath orbitals in groups joined by bath-bath hoppings above :data:`_NO_DIRECT_COUPLING`, each sorted."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    if not bath:
        return []
    sub = hop[np.ix_(bath, bath)] > _NO_DIRECT_COUPLING
    _n, labels = connected_components(sp.csr_matrix(sub), directed=False)
    comps = {}
    for b, label in zip(bath, labels):
        comps.setdefault(int(label), []).append(b)
    return sorted(comps.values(), key=min)


def _merge_bath_linked(h, manifolds, bath, merged=None):
    """``manifolds`` with every set of them that one bath component couples to directly joined into one (sorted)."""
    hop = np.abs(np.asarray(h))
    np.fill_diagonal(hop, 0.0)
    owner = {orb: g for g, orbs in enumerate(manifolds) for orb in orbs}
    imp = sorted(owner)
    parent = list(range(len(manifolds)))

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for comp in _bath_components(hop, bath):
        touched = sorted({owner[o] for o in imp if np.any(hop[comp, o] > _NO_DIRECT_COUPLING)})
        for g in touched[1:]:
            parent[find(g)] = find(touched[0])
    joined = {}
    for g in range(len(manifolds)):
        joined.setdefault(find(g), []).append(g)
    if merged is not None:
        merged.extend([[list(manifolds[g]) for g in gs] for gs in joined.values() if len(gs) > 1])
    return sorted((sorted(o for g in gs for o in manifolds[g]) for gs in joined.values()), key=min)


def _nearest_impurity_orbital(h, imp, bath):
    r"""``{bath orbital: nearest impurity orbital}`` through the hopping graph, for the bath orbitals reached.

    Edge weights :func:`coupling_edge_weights`, the coupling distance
    :func:`basis_restrictions._impurity_coupling_distance` uses too. Multi-source Dijkstra from the impurity orbitals;
    a bath orbital no impurity orbital reaches is absent. Rank-local and deterministic.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    hop = np.abs(np.asarray(h))
    np.fill_diagonal(hop, 0.0)
    weights = coupling_edge_weights(hop)
    if not weights.any():
        return {}
    dist, _pred, sources = dijkstra(
        sp.csr_matrix(weights), directed=False, indices=list(imp), min_only=True, return_predecessors=True
    )
    return {b: int(sources[b]) for b in bath if np.isfinite(dist[b]) and sources[b] >= 0}


# A bath orbital is nominally filled when the filled-bath density matrix puts at least half an electron on
# it; the slack keeps a symmetry-related set that sits at one half up to rounding on one side together.
_BATH_HALF_FILLING = 0.5 - 1e-9
# Occupations inside this band mean no single determinant describes the bath well in this basis.
_BATH_MIXED_BAND = (0.2, 0.8)


def classify_bath_occupation(op, impurity_orbitals, n_orb=None, h0_matrix=None, report=None):
    r"""Split the bath orbitals into initially-occupied (valence) and empty (conduction) sets.

    The bath orbitals are all spin-orbitals of ``op`` that are **not** impurity orbitals. The bath-bath
    block of the one-body matrix is diagonalised and every level below the Fermi level (eigenvalue
    ``< 0``) is filled; a bath orbital whose occupation in that density matrix is at least one half sits
    filled in the nominal configuration (**valence**), the rest are empty (**conduction**). For a diagonal
    bath block (star geometry) this is the sign of the on-site energy ``h[o, o]``. For a chain it is not:
    a site that carries mostly a level above the Fermi level stays conduction even when a small admixture
    of deep levels makes its on-site energy negative.

    The block is the bath alone, so the split does not depend on where the impurity levels sit (double
    counting) and a basis change among the impurity orbitals leaves it unchanged.

    This is only the fallback for a model that carries no split: a supplied split (``bath_split`` of
    :func:`solver_basis.prepare_solver_basis`) always wins.

    Parameters
    ----------
    op : ManyBodyOperator or dict
        The Hamiltonian (only its one-body bath-bath block is used).
    impurity_orbitals : sequence of int
        The impurity spin-orbital indices; everything else in ``op`` is treated as bath.
    n_orb : int, optional
        Number of spin-orbitals (inferred if ``None``).
    h0_matrix : ndarray, optional
        Pre-extracted one-body matrix of ``op``; pass it to avoid re-walking the operator.
    report : callable, optional
        Called with one message when the number of filled orbitals differs from the number of filled
        levels (rounding the occupations does not conserve the electron count), and with one when
        occupations lie in the mixed band, where the nominal filling is a poor reference.

    Returns
    -------
    valence_orbitals : list[int]
        Initially-occupied bath orbital indices (occupation at least one half), sorted.
    conduction_orbitals : list[int]
        Initially-empty bath orbital indices, sorted.
    """
    h = _one_body_matrix(op, n_orb=n_orb, h0_matrix=h0_matrix, must_span=impurity_orbitals)
    imp_set = set(impurity_orbitals)
    bath = [o for o in range(h.shape[0]) if o not in imp_set]
    if not bath:
        return [], []
    h_bath = np.asarray(h)[np.ix_(bath, bath)]
    levels, vectors = np.linalg.eigh((h_bath + h_bath.conj().T) / 2)
    filled = levels < 0
    occupation = (np.abs(vectors[:, filled]) ** 2).sum(axis=1)
    valence = [o for o, n in zip(bath, occupation) if n >= _BATH_HALF_FILLING]
    conduction = [o for o, n in zip(bath, occupation) if n < _BATH_HALF_FILLING]
    if report is not None:
        if len(valence) != int(filled.sum()):
            report(
                f"Bath split: {len(valence)} bath orbitals are nominally filled but the bath block has "
                f"{int(filled.sum())} levels below the Fermi level; the nominal electron count is off by "
                f"{len(valence) - int(filled.sum())}."
            )
        lo, hi = _BATH_MIXED_BAND
        mixed = [(o, n) for o, n in zip(bath, occupation) if lo < n < hi]
        if mixed:
            report(
                f"Bath split: {len(mixed)} bath orbitals have filled-bath occupations between {lo} and {hi} "
                "(" + ", ".join(f"{o}: {n:.3f}" for o, n in mixed[:8]) + (", ..." if len(mixed) > 8 else "") + "); "
                "the nominal valence/conduction filling is a poor reference in this bath basis."
            )
    return valence, conduction


def weighted_restriction(weights, target, slack=0):
    r"""Build one weighted-sum restriction ``({orbital: int weight}, (q_min, q_max))``.

    This is the format consumed by
    ``ManyBodyOperator.set_weighted_restrictions``: a determinant passes iff
    ``q_min <= sum_i weights[i] * n_i <= q_max``. Weights and ``target`` must be
    integers (scale a fractional charge — e.g. ``S_z`` — to integers first; see
    :func:`sz_weighted_restriction`). This is the Phase-6 counterpart of
    :func:`restrictions_from_charges` for charges that are **not** ``{0,1}`` subset
    occupations (``S_z``, ``L_z``, general ``Σ wᵢ nᵢ``).

    Parameters
    ----------
    weights : dict
        ``{orbital_index: integer weight}``.
    target : int
        The conserved weighted-sum value.
    slack : int, optional
        Allow ``target ± slack`` (default 0 = a strict sector).

    Returns
    -------
    tuple
        ``(weights, (target - slack, target + slack))``.
    """
    return (dict(weights), (int(target) - slack, int(target) + slack))


def weighted_parts(entry):
    """``(weights, bounds, tail)`` of one weighted-restriction entry, the only place an entry is unpacked.

    An entry is ``(weights, (q_min, q_max))`` or, with an admission tail, ``(weights, (q_min, q_max), tail)``;
    ``tail`` is ``None`` for the first form. The tail is not consumed anywhere yet.
    """
    if len(entry) == 2:
        return entry[0], entry[1], None
    if len(entry) == 3:
        return entry[0], entry[1], entry[2]
    raise ValueError(f"a weighted restriction has 2 or 3 parts, got {len(entry)}")


def widen_weighted_restrictions(weighted_restrictions, extra=None):
    r"""Widen weighted-restriction bounds so a single addition/removal stays in-bounds.

    A Green's-function transition operator ``c_j^\dagger`` / ``c_j`` shifts a weighted
    charge by ``±w_j``, so the excited sector is ``q_ψ ± w_j`` — the ground-state (tight)
    weighted restriction would wrongly filter it out. This widens each restriction's
    ``[q_min, q_max]`` by the maximum single-orbital weight magnitude (or ``extra``), so
    every single-orbital excitation is admitted while still confining the basis.

    Parameters
    ----------
    weighted_restrictions : list of (dict, (int, int)) or None
        Weighted restrictions (see :func:`weighted_restriction`).
    extra : int, optional
        Amount to widen by. Default: ``max |weight|`` of each restriction.

    Returns
    -------
    list of (dict, (int, int)) or None
        Widened restrictions (or the input unchanged if ``None``/empty).
    """
    if not weighted_restrictions:
        return weighted_restrictions
    widened = []
    for entry in weighted_restrictions:
        weights, (q_min, q_max), tail = weighted_parts(entry)
        by = extra if extra is not None else max((abs(w) for w in weights.values()), default=0)
        widened.append((dict(weights), (q_min - by, q_max + by)) + (() if tail is None else (tail,)))
    return widened


def sz_weighted_restriction(spin_pairs, two_sz_target, slack=0):
    r"""Auto-generate the ``S_z`` weighted restriction from ``(dn, up)`` spin pairs.

    Uses the integer-weight form ``2 S_z = Σ (n_up - n_dn)`` (weight ``+1`` on each up
    orbital, ``-1`` on each down orbital), so ``two_sz_target = 2 * S_z`` is an integer.
    The spin pairs should come from
    ``spin_pairs.impurity_spin_pairs`` / ``spin_pairs.bath_spin_pairs`` after
    ``spin_pairs.spin_layout`` validates them.

    Parameters
    ----------
    spin_pairs : sequence of (int, int)
        ``(dn, up)`` spin-orbital index pairs.
    two_sz_target : int
        Target value of ``2 S_z`` (``N_up - N_dn``).
    slack : int, optional
        Allow ``two_sz_target ± slack``.

    Returns
    -------
    tuple
        A weighted restriction (see :func:`weighted_restriction`).
    """
    return weighted_restriction(two_sz_weights(spin_pairs), two_sz_target, slack)


def two_sz_weights(spin):
    """``{orbital: +1 (up) | -1 (dn)}`` from ``(dn, up)`` pairs, or a copy of an already-built weight mapping.

    ``2 S_z`` needs one sign per orbital, not a pairing: a spin-polarised bath whose dn and up chains differ
    in length has the former and not the latter (:class:`~impurityModel.ed.spin_pairs.SpinLayout`).
    """
    if isinstance(spin, dict):
        return {int(o): int(w) for o, w in spin.items()}
    weights = {}
    for dn, up in spin:
        weights[int(up)] = 1
        weights[int(dn)] = -1
    return weights


def impurity_block_structure(
    op, impurity_orbitals, n_orb=None, h0_matrix=None, interaction_merges_blocks=True, report=None
):
    r"""Impurity ``BlockStructure`` consistent with the interacting Green's function.

    The GF / self-energy paths partition the impurity orbitals into blocks and compute one
    block-Lanczos Green's function per inequivalent block. For that partition to be
    *correct*, ``G_ij`` must be zero for every pair ``(i, j)`` in different blocks, i.e. ``i``
    and ``j`` must transform under inequivalent irreps of the symmetry group of the **full**
    Hamiltonian.

    The partition is derived from the **hybridization-dressed** impurity one-body matrix

    .. math:: M = h_{\mathrm{imp}} + V^\dagger V,

    where ``h_imp = h[imp, imp]`` is the impurity crystal field and ``V = h[bath, imp]`` the
    impurity-bath hopping, so ``V†V`` is the (first-moment) bath-mediated coupling. Running
    :func:`block_structure.build_block_structure` on ``M`` gives both the orbital blocks and
    the value-based equivalences (``identical`` / ``transposed`` / ``particle_hole``) used to
    skip redundant Green's functions. Using ``M`` rather than ``h[imp, imp]`` alone is what
    makes the partition correct:

    * ``V†V`` **merges bath-mediated pairs**: two impurity orbitals with ``h_ij = 0`` but a
      common bath neighbour acquire ``(V†V)_{ij} \neq 0`` and are grouped together. The blocks
      of ``h[imp, imp]`` alone are too fine in that case.
    * ``V†V`` carries the **symmetry cancellation**, so it does *not* over-merge: for a bath
      that respects the impurity symmetry, ``(V†V)`` between different irreps
      (e.g. ``eg``/``t2g``) vanishes even though individual ``V`` elements do not. This avoids
      the collapse that abelian conserved charges of the two-body ``U`` would cause (which
      would fuse a correlated shell into one block per spin).

    This is correct for impurity models because the local Coulomb interaction is rotationally
    invariant — it carries higher symmetry than the one-body part, so ``U`` never couples
    orbitals that the one-body + hybridization symmetry keeps separate.

    When the model is given in a symmetry-adapted single-particle basis (impurity one-body block diagonal), ``M``
    is diagonal and this yields the maximally-split structure — for a cubic d-shell, ten ``1x1`` blocks with the
    ``eg`` and ``t2g`` orbitals detected as *identical* (one inequivalent Green's function per irrep and spin).

    Blocks are returned in the **local** impurity index convention (``0 .. n_imp-1`` over the
    sorted ``impurity_orbitals``), matching what
    :func:`greens_function.build_full_greens_function` and ``selfenergy.get_sigma`` expect.

    Parameters
    ----------
    op : ManyBodyOperator or dict
        The full Hamiltonian (only its one-body part — impurity, bath, and hybridization — is
        used).
    impurity_orbitals : sequence of int
        The impurity spin-orbital indices.
    n_orb : int, optional
        Number of spin-orbitals (inferred if ``None``).
    h0_matrix : ndarray, optional
        Pre-extracted one-body matrix of ``op``; pass it to avoid re-walking the operator.
    interaction_merges_blocks : bool, optional
        ``True`` (default) lets an interaction that couples one-body blocks merge them
        (:func:`reconcile_block_structure_with_interaction`). ``False`` keeps the one-body blocks
        and neglects such couplings; use it when the one-body part was deliberately truncated to
        block-diagonal form.
    report : callable, optional
        Receives the message about a neglected coupling.

    Returns
    -------
    BlockStructure
    """
    imp = sorted(impurity_orbitals)
    imp_set = set(imp)
    h = _one_body_matrix(op, n_orb=n_orb, h0_matrix=h0_matrix, must_span=imp)
    n = h.shape[0]
    bath = [o for o in range(n) if o not in imp_set]

    m = h[np.ix_(imp, imp)]
    if not bath:
        return _reconciled(build_block_structure(None, mat=m), op, imp, m, interaction_merges_blocks, report)
    v = h[np.ix_(bath, imp)]  # (n_bath, n_imp) impurity-bath hopping
    m = m + v.conj().T @ v  # add the bath-mediated (first-moment) coupling
    # M alone cannot tell two orbitals apart whose levels and total hybridization agree but whose
    # baths sit at different energies: their hybridization functions -- and Green's functions --
    # differ from the second moment on (review ledger C10). The higher bath moments
    # V^dag h_bath^k V (the 1/z^(k+2) coefficients of Delta(z)) must agree too, and couplings they
    # carry (bath-bath hopping between different orbitals' baths) merge the blocks they connect.
    h_bath = h[np.ix_(bath, bath)]
    probes = [m]
    w = v
    for _k in (1, 2):
        w = h_bath @ w
        probes.append(v.conj().T @ w)
    return _reconciled(build_block_structure(np.stack(probes), mat=m), op, imp, m, interaction_merges_blocks, report)


def _reconciled(block_structure, op, imp, m, merge=True, report=None):
    """Correct a one-body-derived block structure for ``op``'s two-body interaction.

    The blocks above are read off one-body quantities, on the premise that the interaction has at
    least their symmetry. A Slater-Condon interaction does; a user-supplied one need not, and
    then a coupling between blocks is dropped, or blocks the interaction distinguishes share one
    Green's function (review ledger C10). :func:`reconcile_block_structure_with_interaction`
    merges and prunes accordingly, and returns the input unchanged when the interaction
    respects it. ``O(n_imp^4)``.

    Particle-hole relations are dropped here, and those blocks are computed directly: the
    detector only compares first moments, never checks that the interaction is particle-hole
    invariant, and the image cannot be applied to sampled values without knowing the axis
    (``greens_function.build_full_greens_function`` rejects them; review ledger C1). Measured
    on every production archive in ``impmod_tests``, no particle-hole pair ever occurred, so
    this costs nothing there and at most one extra Green's function per pair elsewhere.
    """
    from impurityModel.ed.block_structure import BlockStructure, get_inequivalent_blocks

    two_body = impurity_two_body_tensor(op, imp)
    block_structure, _changed = reconcile_block_structure_with_interaction(
        block_structure, two_body, m, merge=merge, report=report
    )
    if any(block_structure.particle_hole_blocks) or any(block_structure.particle_hole_transposed_blocks):
        none = [[] for _ in block_structure.blocks]
        identical = [list(members) for members in block_structure.identical_blocks]
        # A block that was only reachable as someone's particle-hole image becomes its own
        # (identical-to-itself) representative.
        covered = {j for members in identical for j in members} | {
            j for members in block_structure.transposed_blocks for j in members
        }
        for b in range(len(block_structure.blocks)):
            if b not in covered:
                identical[b] = [b]
        block_structure = BlockStructure(
            block_structure.blocks,
            identical,
            block_structure.transposed_blocks,
            none,
            [list(x) for x in none],
            get_inequivalent_blocks(identical, block_structure.transposed_blocks, none, none),
        )
    return block_structure


def operator_charge_shift(op, charges, tol=1e-9):
    r"""Net occupation change each conserved subset undergoes under a transition operator.

    A transition operator :math:`\hat{T} = \sum T_{...} \hat{c}^\dagger\cdots\hat{c}\cdots`
    maps a state of definite conserved-charge signature into a *definite* target sector
    **only if every term shifts every conserved subset by the same amount** (e.g. a dipole
    ``c_i^\dagger c_j`` with ``i`` in the d-shell subset and ``j`` in the core-p subset shifts
    ``(d:+1, p:-1)`` for every term). When that holds, ``T|\psi\rangle`` lives in one sector and
    the ensuing Lanczos can be confined to it (see :func:`transition_sector_restrictions`).

    Parameters
    ----------
    op : ManyBodyOperator or dict
        The transition operator.
    charges : sequence of frozenset of int
        Conserved subset charges (from :func:`conserved_subset_charges` on the **full**
        Hamiltonian -- the charges that are actually preserved during the Lanczos).
    tol : float, optional
        Terms with ``|amp| <= tol`` are ignored.

    Returns
    -------
    list of int or None
        The per-subset occupation shift (aligned with ``charges``) if every non-negligible
        term induces the *same* shift; ``None`` if the operator does not have a definite
        sector (its terms disagree), i.e. it cannot be sector-confined.
    """
    terms = op.to_dict() if hasattr(op, "to_dict") else dict(op)
    subset_of = {}
    for k, subset in enumerate(charges):
        for orb in subset:
            subset_of[orb] = k

    reference = None
    for factors, amp in terms.items():
        if abs(amp) <= tol:
            continue
        shift = [0] * len(charges)
        for idx, action in factors:
            k = subset_of.get(idx)
            if k is None:
                # Orbital outside every conserved subset -> cannot reason about the sector.
                return None
            shift[k] += 1 if action == "c" else -1
        if reference is None:
            reference = shift
        elif shift != reference:
            return None
    return reference


def transition_sector_restrictions(charges, gs_occupations, op, slack=0, tol=1e-9):
    r"""Conserved-charge restrictions confining ``op|\psi\rangle`` to its target sector.

    ``op`` may have many terms. The seed ``T|\psi\rangle`` occupies the sector
    ``q_ψ + Δq`` where ``Δq`` is the common per-subset shift of ``T``
    (:func:`operator_charge_shift`). Because the Hamiltonian preserves every conserved subset,
    the whole Krylov space stays in that sector, so the excited basis can be pinned to it --
    pruning determinants that per-shell occupation windows would otherwise admit.

    Parameters
    ----------
    charges : sequence of frozenset of int
        Conserved subset charges of the **full** Hamiltonian.
    gs_occupations : sequence of int
        Ground-state occupation of each charge (from :func:`definite_conserved_charges`).
    op : ManyBodyOperator or dict
        The transition operator.
    slack : int, optional
        Neighbour-sector slack passed to :func:`restrictions_from_charges`.
    tol : float, optional
        Amplitude cutoff forwarded to :func:`operator_charge_shift`.

    Returns
    -------
    dict of frozenset to (int, int) or None
        ``Basis.restrictions`` confining the run to the target sector, or ``None`` when the
        operator has no definite sector (fall back to the occupation-only restrictions).
    """
    shift = operator_charge_shift(op, charges, tol=tol)
    if shift is None:
        return None
    occupations = [g + s for g, s in zip(gs_occupations, shift)]
    if any(o < 0 for o in occupations):
        return None
    return restrictions_from_charges(charges, occupations, slack=slack)


#: Largest charge variance ``<N_S^2> - <N_S>^2`` a state may carry and still count as having a
#: definite charge: roundoff on a normalized state, far below any genuine sector mixing (an
#: admixture of weight ``w`` from a neighbouring sector contributes ``~w``).
DEFINITE_CHARGE_VARIANCE_TOL = 1e-8


def definite_conserved_charges(psi, charges, n_orb, comm=None, tol=DEFINITE_CHARGE_VARIANCE_TOL):
    r"""The conserved subset charges of ``psi`` if every one is definite, else ``None``.

    Rounding ``<N_S>`` to an integer names *a* sector even for a state that has none: an
    eigensolver may return any rotation inside a degenerate multiplet whose members sit in
    different ``(N_up, N_down)`` sectors, and an equal mix of two sectors averages to a
    half-integer that rounds to a sector the state does not occupy. Confining a Krylov space
    to that sector then removes every part of the seed outside it: measured, the whole seed,
    and a spectrum of 0.

    So this checks the variance ``<N_S^2> - <N_S>^2`` of each charge and returns the integer
    charges only when all of them vanish to ``tol``; otherwise ``None``, and the caller must
    not confine by sector.

    .. warning:: **Collective on** ``comm`` (one ``Allreduce``): call it on every rank. The
       verdict is derived from the reduced moments, so it is identical on every rank.
    """
    moments = np.zeros((2, len(charges)))  # sum w N_S, sum w N_S^2
    norm2 = 0.0
    for det, amp in psi.items():
        weight = abs(amp[0]) ** 2
        norm2 += weight
        occupied = {k for k, bit in enumerate(psr.bytes2bitarray(bytes(det.to_bytearray()), n_orb)) if bit}
        for i, subset in enumerate(charges):
            n_s = len(subset & occupied)
            moments[0, i] += weight * n_s
            moments[1, i] += weight * n_s * n_s
    buf = np.concatenate([moments.ravel(), [norm2]])
    if comm is not None:
        comm.Allreduce(MPI.IN_PLACE, buf, op=MPI.SUM)
    norm2 = buf[-1]
    if norm2 == 0:
        return None
    mean, mean_sq = buf[:-1].reshape(2, len(charges)) / norm2
    if np.any(mean_sq - mean**2 > tol):
        return None
    return [int(round(x)) for x in mean]  # noqa: RUF046  (np.float64 round() returns float, cast is needed)


#: Operator terms at or below this magnitude, *relative to the operator's largest term*, are noise,
#: not couplings, when deciding which occupation parities an operator conserves
#: (:func:`conserved_parities`) and whether it conserves ``S_z`` (:func:`conserves_sz`): both tests
#: are exact integer algebra on the terms that remain, so one noise term above the threshold
#: silently breaks a symmetry -- and a fitted bath carries symmetry-breaking noise of 1e-8 to 1e-5,
#: which an absolute 1e-12 would read as physics. Ten orders below the largest term is far under
#: any coupling that splits levels by more than the solver's own tolerances.
PARITY_TERM_TOL = 1e-10


def conserved_parities(op, tol=PARITY_TERM_TOL):
    r"""Every orbital subset ``A`` whose occupation parity ``(-1)^{N_A}`` the operator conserves.

    A term ``c^\dagger_{i_1} ... c_{j_k}`` changes the parity of ``N_A`` by the number of its
    operators acting inside ``A``, modulo 2, so it conserves ``(-1)^{N_A}`` iff its *flip vector*
    -- the orbitals it acts on an odd number of times, over GF(2) -- has even overlap with ``A``.
    The conserved subsets are therefore the GF(2) null space of the flip vectors: exact integer
    linear algebra, rank-invariant by construction.

    These are the labels a selected-CI expansion can never cross: they are diagonal on
    determinants, so ``H`` applied to a state of one parity pattern yields only that pattern. On a
    bath-fitted impurity they are the two-fold rotations of the point group acting on the
    orbital chains (the hard part of the cubic symmetry), which the one-body commutant does not
    see because ``U`` is invariant under them without commuting with any one-body generator.

    Parameters
    ----------
    op : ManyBodyOperator or dict
        The operator. Terms with ``|amplitude| <= tol * max |amplitude|`` are ignored.
    tol : float
        See :data:`PARITY_TERM_TOL`.

    Returns
    -------
    list of int
        A basis of the conserved subsets as orbital bitmasks (bit ``i`` set when orbital ``i`` is
        in the subset), in a canonical (reduced) form. Always contains the total-number parity
        over the orbitals the operator touches when the operator conserves particle number.
    """
    items = list(op.items() if hasattr(op, "items") else dict(op).items())
    cut = tol * max((abs(amp) for _term, amp in items), default=0.0)
    flips = set()
    touched = 0
    for term, amp in items:
        if abs(amp) <= cut:
            continue
        v = 0
        for orb, _action in term:
            v ^= 1 << orb
            touched |= 1 << orb
        if v:
            flips.add(v)
    # Gauss-Jordan elimination over GF(2): `pivots[p]` has its leading bit at `p`, and no other
    # pivot row has bit `p` set.
    pivots = {}
    for flip in sorted(flips):
        v = flip
        for p, row in pivots.items():
            if v >> p & 1:
                v ^= row
        if not v:
            continue
        lead = v.bit_length() - 1
        for p in list(pivots):
            if pivots[p] >> lead & 1:
                pivots[p] ^= v
        pivots[lead] = v
    out = []
    for f in range(touched.bit_length()):
        if not touched >> f & 1 or f in pivots:
            continue
        # The null-space vector of free orbital f: f itself, plus every pivot whose row has bit f.
        z = 1 << f
        for p, row in pivots.items():
            if row >> f & 1:
                z |= 1 << p
        out.append(z)
    return out


def parity_labels(bits, parities):
    r"""The parity pattern of each determinant: ``(n_dets, len(parities))`` of 0/1.

    ``bits`` is the ``(n_dets, n_orb)`` 0/1 occupation array (orbital ``i`` in column ``i``);
    entry ``[d, k]`` is ``N_A mod 2`` of determinant ``d`` for the ``k``-th subset of
    :func:`conserved_parities`.
    """
    bits = np.asarray(bits, dtype=np.int64)
    n_orb = bits.shape[1]
    masks = np.array([[(z >> i) & 1 for i in range(n_orb)] for z in parities], dtype=np.int64).reshape(-1, n_orb)
    return (bits @ masks.T) % 2


def conserves_sz(op, spin_pairs, tol=PARITY_TERM_TOL):
    r"""Whether every term of ``op`` conserves ``2 S_z = sum (n_up - n_dn)`` over ``spin_pairs``.

    ``spin_pairs`` is ``(dn, up)`` pairs or a ``{orbital: +-1}`` weight mapping (:func:`two_sz_weights`).
    Exact: a term changes ``2 S_z`` by its created minus annihilated up orbitals, minus the same
    for down orbitals. An orbital without a weight carries no spin (weight 0), so a term moving an
    electron between it and a labelled orbital changes ``2 S_z`` by one.
    """
    weight = two_sz_weights(spin_pairs)
    items = list(op.items() if hasattr(op, "items") else dict(op).items())
    cut = tol * max((abs(amp) for _term, amp in items), default=0.0)
    for term, amp in items:
        if abs(amp) <= cut:
            continue
        change = 0
        for orb, action in term:
            w = weight.get(orb, 0)
            change += w if action == "c" else -w
        if change:
            return False
    return True


def bath_chains(h1, impurity, n_orb, cut=0.0):
    """Each impurity spin-orbital's bath orbitals in breadth-first order through bath-only hopping.

    Ties within one depth are ordered by on-site energy, then by index, so equivalent chains list
    their sites in corresponding order. Hopping at or below ``cut`` is no edge: the same cut
    :func:`conserves_sz` applies, so a bath orbital counts as reached exactly when ``H`` couples it.
    Orbitals no chain reaches are absent from every list. A mis-ordered pairing is never trusted:
    the full-operator checks of the callers reject it.
    """
    imp = set(impurity)
    adjacency = [np.flatnonzero(np.abs(h1[i]) > cut) for i in range(n_orb)]
    chains = {}
    for i in impurity:
        seen, frontier, order = {i}, [i], []
        while frontier:
            depth = sorted(
                {int(j) for o in frontier for j in adjacency[o] if j not in seen and j not in imp},
                key=lambda j: (round(float(np.real(h1[j, j])), 9), j),
            )
            seen.update(depth)
            order.extend(depth)
            frontier = depth
        chains[i] = order
    return chains
