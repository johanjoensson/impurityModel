r"""The coefficient tensors of an operator, and the one-body symmetry algebra.

:func:`extract_tensors` and :func:`tensors_to_operator` go from a ``ManyBodyOperator`` to its one- and
two-body coefficients and back. :func:`discover_one_body_symmetries` finds the one-body symmetries of a
one-body Hamiltonian (the null space of :math:`[h, O] = 0`), and :func:`component_symmetry_reduction` uses
them to solve only the independent components of a set of transition operators.

**Scope and limitations.**

- Only **one-body** symmetry generators are found here. ``S^2`` and the other
  Casimirs are two-body and do not appear in the one-body null space; they are
  constructed separately (see ``observables.make_spin_operators`` / ``casimir_operator``).
- The method finds only **unitary** symmetries. **Anti-unitary symmetries (time
  reversal / Kramers degeneracy) are not detectable** by ``[H, O] = 0`` over the
  complex field. ``H`` is genuinely complex in this code (spin-orbit coupling), so
  this is a real gap, not a theoretical aside -- report it wherever discovered
  symmetries are surfaced.

Conserved charges, occupation restrictions and block structures are in
:mod:`impurityModel.ed.symmetries`.
"""

from collections import namedtuple

import numpy as np

from impurityModel.ed.ManyBodyUtils import ManyBodyOperator


def extract_tensors(op, n_orb=None, two_body=True):
    r"""Extract the one- and two-body coefficient tensors of a ``ManyBodyOperator``.

    The operator is assumed purely 0-, 1- and 2-body and number-conserving, with
    terms in normal order. With the codebase convention
    (``symmetries.get_2_body_operator``) a stored term is

    - constant: ``()``  ->  ``const``
    - one-body: ``((i,'c'),(j,'a'))``  ->  :math:`h_{ij}` (coeff of
      :math:`c^\dagger_i c_j`)
    - two-body: ``((i,'c'),(j,'c'),(l,'a'),(k,'a'))``  ->  :math:`V_{ijkl}` (coeff of
      :math:`c^\dagger_i c^\dagger_j c_l c_k`)

    Parameters
    ----------
    op : ManyBodyOperator or dict
        The operator (or its term dict).
    n_orb : int, optional
        Number of spin-orbitals. If ``None``, inferred as ``max index + 1``.
    two_body : bool, default True
        If ``False``, skip building the two-body tensor and return ``V=None`` (two-body terms are
        still validated but not stored). The dense ``V`` is ``O(n_orb^4)`` memory -- e.g. 2.7 GB
        for a 114-orbital chain -- so allocating it just to read ``h`` OOMs under MPI when every
        rank builds it. The many callers that need only ``h`` should pass ``two_body=False``.

    Returns
    -------
    h : np.ndarray, shape (n_orb, n_orb)
        One-body coefficient matrix.
    V : np.ndarray, shape (n_orb, n_orb, n_orb, n_orb), or None
        Two-body coefficient tensor, :math:`V_{ijkl}` = coeff of
        :math:`c^\dagger_i c^\dagger_j c_l c_k`; ``None`` when ``two_body=False``.
    const : complex
        Coefficient of the identity (energy shift).

    Raises
    ------
    ValueError
        If any term is not 0/1/2-body number-conserving (e.g. a 3-body term, or a
        non-number-conserving term such as a bare ``c``/``a``).
    """
    terms = op.to_dict() if hasattr(op, "to_dict") else dict(op)
    if n_orb is None:
        n_orb = 1 + max((idx for factors in terms for (idx, _) in factors), default=-1)

    h = np.zeros((n_orb, n_orb), dtype=complex)
    V = np.zeros((n_orb, n_orb, n_orb, n_orb), dtype=complex) if two_body else None
    const = 0.0 + 0.0j

    for factors, amp in terms.items():
        ladder = tuple(c for (_, c) in factors)
        idx = [i for (i, _) in factors]
        if ladder == ():
            const += amp
        elif ladder == ("c", "a"):
            h[idx[0], idx[1]] += amp
        elif ladder == ("c", "c", "a", "a"):
            if two_body:
                i, j, l, k = idx  # term is c†_i c†_j c_l c_k
                V[i, j, k, l] += amp
        else:
            raise ValueError(
                f"Operator term {factors} is not a 0/1/2-body number-conserving term "
                f"(ladder pattern {ladder}); symmetry discovery supports only 1- and "
                f"2-body operators."
            )
    return h, V, const


def tensors_to_operator(h, V=None, const=0.0, tol=0.0):
    r"""Inverse of :func:`extract_tensors`: build a ``ManyBodyOperator`` from tensors.

    Parameters
    ----------
    h : np.ndarray, shape (n_orb, n_orb)
        One-body coefficients :math:`h_{ij}` (coeff of :math:`c^\dagger_i c_j`).
    V : np.ndarray, shape (n_orb,)*4, optional
        Two-body coefficients :math:`V_{ijkl}` (coeff of
        :math:`c^\dagger_i c^\dagger_j c_l c_k`).
    const : complex, optional
        Identity coefficient.
    tol : float, optional
        Drop coefficients with magnitude ``<= tol`` (default 0: keep exact nonzeros).

    Returns
    -------
    ManyBodyOperator
    """
    d = {}
    n_orb = h.shape[0]
    for i in range(n_orb):
        for j in range(n_orb):
            if abs(h[i, j]) > tol:
                d[((i, "c"), (j, "a"))] = h[i, j]
    if V is not None:
        for i in range(n_orb):
            for j in range(n_orb):
                for k in range(n_orb):
                    for l in range(n_orb):
                        if abs(V[i, j, k, l]) > tol:
                            d[((i, "c"), (j, "c"), (l, "a"), (k, "a"))] = V[i, j, k, l]
    if abs(const) > tol:
        d[()] = const
    return ManyBodyOperator(d)


def rotate_two_body(v_tensor, u):
    r"""Rotate the two-body tensor to a new single-particle basis.

    With the :func:`extract_tensors` convention (:math:`V_{ijkl}` = coeff of
    :math:`c^\dagger_i c^\dagger_j c_l c_k`) and ``c'_a = Σ_i U*_{ia} c_i``,

    .. math:: V'_{ijkl} = \sum_{mnpq} U^*_{mi} U^*_{nj} V_{mnpq} U_{pk} U_{ql}.

    Parameters
    ----------
    v_tensor : np.ndarray, shape (n, n, n, n)
    u : np.ndarray, shape (n, n)

    Returns
    -------
    np.ndarray, shape (n, n, n, n)
    """
    u = np.asarray(u, dtype=complex)
    return np.einsum(
        "mi,nj,mnpq,pk,ql->ijkl",
        u.conj(),
        u.conj(),
        np.asarray(v_tensor, dtype=complex),
        u,
        u,
        optimize=True,
    )


def _commutator_superoperator(h):
    r"""Matrix ``A`` of the linear map ``O -> [h, O]`` acting on ``vec(O)``.

    Uses **column-stacking** ``vec`` (``O.reshape(-1, order='F')``). With that
    convention ``vec(h O) = (I ⊗ h) vec(O)`` and ``vec(O h) = (hᵀ ⊗ I) vec(O)``, so

    .. math:: \mathrm{vec}([h, O]) = (I\otimes h - h^{T}\otimes I)\,\mathrm{vec}(O).

    Reshape any null vector back with the **same** ``order='F'``.
    """
    n = h.shape[0]
    eye = np.eye(n)
    return np.kron(eye, h) - np.kron(h.T, eye)


def discover_one_body_symmetries(h, sigma_cut=None):
    r"""Discover the one-body symmetry algebra ``{O : [h, O] = 0}`` of ``h``.

    Solves the single-particle commutant condition by taking the null space of the
    commutator super-operator (via SVD). Each returned generator is an ``n x n``
    matrix; together they form an orthonormal (Frobenius) basis of the commutant.

    For an SU(2)-symmetric ``h`` the algebra contains **all three** one-body spin
    generators ``S_x, S_y, S_z`` (and ``N``), not just ``S_z``. ``S^2`` is two-body
    and by construction cannot appear here.

    Parameters
    ----------
    h : np.ndarray, shape (n, n)
        The one-body Hamiltonian matrix (e.g. from :func:`extract_tensors`).
    sigma_cut : float, optional
        Singular values ``<= sigma_cut`` are treated as zero (in the null space).
        Default ``||h-superoperator||_2 * n * eps`` — scaled to the problem so it is
        robust to the floating-point null space being only approximate.

    Returns
    -------
    list of np.ndarray
        The generator matrices spanning the commutant.

    Notes
    -----
    Unitary symmetries only: ``[H, O] = 0`` over the complex field does not detect
    anti-unitary (time-reversal / Kramers) symmetries. See the module docstring.

    For Hermitian ``h`` the commutant is computed from the eigendecomposition:
    ``[h, O] = 0`` exactly when ``O`` is block diagonal in ``h``'s eigenbasis, and the
    superoperator's singular values are ``|e_i - e_j|``, so the null space at
    ``sigma_cut`` is spanned by the matrix units ``u_i u_j^\dagger`` of eigenvectors
    whose eigenvalues agree within ``sigma_cut``. This is ``O(n^3)`` time and
    ``O(n^2)`` working memory; the dense ``n^2 x n^2`` superoperator SVD it replaces
    is ``O(n^6)`` / ``O(n^4)`` and OOM-killed real workloads already at ``n = 112``
    (12544 x 12544 complex ~ 2.4 GiB before LAPACK workspace). Non-Hermitian input
    falls back to the dense superoperator path.
    """
    h = np.asarray(h, dtype=complex)
    n = h.shape[0]
    norm_h = np.linalg.norm(h)
    if np.linalg.norm(h - h.conj().T) > max(norm_h, 1.0) * n * np.finfo(float).eps:
        a_matrix = _commutator_superoperator(h)
        _, s, vh = np.linalg.svd(a_matrix)
        norm_a = s[0] if s.size else 0.0
        if sigma_cut is None:
            sigma_cut = max(norm_a, 1.0) * n * np.finfo(float).eps
        null_mask = s <= sigma_cut
        null_vecs = vh.conj().T[:, null_mask]  # columns = vec(O), orthonormal
        return [null_vecs[:, a].reshape(n, n, order="F") for a in range(null_vecs.shape[1])]

    es, u = np.linalg.eigh(h)
    if sigma_cut is None:
        # Same scale as the superoperator path: ||A||_2 = max |e_i - e_j| = the spectral spread.
        spread = float(es[-1] - es[0]) if n else 0.0
        sigma_cut = max(spread, 1.0) * n * np.finfo(float).eps
    generators = []
    start = 0
    for k in range(1, n + 1):
        if k == n or es[k] - es[start] > sigma_cut:
            for a in range(start, k):
                for b in range(start, k):
                    generators.append(np.outer(u[:, a], u[:, b].conj()))
            start = k
    return generators


def is_abelian(generators, tol=1e-9):
    r"""Whether the one-body symmetry algebra is abelian (all commutators vanish).

    A non-abelian algebra (some ``[O_a, O_b] != 0``) is the signature of a non-abelian
    symmetry — e.g. SU(2) spin, whose three one-body generators ``S_x, S_y, S_z`` are all
    in the commutant but do not mutually commute (companion plan
    ``nonabelian_symmetry_casimir.md``, Phase A.1).
    """
    gens = [np.asarray(g, dtype=complex) for g in generators]
    for a in range(len(gens)):
        for b in range(a + 1, len(gens)):
            if np.linalg.norm(gens[a] @ gens[b] - gens[b] @ gens[a]) > tol:
                return False
    return True


def hermitian_algebra_basis(generators, tol=1e-9):
    r"""Return an orthonormal **Hermitian** basis of the algebra spanned by ``generators``.

    The commutant of a Hermitian ``h`` is closed under conjugate-transpose, so it is
    the complexification of a real algebra of Hermitian operators. For each generator
    ``O`` both ``(O+O†)/2`` and ``(O-O†)/(2i)`` are Hermitian and lie in the algebra;
    these are orthonormalised (real Gram-Schmidt under the Frobenius inner product
    ``Re Tr(A†B)``) so every returned matrix stays Hermitian.
    """
    candidates = []
    for gen_raw in generators:
        gen = np.asarray(gen_raw, dtype=complex)
        candidates.append(0.5 * (gen + gen.conj().T))
        candidates.append(0.5j * (gen.conj().T - gen))
    basis = []
    for mat in candidates:
        residual = mat.copy()
        for b in basis:
            residual = residual - np.real(np.vdot(b, residual)) * b
        norm = np.sqrt(np.real(np.vdot(residual, residual)))
        if norm > tol:
            basis.append(residual / norm)
    return basis


def joint_diagonalize(commuting_ops, seed=0):
    r"""Simultaneously diagonalise a set of mutually-commuting Hermitian operators.

    Forms a random real combination ``M = Σ rₖ Oₖ``; for generic ``rₖ`` its spectrum
    is non-degenerate, so its eigenvectors diagonalise **all** the ``Oₖ`` at once —
    robust even when an individual ``Oₖ`` has a degenerate spectrum (where the naive
    "diagonalise ``O₁`` then ``O₂`` in its eigenspaces" approach is ambiguous).

    Parameters
    ----------
    commuting_ops : sequence of np.ndarray
        Mutually-commuting Hermitian matrices.
    seed : int, optional
        Seed for the random combination.

    Returns
    -------
    U : np.ndarray
        Unitary whose columns are the common eigenvectors (the single-particle
        transformation).
    diagonals : list of np.ndarray
        For each operator, its real eigenvalues ordered along ``U`` (``diag(U† Oₖ U)``).
    """
    ops = [np.asarray(o, dtype=complex) for o in commuting_ops]
    rng = np.random.default_rng(seed)
    combo = sum(rng.standard_normal() * o for o in ops)
    combo = 0.5 * (combo + combo.conj().T)
    _, u = np.linalg.eigh(combo)
    diagonals = [np.real(np.diag(u.conj().T @ o @ u)) for o in ops]
    return u, diagonals


# Result of :func:`component_symmetry_reduction`.
#
# ``Q`` : (m, m) unitary; column ``a`` is a symmetry-adapted component ``T'_a = sum_alpha
#         Q[alpha, a] T_alpha`` expressed in the original Cartesian component basis.
# ``representatives`` : column indices of ``Q`` that must actually be computed (one per
#         symmetry-equivalence group).
# ``group_of_column`` : length ``m``; ``group_of_column[a]`` is the index *into*
#         ``representatives`` of the representative for column ``a``.
# ``diagonalizable`` : if True, ``chi' = Q^dagger chi Q`` is diagonal with equal entries
#         within each group, so the full spectral tensor is rebuilt from the representative
#         diagonals via ``Q``. If False (no closing continuous symmetry, or a non-abelian
#         commutant), the caller falls back to the full ``m x m`` tensor (``Q`` is the
#         identity, every column is its own representative) -- always correct, just no dedup.
ComponentReduction = namedtuple("ComponentReduction", ["Q", "representatives", "group_of_column", "diagonalizable"])


def _matrix_commutant(mats, tol=None):
    r"""Orthonormal (Frobenius) basis of ``{X : [X, M] = 0 for all M in mats}``.

    Uses column-stacking ``vec``: ``vec(X M) = (M^T (x) I) vec(X)`` and
    ``vec(M X) = (I (x) M) vec(X)``, so ``vec([X, M]) = (M^T (x) I - I (x) M) vec(X)``.
    The joint null space over all ``M`` is the commutant. Returns the null-space matrices
    (generally not Hermitian; Hermitianise separately if needed).
    """
    mats = [np.asarray(m, dtype=complex) for m in mats]
    if not mats:
        return []
    n = mats[0].shape[0]
    eye = np.eye(n)
    rows = [np.kron(m.T, eye) - np.kron(eye, m) for m in mats]
    system = np.vstack(rows)
    # `system` is (len(mats) n^2, n^2): the full form would ask LAPACK for a (len(mats) n^2)^2 array of left
    # singular vectors that nothing below reads. `vh` is (n^2, n^2) either way.
    _, s, vh = np.linalg.svd(system, full_matrices=False)
    norm = s[0] if s.size else 0.0
    if tol is None:
        tol = max(norm, 1.0) * n * np.finfo(float).eps
    null = vh.conj().T[:, [i for i in range(vh.shape[0]) if i >= len(s) or s[i] <= tol]]
    return [null[:, a].reshape(n, n, order="F") for a in range(null.shape[1])]


# Row-block budget for the residual block of :func:`_residual_r_factor`. The block is streamed,
# so this bounds the transient rather than the total: the full block is (m n_orb^2, n_gen) and
# was measured at 443.6 MiB (n_orb=151, n_gen=425) on an FCC-Ni archive geometry, with a peak of
# 1800 MiB once LAPACK's never-read left-singular block is included.
#
# The transient runs ~5.7x this budget, because `vstack` copies the block next to the carried
# factor and `np.linalg.qr` copies again internally. Swept at n_orb=151, n_gen=425 (transient /
# wall time): 64 MiB -> 295.5 MiB / 3.31 s, 32 -> 193.1 / 3.26, 16 -> 91.5 / 3.52,
# 8 -> 52.2 / 4.95, 4 -> 32.7 / 8.06. The knee is at 16: below it the per-block O(n_gen^3)
# re-triangularisation starts to dominate, above it the transient grows for nothing. Every
# budget gave a bit-identical leading singular value to 12 digits.
_RESIDUAL_BLOCK_BYTES = 16 * 2**20


def _residual_r_factor(Ts, gens, q_t, n_orb):
    r"""Triangular factor ``R`` of the "leaves-the-span" residual block, without forming it.

    The residual block ``B`` has one column per generator ``C_k`` and one row per
    ``(component, matrix entry)`` pair::

        B[(alpha, i, j), k] = ([C_k, T_alpha] - P [C_k, T_alpha])[i, j]

    where ``P = q_t q_t^dagger`` projects onto ``span(T)``. Only the null space of ``B`` is
    ever used, and ``B = QR`` with orthonormal ``Q`` gives ``B^dagger B = R^dagger R`` -- so
    ``R`` carries the same singular values and right singular vectors. ``R`` is
    ``(n_gen, n_gen)``; ``B`` is ``(m n_orb^2, n_gen)`` and is **never materialised**, which is
    the point: it is ``O(n_orb^3)``, replicated on every rank, and live on the default XAS path.

    Two passes, because a row block needs every column but the projection needs whole columns:

    1. The projection coefficients ``q_t^dagger vec([C_k, T])``, via the trace identity
       ``<q_j, [C, T]> = tr(Q_j^dagger [C, T]) = tr([T, Q_j^dagger] C)``. The bracket
       ``[T, Q_j^dagger]`` does not depend on ``k``, so each coefficient costs one ``O(n^2)``
       contraction instead of an ``O(n^3)`` commutator.
    2. Row blocks of ``B``, generated from the same dense generators and reduced into ``R`` by
       stacking onto the running factor and re-triangularising.

    Parameters
    ----------
    Ts : list of np.ndarray
        The component matrices, each ``(n_orb, n_orb)``.
    gens : list of np.ndarray
        The commutant generators ``C_k``, each ``(n_orb, n_orb)``.
    q_t : np.ndarray, shape (n_orb**2, r)
        Orthonormal basis of ``span(T)``, columns matching ``T.reshape(-1)`` (C order).
    n_orb : int
        Number of spin-orbitals.

    Returns
    -------
    np.ndarray
        ``R``, shape ``(min(m n_orb^2, n_gen), n_gen)``.

    Notes
    -----
    The residual values differ from a directly-formed ``B`` in the last bits (the projection
    coefficients take a different summation order), and the null-space basis ``R`` yields is a
    different -- equally valid -- basis of the same subspace. Everything downstream depends on
    that subspace, not on the basis: see :func:`component_symmetry_reduction`.
    """
    n_gen = len(gens)
    n_q = q_t.shape[1]

    # Pass 1: projection coefficients, without ever forming a commutator.
    coeffs = np.empty((len(Ts), n_q, n_gen), dtype=complex)
    for a, T in enumerate(Ts):
        for j in range(n_q):
            q_j_dag = q_t[:, j].reshape(n_orb, n_orb).conj().T
            bracket = (T @ q_j_dag - q_j_dag @ T).T.reshape(-1)  # tr(X C) = X.T.ravel() . C.ravel()
            for k, c in enumerate(gens):
                coeffs[a, j, k] = bracket @ c.reshape(-1)

    # Pass 2: stream row blocks of B into R. Chunk over the row index i of the (i, j) entry, so
    # a chunk is a contiguous slice of both the flattened matrix and q_t's rows.
    rows_per_i = n_orb
    chunk_i = max(1, int(_RESIDUAL_BLOCK_BYTES // (16 * rows_per_i * max(n_gen, 1))))
    r_factor = np.zeros((0, n_gen), dtype=complex)
    for a, T in enumerate(Ts):
        for i0 in range(0, n_orb, chunk_i):
            i1 = min(i0 + chunk_i, n_orb)
            block = np.empty(((i1 - i0) * n_orb, n_gen), dtype=complex)
            for k, c in enumerate(gens):
                block[:, k] = (c[i0:i1] @ T - T[i0:i1] @ c).reshape(-1)
            block -= q_t[i0 * rows_per_i : i1 * rows_per_i, :] @ coeffs[a]
            r_factor = np.linalg.qr(np.vstack((r_factor, block)), mode="r")
            del block
    assert r_factor.shape[1] == n_gen, f"R has {r_factor.shape[1]} columns, expected {n_gen}"
    return r_factor


def component_symmetry_reduction(component_ops, h_onebody, n_orb=None, tol=1e-8):
    r"""Point-group dedup of a set of one-body *component* transition operators.

    A dipole (or other one-body) transition tensor
    :math:`\chi_{\alpha\beta}(\omega) = \langle g| T_\alpha^\dagger (\omega - H)^{-1}
    T_\beta |g\rangle` is invariant under any continuous single-particle symmetry ``G`` of
    ``h`` (``[h, G] = 0``): if ``G`` maps the component span onto itself,
    :math:`[G, T_\alpha] = \sum_\beta M_{\beta\alpha} T_\beta`, then :math:`\chi` commutes
    with the representation ``{M}`` on component space. When that representation is
    multiplicity-free (commutant abelian) a common eigenbasis ``Q`` of the commutant makes
    :math:`\chi' = Q^\dagger \chi Q` diagonal with **equal** entries within each
    symmetry-equivalence group -- so only one representative component per group needs a
    Lanczos run and the whole tensor is rebuilt from ``Q``.

    Only **continuous** (Lie-algebra) symmetries are detected (via
    :func:`discover_one_body_symmetries`): a fully rotational ``h`` collapses the three
    Cartesian dipoles to a single representative. Lower continuous symmetry (e.g. axial
    ``L_z``) still block-diagonalises the tensor -- ``chi`` comes back diagonal in ``Q`` --
    but does not by itself equate the two in-plane components (``chi_{+} = chi_{-}`` needs a
    reflection / time reversal, which ``[h, G] = 0`` cannot see), so no columns are dropped.
    A purely **discrete** point group (e.g. a cubic crystal field) or no symmetry falls back
    to the identity reduction and the full ``m x m`` tensor -- always correct, just no dedup.

    Parameters
    ----------
    component_ops : sequence of ManyBodyOperator or dict
        The one-body component operators (e.g. the three Cartesian dipole operators).
    h_onebody : np.ndarray, shape (n_orb, n_orb)
        One-body Hamiltonian matrix whose symmetries are used (from :func:`extract_tensors`).
    n_orb : int, optional
        Number of spin-orbitals; inferred from the operators/matrix if ``None``.
    tol : float, optional
        Closure / commutant residual tolerance.

    Returns
    -------
    ComponentReduction
    """
    if n_orb is None:
        n_orb = np.asarray(h_onebody).shape[0]
    m = len(component_ops)
    Ts = [extract_tensors(op, n_orb=n_orb, two_body=False)[0] for op in component_ops]
    identity = ComponentReduction(np.eye(m, dtype=complex), list(range(m)), list(range(m)), m <= 1)
    if m <= 1:
        return identity

    # Component matrices, vectorised, as the least-squares span for the closure test.
    tvec = np.array([T.reshape(-1) for T in Ts]).T  # (n^2, m)
    q_t, _ = np.linalg.qr(tvec)  # orthonormal basis of span(T); projector P = q_t q_t^dagger
    generators = discover_one_body_symmetries(np.asarray(h_onebody, dtype=complex))
    if not generators:
        return identity

    # The commutant basis from discovery is arbitrary: the generators that *close* on the
    # component span (``[G, T_alpha] in span(T)``) are linear combinations ``G = sum_k x_k C_k``.
    # Solve for that closing subalgebra as the null space of the "leaves-the-span" residual,
    # then represent each closing generator on the component span as an m x m matrix M.
    gens = [np.asarray(g, dtype=complex) for g in generators]
    r_triangular = _residual_r_factor(Ts, gens, q_t, n_orb)
    # The null space of the residual block B is the null space of its R factor: B = QR with Q
    # orthonormal gives B^dagger B = R^dagger R, so R has the same singular values and the same
    # right singular vectors. R is (n_gen, n_gen) instead of (m n^2, n_gen), and
    # :func:`_residual_r_factor` never holds more than one row block of B at a time.
    _, s_b, vh_b = np.linalg.svd(r_triangular, full_matrices=r_triangular.shape[1] > r_triangular.shape[0])
    scale = s_b[0] if s_b.size else 0.0
    # The row count is B's, not R's: it scales the tolerance to the size of the problem that was
    # actually solved, and R has only n_gen rows. `m * n_orb * n_orb` reconstructs that count
    # rather than reading it off the block, so it relies on an invariant worth stating: `m` is
    # `len(component_ops)` == `len(Ts)`, and every `T` is `(n_orb, n_orb)` because `Ts` comes
    # from `extract_tensors(..., n_orb=n_orb)`. Under that, this is exactly the number of rows
    # `_residual_r_factor` streamed. Do not "simplify" it to `r_triangular.shape[0]`.
    cut = max(scale, 1.0) * (m * n_orb * n_orb) * np.finfo(float).eps
    null_coeffs = [vh_b[i].conj() for i in range(vh_b.shape[0]) if i >= len(s_b) or s_b[i] <= cut]

    reps = []
    for x in null_coeffs:
        g = sum(x[k] * gens[k] for k in range(len(gens)))
        M = np.zeros((m, m), dtype=complex)
        for a, T in enumerate(Ts):
            coeff, *_ = np.linalg.lstsq(tvec, (g @ T - T @ g).reshape(-1), rcond=None)
            M[:, a] = coeff
        if np.linalg.norm(M) > tol:
            reps.append(M)

    if not reps:
        return identity  # no continuous symmetry acts non-trivially -> full tensor

    # chi commutes with the representation; work with the commutant of {M, M^dagger} so it is
    # closed under adjoint, then take its Hermitian basis.
    commutant = _matrix_commutant([r for M in reps for r in (M, M.conj().T)], tol=tol)
    herm = hermitian_algebra_basis(commutant, tol=tol)
    if not herm or not is_abelian(herm, tol=tol):
        return identity  # multiplicity > 1 (non-abelian commutant): keep the full tensor

    # Common eigenbasis of the abelian commutant; group columns by identical eigenvalue
    # signature (same "character" -> chi forced equal on them).
    Q, diagonals = joint_diagonalize(herm)
    signatures = np.round(np.array(diagonals).T / max(tol, 1e-12)).astype(np.int64)  # (m, len(herm))
    group_of_column = [0] * m
    representatives = []
    seen = {}
    for a in range(m):
        key = tuple(signatures[a])
        if key not in seen:
            seen[key] = len(representatives)
            representatives.append(a)
        group_of_column[a] = seen[key]
    return ComponentReduction(Q, representatives, group_of_column, True)
