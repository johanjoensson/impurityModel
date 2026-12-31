# ===========================================================================
# Many-body operator
# ===========================================================================
# ManyBodyOperator wraps the C++ operator (ManyBodyOperator.pxd), with the tuple<->int
# process conversions (processes_to_ints / ints_to_processes) and applyOp. The matvec hot
# path (ManyBodyOperator::apply, optionally threaded via -DPARALLEL) lives in the C++ layer.

cdef ManyBodyOperator_cpp.value_type.first_type processes_to_ints(tuple[tuple[int, str]] processes):
    cdef tuple[int, str] process
    cdef ManyBodyOperator_cpp.key_type ints
    ints.reserve(len(processes))
    for process in processes[::-1]:
        if process[1] == 'a':
            ints.push_back(-process[0] -1)
        else:
            ints.push_back(process[0])
    return ints

cdef tuple[tuple[int, str]] ints_to_processes(ManyBodyOperator_cpp.value_type.first_type& ints):
    cdef  list[tuple[int, str]] processes = []
    cdef ManyBodyOperator_cpp.value_type.first_type.value_type i
    for i in ints:
        if i < 0:
            processes.append((-i-1, 'a'))
        else:
            processes.append((i, 'c'))
    return  tuple(processes[::-1])

cdef class OccupationWindow:
    """Which determinants a calculation admits: every condition must hold. It never changes once made.

    Parameters
    ----------
    restrictions : dict, optional
        ``{frozenset of orbitals: (min, max)}``: the occupation of those orbitals lies in ``[min, max]``.
    weighted_restrictions : list, optional
        ``[({orbital: integer weight}, (q_min, q_max)), ...]``: ``q_min <= sum_i weights[i] * n_i <= q_max``, e.g.
        ``S_z = sum +-1 n_i`` or ``L_z = sum m_l n_i`` scaled to integers.

    Both are kept as they were given, ``None`` included: no condition of that kind. Two windows are equal when their
    conditions are.
    """

    cdef WindowPtr p
    cdef readonly object restrictions
    cdef readonly object weighted_restrictions

    def __cinit__(self, restrictions=None, weighted_restrictions=None):
        cdef vector[pair[vector[pair[long, vector[size_t]]], pair[long, long]]] forms
        cdef vector[pair[long, vector[size_t]]] groups
        cdef long w
        self.restrictions = None if restrictions is None else dict(restrictions)
        self.weighted_restrictions = None if weighted_restrictions is None else list(weighted_restrictions)
        for orbitals, bounds in (self.restrictions or {}).items():
            if len(orbitals) == 0:
                continue
            groups.clear()
            groups.push_back(pair[long, vector[size_t]](1, sorted(orbitals)))
            forms.push_back(
                pair[vector[pair[long, vector[size_t]]], pair[long, long]](
                    groups, pair[long, long](<long>bounds[0], <long>bounds[1])
                )
            )
        for entry in self.weighted_restrictions or []:
            if len(entry) != 2:
                raise ValueError("a weighted restriction with an admission tail is not supported by the operator yet")
            weights, bounds = entry
            by_weight = {}
            for orb, weight in weights.items():
                by_weight.setdefault(int(weight), []).append(int(orb))
            groups.clear()
            for w, orbs in by_weight.items():
                if w != 0:
                    groups.push_back(pair[long, vector[size_t]](w, sorted(orbs)))
            forms.push_back(
                pair[vector[pair[long, vector[size_t]]], pair[long, long]](
                    groups, pair[long, long](<long>bounds[0], <long>bounds[1])
                )
            )
        with nogil:
            self.p = make_window(forms)

    def with_weighted(self, weighted_restrictions):
        """This window with these weighted conditions in place of its own."""
        return OccupationWindow(self.restrictions, weighted_restrictions)

    def __eq__(self, other):
        return isinstance(other, OccupationWindow) and (self.restrictions, self.weighted_restrictions) == (
            other.restrictions, other.weighted_restrictions
        )

    def __reduce__(self):
        return (OccupationWindow, (self.restrictions, self.weighted_restrictions))

    def __repr__(self):
        return f"OccupationWindow({self.restrictions!r}, {self.weighted_restrictions!r})"


cdef WindowPtr _window_ptr(OccupationWindow window):
    cdef WindowPtr p
    if window is not None:
        p = window.p
    return p


cdef class KeyFilter:
    """Bloom filter over determinant keys, for :meth:`ManyBodyOperator.apply_block`'s ``keep``.

    No false negatives; at the default size (8-16 bits per key, three probes) up to ~3% false
    positives. The hash depends only on the key chunks, so a filter filled on every rank with that
    rank's rows and OR-reduced over :meth:`words` (``comm.Allreduce(MPI.IN_PLACE, f.words(),
    op=MPI.BOR)``) answers for the whole distributed support -- what an apply needs, because the
    determinants it generates are mostly owned by other ranks.
    """

    cdef KeyBloom_cpp* f

    def __cinit__(self, size_t n_keys, size_t bits_per_key=8):
        """Sized for ``n_keys`` keys (the global count when it will be OR-reduced: every rank must
        pass the same value), rounded up to a power of two of at least ``bits_per_key`` bits each."""
        cdef unsigned log2_bits = 6
        cdef size_t want = max(n_keys, 1) * max(bits_per_key, 1)
        while (<size_t>1 << log2_bits) < want:
            log2_bits += 1
        self.f = new KeyBloom_cpp(log2_bits)

    def __dealloc__(self):
        del self.f

    def add(self, ManyBodyState block):
        """Insert every determinant of ``block`` (amplitudes are ignored). Rank-local."""
        with nogil:
            self.f.insert_keys(block.b)

    def words(self):
        """The filter's bit words as a writable ``uint64`` array over its own storage (for the
        OR-reduction). Valid while this filter is alive."""
        cdef size_t n = self.f.n_words()
        cdef uint64_t[::1] view = <uint64_t[:n]> self.f.words()
        return np.asarray(view)

    def __len__(self):
        return 64 * self.f.n_words()


cdef class ManyBodyOperator:
    """
    Cython wrapper class for C++ ManyBodyOperator.

    Represents a quantum many-body operator composed of creation
    and annihilation process sequences with corresponding amplitudes. A term is keyed
    by its process tuple in product (left-to-right) order, e.g.
    ``((i, 'c'), (j, 'a'))`` for :math:`c^\\dagger_i c_j`; the empty tuple ``()`` keys
    the constant (identity) term.

    Stored terms are kept in **canonical normal order**: creations before
    annihilations, each group ascending in orbital, Pauli-vanishing terms dropped and
    terms equal up to ordering merged. Constructors and all algebra maintain this, so
    ``to_dict()`` reports the canonical form rather than the terms as they were
    written -- e.g. ``{((0, 'a'), (0, 'c')): 1}`` reads back as
    ``{(): 1, ((0, 'c'), (0, 'a')): -1}``, the same operator. Only ``__setitem__`` can
    break the invariant; see :meth:`canonicalize`.

    An operator knows no occupation limits. Whoever applies it says with ``window`` which
    determinants may come out (an :class:`OccupationWindow`; ``None``: all of them).
    """
    # Opt out of numpy's ufunc dispatch. Without this a numpy scalar on the left of a
    # mixed expression (`np.complex128(z) - hOp`, which is what a frequency taken from a
    # mesh actually is) tries to broadcast the operator as an array element and raises
    # _UFuncNoLoopError instead of deferring; setting it to None is numpy's documented
    # way to make it return NotImplemented so __rsub__/__radd__/__rmul__ run.
    __array_ufunc__ = None

    cdef ManyBodyOperator_cpp o

    def __cinit__(self, dict[tuple[tuple[int, str]], complex_cpp] op=None):
        if op is None:
            op = {}
        cdef ManyBodyOperator_cpp.mapped_type amp
        cdef tuple[int, str] processes
        cdef vector[ManyBodyOperator_cpp.value_type] new_ops
        for processes, amp in op.items():
            new_ops.emplace_back(processes_to_ints(processes), amp)

        with nogil:
            self.o = ManyBodyOperator_cpp(new_ops)

    def __reduce__(self):
        return (self.__class__, (self.to_dict(), ))

    def __repr__(self):
        cdef ManyBodyOperator_cpp.value_type p
        return "ManyBodyOperator({" + ", ".join([f"{ints_to_processes(p.first)}: {p.second}" for p in self.o]) + "})"

    def __eq__(self, ManyBodyOperator other):
        return self.o == other.o

    def __getitem__(self, tuple[tuple[int, str]] key):
        return self.o[processes_to_ints(key)]

    def __setitem__(self, tuple[tuple[int, str]]key, ManyBodyOperator_cpp.mapped_type value):
        self.o[processes_to_ints(key)] = value

    @staticmethod
    def identity(scale=1.0) -> ManyBodyOperator:
        """
        Return ``scale`` times the identity operator.

        The identity is the single empty-string term ``{(): scale}``; note that a
        default-constructed ``ManyBodyOperator()`` is the *zero* operator, not this.
        """
        cdef ManyBodyOperator res = ManyBodyOperator()
        cdef ManyBodyOperator_cpp.mapped_type s = scale
        with nogil:
            res.o.set_constant(s)
        return res

    @property
    def constant(self) -> complex:
        """
        Coefficient of the identity: the amplitude of the empty term ``()``.

        Writable. Setting it to zero removes the term.
        """
        return self.o.constant()

    @constant.setter
    def constant(self, ManyBodyOperator_cpp.mapped_type value):
        with nogil:
            self.o.set_constant(value)

    def __add__(self, other) -> ManyBodyOperator:
        cdef ManyBodyOperator res = ManyBodyOperator()
        cdef ManyBodyOperator rhs
        cdef ManyBodyOperator_cpp.mapped_type s
        if isinstance(other, ManyBodyOperator):
            rhs = <ManyBodyOperator>other
            with nogil:
                res.o = self.o + rhs.o
        else:
            s = other
            with nogil:
                res.o = self.o + s
        return res

    def __radd__(self, other) -> ManyBodyOperator:
        return self.__add__(other)

    def __iadd__(self, other) -> ManyBodyOperator:
        cdef ManyBodyOperator rhs
        cdef ManyBodyOperator_cpp.mapped_type s
        if isinstance(other, ManyBodyOperator):
            rhs = <ManyBodyOperator>other
            with nogil:
                self.o = self.o + rhs.o
        else:
            s = other
            with nogil:
                self.o = self.o + s
        return self

    def __sub__(self, other) -> ManyBodyOperator:
        cdef ManyBodyOperator res = ManyBodyOperator()
        cdef ManyBodyOperator rhs
        cdef ManyBodyOperator_cpp.mapped_type s
        if isinstance(other, ManyBodyOperator):
            rhs = <ManyBodyOperator>other
            with nogil:
                res.o = self.o - rhs.o
        else:
            s = other
            with nogil:
                res.o = self.o - s
        return res

    def __rsub__(self, other) -> ManyBodyOperator:
        """``scalar - op``, i.e. ``scalar*I - op`` (used for resolvents ``z - H``)."""
        cdef ManyBodyOperator res = ManyBodyOperator()
        cdef ManyBodyOperator_cpp.mapped_type s = other
        with nogil:
            res.o = s - self.o
        return res

    def __isub__(self, other) -> ManyBodyOperator:
        cdef ManyBodyOperator rhs
        cdef ManyBodyOperator_cpp.mapped_type s
        if isinstance(other, ManyBodyOperator):
            rhs = <ManyBodyOperator>other
            with nogil:
                self.o = self.o - rhs.o
        else:
            s = other
            with nogil:
                self.o = self.o - s
        return self

    def __neg__(self) -> ManyBodyOperator:
        res = ManyBodyOperator()
        with nogil:
            res.o = -self.o
        return res

    def __mul__(self, other) -> ManyBodyOperator:
        """
        Scale by a scalar, or compose with another operator.

        ``A * B`` is composition: ``(A * B)(psi) == A(B(psi))``. The result is
        canonicalized, so terms that cancel do cancel. Cost is ``len(A) * len(B)`` term
        pairs *before* that cancellation, so compose small operators -- squaring a full
        Hamiltonian is not tractable. ``A @ B`` is a synonym.
        """
        cdef ManyBodyOperator res = ManyBodyOperator()
        cdef ManyBodyOperator rhs
        cdef ManyBodyOperator_cpp.mapped_type s
        if isinstance(other, ManyBodyOperator):
            rhs = <ManyBodyOperator>other
            with nogil:
                res.o = self.o * rhs.o
        else:
            s = other
            with nogil:
                res.o = self.o * s
        return res

    def __matmul__(self, other) -> ManyBodyOperator:
        """Operator composition; a synonym for ``*`` between two operators."""
        return self.__mul__(other)

    def __imul__(self, other) -> ManyBodyOperator:
        cdef ManyBodyOperator rhs
        cdef ManyBodyOperator_cpp.mapped_type s
        if isinstance(other, ManyBodyOperator):
            rhs = <ManyBodyOperator>other
            with nogil:
                self.o = self.o * rhs.o
        else:
            s = other
            with nogil:
                self.o = self.o * s
        return self

    def __rmul__(self, ManyBodyOperator_cpp.mapped_type s) -> ManyBodyOperator:
        return self * s

    def __pow__(self, int n, mod=None) -> ManyBodyOperator:
        """``op ** n``: the n-fold composition. ``n == 0`` gives the identity."""
        if mod is not None:
            raise TypeError("ManyBodyOperator does not support modular exponentiation")
        if n < 0:
            raise ValueError("ManyBodyOperator cannot be raised to a negative power (no inverse)")
        cdef ManyBodyOperator res = ManyBodyOperator()
        cdef unsigned int k = n
        with nogil:
            res.o = self.o.power(k)
        return res

    def __truediv__(self, ManyBodyOperator_cpp.mapped_type s) -> ManyBodyOperator:
        res = ManyBodyOperator()
        with nogil:
            res.o = self.o / s
        return res

    def __itruediv__(self, ManyBodyOperator_cpp.mapped_type s) -> ManyBodyOperator:
        with nogil:
            self.o = self.o / s
        return self

    def __len__(self):
        with nogil:
            res = self.o.size()
        return res

    def size(self):
        """
        Return the number of operator terms.
        """
        return len(self)

    def  __call__(self, psi, double cutoff = 0, OccupationWindow window = None):
        """Apply to a ``ManyBodyState`` (any width -- ``p == 1`` an ordinary block)."""
        return self.apply_block(psi, cutoff, None, window)

    def apply(self, psi, double cutoff=0, OccupationWindow window = None):
        """Same as :meth:`__call__` (this is the ``self.o.apply(...)`` spelling rather
        than ``self.o(...)``; both reach the same C++ ``apply`` -- ``operator()`` is
        defined to forward to it)."""
        return self.apply_block(psi, cutoff, None, window)

    def apply_multi(self, list psis, double cutoff = 0, OccupationWindow window = None) -> list:
        """
        Apply operator to a list of ManyBodyStates.

        Each block may have its own support and width, so this can't share one C++
        batch call across the whole list -- applied one block at a time via
        :meth:`apply_block` instead.
        """
        return [self.apply_block(p, cutoff, None, window) for p in psis]

    def apply_block(
        self, ManyBodyState block, double cutoff = 0, KeyFilter keep = None, OccupationWindow window = None
    ):
        """Apply the operator to a shared-support block of p vectors (Phase 2.2).

        The term loop, fermion sign, restriction checks and the accumulator hash
        operation run once per (determinant, term); the p amplitudes are emitted with
        p multiply-adds — near-flat cost in p vs the linear scaling of applying to p
        independent width-1 blocks (see the p-scaling baseline in the campaign doc).
        Per-column arithmetic is identical to p independent width-1 ``apply`` calls
        (bit-for-bit at ``cutoff=0``). The cutoff keeps whole rows (any column above
        threshold), so the output block retains its shared support.

        ``keep`` (a :class:`KeyFilter`) drops every out-determinant the filter rules out as it
        is generated, as a window would: the rows that are kept are bit-identical to the
        unfiltered apply's, and a false positive only keeps a row the caller does not read.

        ``window`` drops every out-determinant outside it, exactly. The operator remembers what its
        terms do to the last window it saw, so pass the same object again rather than an equal one.
        """
        cdef ManyBodyState res = ManyBodyState()
        cdef KeyBloom_cpp* f = NULL
        cdef WindowPtr w = _window_ptr(window)
        if keep is not None:
            f = keep.f
        with nogil:
            res.b = self.o.apply(block.b, cutoff, f, w)
        return res

    def diagonal(self, ManyBodyState block, OccupationWindow window = None):
        """The diagonal elements ``<D|H|D>`` for every determinant of ``block``, in row order; zero outside ``window``.

        Amplitudes and width are ignored — only the keys are read — so the natural argument is
        whatever block already holds the determinants of interest, with no new state built for
        the purpose. Returns a complex ndarray of length ``len(block)``.

        This is the diagonal half of :meth:`apply_block` with every row-emitting branch removed,
        and it returns bit-identically what reading row ``D`` out of ``apply``-on-``{D: 1}``
        would: a term can map ``D`` to itself only if its created and annihilated multisets
        agree, which makes it diagonal for *every* determinant, so no off-diagonal term ever
        reaches that row.

        Epstein-Nesbet PT2 needs `<D|H|D>` and nothing else, and getting it out of an apply costs
        the entire off-diagonal image — measured at 10 rows built per row read in the CIPSI
        selection round (`doc/plans/dc_smo_memory.md` round 9). This costs O(rows x terms) time
        and O(rows) memory, and — unlike the probe it replaces — it is exact rather than an
        estimate contaminated by candidate-candidate couplings.
        """
        cdef vector[ManyBodyBlockState_cpp.Value] vals
        cdef Py_ssize_t n
        cdef Py_ssize_t i
        cdef WindowPtr w = _window_ptr(window)
        with nogil:
            vals = self.o.diagonal(block.b, w)
        n = <Py_ssize_t>vals.size()
        out = np.empty(n, dtype=complex)
        cdef double complex[::1] ov = out
        with nogil:
            for i in range(n):
                ov[i] = _amp_to_py(vals[i])
        return out

    def erase(self, tuple[tuple[int, str]]key):
        """
        Remove a term from the operator.
        """
        self.o.erase(processes_to_ints(key))

    def __contains__(self, tuple[tuple[int, str]]key):
        cdef ManyBodyOperator_cpp.key_type k = processes_to_ints(key)
        cdef ManyBodyOperator_cpp.iterator it = self.o.find(k)
        return it != self.o.end() and dereference(it).first == k

    def __iter__(self):
        it = self.o.begin()
        while it != self.o.end():
            yield ints_to_processes(dereference(it).first)
            preincrement(it)

    def keys(self):
        """
        Yield all operator terms.
        """
        return (ints_to_processes(p.first) for p in self.o)

    def values(self):
        """
        Yield all operator amplitudes.
        """
        return (p.second for p in self.o)

    def items(self):
        """
        Yield pairs of (operator_term, amplitude).
        """
        return ((ints_to_processes(p.first), p.second) for p in self.o)

    def to_dict(self):
        """
        Convert operator terms to a python dict.
        """
        return dict((ints_to_processes(p.first), p.second) for p in self.o)

    def is_empty(self):
        """
        Returns True if the ManyBodyOperator is empty (contains no processes).
        """
        return self.o.empty()

    def clear(self):
        """
        Clears the operator (removes all processes)
        """
        self.o.clear()

    def commutator(self, ManyBodyOperator other) -> ManyBodyOperator:
        """
        Return the commutator ``[self, other] = self*other - other*self``.

        Term pairs acting on disjoint orbitals are skipped without being formed --
        exactly, not within a tolerance: two strings on disjoint orbitals satisfy
        ``a b = (-1)^(len_a * len_b) b a``, so the pair cancels unless both strings have
        odd length. That is what makes ``H.commutator(c_i)`` cost a pass over the terms
        touching orbital ``i`` rather than ``len(H)`` products.
        """
        cdef ManyBodyOperator res = ManyBodyOperator()
        with nogil:
            res.o = commutator_cpp(self.o, other.o)
        return res

    def anticommutator(self, ManyBodyOperator other) -> ManyBodyOperator:
        """
        Return the anticommutator ``{self, other} = self*other + other*self``.

        Same disjoint-support skip as :meth:`commutator`, with the opposite parity rule:
        a disjoint pair cancels exactly when both strings have odd length (which is why
        ``{c_i, c_j} == 0`` for ``i != j`` costs nothing to discover).
        """
        cdef ManyBodyOperator res = ManyBodyOperator()
        with nogil:
            res.o = anticommutator_cpp(self.o, other.o)
        return res

    def adjoint(self) -> ManyBodyOperator:
        """
        Return the Hermitian adjoint ``self^dagger``.

        Each operator string is reversed and each factor exchanged between creation and
        annihilation on the same orbital, with the coefficient conjugated. The
        operator-level counterpart of :func:`operator_algebra.daggerOp`, which does the
        same thing on a plain term dict for the Hamiltonian-construction path.
        """
        cdef ManyBodyOperator res = ManyBodyOperator()
        with nogil:
            res.o = self.o.adjoint()
        return res

    def dagger(self) -> ManyBodyOperator:
        """Alias for :meth:`adjoint`."""
        return self.adjoint()

    def is_hermitian(self, double tol=1e-12) -> bool:
        """Whether the operator equals its adjoint to within ``tol``."""
        return self.o.is_hermitian(tol)

    def hermitian_part(self) -> ManyBodyOperator:
        """Return ``(self + self.adjoint()) / 2``."""
        cdef ManyBodyOperator res = ManyBodyOperator()
        with nogil:
            res.o = self.o.hermitian_part()
        return res

    def orbitals(self) -> tuple:
        """Sorted spin-orbital indices this operator acts on."""
        return tuple(self.o.orbitals())

    def body_rank(self) -> int:
        """
        Highest n-body rank present: 0 for a pure constant, 1 for a one-body operator,
        2 for a Coulomb term. Computed as ``ceil(len / 2)`` over the term strings, so a
        bare ``c_i`` counts as one-body.
        """
        return self.o.body_rank()

    def approx_equal(self, ManyBodyOperator other, double tol=1e-12) -> bool:
        """
        Whether every coefficient agrees with ``other``'s to within ``tol``.

        ``==`` compares complex coefficients exactly, which is rarely what you want
        after a chain of algebra.
        """
        return self.o.approx_equal(other.o, tol)

    def prune(self, double tol):
        """
        Drop every term with ``abs(coefficient) <= tol``, in place.

        Products and commutators canonicalize their result, which already removes terms
        that cancel exactly. ``+`` and ``-`` do not: they merge coefficients but keep the
        key, so ``A - A`` retains its terms with zero amplitude. Prune when that matters.
        """
        with nogil:
            self.o.prune(tol)

    def canonicalize(self):
        """
        Rewrite the stored terms into canonical normal order, in place.

        Only ever needed after mutating the operator through ``__setitem__``, which is
        the one route that can introduce a non-normal-ordered term; every constructor
        and every algebraic operation leaves the operator canonical already.

        Representation change only -- the operator's action on any state is unchanged.
        """
        with nogil:
            self.o.canonicalize()

    def is_canonical(self) -> bool:
        """Whether the stored terms are known to be in canonical normal order."""
        return self.o.is_canonical()

    def set_normal_ordering(self, bint enable):
        """
        Enable/disable build-time normal ordering of the apply() representation.

        Only observable on an operator made non-canonical through ``__setitem__``;
        see :meth:`canonicalize`. Representation change only; the operator's action
        is unchanged. Default enabled.
        """
        self.o.set_normal_ordering(enable)

    def normal_ordering(self) -> bool:
        """Return whether build-time normal ordering is enabled."""
        return self.o.normal_ordering()

    def num_flat_terms(self) -> int:
        """Number of terms in the (possibly normal-ordered) apply() representation."""
        return self.o.num_flat_terms()


def applyOp(ManyBodyOperator op, psi, double cutoff=0, OccupationWindow window=None):
    """
    Apply a ManyBodyOperator to a ManyBodyState (see ManyBodyOperator.__call__).
    """
    return op(psi, cutoff, window)


def commutator(ManyBodyOperator A, ManyBodyOperator B) -> ManyBodyOperator:
    """
    Return ``[A, B] = A*B - B*A``. See :meth:`ManyBodyOperator.commutator`.
    """
    return A.commutator(B)


def anticommutator(ManyBodyOperator A, ManyBodyOperator B) -> ManyBodyOperator:
    """
    Return ``{A, B} = A*B + B*A``. See :meth:`ManyBodyOperator.anticommutator`.
    """
    return A.anticommutator(B)
