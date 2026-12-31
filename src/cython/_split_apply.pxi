# H|psi> by a plan that is made once (SplitApply.cpp).


cdef class SplitPlan:
    """What an operator makes of one set of determinants, worked out once for any amplitudes.

    The rows of ``H x`` are the determinants ``H`` reaches from the given ones. The plan knows them all, and the rank
    that owns each (``routing_hash() % n_ranks``); :meth:`product` sums what the given determinants contribute to
    them. The rows come in parts, ``len(plan)`` of them, the units in which a product can be cut (:meth:`cut`).

    Parameters
    ----------
    op : ManyBodyOperator
    keys : array of uint64
        The determinants, ``chunks_per_state`` words each, back to back, in any order, no two alike.
    chunks_per_state : int
    n_ranks : int
    keep : KeyFilter, optional
        Rows it rules out are left out.
    window : OccupationWindow, optional
        Rows outside it are left out, as in :meth:`ManyBodyOperator.apply_block`.

    Raises
    ------
    ValueError
        This kernel does not take the operator or the determinants (more than 256 orbitals, an interaction beyond the
        first 64, more than 65,534 different impurity configurations): :meth:`ManyBodyOperator.apply_block` does.
    """

    cdef unique_ptr[SplitPlan_cpp] p
    cdef readonly size_t n_rows
    cdef readonly size_t chunks_per_state
    cdef readonly size_t n_ranks

    def __cinit__(self, ManyBodyOperator op, const uint64_t[::1] keys, size_t chunks_per_state, size_t n_ranks=1,
                  KeyFilter keep=None, OccupationWindow window=None):
        if chunks_per_state == 0 or keys.shape[0] % <Py_ssize_t>chunks_per_state != 0:
            raise ValueError(f"{keys.shape[0]} words are not whole determinants of {chunks_per_state} words")
        self.n_rows = <size_t>keys.shape[0] // chunks_per_state
        self.chunks_per_state = chunks_per_state
        self.n_ranks = n_ranks
        cdef const uint64_t* first = &keys[0] if self.n_rows else NULL
        cdef KeyBloom_cpp* wanted = keep.f if keep is not None else NULL
        cdef WindowPtr w = _window_ptr(window)
        with nogil:
            self.p = op.o.split_plan(first, self.n_rows, chunks_per_state, n_ranks, wanted, w)

    def __len__(self):
        return dereference(self.p).n_parts()

    def cut(self, size_t n_rounds):
        """``n_rounds + 1`` bounds (``int64``) that cut the parts into rounds of about as many rows each."""
        if n_rounds == 0:
            raise ValueError("a product has at least one round")
        out = np.empty(<Py_ssize_t>n_rounds + 1, dtype=np.int64)
        cdef int64_t[::1] view = out
        dereference(self.p).cut(n_rounds, &view[0])
        return out

    cdef int _check(self, size_t first, size_t last, const int64_t[::1] start) except -1:
        if first > last or last > dereference(self.p).n_parts():
            raise ValueError(f"no parts [{first}, {last}) in a plan of {len(self)}")
        if start is not None and start.shape[0] != <Py_ssize_t>self.n_ranks:
            raise ValueError(f"{start.shape[0]} starts for {self.n_ranks} ranks")
        return 0

    def counts(self, size_t first, size_t last):
        """The number of rows in the parts ``[first, last)`` that each rank owns (``int64``)."""
        self._check(first, last, None)
        out = np.empty(<Py_ssize_t>self.n_ranks, dtype=np.int64)
        cdef int64_t[::1] view = out
        dereference(self.p).count(first, last, &view[0])
        return out

    def keys(self, size_t first, size_t last, const int64_t[::1] start, uint64_t[::1] out):
        """Write the determinants of those rows into ``out``: rank ``r``'s from row ``start[r]`` on, in the order in
        which :meth:`product` has their amplitudes. The caller sees to it that ``out`` is large enough
        (:meth:`counts`)."""
        self._check(first, last, start)
        if out.shape[0]:
            with nogil:
                dereference(self.p).keys(first, last, &start[0], &out[0])

    def product(self, const double complex[:, ::1] X, size_t first, size_t last, const int64_t[::1] start,
                double complex[:, ::1] out):
        """Write the amplitudes of the rows in the parts ``[first, last)`` into ``out``, placed as :meth:`keys` places
        the determinants. ``X`` has one row per determinant of the plan, in the order they were given."""
        self._check(first, last, start)
        if X.shape[0] != <Py_ssize_t>self.n_rows or X.shape[1] != out.shape[1]:
            raise ValueError(f"a block of {X.shape[0]} x {X.shape[1]} for {self.n_rows} rows and {out.shape[1]} columns")
        if X.shape[0] == 0 or X.shape[1] == 0 or out.shape[0] == 0:
            return
        cdef size_t width = <size_t>X.shape[1]
        with nogil:
            dereference(self.p).product(
                <const complex_cpp[double]*>&X[0, 0], width, width, first, last, &start[0],
                <complex_cpp[double]*>&out[0, 0]
            )

    def columns(self, const int64_t[::1] numbers):
        """The matrix elements, by determinant of the plan.

        Parameters
        ----------
        numbers : array of int64
            What to call each row of the output: first those of rank 0, then those of rank 1, and so on, in the order
            in which :meth:`keys` has their determinants. A row with a negative number is left out.

        Returns
        -------
        indptr, rows, values : np.ndarray
            The elements ``[indptr[i], indptr[i + 1])`` are those of determinant ``i``: the numbers of their rows
            (``int64``), none twice and in no particular order, and their values. None is zero.
        """
        counts = self.counts(0, len(self))
        if numbers.shape[0] != counts.sum():
            raise ValueError(f"{numbers.shape[0]} numbers for {counts.sum()} rows")
        cdef Py_ssize_t n = <Py_ssize_t>self.n_rows
        cdef int64_t[::1] start = np.cumsum(counts) - counts
        indptr = np.zeros(n + 1, dtype=np.int64)
        cdef int64_t[::1] sizes = indptr[1:]
        if n and numbers.shape[0]:
            with nogil:
                dereference(self.p).column_sizes(&numbers[0], &start[0], &sizes[0])
        np.cumsum(indptr, out=indptr)
        rows, values = np.empty(indptr[n], dtype=np.int64), np.empty(indptr[n], dtype=complex)
        cdef int64_t[::1] next_ = indptr[:n].copy()
        cdef int64_t[::1] rows_ = rows
        cdef double complex[::1] values_ = values
        if rows_.shape[0]:
            with nogil:
                dereference(self.p).columns(
                    &numbers[0], &start[0], &next_[0], &rows_[0], <complex_cpp[double]*>&values_[0]
                )
        return indptr, rows, values

    @property
    def n_elements(self):
        """How many matrix elements :meth:`columns` can have at most (it has fewer if rows are left out)."""
        return dereference(self.p).n_elements()

    @property
    def nbytes(self):
        return dereference(self.p).bytes()


def split_diagonal(
    ManyBodyOperator op, const uint64_t[::1] keys, size_t chunks_per_state, OccupationWindow window=None
):
    """:meth:`ManyBodyOperator.diagonal` of packed determinants, in any order: many times faster, and rounded
    differently. Raises ``ValueError`` for an operator that :class:`SplitPlan` does not take."""
    if chunks_per_state == 0 or keys.shape[0] % <Py_ssize_t>chunks_per_state != 0:
        raise ValueError(f"{keys.shape[0]} words are not whole determinants of {chunks_per_state} words")
    out = np.empty(keys.shape[0] // <Py_ssize_t>chunks_per_state, dtype=complex)
    cdef double complex[::1] view = out
    cdef WindowPtr w = _window_ptr(window)
    if view.shape[0]:
        with nogil:
            op.o.split_diagonal(
                &keys[0], <size_t>view.shape[0], chunks_per_state, <complex_cpp[double]*>&view[0], w
            )
    return out


def add_rows(const int32_t[::1] slots, const double complex[:, ::1] X, double complex[:, ::1] out):
    """``out[slots[i]] += X[i]`` for every row ``i`` of ``X``; a row with a negative slot is left out."""
    if X.shape[0] != slots.shape[0] or X.shape[1] != out.shape[1]:
        raise ValueError(f"{slots.shape[0]} slots and {out.shape[1]} columns for a block of {X.shape[0]} x {X.shape[1]}")
    if X.shape[0] == 0 or X.shape[1] == 0:
        return
    if out.shape[0] == 0:
        return
    with nogil:
        add_rows_cpp(
            &slots[0], <size_t>slots.shape[0], <size_t>X.shape[1], <const complex_cpp[double]*>&X[0, 0],
            <complex_cpp[double]*>&out[0, 0]
        )
