# Determinants numbered in the order in which they come (KeyIndex.h).


cdef class KeyIndex:
    """Determinants of ``chunks_per_state`` words, numbered 0, 1, 2, ... in the order in which they are added.

    A number never changes and is never used again, so an array with a row per determinant grows at its end. Every
    method takes or gives determinants packed back to back (``uint64``) and numbers as ``int64``.
    """

    cdef unique_ptr[KeyIndex_cpp] i
    cdef readonly size_t chunks_per_state

    def __cinit__(self, size_t chunks_per_state):
        self.i = make_key_index(chunks_per_state)
        self.chunks_per_state = chunks_per_state

    def __len__(self):
        return dereference(self.i).size()

    cdef Py_ssize_t _count(self, const uint64_t[::1] keys) except -1:
        if keys.shape[0] % <Py_ssize_t>self.chunks_per_state != 0:
            raise ValueError(f"{keys.shape[0]} words are not whole determinants of {self.chunks_per_state} words")
        return keys.shape[0] // <Py_ssize_t>self.chunks_per_state

    def add(self, const uint64_t[::1] keys):
        """The number of each determinant. One that is new gets the next number."""
        out = np.empty(self._count(keys), dtype=np.int64)
        cdef int64_t[::1] view = out
        if view.shape[0]:
            with nogil:
                dereference(self.i).add(&keys[0], <size_t>view.shape[0], &view[0])
        return out

    def find(self, const uint64_t[::1] keys):
        """The number of each determinant, -1 for one that was never added."""
        out = np.empty(self._count(keys), dtype=np.int64)
        cdef int64_t[::1] view = out
        if view.shape[0]:
            with nogil:
                dereference(self.i).find(&keys[0], <size_t>view.shape[0], &view[0])
        return out

    def take(self, const int64_t[::1] numbers):
        """The determinants with these numbers, in their order."""
        cdef Py_ssize_t n = numbers.shape[0]
        cdef Py_ssize_t size = <Py_ssize_t>dereference(self.i).size()
        cdef Py_ssize_t k
        for k in range(n):
            if numbers[k] < 0 or numbers[k] >= size:
                raise IndexError(f"no determinant {numbers[k]} among {size}")
        out = np.empty(n * <Py_ssize_t>self.chunks_per_state, dtype=np.uint64)
        cdef uint64_t[::1] view = out
        if n:
            with nogil:
                dereference(self.i).take(&numbers[0], <size_t>n, &view[0])
        return out

    @property
    def nbytes(self):
        return dereference(self.i).bytes()
