# ===========================================================================
# Slater determinant
# ===========================================================================
# SlaterDeterminant wraps the C++ type (SlaterDeterminant.pxd). The orbital->bit
# convention is MSB-first: orbital i is bit (7 - i) of each byte, so orbital 0 is 0x80.
# ManyBodyState (the block class, p == 1 an ordinary block) lives in _block_state.pxi.

cdef class SlaterDeterminant:
    """
    Cython wrapper class for C++ SlaterDeterminant.

    Represents a many-body Slater determinant using 64-bit integer chunks
    to track spin-orbital occupations.
    """
    cdef SlaterDeterminant_cpp[uint64_t] s

    def __cinit__(self, chunks: tuple[uint64_t] = None):
        if chunks is None:
            return
        cdef uint64_t chunk
        self.s.reserve(len(chunks))
        for chunk in chunks:
            self.s.push_back(chunk)

    @classmethod
    def from_bytes(cls, bytes b):
        """
        Create a SlaterDeterminant from bytes representation.
        """
        cdef SlaterDeterminant_cpp[uint64_t] _s
        cdef size_t n_bytes = sizeof(SlaterDeterminant_cpp[uint64_t].value_type)
        cdef size_t n_chunks = len(b) // n_bytes
        if len(b) % n_bytes:
            n_chunks += 1
        cdef bytes padded_b = int.from_bytes(b, byteorder='little').to_bytes(n_bytes*n_chunks)[::-1]

        return cls(tuple(int.from_bytes(padded_b[i:i+n_bytes]) for i in range(0, len(padded_b), n_bytes)))

    def to_bytearray(self):
        """
        The determinant's bytes, 8 per word: orbital 0 is the highest bit of the first byte.

        :meth:`from_bytes` is the inverse.
        """
        cdef size_t n_bytes = sizeof(SlaterDeterminant_cpp[uint64_t].value_type)
        res = bytearray(n_bytes*len(self))
        for i in range(len(self)):
            res[i*n_bytes:(i+1)*n_bytes] = self[i].to_bytes(n_bytes)
        return res

    def __getitem__(self, index: int):
        if index < 0:
            index = self.s.size() + index
        return self.s[index]

    def __setitem__(self, index: int, val: uint64_t):
        if index < 0:
            index = self.s.size() + index
        self.s[index] = val

    def __reduce__(self):
        return (self.__class__, (tuple(chunk for chunk in self.s),))

    def __len__(self):
        return self.s.size()

    def __repr__(self):
        return self.s.to_string().decode('utf-8')

    def __eq__(self, SlaterDeterminant other):
        return self.s == other.s

    def __ne__(self, SlaterDeterminant other):
        return self.s != other.s

    def __lt__(self, SlaterDeterminant other):
        return self.s < other.s

    def __le__(self, SlaterDeterminant other):
        return self.s <= other.s

    def __gt__(self, SlaterDeterminant other):
        return self.s > other.s

    def __ge__(self, SlaterDeterminant other):
        return self.s >= other.s

    def __iter__(self):
        it = self.s.begin()
        while it != self.s.end():
            yield dereference(it)
            preincrement(it)

    def __copy__(self):
        cls = self.__class__
        cdef SlaterDeterminant result = cls.__new__(cls)
        result.s = self.s
        return result

    def __deepcopy__(self, memo=None):
        cdef uint64_t val
        cdef SlaterDeterminant result = SlaterDeterminant(tuple(val for val in self.s))
        return result

    def __hash__(self):
        return self.s.hash()

    def get_hash(self):
        return self.s.hash()

    def routing_hash(self):
        """The ownership hash (``% comm_size`` picks the rank): the mode of ``IMPURITYMODEL_ROUTING_HASH``."""
        return self.s.routing_hash()

    def routing_hash_nibble(self):
        """The nibble-popcount hash, whatever ``IMPURITYMODEL_ROUTING_HASH`` says (the default mode)."""
        return self.s.routing_hash_nibble()

    def routing_hash_orbital(self):
        """The per-orbital-weight hash, whatever ``IMPURITYMODEL_ROUTING_HASH`` says (the balanced mode)."""
        return self.s.routing_hash_orbital()

    def copy(self, deep: bool = False):
        """
        Return a copy of the Slater determinant.
        """
        if deep:
            return deepcopy(self)
        return copy(self)


def inner(a, b):
    """
    Compute the inner product of many-body states: <a|b>.

    Both operands must be width-1 blocks (``block_inner_scalar`` raises otherwise).
    """
    return block_inner_scalar(a, b)
