# distutils: language = c++

from libcpp.memory cimport unique_ptr
from libc.stdint cimport int64_t, uint64_t


cdef extern from "KeyIndex.h" namespace "key_index" nogil:
    cdef cppclass KeyIndex:
        size_t size()
        size_t bytes()
        void add(const uint64_t*, size_t, int64_t*) except +
        void find(const uint64_t*, size_t, int64_t*)
        void take(const int64_t*, size_t, uint64_t*)

    unique_ptr[KeyIndex] make_key_index(size_t) except +
