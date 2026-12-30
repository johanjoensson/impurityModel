# distutils: language = c++

from libcpp.complex cimport complex
from libcpp.memory cimport unique_ptr
from libc.stdint cimport int32_t, int64_t, uint64_t


cdef extern from "SplitApply.h" namespace "split_apply" nogil:
    cdef cppclass Plan:
        size_t n_parts()
        size_t n_elements()
        void cut(size_t, int64_t*)
        void count(size_t, size_t, int64_t*)
        void keys(size_t, size_t, const int64_t*, uint64_t*)
        void product(const complex[double]*, size_t, size_t, size_t, size_t, const int64_t*, complex[double]*) except +
        void column_sizes(const int64_t*, const int64_t*, int64_t*) except +
        void columns(const int64_t*, const int64_t*, int64_t*, int64_t*, complex[double]*) except +
        size_t bytes()

    void add_rows(const int32_t*, size_t, size_t, const complex[double]*, complex[double]*)
