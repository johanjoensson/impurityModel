# distutils: language = c++

from libcpp.map cimport map
from libcpp.vector cimport vector
from libcpp.pair cimport pair
from libc.stdint cimport int64_t, uint8_t, uint64_t
from libcpp.complex cimport complex
from libcpp.memory cimport unique_ptr
cimport cython

from ManyBodyBlockState cimport ManyBodyBlockState
from SplitApply cimport Plan as SplitPlan

cdef extern from "ManyBodyOperator.cpp" nogil:
    pass

cdef extern from "ManyBodyOperator.h" nogil:
    bint apply_parallel_build()

    cdef cppclass KeyBloom:
        KeyBloom(unsigned)
        void insert(const uint64_t*, size_t)
        void insert_keys(const ManyBodyBlockState&)
        bint may_contain(const uint64_t*, size_t)
        uint64_t* words()
        size_t n_words()

    cdef cppclass ManyBodyOperator:
        cppclass Comparer[T]:
            bint operator()(const vector[T]&, const vector[T]&)

        ctypedef vector[int64_t] key_type
        ctypedef complex[double] mapped_type
        ctypedef pair[key_type, mapped_type] value_type
        ctypedef vector[value_type].size_type size_type
        ctypedef vector[value_type].iterator iterator
        ctypedef vector[value_type].const_iterator const_iterator
        ctypedef vector[value_type].reverse_iterator reverse_iterator
        ctypedef vector[value_type].const_reverse_iterator const_reverse_iterator
        ctypedef vector[pair[vector[size_t], pair[size_t, size_t]]] restrictions
        ctypedef vector[pair[vector[pair[long, vector[size_t]]], pair[long, long]]] weighted_restrictions

        ManyBodyOperator()
        ManyBodyOperator(const ManyBodyOperator&)
        ManyBodyOperator& operator=(const ManyBodyOperator&)
        ManyBodyOperator(const vector[value_type]&)
        ManyBodyOperator(const vector[key_type]&, const vector[mapped_type]&)

        mapped_type& operator[](const key_type&)
        mapped_type& at(const key_type&)
        void build_restriction_mask(const restrictions&)
        void build_weighted_restriction_mask(const weighted_restrictions&)
        ManyBodyBlockState apply(const ManyBodyBlockState&, double)
        ManyBodyBlockState apply(const ManyBodyBlockState&, double, const KeyBloom*)
        vector[ManyBodyBlockState.Value] diagonal(const ManyBodyBlockState&)
        unique_ptr[SplitPlan] split_plan(const uint64_t*, size_t, size_t, size_t, const KeyBloom*) except +
        void split_diagonal(const uint64_t*, size_t, size_t, mapped_type*) except + nogil

        mapped_type constant()
        void set_constant(mapped_type)
        ManyBodyOperator power(unsigned int) except +
        void prune(double)
        ManyBodyOperator adjoint() except +
        bint is_hermitian(double) except +
        ManyBodyOperator hermitian_part() except +
        vector[int64_t] orbitals() except +
        size_t body_rank()
        bint approx_equal(const ManyBodyOperator&, double) except +

        ManyBodyOperator operator-()
        ManyBodyOperator operator+(const ManyBodyOperator&, const ManyBodyOperator&)
        ManyBodyOperator operator-(const ManyBodyOperator&, const ManyBodyOperator&)
        ManyBodyOperator operator+(const ManyBodyOperator&, mapped_type)
        ManyBodyOperator operator+(mapped_type, const ManyBodyOperator&)
        ManyBodyOperator operator-(const ManyBodyOperator&, mapped_type)
        ManyBodyOperator operator-(mapped_type, const ManyBodyOperator&)
        ManyBodyOperator operator*(const ManyBodyOperator&, const ManyBodyOperator&) except +
        ManyBodyOperator operator*(const ManyBodyOperator&, mapped_type)
        ManyBodyOperator operator*(mapped_type, const ManyBodyOperator&)
        ManyBodyOperator operator/(const ManyBodyOperator&, mapped_type)

        bint empty()
        size_type size()
        size_type max_size()
        void clear()
        void canonicalize()
        bint is_canonical()
        void set_normal_ordering(bint)
        bint normal_ordering()
        size_type num_flat_terms()

        bint operator==(const ManyBodyOperator&)
        bint operator!=(const ManyBodyOperator&)
        iterator begin()
        iterator end()
        const_iterator cbegin()
        const_iterator cend()
        reverse_iterator rbegin()
        reverse_iterator rend()
        const_reverse_iterator crbegin()
        const_reverse_iterator crend()

        pair[iterator, bint] insert(const value_type&)
        iterator insert(iterator, const value_type&)
        void insert[InputIt](InputIt, InputIt)

        iterator erase(iterator)
        iterator erase(const_iterator, const_iterator)
        size_t erase(const key_type&)

        void swap(ManyBodyOperator&)

        iterator find[K](const K&)
        iterator find[K](iterator, iterator, const K &)

        iterator lower_bound[K](const K&)

        iterator upper_bound[K](const K&)

    ManyBodyOperator commutator(const ManyBodyOperator&, const ManyBodyOperator&) except +
    ManyBodyOperator anticommutator(const ManyBodyOperator&, const ManyBodyOperator&) except +
