#ifndef SPARSEGATHER_H
#define SPARSEGATHER_H

#include <atomic>
#include <complex>
#include <cstddef>
#include <type_traits>

// The product of a Hermitian matrix that is stored by columns, computed by reading: this rank's row j of H x is
// sum_i conj(H_ij) x_i over its own stored column j. Nothing is written but the row itself, so no buffer of partial
// sums exists; every x_i is read where its owner put it.
namespace sparse_gather {

using Complex = std::complex<double>;

// The rows of x (and the table behind `split`) are read at random, so each is requested this many entries ahead.
constexpr long kAhead = 24;

// P: the number of vectors when it is known at compile time, 0 otherwise. Column j has the element diagonal[j] in its
// own row, which is row own + j of x, and the rows rows[row_ptr[j] .. row_ptr[j + 1]) with as many values, the first of
// which is values[numbers[number_ptr[j]]]. A row is stored as owner << shift | slot, and is row start[owner] + slot of
// x. x holds `width` entries per row, y `stride` per row, of which `width` are written.
template <int P, class Row, class Number>
void columns(const long *row_ptr, const long *number_ptr, long n_columns, const Row *rows, const Number *numbers,
             const Complex *values, const Complex *diagonal, const char *alive, const long *start, long shift,
             const Complex *x, long own, Complex *y, std::size_t width, std::size_t stride) {
  const std::size_t p = 2 * (P ? static_cast<std::size_t>(P) : width);
  const double *xr = reinterpret_cast<const double *>(x), *table = reinterpret_cast<const double *>(values);
  const long end = row_ptr[n_columns], slot_mask = (1L << shift) - 1;
  const auto from = [&](long e) {
    const long entry = rows[e];
    return xr + p * (start[entry >> shift] + (entry & slot_mask));
  };
  for (long j = 0; j < n_columns; ++j) {
    double *row = reinterpret_cast<double *>(y + stride * j);
    double local[P ? 2 * P : 1];
    double *sum = P ? local : row; // a width known here is summed in registers
    if (alive[j]) {
      const double *xj = xr + p * (own + j);
      const double dr = diagonal[j].real(), di = diagonal[j].imag();
      for (std::size_t c = 0; c < p; c += 2) {
        sum[c] = dr * xj[c] + di * xj[c + 1];
        sum[c + 1] = dr * xj[c + 1] - di * xj[c];
      }
      const Number *number = numbers + number_ptr[j];
      for (long e = row_ptr[j]; e < row_ptr[j + 1]; ++e, ++number) {
        if (e + kAhead < end) {
          __builtin_prefetch(from(e + kAhead));
        }
        const double *xi = from(e);
        const double *value = table + 2 * static_cast<std::size_t>(*number);
        const double re = value[0], im = value[1];
        if (im == 0.0) {
          for (std::size_t c = 0; c < p; ++c) {
            sum[c] += re * xi[c];
          }
        } else {
          for (std::size_t c = 0; c < p; c += 2) {
            sum[c] += re * xi[c] + im * xi[c + 1];
            sum[c + 1] += re * xi[c + 1] - im * xi[c];
          }
        }
      }
    } else {
      for (std::size_t c = 0; c < p; ++c) {
        sum[c] = 0.0;
      }
    }
    if (P) {
      for (std::size_t c = 0; c < p; ++c) {
        row[c] = sum[c];
      }
    }
  }
}

template <class Row, class Number>
void gather(const long *row_ptr, const long *number_ptr, long n_columns, const Row *rows, const Number *numbers,
            const Complex *values, const Complex *diagonal, const char *alive, const long *start, long shift,
            const Complex *x, long own, Complex *y, std::size_t width, std::size_t stride) {
  const auto run = [&](auto p) {
    columns<decltype(p)::value>(row_ptr, number_ptr, n_columns, rows, numbers, values, diagonal, alive, start, shift, x,
                                own, y, width, stride);
  };
  switch (width) {
  case 1: return run(std::integral_constant<int, 1>{});
  case 2: return run(std::integral_constant<int, 2>{});
  case 3: return run(std::integral_constant<int, 3>{});
  case 4: return run(std::integral_constant<int, 4>{});
  case 5: return run(std::integral_constant<int, 5>{});
  case 6: return run(std::integral_constant<int, 6>{});
  case 8: return run(std::integral_constant<int, 8>{});
  default: return run(std::integral_constant<int, 0>{});
  }
}

// Reorders the entries of every column in place: those whose row is a column of the matrix come first, both groups in
// the order they had. `column_of[goff[owner] + slot]` is the number a row has among its owner's columns, negative for
// none. `row_ptr` (n_columns + 1) and `where` (room for every entry) describe the first groups: where[] is the entry's
// row in x. `spare_rows` and `spare_numbers` have room for the longest column. Allocates nothing, so nothing can fail
// with a column half done. Returns the number of entries in the first groups.
template <class Row, class Number>
long split(const long *indptr, long n_columns, Row *rows, Number *numbers, const long *start, const long *goff,
           const long *column_of, long shift, long *row_ptr, int *where, Row *spare_rows, Number *spare_numbers) {
  const long end = indptr[n_columns], slot_mask = (1L << shift) - 1;
  long found = 0;
  row_ptr[0] = 0;
  for (long j = 0; j < n_columns; ++j) {
    long kept = indptr[j], spared = 0;
    for (long e = indptr[j]; e < indptr[j + 1]; ++e) {
      if (e + kAhead < end) {
        const long ahead = rows[e + kAhead];
        __builtin_prefetch(column_of + goff[ahead >> shift] + (ahead & slot_mask));
      }
      const long entry = rows[e], owner = entry >> shift;
      const long column = column_of[goff[owner] + (entry & slot_mask)];
      if (column < 0) {
        spare_rows[spared] = rows[e];
        spare_numbers[spared++] = numbers[e];
        continue;
      }
      where[found++] = static_cast<int>(start[owner] + column);
      rows[kept] = rows[e];
      numbers[kept++] = numbers[e];
    }
    for (long k = 0; k < spared; ++k) {
      rows[kept + k] = spare_rows[k];
      numbers[kept + k] = spare_numbers[k];
    }
    row_ptr[j + 1] = found;
  }
  return found;
}

// Orders this process's writes to shared memory before, and its reads of it after, a barrier between processes.
inline void fence() { std::atomic_thread_fence(std::memory_order_seq_cst); }

} // namespace sparse_gather

#endif
