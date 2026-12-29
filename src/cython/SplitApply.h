#ifndef SPLITAPPLY_H
#define SPLITAPPLY_H

// H|psi> in two steps: a Plan, which depends on the determinants alone, and products, which repeat it for any
// amplitudes. How it works is described in SplitApply.cpp; this is what the rest of the package sees.

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

class KeyBloom;

namespace split_apply {

using Complex = std::complex<double>;
using Word = std::uint64_t;

// The strings of an operator for determinants of `n_words` words (ManyBodyOperator::build_fire_masks makes them).
struct Strings {
  std::size_t n_terms, n_words, stride; // word c of string t's `occ` and `vac` is at [c * stride + t]
  const Word *occ, *vac;                // orbitals the string needs filled, and empty
  const Word *flip, *below;             // word c at [t * n_words + c]: what it toggles; whose parity is its sign
  const Complex *coeff;                 // with the string's constant sign
};

// lo <= sum over the groups of weight * (filled orbitals in the group's mask) <= hi, for every row of the output
struct Bound {
  long lo, hi;
  std::vector<std::pair<long, std::vector<Word>>> groups;
};

// An operator or a set of determinants that is not for this kernel. ManyBodyOperator::apply takes any.
struct Unsupported : std::domain_error {
  using std::domain_error::domain_error;
};

// What an operator makes of one set of determinants, for any amplitudes. The output comes in parts [0, n_parts), the
// units in which a product can be cut; every row of it is in one part.
class Plan {
public:
  virtual ~Plan() = default;
  virtual std::size_t n_parts() const = 0;
  // How many matrix elements `columns` can have at most.
  virtual std::size_t n_elements() const = 0;
  // n_rounds + 1 bounds that cut the parts into rounds with about as many rows each.
  virtual void cut(std::size_t n_rounds, std::int64_t *bounds) const = 0;
  // The rows of the parts [first, last) that each rank owns.
  virtual void count(std::size_t first, std::size_t last, std::int64_t *per_rank) const = 0;
  // Their determinants, the ones of rank r from row start[r] of `out` on, in the order `product` has them.
  virtual void keys(std::size_t first, std::size_t last, const std::int64_t *start, Word *out) const = 0;
  // Their amplitudes. Row i of `x` (rows `stride` apart, `width` of each used) belongs to the i-th determinant. Not
  // for two threads at once.
  virtual void product(const Complex *x, std::size_t stride, std::size_t width, std::size_t first, std::size_t last,
                       const std::int64_t *start, Complex *out) = 0;
  // The matrix elements by column: column i holds what the i-th determinant contributes to every row. number[k] is
  // what to call row k, the rows of all parts placed as `keys` places them; a row with a negative number is left out,
  // and so is an element that is zero. First the sizes of the columns, then the elements, column i's from next[i] on.
  virtual void column_sizes(const std::int64_t *number, const std::int64_t *start, std::int64_t *sizes) const = 0;
  virtual void columns(const std::int64_t *number, const std::int64_t *start, std::int64_t *next, std::int64_t *rows,
                       Complex *values) const = 0;
  virtual std::size_t bytes() const = 0;
};

// An operator, ready to make plans. Immutable, so copies of an operator may share one.
class Splitter {
public:
  virtual ~Splitter() = default;
  // For `n` determinants, in any order and no two alike. With `keep`, rows it rules out are dropped.
  virtual std::unique_ptr<Plan> plan(const Word *keys, std::size_t n, std::size_t n_ranks,
                                     const KeyBloom *keep) const = 0;
  // <D|H|D> of n determinants, in any order; zero for one outside the restrictions.
  virtual void diagonal(const Word *keys, std::size_t n, Complex *out) const = 0;
};

// `lead_bits`: how many of the first orbitals are the lead.
std::shared_ptr<const Splitter> make_splitter(const Strings &strings, const std::vector<Bound> &bounds,
                                              std::int64_t lead_bits);

// y[slot[i]] += x[i] for n rows of `width` numbers; a row with a negative slot is left out.
void add_rows(const std::int32_t *slot, std::size_t n, std::size_t width, const Complex *x, Complex *y);

} // namespace split_apply
#endif
