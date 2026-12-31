// H|psi> for large blocks of determinants, by a plan that is made once and products that repeat it (SplitApply.h).
//
// Every determinant is split into its leading orbitals (the `lead`: the impurity) and the others (the `rest`: the
// bath). A string of H acts on the two parts separately: it fires if both allow it, it changes both, and its sign is a
// sign from the lead times a sign from the rest. So what the strings on the lead alone (the interaction) do is worked
// out once per distinct lead, and where a hop takes a rest once per distinct rest.
//
// A product runs over the rests of the output, its parts. The rows of one part differ in the lead only, of which there
// are few: they are summed in a small array indexed by lead, which stays in the cache, and leave it once, each to its
// place in the buffer for the rank that owns it. Everything that takes looking up is in the plan: the rows every
// contribution of a hop connects, the rows of the output, their owners.
//
// Restrictions split the same way. A bound on a sum over orbitals is decided per rest, per lead, or, if it spans both,
// from one number of each.

#include "SplitApply.h"
#include "KeyIndex.h"
#include "ManyBodyOperator.h"
#include "SlaterDeterminant.h"
#include <algorithm>
#include <cstring>
#include <map>

namespace split_apply {
namespace {

using key_index::Key;
using key_index::KeyTable;
using key_index::Row;
using Small = std::uint16_t; // numbers leads, coefficients and ranks
constexpr std::size_t kSmallLimit = 65535;
constexpr Small kNobody = 65535; // the rank of a row that is dropped
constexpr Row kNoRow = ~Row{0};
constexpr double kCancelled = 0x1p-46; // what is left of a sum, relative to its terms, when only rounding is

template <int W> Key<W> load(const Word *words, std::size_t row) {
  Key<W> key;
  std::memcpy(key.w, words + W * row, sizeof key);
  return key;
}

template <int W> int filled(const Key<W> &a, const Key<W> &mask) {
  int n = 0;
  for (int j = 0; j < W; ++j) n += __builtin_popcountll(a.w[j] & mask.w[j]);
  return n;
}

// A list that grows without copying what it has, and is given back piece by piece.
template <class T> class Pieces {
public:
  void push(const T &value) {
    if (m_used == kPiece) {
      m_pieces.emplace_back(new T[kPiece]);
      m_used = 0;
    }
    m_pieces.back()[m_used++] = value;
  }
  std::size_t size() const { return m_pieces.empty() ? 0 : (m_pieces.size() - 1) * kPiece + m_used; }
  template <class Visit> void each(const Visit &visit, bool give_back = false) {
    for (std::size_t i = 0; i < m_pieces.size(); ++i) {
      const std::size_t n = i + 1 == m_pieces.size() ? m_used : kPiece;
      for (std::size_t k = 0; k < n; ++k) visit(m_pieces[i][k]);
      if (give_back) m_pieces[i].reset();
    }
  }

private:
  static constexpr std::size_t kPiece = 1 << 15;
  std::vector<std::unique_ptr<T[]>> m_pieces;
  std::size_t m_used{kPiece}; // of the last piece
};

// An operator, its strings split into what they do to the two parts. Immutable once built.
template <int W> class Program {
public:
  Program(const Strings &strings, const std::vector<Bound> &bounds, int lead_bits);

  // What a string asks of a lead, and does to it.
  struct Action {
    Word need, care, flip, below;
    bool fires(Word lead) const { return (lead & care) == need; }
    bool odd(Word lead) const { return __builtin_popcountll(lead & below) & 1; }
    bool operator<(const Action &o) const {
      const Word a[] = {need, care, flip, below}, b[] = {o.need, o.care, o.flip, o.below};
      return std::lexicographical_compare(a, a + 4, b, b + 4);
    }
  };
  struct LeadString {
    Action action;
    Complex coeff;
  };
  // A string on the rest alone that changes nothing, not even a sign.
  struct RestDiagonal {
    Key<W> need, care;
    Complex coeff;
  };
  // A string with an operator on the rest: what it does to the lead, and its coefficient's number.
  struct User {
    std::uint32_t action, coeff;
  };
  // A restriction, its orbitals split over the two parts.
  struct Form {
    long lo, hi;
    std::vector<std::pair<long, Word>> lead;
    std::vector<std::pair<long, Key<W>>> rest;
    long of_lead(Word bits) const {
      long v = 0;
      for (const auto &[weight, mask] : lead) v += weight * __builtin_popcountll(bits & mask);
      return v;
    }
    long of_rest(const Key<W> &key) const {
      long v = 0;
      for (const auto &[weight, mask] : rest) v += weight * filled(key, mask);
      return v;
    }
    bool allows(long v) const { return lo <= v && v <= hi; }
  };

  Word lead_mask;
  bool real;                            // every coefficient is, as far as they can be trusted
  std::vector<LeadString> on_lead;      // strings on the lead alone
  std::vector<RestDiagonal> on_rest;    // densities of the rest
  std::vector<Action> actions;          // the distinct lead parts of the other strings
  std::vector<Complex> coeffs;          // their coefficients: number 2k is c_k, 2k + 1 is -c_k
  std::size_t n_rest_ops{0}, stride{0}; // distinct operators on the rest; word j of operator u is at [j * stride + u]
  std::vector<Word> need, care, flip, below;
  std::vector<User> users; // of operator u: [user_ptr[u], user_ptr[u + 1])
  std::vector<std::size_t> user_ptr{0};
  std::vector<Form> lead_forms, rest_forms, both_forms;

  Key<W> rest_part(Key<W> key) const {
    key.w[0] &= ~lead_mask;
    return key;
  }
  bool allows_lead(Word lead) const {
    return std::all_of(lead_forms.begin(), lead_forms.end(), [&](const Form &f) { return f.allows(f.of_lead(lead)); });
  }
  bool allows_rest(const Key<W> &rest) const {
    return std::all_of(rest_forms.begin(), rest_forms.end(), [&](const Form &f) { return f.allows(f.of_rest(rest)); });
  }
};

template <int W>
Program<W>::Program(const Strings &s, const std::vector<Bound> &bounds, int lead_bits)
    : lead_mask(lead_bits == 0 ? 0 : ~Word{0} << (64 - lead_bits)) {
  // A real operator that was rotated keeps imaginary parts of the size of the rounding in its coefficients.
  double largest = 0.0, imaginary = 0.0;
  for (std::size_t t = 0; t < s.n_terms; ++t) {
    largest = std::max(largest, std::abs(s.coeff[t].real()));
    imaginary = std::max(imaginary, std::abs(s.coeff[t].imag()));
  }
  real = imaginary <= 0x1p-53 * largest;
  using RestOp = std::vector<Word>; // need, care, flip, below of every word
  struct Total {
    Complex coeff{0.0};
    double size{0.0}; // of its terms, all taken positive
  };
  std::map<RestOp, std::map<Action, Total>> by_rest; // strings that do the same are added up
  for (std::size_t t = 0; t < s.n_terms; ++t) {
    Key<W> occ, vac, fl, be;
    bool never = false;
    for (std::size_t j = 0; j < W; ++j) {
      occ.w[j] = s.occ[j * s.stride + t];
      vac.w[j] = s.vac[j * s.stride + t];
      fl.w[j] = s.flip[t * s.n_words + j];
      be.w[j] = s.below[t * s.n_words + j];
      never |= (occ.w[j] & vac.w[j]) != 0;
    }
    if (never || s.coeff[t] == 0.0) continue;
    const Action lead{occ.w[0] & lead_mask, (occ.w[0] | vac.w[0]) & lead_mask, fl.w[0] & lead_mask, be.w[0] & lead_mask};
    const Key<W> r_need = rest_part(occ), r_flip = rest_part(fl), r_below = rest_part(be);
    Key<W> r_care = rest_part(vac);
    for (int j = 0; j < W; ++j) r_care.w[j] |= r_need.w[j];
    if (!r_care.any()) { // then it leaves the rest alone, and the orbitals its sign counts are below the lead's last
      on_lead.push_back({lead, s.coeff[t]});
    } else if (!r_flip.any() && !r_below.any() && (lead.care | lead.below) == 0) {
      on_rest.push_back({r_need, r_care, s.coeff[t]});
    } else {
      RestOp op;
      for (int j = 0; j < W; ++j) op.insert(op.end(), {r_need.w[j], r_care.w[j], r_flip.w[j], r_below.w[j]});
      Total &total = by_rest[op][lead];
      total.coeff += s.coeff[t];
      total.size += std::abs(s.coeff[t]);
    }
  }
  n_rest_ops = by_rest.size();
  stride = (n_rest_ops + 63) / 64 * 64;
  for (auto *v : {&need, &care, &flip, &below}) v->assign(stride * W, 0);
  std::map<Action, std::uint32_t> action_number;
  std::map<std::pair<double, double>, std::uint32_t> coeff_number;
  std::size_t u = 0;
  for (const auto &[op, strings] : by_rest) {
    for (std::size_t j = 0; j < W; ++j) {
      need[j * stride + u] = op[4 * j];
      care[j * stride + u] = op[4 * j + 1];
      flip[j * stride + u] = op[4 * j + 2];
      below[j * stride + u] = op[4 * j + 3];
    }
    for (const auto &[lead, total] : strings) {
      const Complex c = total.coeff;
      if (std::abs(c) <= kCancelled * total.size) continue;
      const auto a = action_number.insert({lead, static_cast<std::uint32_t>(actions.size())});
      if (a.second) actions.push_back(lead);
      const auto k = coeff_number.insert({{c.real(), c.imag()}, static_cast<std::uint32_t>(coeffs.size())});
      if (k.second) coeffs.insert(coeffs.end(), {c, -c});
      users.push_back({a.first->second, k.first->second});
    }
    user_ptr.push_back(users.size());
    ++u;
  }
  for (u = n_rest_ops; u < stride; ++u) need[u] = 1; // the padding never fires: it needs a bit it does not look at
  if (coeffs.size() > kSmallLimit) throw Unsupported("too many different hopping amplitudes");
  for (const Bound &b : bounds) {
    Form form{b.lo, b.hi, {}, {}};
    for (const auto &[weight, mask] : b.groups) {
      Key<W> m{};
      for (std::size_t j = 0; j < std::min<std::size_t>(W, mask.size()); ++j) m.w[j] = mask[j]; // none are beyond
      const Key<W> r = rest_part(m);
      if (weight != 0 && (m.w[0] & lead_mask) != 0) form.lead.push_back({weight, m.w[0] & lead_mask});
      if (weight != 0 && r.any()) form.rest.push_back({weight, r});
    }
    // A form without orbitals is a constant: decided once per lead, like one on the lead alone.
    (form.rest.empty() ? lead_forms : form.lead.empty() ? rest_forms : both_forms).push_back(std::move(form));
  }
}

template <int P, bool Real>
inline void add(double *__restrict y, const double *__restrict x, double re, double im, std::size_t width) {
  const std::size_t p = 2 * (P ? static_cast<std::size_t>(P) : width);
  if (Real) {
    for (std::size_t c = 0; c < p; ++c) y[c] += re * x[c];
  } else {
    for (std::size_t c = 0; c < p; c += 2) {
      y[c] += re * x[c] - im * x[c + 1];
      y[c + 1] += re * x[c + 1] + im * x[c];
    }
  }
}

// What a product reads. It never looks at a determinant, so this does not depend on their length.
class PlanBody : public Plan {
public:
  PlanBody(std::size_t n_ranks, bool real, const std::vector<Complex> &coeffs)
      : m_n_ranks(n_ranks), m_real(real), m_coeffs(coeffs) {
    if (n_ranks >= kSmallLimit) throw Unsupported("too many ranks");
  }
  std::size_t n_parts() const override { return m_out_ptr.size() - 1; }
  std::size_t n_elements() const override;
  void cut(std::size_t n_rounds, std::int64_t *bounds) const override;
  void count(std::size_t first, std::size_t last, std::int64_t *per_rank) const override;
  void product(const Complex *x, std::size_t stride, std::size_t width, std::size_t first, std::size_t last,
               const std::int64_t *start, Complex *out) override;
  void column_sizes(const std::int64_t *number, const std::int64_t *start, std::int64_t *sizes) const override;
  void columns(const std::int64_t *number, const std::int64_t *start, std::int64_t *next, std::int64_t *rows,
               Complex *values) const override;
  std::size_t bytes() const override;

protected:
  struct Hop { // coeffs[coeff] * x[row] is added to the row with this lead
    Row row;
    Small lead, coeff;
  };
  struct Out {
    Small lead, rank;
  };
  template <class T> static std::size_t bytes_of(const std::vector<T> &v) { return v.capacity() * sizeof(T); }

  std::size_t m_n_ranks;
  // The rests of the output are the parts. The first m_n_in are the input's, whose rows are m_row[m_row_ptr[s] ..].
  std::size_t m_n_in{0};
  std::vector<std::uint8_t> m_rest_kept; // inside every bound on the rest alone
  std::vector<Row> m_row_ptr, m_row;
  std::vector<Small> m_row_lead;
  std::vector<Complex> m_rest_diag; // the strings of on_rest, per rest of the input
  // The leads by number, the input's first.
  std::vector<Word> m_leads;
  std::vector<std::uint8_t> m_lead_kept; // inside every bound on the lead alone
  std::vector<Complex> m_lead_diag;      // the strings of on_lead that change nothing, per lead of the input
  // The other strings of on_lead take lead i to the leads m_link_to[m_link_ptr[i] ..].
  std::vector<Row> m_link_ptr;
  std::vector<Small> m_link_to;
  std::vector<Complex> m_link_coeff;
  // The contributions of the strings that act on the rest, by part.
  std::vector<std::size_t> m_hop_ptr;
  std::vector<Hop> m_hops;
  // The rows of every part: all that `sum` touches, the dropped ones with rank kNobody.
  std::vector<std::size_t> m_out_ptr;
  std::vector<Out> m_out;

private:
  template <int P, bool Real>
  void sum(const double *x, std::size_t stride, std::size_t width, std::size_t first, std::size_t last,
           std::int64_t *next, double *out);
  template <class Visit>
  void each_element(const std::int64_t *number, const std::int64_t *start, const Visit &visit) const;

  bool m_real;
  const std::vector<Complex> &m_coeffs; // the program's
  std::vector<double> m_sums;           // a row per lead; zero between products
};

std::size_t PlanBody::n_elements() const {
  std::size_t n = m_row.size() + m_hops.size();
  for (const Small i : m_row_lead) n += m_link_ptr[i + 1] - m_link_ptr[i];
  return n;
}

void PlanBody::cut(std::size_t n_rounds, std::int64_t *bounds) const {
  const std::size_t rows = m_out.size();
  bounds[0] = 0;
  for (std::size_t r = 1; r < n_rounds; ++r) {
    const std::size_t before = rows / n_rounds * r + rows % n_rounds * r / n_rounds;
    bounds[r] = std::lower_bound(m_out_ptr.begin(), m_out_ptr.end(), before) - m_out_ptr.begin();
  }
  bounds[n_rounds] = static_cast<std::int64_t>(n_parts());
}

void PlanBody::count(std::size_t first, std::size_t last, std::int64_t *per_rank) const {
  std::fill(per_rank, per_rank + m_n_ranks, 0);
  for (std::size_t k = m_out_ptr[first]; k < m_out_ptr[last]; ++k) {
    if (m_out[k].rank != kNobody) ++per_rank[m_out[k].rank];
  }
}

std::size_t PlanBody::bytes() const {
  return bytes_of(m_rest_kept) + bytes_of(m_row_ptr) + bytes_of(m_row) + bytes_of(m_row_lead) + bytes_of(m_rest_diag) +
         bytes_of(m_leads) + bytes_of(m_lead_kept) + bytes_of(m_lead_diag) + bytes_of(m_link_ptr) +
         bytes_of(m_link_to) + bytes_of(m_link_coeff) + bytes_of(m_hop_ptr) + bytes_of(m_hops) + bytes_of(m_out_ptr) +
         bytes_of(m_out) + bytes_of(m_sums);
}

void PlanBody::product(const Complex *x, std::size_t stride, std::size_t width, std::size_t first, std::size_t last,
                       const std::int64_t *start, Complex *out) {
  if (m_sums.size() < 2 * width * m_leads.size()) m_sums.assign(2 * width * m_leads.size(), 0.0);
  std::vector<std::int64_t> next(start, start + m_n_ranks);
  const auto run = [&](auto real_kernel, auto complex_kernel) {
    (this->*(m_real ? real_kernel : complex_kernel))(reinterpret_cast<const double *>(x), stride, width, first, last,
                                                     next.data(), reinterpret_cast<double *>(out));
  };
  switch (width) {
  case 1: return run(&PlanBody::sum<1, true>, &PlanBody::sum<1, false>);
  case 2: return run(&PlanBody::sum<2, true>, &PlanBody::sum<2, false>);
  case 3: return run(&PlanBody::sum<3, true>, &PlanBody::sum<3, false>);
  case 4: return run(&PlanBody::sum<4, true>, &PlanBody::sum<4, false>);
  default: return run(&PlanBody::sum<0, true>, &PlanBody::sum<0, false>);
  }
}

template <int P, bool Real>
void PlanBody::sum(const double *x, std::size_t stride, std::size_t width, std::size_t first, std::size_t last,
                   std::int64_t *next, double *out) {
  constexpr std::size_t kAhead = 16;
  const std::size_t p = 2 * (P ? static_cast<std::size_t>(P) : width), step = 2 * stride, n_hops = m_hops.size();
  const double *coeffs = reinterpret_cast<const double *>(m_coeffs.data());
  const double *links = reinterpret_cast<const double *>(m_link_coeff.data());
  double *y = m_sums.data();
  for (std::size_t t = first; t < last; ++t) {
    if (t < m_n_in && m_rest_kept[t]) {
      for (Row r = m_row_ptr[t]; r < m_row_ptr[t + 1]; ++r) {
        const Small i = m_row_lead[r];
        const double *from = x + step * m_row[r];
        if (m_lead_kept[i]) {
          const Complex d = m_lead_diag[i] + m_rest_diag[t];
          add<P, Real>(y + p * i, from, d.real(), d.imag(), width);
        }
        for (Row e = m_link_ptr[i]; e < m_link_ptr[i + 1]; ++e) {
          add<P, Real>(y + p * m_link_to[e], from, links[2 * e], links[2 * e + 1], width);
        }
      }
    }
    for (std::size_t e = m_hop_ptr[t]; e < m_hop_ptr[t + 1]; ++e) {
      if (e + kAhead < n_hops) __builtin_prefetch(x + step * m_hops[e + kAhead].row);
      const Hop h = m_hops[e];
      add<P, Real>(y + p * h.lead, x + step * h.row, coeffs[2 * h.coeff], coeffs[2 * h.coeff + 1], width);
    }
    for (std::size_t k = m_out_ptr[t]; k < m_out_ptr[t + 1]; ++k) {
      double *row = y + p * m_out[k].lead;
      if (m_out[k].rank != kNobody) {
        double *to = out + p * static_cast<std::size_t>(next[m_out[k].rank]++);
        for (std::size_t c = 0; c < p; ++c) to[c] = row[c];
      }
      for (std::size_t c = 0; c < p; ++c) row[c] = 0.0;
    }
  }
}

// Calls visit(column, number of the row, element) for the nonzero elements. No pair comes twice: strings that act alike
// were added up, and two different ones that act on the rest never take a determinant to the same one, as they have at
// most two operators.
template <class Visit>
void PlanBody::each_element(const std::int64_t *number, const std::int64_t *start, const Visit &visit) const {
  std::vector<std::int64_t> next(start, start + m_n_ranks), row_of(m_leads.size());
  const auto element = [&](Row column, Small lead, Complex value) {
    if (m_real) value = value.real();
    if (row_of[lead] >= 0 && value != 0.0) visit(column, row_of[lead], value);
  };
  for (std::size_t t = 0; t < n_parts(); ++t) {
    for (std::size_t k = m_out_ptr[t]; k < m_out_ptr[t + 1]; ++k) {
      row_of[m_out[k].lead] = m_out[k].rank == kNobody ? -1 : number[next[m_out[k].rank]++];
    }
    if (t < m_n_in && m_rest_kept[t]) {
      for (Row r = m_row_ptr[t]; r < m_row_ptr[t + 1]; ++r) {
        const Small i = m_row_lead[r];
        if (m_lead_kept[i]) element(m_row[r], i, m_lead_diag[i] + m_rest_diag[t]);
        for (Row e = m_link_ptr[i]; e < m_link_ptr[i + 1]; ++e) element(m_row[r], m_link_to[e], m_link_coeff[e]);
      }
    }
    for (std::size_t e = m_hop_ptr[t]; e < m_hop_ptr[t + 1]; ++e) {
      element(m_hops[e].row, m_hops[e].lead, m_coeffs[m_hops[e].coeff]);
    }
  }
}

void PlanBody::column_sizes(const std::int64_t *number, const std::int64_t *start, std::int64_t *sizes) const {
  std::fill(sizes, sizes + m_row.size(), 0);
  each_element(number, start, [&](Row column, std::int64_t, Complex) { ++sizes[column]; });
}

void PlanBody::columns(const std::int64_t *number, const std::int64_t *start, std::int64_t *next, std::int64_t *rows,
                       Complex *values) const {
  each_element(number, start, [&](Row column, std::int64_t row, Complex value) {
    const std::int64_t at = next[column]++;
    rows[at] = row;
    values[at] = value;
  });
}

template <int W> class PlanOf final : public PlanBody {
public:
  PlanOf(std::shared_ptr<const Program<W>> program, const Word *keys, std::size_t n, std::size_t n_ranks,
         const KeyBloom *keep)
      : PlanBody(n_ranks, program->real, program->coeffs), m_program(std::move(program)) {
    split_rows(keys, n);
    lead_strings();
    hops();
    rows_out(keep);
  }

  void keys(std::size_t first, std::size_t last, const std::int64_t *start, Word *out) const override {
    std::vector<std::int64_t> next(start, start + m_n_ranks);
    for (std::size_t t = first; t < last; ++t) {
      for (std::size_t k = m_out_ptr[t]; k < m_out_ptr[t + 1]; ++k) {
        if (m_out[k].rank == kNobody) continue;
        Key<W> key = m_rests[t];
        key.w[0] |= m_leads[m_out[k].lead];
        std::memcpy(out + W * next[m_out[k].rank]++, key.w, sizeof key);
      }
    }
  }

  std::size_t bytes() const override { return PlanBody::bytes() + bytes_of(m_rests) + bytes_of(m_go); }

private:
  static constexpr std::int32_t kNever = -1;

  void split_rows(const Word *keys, std::size_t n);
  void lead_strings();
  void hops();
  void rows_out(const KeyBloom *keep);

  std::shared_ptr<const Program<W>> m_program;
  std::size_t m_n_lead_in{0};
  std::vector<Key<W>> m_rests;
  std::vector<std::int32_t> m_go; // [i * n_actions + a]: where action a takes lead i, as number << 1 | odd
};

// Numbers the distinct rests and leads of the input, and lists the rows of every rest.
template <int W> void PlanOf<W>::split_rows(const Word *words, std::size_t n) {
  const Program<W> &op = *m_program;
  if (n >= kNoRow) throw Unsupported("too many determinants on one rank");
  KeyTable<W> rests(n / 2 + 64);
  KeyTable<1> leads(256);
  std::vector<Row> rest(n);
  std::vector<Small> lead(n);
  rests.each(n, [&](std::size_t r) { return op.rest_part(load<W>(words, r)); },
             [&](std::size_t r, const Key<W> &key, Word hash) { rest[r] = rests.number(key, hash); });
  for (std::size_t r = 0; r < n; ++r) {
    const Key<1> bits{{words[W * r] & op.lead_mask}};
    lead[r] = static_cast<Small>(leads.number(bits, bits.hash()));
    if (leads.keys.size() > kSmallLimit) throw Unsupported("too many different impurity parts");
  }
  m_n_in = rests.keys.size();
  m_rests = std::move(rests.keys);
  m_n_lead_in = leads.keys.size();
  for (const auto &key : leads.keys) m_leads.push_back(key.w[0]);
  m_row_ptr.assign(m_n_in + 1, 0);
  for (std::size_t r = 0; r < n; ++r) ++m_row_ptr[rest[r] + 1];
  for (std::size_t s = 0; s < m_n_in; ++s) m_row_ptr[s + 1] += m_row_ptr[s];
  m_row.resize(n);
  m_row_lead.resize(n);
  std::vector<Row> next(m_row_ptr.begin(), m_row_ptr.end() - 1);
  for (std::size_t r = 0; r < n; ++r) {
    const Row at = next[rest[r]]++;
    m_row[at] = static_cast<Row>(r);
    m_row_lead[at] = lead[r];
  }
  m_rest_diag.assign(m_n_in, 0.0);
  for (const auto &string : op.on_rest) {
    for (std::size_t s = 0; s < m_n_in; ++s) {
      Word bad = 0;
      for (int j = 0; j < W; ++j) bad |= (m_rests[s].w[j] & string.care.w[j]) ^ string.need.w[j];
      if (bad == 0) m_rest_diag[s] += string.coeff;
    }
  }
}

// What the strings on the lead alone make of every lead of the input, and where the other strings take it.
template <int W> void PlanOf<W>::lead_strings() {
  const Program<W> &op = *m_program;
  KeyTable<1> numbers(4 * m_leads.size() + 64);
  for (const Word lead : m_leads) {
    numbers.number(Key<1>{{lead}}, Key<1>{{lead}}.hash());
    m_lead_kept.push_back(op.allows_lead(lead));
  }
  const auto kept_number = [&](Word lead) { // of a lead inside the bounds, else kNever
    const Key<1> key{{lead}};
    const Row n = numbers.number(key, key.hash());
    if (n >= kSmallLimit) throw Unsupported("too many different impurity parts");
    if (n == m_leads.size()) {
      m_leads.push_back(lead);
      m_lead_kept.push_back(op.allows_lead(lead));
    }
    return m_lead_kept[n] ? static_cast<std::int32_t>(n) : kNever;
  };
  std::vector<Complex> total; // per lead that is reached from the current one
  std::vector<double> size;   // and of the terms, all taken positive
  std::vector<Row> stamp, reached;
  const std::size_t n_actions = op.actions.size();
  m_link_ptr.push_back(0);
  m_lead_diag.assign(m_n_lead_in, 0.0);
  m_go.assign(m_n_lead_in * n_actions, kNever);
  for (std::size_t i = 0; i < m_n_lead_in; ++i) {
    const Word lead = m_leads[i];
    reached.clear();
    for (const auto &string : op.on_lead) {
      if (!string.action.fires(lead)) continue;
      const Complex c = string.action.odd(lead) ? -string.coeff : string.coeff;
      if (string.action.flip == 0) {
        m_lead_diag[i] += c;
        continue;
      }
      const std::int32_t j = kept_number(lead ^ string.action.flip);
      if (j == kNever) continue;
      const auto to = static_cast<std::size_t>(j);
      if (to >= stamp.size()) {
        stamp.resize(2 * m_leads.size(), kNoRow);
        total.resize(stamp.size());
        size.resize(stamp.size());
      }
      if (stamp[to] != i) {
        stamp[to] = static_cast<Row>(i);
        total[to] = 0.0;
        size[to] = 0.0;
        reached.push_back(static_cast<Row>(to));
      }
      total[to] += c;
      size[to] += std::abs(c);
    }
    for (const Row to : reached) {
      if (std::abs(total[to]) <= kCancelled * size[to]) continue; // or it would be a row that H does not reach
      m_link_to.push_back(static_cast<Small>(to));
      m_link_coeff.push_back(total[to]);
    }
    m_link_ptr.push_back(static_cast<Row>(m_link_to.size()));
    for (std::size_t a = 0; a < n_actions; ++a) {
      if (!op.actions[a].fires(lead)) continue;
      const std::int32_t j = kept_number(lead ^ op.actions[a].flip);
      if (j != kNever) m_go[i * n_actions + a] = j << 1 | static_cast<std::int32_t>(op.actions[a].odd(lead));
    }
  }
}

// Every contribution of a string that acts on the rest, listed by the rest it leads to.
template <int W> void PlanOf<W>::hops() {
  const Program<W> &op = *m_program;
  const std::size_t n_ops = op.n_rest_ops, n_actions = op.actions.size();
  KeyTable<W> table(4 * m_n_in + 64);
  for (const auto &rest : m_rests) {
    table.number(rest, rest.hash());
    m_rest_kept.push_back(op.allows_rest(rest));
  }
  struct Found {
    Row to;
    Hop hop;
  };
  Pieces<Found> found;
  struct Target {
    Key<W> key;
    Word hash;
    std::size_t first; // its contributions in `made`
  };
  std::vector<Target> targets(n_ops + 1);
  std::vector<Hop> made;
  std::vector<std::uint8_t> fires(op.stride);
  for (std::size_t s = 0; s < m_n_in; ++s) {
    const Key<W> rest = table.keys[s];
    for (std::size_t u = 0; u < op.stride; ++u) {
      Word bad = 0;
      for (std::size_t j = 0; j < W; ++j) bad |= (rest.w[j] & op.care[j * op.stride + u]) ^ op.need[j * op.stride + u];
      fires[u] = bad == 0;
    }
    made.clear();
    std::size_t n_targets = 0;
    for (std::size_t u = 0; u < n_ops; ++u) {
      if (!fires[u]) continue;
      Key<W> to;
      Word parity = 0;
      for (std::size_t j = 0; j < W; ++j) {
        to.w[j] = rest.w[j] ^ op.flip[j * op.stride + u];
        parity ^= rest.w[j] & op.below[j * op.stride + u];
      }
      const auto odd = static_cast<std::uint32_t>(__builtin_popcountll(parity) & 1);
      const std::size_t first = made.size();
      for (Row r = m_row_ptr[s]; r < m_row_ptr[s + 1]; ++r) {
        const std::int32_t *go = m_go.data() + m_row_lead[r] * n_actions;
        for (std::size_t q = op.user_ptr[u]; q < op.user_ptr[u + 1]; ++q) {
          const std::int32_t g = go[op.users[q].action];
          if (g == kNever) continue;
          const std::uint32_t coeff = op.users[q].coeff ^ odd ^ static_cast<std::uint32_t>(g & 1);
          made.push_back({m_row[r], static_cast<Small>(g >> 1), static_cast<Small>(coeff)});
        }
      }
      if (made.size() == first) continue;
      targets[n_targets] = {to, to.hash(), first};
      table.prefetch(targets[n_targets++].hash);
    }
    targets[n_targets].first = made.size();
    for (std::size_t i = 0; i < n_targets; ++i) {
      const Row to = table.number(targets[i].key, targets[i].hash);
      if (to == m_rest_kept.size()) m_rest_kept.push_back(op.allows_rest(targets[i].key));
      if (!m_rest_kept[to]) continue;
      for (std::size_t k = targets[i].first; k < targets[i + 1].first; ++k) found.push({to, made[k]});
    }
  }
  m_rests = std::move(table.keys);
  m_hop_ptr.assign(m_rests.size() + 1, 0);
  found.each([&](const Found &f) { ++m_hop_ptr[f.to + 1]; });
  for (std::size_t t = 0; t < m_rests.size(); ++t) m_hop_ptr[t + 1] += m_hop_ptr[t];
  m_hops.resize(found.size());
  std::vector<std::size_t> next(m_hop_ptr.begin(), m_hop_ptr.end() - 1);
  found.each([&](const Found &f) { m_hops[next[f.to]++] = f.hop; }, true);
}

// The rows of every part, and the rank that owns each.
template <int W> void PlanOf<W>::rows_out(const KeyBloom *keep) {
  const Program<W> &op = *m_program;
  const std::size_t n_lead = m_leads.size(), n_both = op.both_forms.size();
  // The owner's hash is a sum over the bytes of a determinant: that of the lead plus that of the rest.
  std::vector<Word> lead_hash(n_lead);
  std::vector<long> lead_sum(n_lead * n_both), rest_sum(n_both);
  for (std::size_t j = 0; j < n_lead; ++j) {
    Key<W> key{};
    key.w[0] = m_leads[j];
    lead_hash[j] = SlaterDeterminant<Word>::routing_hash_of(key.w, W);
    for (std::size_t f = 0; f < n_both; ++f) lead_sum[j * n_both + f] = op.both_forms[f].of_lead(m_leads[j]);
  }
  std::vector<Row> stamp(n_lead, kNoRow);
  std::vector<Small> touched;
  m_out_ptr.reserve(m_rests.size() + 1);
  m_out_ptr.push_back(0);
  for (std::size_t t = 0; t < m_rests.size(); ++t) {
    touched.clear();
    const auto touch = [&](Small lead) {
      if (stamp[lead] == t) return;
      stamp[lead] = static_cast<Row>(t);
      touched.push_back(lead);
    };
    if (t < m_n_in && m_rest_kept[t]) {
      for (Row r = m_row_ptr[t]; r < m_row_ptr[t + 1]; ++r) {
        const Small i = m_row_lead[r];
        if (m_lead_kept[i]) touch(i);
        for (Row e = m_link_ptr[i]; e < m_link_ptr[i + 1]; ++e) touch(m_link_to[e]);
      }
    }
    for (std::size_t e = m_hop_ptr[t]; e < m_hop_ptr[t + 1]; ++e) touch(m_hops[e].lead);
    if (!touched.empty()) {
      const Word rest_hash = SlaterDeterminant<Word>::routing_hash_of(m_rests[t].w, W);
      for (std::size_t f = 0; f < n_both; ++f) rest_sum[f] = op.both_forms[f].of_rest(m_rests[t]);
      for (const Small j : touched) {
        bool wanted = true;
        for (std::size_t f = 0; f < n_both; ++f) wanted &= op.both_forms[f].allows(rest_sum[f] + lead_sum[j * n_both + f]);
        if (wanted && keep != nullptr) {
          Key<W> key = m_rests[t];
          key.w[0] |= m_leads[j];
          wanted = keep->may_contain(key.w, W);
        }
        m_out.push_back({j, wanted ? static_cast<Small>((rest_hash + lead_hash[j]) % m_n_ranks) : kNobody});
      }
    }
    m_out_ptr.push_back(m_out.size());
  }
}

template <int W> class SplitterOf final : public Splitter {
public:
  SplitterOf(const Strings &strings, const std::vector<Bound> &bounds, int lead_bits)
      : m_program(std::make_shared<const Program<W>>(strings, bounds, lead_bits)) {}
  std::unique_ptr<Plan> plan(const Word *keys, std::size_t n, std::size_t n_ranks,
                             const KeyBloom *keep) const override {
    return std::make_unique<PlanOf<W>>(m_program, keys, n, n_ranks, keep);
  }

  void diagonal(const Word *keys, std::size_t n, Complex *out) const override;

private:
  std::shared_ptr<const Program<W>> m_program;
};

// The strings on the lead are added up once per distinct lead. Those on the rest are densities of one orbital each:
// their sum is one number per byte of the determinant, from a table of what the 256 values of that byte make.
template <int W> void SplitterOf<W>::diagonal(const Word *keys, std::size_t n, Complex *out) const {
  const Program<W> &op = *m_program;
  const std::size_t n_both = op.both_forms.size();
  constexpr std::size_t kBytes = 8 * W;
  for (std::size_t u = 0; u < op.n_rest_ops; ++u) {
    Word changes = 0;
    for (std::size_t j = 0; j < W; ++j) changes |= op.flip[j * op.stride + u];
    for (std::size_t q = op.user_ptr[u]; q < op.user_ptr[u + 1]; ++q) {
      if ((changes | op.actions[op.users[q].action].flip) == 0) throw Unsupported("a density across the two parts");
    }
  }
  std::vector<Complex> table(256 * kBytes, 0.0);
  for (const auto &string : op.on_rest) {
    int filled_bits = 0, bit = 0;
    for (int j = 0; j < W; ++j) {
      if (string.care.w[j] != 0) bit = 64 * j + __builtin_ctzll(string.care.w[j]);
      filled_bits += __builtin_popcountll(string.care.w[j]);
    }
    if (filled_bits != 1) throw Unsupported("a density of more than one orbital outside the interaction");
    const bool needs = (string.need.w[bit / 64] >> (bit % 64)) & 1;
    for (std::size_t v = 0; v < 256; ++v) {
      if (((v >> (bit % 8)) & 1) == needs) table[256 * (bit / 8) + v] += string.coeff;
    }
  }
  struct Lead {
    Complex energy;
    bool kept;
  };
  KeyTable<1> numbers(256);
  std::vector<Lead> leads;
  std::vector<long> lead_sum; // of the restrictions on both parts
  for (std::size_t r = 0; r < n; ++r) {
    const Key<W> key = load<W>(keys, r), rest = op.rest_part(key);
    const Key<1> lead{{key.w[0] & op.lead_mask}};
    const Row i = numbers.number(lead, lead.hash());
    if (i == leads.size()) {
      Lead made{0.0, op.allows_lead(lead.w[0])};
      for (const auto &string : op.on_lead) {
        if (string.action.flip != 0 || !string.action.fires(lead.w[0])) continue;
        made.energy += string.action.odd(lead.w[0]) ? -string.coeff : string.coeff;
      }
      leads.push_back(made);
      for (const auto &form : op.both_forms) lead_sum.push_back(form.of_lead(lead.w[0]));
    }
    bool kept = leads[i].kept && op.allows_rest(rest);
    for (std::size_t f = 0; f < n_both && kept; ++f) {
      kept = op.both_forms[f].allows(op.both_forms[f].of_rest(rest) + lead_sum[i * n_both + f]);
    }
    if (!kept) {
      out[r] = 0.0;
      continue;
    }
    Complex energy = leads[i].energy;
    for (std::size_t b = 0; b < kBytes; ++b) energy += table[256 * b + ((rest.w[b / 8] >> (8 * (b % 8))) & 0xFF)];
    out[r] = energy;
  }
}

template <int P> void add_rows_of(const std::int32_t *slot, std::size_t n, std::size_t width, const double *x, double *y) {
  constexpr std::size_t kAhead = 16;
  const std::size_t p = 2 * (P ? static_cast<std::size_t>(P) : width);
  for (std::size_t i = 0; i < n; ++i) {
    if (i + kAhead < n && slot[i + kAhead] >= 0) __builtin_prefetch(y + p * static_cast<std::size_t>(slot[i + kAhead]), 1);
    if (slot[i] < 0) continue;
    double *row = y + p * static_cast<std::size_t>(slot[i]);
    for (std::size_t c = 0; c < p; ++c) row[c] += x[p * i + c];
  }
}

} // namespace

std::shared_ptr<const Splitter> make_splitter(const Strings &strings, const std::vector<Bound> &bounds,
                                              std::int64_t lead_bits) {
  if (lead_bits > 64) throw Unsupported("the interaction reaches beyond the first 64 orbitals");
  const int bits = static_cast<int>(lead_bits);
  switch (strings.n_words) {
  case 1: return std::make_shared<SplitterOf<1>>(strings, bounds, bits);
  case 2: return std::make_shared<SplitterOf<2>>(strings, bounds, bits);
  case 3: return std::make_shared<SplitterOf<3>>(strings, bounds, bits);
  case 4: return std::make_shared<SplitterOf<4>>(strings, bounds, bits);
  default: throw Unsupported("determinants of more than 256 orbitals");
  }
}

void add_rows(const std::int32_t *slot, std::size_t n, std::size_t width, const Complex *x, Complex *y) {
  const auto *from = reinterpret_cast<const double *>(x);
  auto *to = reinterpret_cast<double *>(y);
  switch (width) {
  case 1: return add_rows_of<1>(slot, n, width, from, to);
  case 2: return add_rows_of<2>(slot, n, width, from, to);
  case 3: return add_rows_of<3>(slot, n, width, from, to);
  case 4: return add_rows_of<4>(slot, n, width, from, to);
  default: return add_rows_of<0>(slot, n, width, from, to);
  }
}

} // namespace split_apply

std::unique_ptr<split_apply::Plan> ManyBodyOperator::split_plan(const std::uint64_t *keys, std::size_t n,
                                                                std::size_t n_words, std::size_t n_ranks,
                                                                const KeyBloom *keep,
                                                                const WindowPtr &window) const {
  return splitter(n_words, window).plan(keys, n, n_ranks, keep);
}

void ManyBodyOperator::split_diagonal(const std::uint64_t *keys, std::size_t n, std::size_t n_words,
                                      std::complex<double> *out, const WindowPtr &window) const {
  splitter(n_words, window).diagonal(keys, n, out);
}

const split_apply::Splitter &ManyBodyOperator::splitter(std::size_t n_words, const WindowPtr &window) const {
  build_flat_representation();
  use_window(window);
  if (m_splitter && m_splitter_words == n_words) return *m_splitter;
  if (m_fire_nc != n_words) build_fire_masks(n_words);
  // The lead has every orbital that a string of more than two operators touches, so only one-body strings reach the
  // rest.
  int64_t lead_bits = 0;
  for (std::size_t t = 0; t < m_flat_coeffs.size(); ++t) {
    if (m_flat_offsets[t + 1] - m_flat_offsets[t] <= 2) continue;
    for (std::size_t i = m_flat_offsets[t]; i < m_flat_offsets[t + 1]; ++i) {
      const int64_t idx = m_flat_indices[i];
      lead_bits = std::max(lead_bits, (idx >= 0 ? idx : -(idx + 1)) + 1);
    }
  }
  std::vector<SCALAR> coeff(m_signed_coeff);
  for (std::size_t t = 0; t < coeff.size(); ++t) {
    if (m_flat_density[t]) coeff[t] = m_density_coeff[t];
  }
  const split_apply::Strings strings{m_flat_coeffs.size(), n_words,       m_fire_tpad,        m_fire_occ.data(),
                                     m_fire_vac.data(),    m_flip.data(), m_sign_mask.data(), coeff.data()};
  std::vector<split_apply::Bound> bounds;
  for (std::size_t f = 0; window && f < window->forms().size(); ++f) {
    const OccupationWindow::Form &form = window->forms()[f];
    split_apply::Bound bound{form.bounds.first, form.bounds.second, {}};
    for (const auto &[weight, mask] : form.groups) {
      bound.groups.emplace_back(weight, std::vector<uint64_t>(mask.begin(), mask.end()));
    }
    bounds.push_back(std::move(bound));
  }
  m_splitter = split_apply::make_splitter(strings, bounds, lead_bits);
  m_splitter_words = n_words;
  return *m_splitter;
}
