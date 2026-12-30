#ifndef MANYBODYOPERATOR_H
#define MANYBODYOPERATOR_H

#include "ManyBodyBlockState.h"
#include "SlaterDeterminant.h"
#include <complex>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace split_apply {
class Plan;
class Splitter;
} // namespace split_apply

/**
 * @brief True when compiled with the opt-in threaded apply
 * (IMPURITYMODEL_PARALLEL=1).
 *
 * The threaded merge changes the duplicate-accumulation order, so bit-for-bit
 * reproducibility of apply results is a serial-build property; tests use this
 * to choose exact vs tolerance assertions.
 */
bool apply_parallel_build() noexcept;

/**
 * @brief Bloom filter over determinant keys: no false negatives, a few false
 * positives.
 *
 * Lets apply() drop, as they are generated, the out-determinants a caller
 * will never read (the GF moments' third order only reads (H - E) s1 on the
 * support of s1, 28-43% of its rows on CrI3). The hash depends only on the key
 * chunks, so a filter built on every rank and OR-reduced word by word (the
 * words are exposed for that) answers for the whole distributed support: a
 * rank cannot test membership of a determinant another rank owns, but it can
 * test the filter. A false positive only emits a row the caller multiplies by
 * zero.
 */
class KeyBloom {
public:
  /// 2^log2_bits bits (at least 64), all clear.
  explicit KeyBloom(unsigned log2_bits)
      : m_words(std::size_t{1} << (log2_bits < word_shift ? 0 : log2_bits - word_shift), 0),
        m_mask((std::uint64_t{1} << (log2_bits < word_shift ? word_shift : log2_bits)) - 1) {}

  void insert(const std::uint64_t *key, std::size_t n) noexcept {
    std::uint64_t h1 = 0, h2 = 0;
    hashes(key, n, h1, h2);
    for (unsigned i = 0; i < k_hashes; ++i) {
      const std::uint64_t bit = (h1 + i * h2) & m_mask;
      m_words[bit >> word_shift] |= std::uint64_t{1} << (bit & bit_in_word);
    }
  }

  /// Insert every determinant of @p block (its keys; amplitudes are ignored).
  void insert_keys(const ManyBodyBlockState &block) noexcept {
    for (std::size_t r = 0; r < block.rows(); ++r) {
      const auto kv = block.key_view(r);
      insert(kv.data(), kv.size());
    }
  }

  [[nodiscard]] bool may_contain(const std::uint64_t *key,
                                 std::size_t n) const noexcept {
    std::uint64_t h1 = 0, h2 = 0;
    hashes(key, n, h1, h2);
    for (unsigned i = 0; i < k_hashes; ++i) {
      const std::uint64_t bit = (h1 + i * h2) & m_mask;
      if (!(m_words[bit >> word_shift] & (std::uint64_t{1} << (bit & bit_in_word)))) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] std::uint64_t *words() noexcept { return m_words.data(); }
  [[nodiscard]] std::size_t n_words() const noexcept { return m_words.size(); }

private:
  static constexpr unsigned k_hashes = 3;
  static constexpr unsigned word_shift = 6;          // 64-bit words
  static constexpr std::uint64_t bit_in_word = 63;

  static std::uint64_t mix(std::uint64_t z) noexcept {
    // splitmix64 finalizer
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  static void hashes(const std::uint64_t *key, std::size_t n, std::uint64_t &h1,
                     std::uint64_t &h2) noexcept {
    std::uint64_t h = 0x9E3779B97F4A7C15ULL ^ n;
    for (std::size_t i = 0; i < n; ++i) {
      h = mix(h ^ key[i]);
    }
    h1 = h;
    h2 = mix(h ^ 0xD6E8FEB86659FD93ULL) | 1; // odd: the k probes stay distinct
  }

  std::vector<std::uint64_t> m_words;
  std::uint64_t m_mask;
};

/**
 * @class ManyBodyOperator
 * @brief Represents a quantum many-body operator in second quantization.
 *
 * This class stores a collection of creation and annihilation operator
 * sequences along with their corresponding complex amplitudes. It provides
 * functionality to apply the operator to a shared-support block of many-body
 * state vectors (ManyBodyBlockState), with support for multithreading (when
 * PARALLEL is defined) and restriction masks to filter allowed states.
 */
class ManyBodyOperator {

public:
  template <typename T> struct Comparer {
    bool operator()(const std::vector<T> &a,
                    const std::vector<T> &b) const noexcept {
      size_t i;
      for (i = 0; i < std::min(a.size(), b.size()); i++) {
        if (a[i] < b[i]) {
          return true;
        } else if (a[i] > b[i]) {
          return false;
        }
      }
      return i >= a.size();
    }
  };
  using SCALAR = std::complex<double>;
  using OPS = std::vector<int64_t>;
  using OPS_VEC = std::vector<OPS>;
  using SCALAR_VEC = std::vector<SCALAR>;
  using SLATER = SlaterDeterminant<uint64_t>;
  using Restrictions =
      std::vector<std::pair<std::vector<size_t>, std::pair<size_t, size_t>>>;
  // Weighted-sum restrictions: each entry is a list of (integer weight, orbital
  // subset) groups together with an inclusive [q_min, q_max] bound on the
  // weighted occupation sum  sum_w  w * (#occupied orbitals in that group).
  // Lets a charge like S_z = sum +-1 n_i (after scaling to integer weights) or
  // L_z = sum m_l n_i be expressed, which a plain subset-occupation bound
  // cannot.
  using WeightedRestrictions =
      std::vector<std::pair<std::vector<std::pair<long, std::vector<size_t>>>,
                            std::pair<long, long>>>;

public:
  using key_type = OPS;
  using mapped_type = SCALAR;
  using value_type = std::pair<key_type, mapped_type>;
  using size_type = std::vector<value_type>::size_type;
  using difference_type = std::vector<std::pair<OPS, SCALAR>>::difference_type;
  using reference = std::pair<const key_type &, mapped_type &>;
  using const_reference = std::pair<const key_type &, const mapped_type &>;
  using compare_type = Comparer<OPS::value_type>;
  using iterator = std::vector<value_type>::iterator;
  using const_iterator = std::vector<value_type>::const_iterator;
  using reverse_iterator = std::vector<value_type>::reverse_iterator;
  using const_reverse_iterator =
      std::vector<value_type>::const_reverse_iterator;

  ManyBodyOperator() = default;
  ManyBodyOperator(const ManyBodyOperator &) = default;
  ManyBodyOperator(ManyBodyOperator &&) = default;
  ~ManyBodyOperator() = default;
  ManyBodyOperator &operator=(const ManyBodyOperator &) = default;
  ManyBodyOperator &operator=(ManyBodyOperator &&) = default;

  ManyBodyOperator(const std::vector<value_type> &);
  ManyBodyOperator(std::vector<value_type> &&);
  ManyBodyOperator(const OPS_VEC &, const SCALAR_VEC &);
  ManyBodyOperator(OPS_VEC &&, SCALAR_VEC &&);

  /**
   * @brief Configure orbital occupation constraints.
   */
  void build_restriction_mask(const Restrictions &restrictions) noexcept;

  /**
   * @brief Configure weighted-sum occupation constraints (e.g. S_z, L_z).
   */
  void build_weighted_restriction_mask(
      const WeightedRestrictions &restrictions) noexcept;

  /**
   * @brief Apply this operator to a shared-support block of p vectors.
   *
   * The term loop, fermion sign, restriction check and accumulator hash
   * operation run once per (determinant, term); the p amplitudes are emitted
   * with p fused multiply-adds. Per-column arithmetic is identical to p
   * independent apply() calls (bit-for-bit at cutoff 0). The cutoff acts on
   * whole rows: a row is kept when ANY column survives the |amp|^2 > cutoff^2
   * test, so the output block keeps its shared support (sub-cutoff residuals
   * in the other columns are retained, unlike per-column pruning).
   *
   * With @p keep, an out-determinant the filter rules out is not emitted, as
   * if a restriction excluded it; every kept row accumulates the same terms in
   * the same order, so its amplitudes are bit-identical to the unfiltered
   * apply's. The input determinant's own (diagonal) row is filtered the same
   * way.
   */
  [[nodiscard]] ManyBodyBlockState apply(const ManyBodyBlockState &block,
                                         double cutoff = 0,
                                         const KeyBloom *keep = nullptr) const;

  /**
   * @brief The diagonal matrix elements <D|H|D> for every determinant of
   * @p block, in row order. Amplitudes and width are ignored: only the keys
   * are read.
   *
   * Exactly the `diag_accum` half of apply(): the same sums in the same order,
   * over only the terms that map a determinant to itself (the density terms
   * and the other strings flagged m_flat_diagonal), and emitting no rows at
   * all. So the result is bit-identical to reading back row D of `apply()` applied to the
   * single-determinant state {D: 1} -- no off-diagonal term can contribute to
   * that row, because a term maps D to D for one determinant only if its
   * created and annihilated multisets agree, which makes it diagonal for every
   * determinant.
   *
   * This exists because Epstein-Nesbet PT2 needs <D|H|D> and nothing else,
   * while obtaining it from apply() costs the whole off-diagonal image: the
   * CIPSI selection round measured a 10:1 ratio of rows built to rows read
   * (doc/plans/dc_smo_memory.md round 9). Cost is O(rows x diagonal terms)
   * time and O(rows) memory, with no accumulator and no hashing.
   */
  [[nodiscard]] std::vector<std::complex<double>>
  diagonal(const ManyBodyBlockState &block) const;

  /**
   * @brief What this operator, restrictions included, makes of `n` determinants of `n_words` words each, worked out
   * once for any amplitudes (SplitApply.h).
   *
   * The determinants come in any order, no two alike; the output's rows are owned by `n_ranks` ranks, and with @p keep
   * those it rules out are left out. Throws `split_apply::Unsupported` where only apply() will do.
   */
  [[nodiscard]] std::unique_ptr<split_apply::Plan> split_plan(const std::uint64_t *keys, std::size_t n,
                                                              std::size_t n_words, std::size_t n_ranks,
                                                              const KeyBloom *keep = nullptr) const;

  /**
   * @brief diagonal() for `n` determinants of `n_words` words each, in any order: many times faster, and with other
   * rounding. Throws `split_apply::Unsupported` for an operator that split_plan() does not take.
   */
  void split_diagonal(const std::uint64_t *keys, std::size_t n, std::size_t n_words, std::complex<double> *out) const;

  [[nodiscard]] size_type size() const noexcept;
  [[nodiscard]] bool empty() const noexcept;
  bool clear();

  /**
   * @brief Rewrite the STORED terms into canonical normal order.
   *
   * Canonical form: creations before annihilations, each group ascending in
   * orbital, Pauli-vanishing terms dropped, terms equal up to ordering merged,
   * and coefficients below 1e-12 in magnitude removed. Contractions emitted
   * when a creation crosses an annihilation of the same orbital produce shorter
   * terms, down to the constant (empty) term.
   *
   * This is a representation change only: the operator's action on any state is
   * unchanged. Every constructor and every algebraic operation
   * (product/commutator/adjoint/...) leaves the operator canonical, so that
   * algebra actually cancels -- without it A*B - B*A never simplifies. Only the
   * raw map-style mutators (operator[], insert, emplace, non-const at) can
   * break the invariant; they clear the flag and apply() falls back to
   * normal-ordering the flat representation, so correctness never depends on
   * the invariant holding.
   */
  void canonicalize();
  /** @brief Whether the stored terms are known to be in canonical normal order.
   */
  [[nodiscard]] bool is_canonical() const noexcept;

  /**
   * @brief Enable/disable build-time normal ordering of the apply()
   * representation.
   *
   * Only has an observable effect on an operator whose stored terms are NOT
   * canonical, i.e. one mutated through operator[] / insert / emplace after
   * construction -- everything built through a constructor or through the
   * algebra is canonical already, and its flat representation is a plain copy
   * of the stored terms either way. Disabling it on such an operator makes
   * apply() run the raw, unordered term strings.
   */
  void set_normal_ordering(bool enable) noexcept;
  [[nodiscard]] bool normal_ordering() const noexcept;
  /** @brief Number of terms in the (possibly normal-ordered) apply()
   * representation. */
  [[nodiscard]] size_type num_flat_terms() const;

  /**
   * @brief Coefficient of the identity, i.e. the amplitude of the empty term.
   *
   * A constant is just the zero-length operator string: it needs no orbitals
   * and no ladder operators, and apply() already handles it through the
   * number-operator fast path with an empty occupancy mask. Building z*I as
   * `z*(n_i + (1 - n_i))` -- two single-particle terms on the same orbital --
   * is the same operator the long way round.
   */
  [[nodiscard]] mapped_type constant() const noexcept;
  /**
   * @brief Set the identity coefficient, dropping the term when it is zero.
   *
   * Keeps the operator canonical: the empty key IS in canonical form and sorts
   * before every other term, so this is not one of the invariant-breaking raw
   * mutators.
   */
  void set_constant(mapped_type) noexcept;

  ManyBodyOperator &operator+=(const ManyBodyOperator &) noexcept;
  ManyBodyOperator &operator-=(const ManyBodyOperator &) noexcept;
  /**
   * @brief Operator composition: `(A *= B)` acts as A(B|psi>).
   *
   * Each pair of terms concatenates its operator strings. Terms are stored
   * rightmost-first (apply order), so the RIGHT factor's string is laid down
   * first -- writing them the other way round silently computes B*A.
   *
   * The result is canonicalized, which is what makes the product usable: the
   * raw concatenation has |A|*|B| terms of combined length, and normal ordering
   * merges and cancels them back down. Cost is still |A|*|B| pairs before that
   * cancellation, so this is for small operators (a few ladder operators, a
   * transition operator, an impurity-only interaction) -- squaring a full
   * Hamiltonian is not tractable.
   */
  ManyBodyOperator &operator*=(const ManyBodyOperator &);
  /** @brief n-fold product with itself; n == 0 gives the identity. */
  [[nodiscard]] ManyBodyOperator power(unsigned n) const;

  /** @brief Drop every term whose coefficient satisfies |c| <= tol. */
  void prune(double tol) noexcept;

  /**
   * @brief Hermitian adjoint: reverse each operator string, exchange creation
   * with annihilation on the same orbital, and conjugate the coefficient.
   */
  [[nodiscard]] ManyBodyOperator adjoint() const;
  /** @brief Whether the operator equals its adjoint to within `tol`. */
  [[nodiscard]] bool is_hermitian(double tol = 1e-12) const;
  /** @brief (A + A^dagger) / 2. */
  [[nodiscard]] ManyBodyOperator hermitian_part() const;

  /** @brief Sorted, de-duplicated orbital indices this operator acts on. */
  [[nodiscard]] std::vector<int64_t> orbitals() const;
  /**
   * @brief Highest n-body rank present, i.e. ceil(len / 2) over the term
   * strings: 0 for a pure constant, 1 for one-body, 2 for a Coulomb term.
   */
  [[nodiscard]] size_t body_rank() const noexcept;
  /** @brief Whether every coefficient agrees with `other`'s to within `tol`. */
  [[nodiscard]] bool approx_equal(const ManyBodyOperator &other,
                                  double tol) const;
  /** @brief Add a multiple of the identity. */
  ManyBodyOperator &operator+=(mapped_type) noexcept;
  /** @brief Subtract a multiple of the identity. */
  ManyBodyOperator &operator-=(mapped_type) noexcept;
  ManyBodyOperator &operator*=(mapped_type) noexcept;
  ManyBodyOperator &operator/=(mapped_type) noexcept;
  [[nodiscard]] ManyBodyOperator operator-() const noexcept;

  [[nodiscard]] friend ManyBodyOperator
  operator+(const ManyBodyOperator &self, const ManyBodyOperator &other) {
    return ManyBodyOperator{self} += other;
  }

  [[nodiscard]] friend ManyBodyOperator
  operator-(const ManyBodyOperator &self, const ManyBodyOperator &other) {
    return ManyBodyOperator{self} -= other;
  }

  [[nodiscard]] friend ManyBodyOperator
  operator*(const ManyBodyOperator &self, const ManyBodyOperator &other) {
    return ManyBodyOperator{self} *= other;
  }

  [[nodiscard]] friend ManyBodyOperator operator+(const ManyBodyOperator &self,
                                                  mapped_type s) {
    return ManyBodyOperator{self} += s;
  }

  [[nodiscard]] friend ManyBodyOperator operator+(mapped_type s,
                                                  const ManyBodyOperator &o) {
    return o + s;
  }

  [[nodiscard]] friend ManyBodyOperator operator-(const ManyBodyOperator &self,
                                                  mapped_type s) {
    return ManyBodyOperator{self} -= s;
  }

  /** @brief s*I - op (note the operand order: this is not -(op - s)). */
  [[nodiscard]] friend ManyBodyOperator operator-(mapped_type s,
                                                  const ManyBodyOperator &o) {
    return -o += s;
  }

  [[nodiscard]] friend ManyBodyOperator operator*(const ManyBodyOperator &self,
                                                  mapped_type s) {
    return ManyBodyOperator{self} *= s;
  }

  [[nodiscard]] friend ManyBodyOperator operator*(mapped_type s,
                                                  const ManyBodyOperator &o) {
    return o * s;
  }

  [[nodiscard]] friend ManyBodyOperator operator/(const ManyBodyOperator &self,
                                                  mapped_type s) {
    return ManyBodyOperator{self} /= s;
  }

  [[nodiscard]] bool operator==(const ManyBodyOperator &other) const {
    return this->m_ops == other.m_ops;
  }
  [[nodiscard]] bool operator!=(const ManyBodyOperator &other) const {
    return !(*this == other);
  }
  mapped_type &operator[](const key_type &key);
  mapped_type &operator[](key_type &&key);

  mapped_type &at(const key_type &key);
  const mapped_type &at(const key_type &key) const;

  std::pair<iterator, bool> insert(const value_type &val);
  std::pair<iterator, bool> insert(value_type &&val);
  iterator insert(iterator pos, const value_type &val);
  iterator insert(iterator pos, value_type &&val);
  template <class InputIt> void insert(InputIt first, InputIt last);
  void insert(std::initializer_list<value_type> l);

  template <class... Args> std::pair<iterator, bool> emplace(Args &&...args);
  template <class... Args>
  iterator emplace_hint(const_iterator hint, Args &&...args);

  iterator erase(iterator pos);
  iterator erase(const_iterator pos);
  iterator erase(const_iterator first, const_iterator last);
  size_type erase(const key_type &key);

  void swap(ManyBodyOperator &other) noexcept { m_ops.swap(other.m_ops); }

  [[nodiscard]] iterator find(const key_type &);
  [[nodiscard]] iterator find(iterator, iterator, const key_type &);
  [[nodiscard]] const_iterator find(const key_type &key) const;
  [[nodiscard]] const_iterator find(const_iterator, const_iterator,
                                    const key_type &) const;
  template <class K> [[nodiscard]] iterator find(const K &);
  template <class K> [[nodiscard]] iterator find(iterator, iterator, const K &);
  template <class K> [[nodiscard]] const_iterator find(const K &) const;
  template <class K>
  [[nodiscard]] const_iterator find(const_iterator, const_iterator,
                                    const K &) const;

  [[nodiscard]] iterator lower_bound(const key_type &);
  [[nodiscard]] const_iterator lower_bound(const key_type &) const;
  template <class K> [[nodiscard]] iterator lower_bound(const K &);
  template <class K> [[nodiscard]] const_iterator lower_bound(const K &) const;

  [[nodiscard]] iterator upper_bound(const key_type &ey);
  [[nodiscard]] const_iterator upper_bound(const key_type &ey) const;
  template <class K> [[nodiscard]] iterator upper_bound(const K &);
  template <class K> [[nodiscard]] const_iterator upper_bound(const K &) const;

  [[nodiscard]] iterator begin() { return m_ops.begin(); }
  [[nodiscard]] const_iterator begin() const { return m_ops.begin(); }
  [[nodiscard]] const_iterator cbegin() const noexcept {
    return m_ops.cbegin();
  }
  [[nodiscard]] iterator end() { return m_ops.end(); }
  [[nodiscard]] const_iterator end() const { return m_ops.end(); }
  [[nodiscard]] const_iterator cend() const noexcept { return m_ops.cend(); }
  [[nodiscard]] reverse_iterator rbegin() { return m_ops.rbegin(); }
  [[nodiscard]] const_reverse_iterator rbegin() const { return m_ops.rbegin(); }
  [[nodiscard]] const_reverse_iterator crbegin() const noexcept {
    return m_ops.crbegin();
  }
  [[nodiscard]] reverse_iterator rend() { return m_ops.rend(); }
  [[nodiscard]] const_reverse_iterator rend() const { return m_ops.rend(); }
  [[nodiscard]] const_reverse_iterator crend() const noexcept {
    return m_ops.crend();
  }

private:
  std::vector<std::pair<key_type, mapped_type>> m_ops;

  std::tuple<std::vector<SLATER>, std::vector<size_t>,
             std::vector<size_t>>
      m_restrictions_mask;

  // For each weighted restriction: a list of (weight, precomputed bitmask)
  // groups and the inclusive [q_min, q_max] bound on the weighted occupation
  // sum.
  std::vector<std::pair<std::vector<std::pair<long, SLATER>>,
                        std::pair<long, long>>>
      m_weighted_restrictions_mask;

  bool m_normal_order{true};
  // True when m_ops is known to be in canonical normal order (see
  // canonicalize()). Set by canonicalize(), preserved by the algebraic
  // operations, cleared by the raw map-style mutators. Purely an optimization
  // hint for build_flat_representation: when set, the flat rep is a copy of
  // m_ops and the normal-ordering recursion is skipped.
  bool m_canonical{false};
  mutable bool m_flat_dirty{true};
  mutable std::vector<int64_t> m_flat_indices;
  mutable std::vector<size_t> m_flat_offsets;
  mutable std::vector<std::complex<double>> m_flat_coeffs;
  // Per-term flag (1 = diagonal): the created-orbital multiset equals the
  // annihilated-orbital multiset, so the term maps every occupation basis state
  // to itself up to a scalar. Lets apply() accumulate all diagonal terms of one
  // input SD into a single output insert. Constants (zero operators) are
  // diagonal.
  mutable std::vector<uint8_t> m_flat_diagonal;
  // Per-term flag (1 = pure number-operator product, e.g. n_i, n_i n_j, or a
  // constant): balanced + all-distinct orbitals AND the build-time all-occupied
  // probe gives a nonzero (occupancy-independent) sign. These get the Phase 2b
  // fast path: a single occupancy AND-test against m_density_mask instead of
  // running create/annihilate, with the constant sign folded into
  // m_density_coeff. Balanced terms that are NOT pure n-products (e.g. c_i
  // c^d_i = 1 - n_i) fail the probe and fall back to the general diagonal path,
  // so correctness never depends on this optimization firing.
  mutable std::vector<uint8_t> m_flat_density;
  mutable std::vector<SLATER> m_density_mask;
  mutable std::vector<std::complex<double>> m_density_coeff;
  void build_flat_representation() const;

  // Restrictions as linear forms for the block apply: form f is sum_g w_g * popcount(state & mask_g), required
  // in [lo_f, hi_f] (a plain count restriction is one group of weight 1). A number-changing term moves each
  // form by a per-term CONSTANT (the net created-minus-annihilated orbitals, weighted), so an output's
  // restriction check is `row value + delta` against the bounds instead of a popcount pass over the output.
  // `m_restr_term_delta` is n_terms x n_forms, row-major, valid while `m_restr_delta_dirty` is clear.
  mutable bool m_restr_delta_dirty{true};
  mutable std::vector<std::vector<std::pair<long, SLATER>>> m_restr_forms;
  mutable std::vector<std::pair<long, long>> m_restr_bounds;
  mutable std::vector<long> m_restr_term_delta;
  mutable std::vector<uint8_t> m_restr_term_neutral; // every form's delta is 0
  void build_restriction_deltas() const;

  // Firing masks for the block apply, for determinants of `m_fire_nc` words (cached; reset when the flat terms
  // change). A term acts on a determinant iff `(state & occ) == occ` and `(state & vac) == 0`, where `occ`/`vac`
  // are the orbitals the operator string finds occupied / empty when it first touches them -- exactly the
  // condition under which applying the operators one by one gives a nonzero sign. A one-body hop c^d_i c_j has
  // occ = {j}, vac = {i}; a density term has occ = its mask, vac = 0. The masks are stored structure-of-arrays,
  // `m_fire_occ[c * m_fire_tpad + t]` for chunk c and term t, with the term count padded to a multiple of 64
  // (`m_fire_tpad`), so one row's firing test over ALL terms is a branch-free, vectorisable sweep that yields a
  // bitmap; apply then visits only the set bits, in term order. A term that can never fire here (an inconsistent
  // string, or an orbital beyond the determinant's width) and every padding slot holds occ = vac = ~0 in word 0,
  // which no state satisfies.
  // `m_term_kind`: 0 off-diagonal string, 1 diagonal string that is no density term, 2 density.
  // What a firing string (kinds 0 and 1) does to a determinant takes no walk over its operators either. The output is
  // `state ^ m_flip`. Every operator contributes the parity of the occupied orbitals below its own, and an operator
  // toggles one orbital, so the parities of the whole string combine into one mask and a constant:
  // sign = (-1)^popcount(state & m_sign_mask), with the constant in `m_signed_coeff` (see `term_sign`).
  // `m_flip` and `m_sign_mask` hold `m_fire_nc` words per term, back to back.
  // Not safe for concurrent `apply` calls on one operator (the lazy builders write these), as before.
  mutable std::size_t m_fire_nc{0};
  mutable std::size_t m_fire_tpad{0};
  mutable std::vector<uint64_t> m_fire_occ;
  mutable std::vector<uint64_t> m_fire_vac;
  mutable std::vector<uint8_t> m_term_kind;
  mutable std::vector<uint64_t> m_flip;
  mutable std::vector<uint64_t> m_sign_mask;
  mutable std::vector<std::complex<double>> m_signed_coeff;
  // Density terms (kind 2) apart from the rest: their coefficients (`m_density_coeff`, sign folded in) split into
  // real and imaginary arrays indexed by term, and a bitmap of which terms they are, so the diagonal contribution
  // of every firing density term is one tight sum over the set bits and one multiply per amplitude column.
  mutable std::vector<double> m_dens_re;
  mutable std::vector<double> m_dens_im;
  mutable std::vector<uint64_t> m_dens_words;
  // The firing masks of the density terms once more, without the other kinds in between, for `diagonal()`: entry k is
  // term `m_only_dens_term[k]` (ascending), laid out and padded as `m_fire_occ`. `m_other_diagonal` lists the
  // diagonal terms that are no density term; normal ordering leaves none.
  mutable std::size_t m_only_dens_tpad{0};
  mutable std::vector<std::size_t> m_only_dens_term;
  mutable std::vector<uint64_t> m_only_dens_occ;
  mutable std::vector<uint64_t> m_only_dens_vac;
  mutable std::vector<std::size_t> m_other_diagonal;
  void build_fire_masks(std::size_t n_chunks) const;
  // The operator as split_plan() needs it, and for determinants of how many words. Made on first use, and dropped by
  // the two builders above that clear the dirty flags: whichever runs first has seen the change.
  const split_apply::Splitter &splitter(std::size_t n_words) const;
  mutable std::shared_ptr<const split_apply::Splitter> m_splitter;
  mutable std::size_t m_splitter_words{0};
  // The state-dependent sign (+1.0 or -1.0) of string `t` on a determinant of `m_fire_nc` words it fires on.
  [[nodiscard]] double term_sign(const uint64_t *state, std::size_t t) const noexcept;

  [[nodiscard]] bool
  state_is_within_restrictions(const SLATER &) const noexcept;
};

/**
 * @brief [A, B] = AB - BA.
 *
 * Term pairs acting on disjoint sets of orbitals are skipped without being
 * formed. Two operator strings on disjoint orbitals satisfy
 * `a b = (-1)^(len_a * len_b) b a`, so such a pair cancels exactly in the
 * commutator unless BOTH strings have odd length. The test is exact, not a
 * tolerance -- it only ever drops pairs whose contribution is identically zero.
 *
 * This is what makes commutators against a large Hamiltonian affordable: [H,
 * c_i] costs one pass over the terms that actually touch orbital i instead of
 * the |H| products of the naive definition.
 */
[[nodiscard]] ManyBodyOperator commutator(const ManyBodyOperator &A,
                                          const ManyBodyOperator &B);

/**
 * @brief {A, B} = AB + BA.
 *
 * Same disjoint-support skip as commutator(), with the opposite parity rule: a
 * disjoint pair cancels in the anticommutator exactly when both strings have
 * odd length (e.g. {c_i, c_j} for i != j).
 */
[[nodiscard]] ManyBodyOperator anticommutator(const ManyBodyOperator &A,
                                              const ManyBodyOperator &B);
#endif // MANYBODYOPERATOR_H
