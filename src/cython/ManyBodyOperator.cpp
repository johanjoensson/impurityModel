#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include "ManyBodyOperator.h"
#include <algorithm>
#include <boost/unordered/unordered_flat_map.hpp>
#include <cassert>
#include <numeric>
#if __cplusplus >= 202002L
#include <bit>
#else
#include <bitset>
#include <climits>
#endif
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>

using SlaterKey = ManyBodyOperator::SLATER;

int set_bits(SlaterKey::value_type byte) noexcept {
#if __cplusplus >= 202002L
  return std::popcount<SlaterKey::value_type>(byte);
#else
  return std::bitset<sizeof(SlaterKey::value_type) * CHAR_BIT>(
             byte)
      .count();
#endif
}

[[nodiscard]] int create(SlaterKey &state,
                         size_t idx) /*noexcept*/ {
  const size_t num_bits{8 * sizeof(SlaterKey::value_type)};
  const size_t state_idx = idx / num_bits;
  if (state_idx >= state.size()) {
    return 0;
  }
  const size_t bit_idx = num_bits - 1 - (idx % num_bits);
  const SlaterKey::value_type mask =
      static_cast<SlaterKey::value_type>(1) << bit_idx;
  if (state[state_idx] & mask) {
    return 0;
  }
  size_t n_set = 0;
  for (size_t i = 0; i < state_idx; i++) {
    n_set += set_bits(state[i]);
  }
  n_set += set_bits(state[state_idx] >> bit_idx);
  state[state_idx] ^= mask;
  return n_set % 2 ? -1 : 1;
}

[[nodiscard]] int annihilate(SlaterKey &state,
                             size_t idx) /*noexcept*/ {
  const size_t num_bits = 8 * sizeof(SlaterKey::value_type);
  const size_t state_idx = idx / num_bits;
  if (state_idx >= state.size()) {
    return 0;
  }
  const size_t bit_idx = num_bits - 1 - (idx % num_bits);
  const SlaterKey::value_type mask =
      static_cast<SlaterKey::value_type>(1) << bit_idx;
  if (!(state[state_idx] & mask)) {
    return 0;
  }
  int n_set = 0;
  for (size_t i = 0; i < state_idx; i++) {
    n_set += set_bits(state[i]);
  }
  state[state_idx] ^= mask;
  n_set += set_bits(state[state_idx] >> bit_idx);
  return n_set % 2 ? -1 : 1;
}

// Undo helper for the in-place apply (Phase 1a): toggle the occupation bit of
// orbital `idx`. Only ever called on orbitals whose create/annihilate already
// succeeded, so `state_idx` is in range. Bit-toggle is its own inverse and
// order-independent, so re-toggling every successfully-applied operator
// restores the determinant to its input value without copying it again per
// term.
static inline void toggle_bit(SlaterKey &state,
                              size_t idx) noexcept {
  const size_t num_bits = 8 * sizeof(SlaterKey::value_type);
  const size_t state_idx = idx / num_bits;
  const size_t bit_idx = num_bits - 1 - (idx % num_bits);
  state[state_idx] ^=
      (static_cast<SlaterKey::value_type>(1) << bit_idx);
}

// Phase 2b fast-path test: are all orbitals in `mask` occupied in `state`?
// Chunks of `mask` beyond `state.size()` would require occupied orbitals the
// determinant cannot hold, so they fail. Zero mask chunks (and the empty mask
// of a constant term) pass.
static inline bool mask_occupied(const SlaterKey &state,
                                 const SlaterKey &mask) noexcept {
  for (size_t j = 0; j < mask.size(); j++) {
    if (mask[j] == 0) {
      continue;
    }
    if (j >= state.size() || (state[j] & mask[j]) != mask[j]) {
      return false;
    }
  }
  return true;
}

// Pack `nw * 64` flag bytes (0x00 / 0xFF, one per term) into `nw` words, bit k of word w = flag 64 w + k.
static inline void pack_flags(const uint8_t *flags, std::size_t nw, uint64_t *words) noexcept {
  for (std::size_t w = 0; w < nw; ++w) {
    const uint8_t *f = flags + w * 64;
#if defined(__AVX2__)
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(f));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(f + 32));
    words[w] = static_cast<uint64_t>(static_cast<uint32_t>(_mm256_movemask_epi8(lo))) |
               (static_cast<uint64_t>(static_cast<uint32_t>(_mm256_movemask_epi8(hi))) << 32);
#else
    // Eight flags per step: gather bit 0 of each byte into the top byte with one multiply (little endian).
    uint64_t word = 0;
    for (std::size_t g = 0; g < 8; ++g) {
      uint64_t v;
      std::memcpy(&v, f + g * 8, sizeof(v));
      const uint64_t bits = ((v & 0x0101010101010101ULL) * 0x0102040810204080ULL) >> 56;
      word |= bits << (8 * g);
    }
    words[w] = word;
#endif
  }
}

// The firing test of every term against one determinant `s` of `NC` words: a branch-free sweep over the
// structure-of-arrays masks that the compiler vectorises, then a pack into a bitmap with bit t set iff term t fires
// (see `ManyBodyOperator::m_fire_occ`). `NC == 0` is the test for a number of words only known at run time, `nc`: it
// takes 64 terms at a time and one word after the other, because a loop over the words of one term does not vectorise.
template <int NC>
static void fire_bitmap(const uint64_t *s, std::size_t nc, const uint64_t *occ, const uint64_t *vac,
                        std::size_t tpad, uint8_t *flags, uint64_t *words) noexcept {
  if constexpr (NC == 0) {
    for (std::size_t first = 0; first < tpad; first += 64) {
      uint64_t wrong[64] = {}; // per term: orbitals it needs occupied that are empty, or empty that are occupied
      for (std::size_t c = 0; c < nc; ++c) {
        const uint64_t *o = occ + c * tpad + first;
        const uint64_t *v = vac + c * tpad + first;
        for (std::size_t k = 0; k < 64; ++k) {
          wrong[k] |= (o[k] & ~s[c]) | (v[k] & s[c]);
        }
      }
      for (std::size_t k = 0; k < 64; ++k) {
        flags[first + k] = wrong[k] == 0 ? 0xFF : 0x00;
      }
    }
  } else {
    for (std::size_t t = 0; t < tpad; ++t) {
      bool f = true;
      for (std::size_t c = 0; c < static_cast<std::size_t>(NC); ++c) {
        const uint64_t o = occ[c * tpad + t];
        f &= ((s[c] & o) == o) & ((s[c] & vac[c * tpad + t]) == 0);
      }
      flags[t] = static_cast<uint8_t>(-static_cast<int>(f));
    }
  }
  pack_flags(flags, tpad / 64, words);
}

using FireFn = void (*)(const uint64_t *, std::size_t, const uint64_t *, const uint64_t *, std::size_t, uint8_t *,
                        uint64_t *);
static FireFn fire_kernel(std::size_t n_words) noexcept {
  return n_words == 1 ? &fire_bitmap<1> : n_words == 2 ? &fire_bitmap<2> : &fire_bitmap<0>;
}

// Is orbital `idx` occupied in `state`? (chunks beyond the determinant are
// empty.)
static inline bool bit_set(const SlaterKey &state,
                           size_t idx) noexcept {
  const size_t num_bits = 8 * sizeof(SlaterKey::value_type);
  const size_t state_idx = idx / num_bits;
  if (state_idx >= state.size()) {
    return false;
  }
  const size_t bit_idx = num_bits - 1 - (idx % num_bits);
  return (state[state_idx] >> bit_idx) & 1U;
}

// Parity (0/1) of the number of occupied orbitals selected by `mask` -- the
// one-body fermion sign exponent. Loops over the actual key_size chunks.
static inline int mask_parity(const SlaterKey &state,
                              const SlaterKey &mask) noexcept {
  int pc = 0;
  const size_t lim = std::min(state.size(), mask.size());
  for (size_t j = 0; j < lim; j++) {
    pc += set_bits(state[j] & mask[j]);
  }
  return pc & 1;
}

// Every constructor leaves the operator canonical (see canonicalize()), so the
// stored terms of anything built from Python or from the algebra are in normal
// order. canonicalize() subsumes initialize_from_ops: it sorts, merges equal
// terms and drops the zeros as part of the rewrite.
ManyBodyOperator::ManyBodyOperator(const std::vector<value_type> &ops)
    : m_ops(ops) {
  canonicalize();
}

bool ManyBodyOperator::empty() const noexcept { return m_ops.empty(); }

bool ManyBodyOperator::clear() {
  m_ops.clear();
  m_flat_dirty = true;
  m_canonical = true; // the empty (zero) operator is trivially canonical
  return true;
}

ManyBodyOperator::ManyBodyOperator(std::vector<value_type> &&ops)
    : m_ops(std::move(ops)) {
  canonicalize();
}

ManyBodyOperator::ManyBodyOperator(const OPS_VEC &ops, const SCALAR_VEC &amps)
    : m_ops() {
  m_ops.reserve(ops.size());
  for (size_t i = 0; i < ops.size(); i++) {
    m_ops.emplace_back(ops[i], amps[i]);
  }
  canonicalize();
}
ManyBodyOperator::ManyBodyOperator(OPS_VEC &&ops, SCALAR_VEC &&amps) : m_ops() {
  m_ops.reserve(ops.size());
  for (size_t i = 0; i < ops.size(); i++) {
    m_ops.emplace_back(std::move(ops[i]), std::move(amps[i]));
  }
  canonicalize();
}

ManyBodyOperator::iterator ManyBodyOperator::find(iterator first, iterator last,
                                                  const key_type &key) {
  return std::lower_bound(
      first, last, key,
      [](const value_type &a, const key_type &b) { return a.first < b; });
}

ManyBodyOperator::iterator ManyBodyOperator::find(const key_type &key) {
  return find(m_ops.begin(), m_ops.end(), key);
}

ManyBodyOperator::const_iterator
ManyBodyOperator::find(const_iterator first, const_iterator last,
                       const key_type &key) const {
  return std::lower_bound(
      first, last, key,
      [](const value_type &a, const key_type &b) { return a.first < b; });
}

ManyBodyOperator::const_iterator
ManyBodyOperator::find(const key_type &key) const {
  return find(m_ops.cbegin(), m_ops.cend(), key);
}

template <class K>
ManyBodyOperator::iterator ManyBodyOperator::find(const K &key) {
  return find(m_ops.begin(), m_ops.end(), static_cast<key_type>(key));
}

template <class K>
ManyBodyOperator::const_iterator ManyBodyOperator::find(const K &key) const {
  return find(m_ops.cbegin(), m_ops.cend(), static_cast<key_type>(key));
}

// The raw map-style accessors hand out a mutable reference to a coefficient and
// may insert an arbitrary (possibly non-normal-ordered) key, so they have to
// invalidate BOTH caches conservatively: the flat representation, because the
// caller is about to write a new amplitude through the returned reference, and
// the canonical flag, because the new key need not be in normal order.
ManyBodyOperator::mapped_type &
ManyBodyOperator::operator[](const key_type &key) {
  auto it = find(key);
  if (it == m_ops.end() || it->first != key) {
    it = m_ops.emplace(it, key, mapped_type{});
    m_canonical = false;
  }
  m_flat_dirty = true;
  return it->second;
}

ManyBodyOperator::mapped_type &ManyBodyOperator::operator[](key_type &&key) {
  auto it = find(key);
  if (it == m_ops.end() || it->first != key) {
    it = m_ops.emplace(it, std::move(key), mapped_type{});
    m_canonical = false;
  }
  m_flat_dirty = true;
  return it->second;
}

ManyBodyOperator::mapped_type &ManyBodyOperator::at(const key_type &key) {
  auto it = find(key);
  if (it == m_ops.end() || it->first != key) {
    throw std::out_of_range("Element not found!");
  }
  m_flat_dirty = true;
  return it->second;
}

const ManyBodyOperator::mapped_type &
ManyBodyOperator::at(const key_type &key) const {
  const auto it = find(key);
  if (it == m_ops.end() || it->first != key) {
    throw std::out_of_range("Element not found!");
  }
  return it->second;
}

std::pair<ManyBodyOperator::iterator, bool>
ManyBodyOperator::insert(const value_type &val) {
  auto it = find(val.first);
  if (it != m_ops.end() && it->first == val.first) {
    return {it, false};
  }
  it = m_ops.emplace(it, val);
  m_flat_dirty = true;
  m_canonical = false;
  return {it, true};
}
std::pair<ManyBodyOperator::iterator, bool>
ManyBodyOperator::insert(value_type &&val) {
  auto it = find(val.first);
  if (it != m_ops.end() && it->first == val.first) {
    return {it, false};
  }
  it = m_ops.emplace(it, std::move(val));
  m_flat_dirty = true;
  m_canonical = false;
  return {it, true};
}
ManyBodyOperator::iterator ManyBodyOperator::insert(iterator pos,
                                                    const value_type &val) {
  auto it = find(m_ops.begin(), pos, val.first);
  m_flat_dirty = true;
  m_canonical = false;
  return m_ops.emplace(it, val);
}

ManyBodyOperator::iterator ManyBodyOperator::insert(iterator pos,
                                                    value_type &&val) {
  auto it = find(m_ops.begin(), pos, val.first);
  m_flat_dirty = true;
  m_canonical = false;
  return m_ops.emplace(it, std::move(val));
}
template <class InputIt>
void ManyBodyOperator::insert(InputIt first, InputIt last) {
  for (auto it = first; it != last; it++) {
    insert(std::move(*it));
  }
}

void ManyBodyOperator::insert(std::initializer_list<value_type> l) {
  for (auto val : l) {
    insert(std::move(val));
  }
}

template <class... Args>
std::pair<ManyBodyOperator::iterator, bool>
ManyBodyOperator::emplace(Args &&...args) {
  value_type val{std::forward<Args>(args)...};
  auto it = find(val.first);
  if (it != m_ops.end() && it->first == val.first) {
    return {it, false};
  }
  it = m_ops.emplace(it, std::move(val));
  m_flat_dirty = true;
  m_canonical = false;
  return {it, true};
}

template <class... Args>
ManyBodyOperator::iterator ManyBodyOperator::emplace_hint(const_iterator hint,
                                                          Args &&...args) {
  value_type val{std::forward<Args>(args)...};
  auto it = find(m_ops.begin(), hint, val.first);
  if (it == m_ops.end() || it->first == val.first) {
    return m_ops.begin() + (it - m_ops.begin());
  }
  it = m_ops.emplace(it, std::move(val));
  return m_ops.begin() + (it - m_ops.begin());
}

ManyBodyOperator::iterator ManyBodyOperator::erase(iterator pos) {
  m_flat_dirty = true;
  return m_ops.erase(pos);
}

ManyBodyOperator::iterator ManyBodyOperator::erase(const_iterator pos) {
  m_flat_dirty = true;
  return m_ops.erase(pos);
}
ManyBodyOperator::iterator ManyBodyOperator::erase(const_iterator first,
                                                   const_iterator last) {
  m_flat_dirty = true;
  return m_ops.erase(first, last);
}
ManyBodyOperator::size_type ManyBodyOperator::erase(const key_type &key) {
  auto it = find(key);
  if (it == m_ops.end() || it->first != key) {
    return 0;
  }
  m_ops.erase(it);
  m_flat_dirty = true;
  return 1;
}

ManyBodyOperator::iterator ManyBodyOperator::lower_bound(const key_type &key) {
  return std::lower_bound(
      m_ops.begin(), m_ops.end(), key,
      [](const value_type &a, const key_type &b) { return a.first < b; });
}
ManyBodyOperator::const_iterator
ManyBodyOperator::lower_bound(const key_type &key) const {
  return std::lower_bound(
      m_ops.cbegin(), m_ops.cend(), key,
      [](const value_type &a, const key_type &b) { return a.first < b; });
}
template <class K>
ManyBodyOperator::iterator ManyBodyOperator::lower_bound(const K &key) {
  return std::lower_bound(
      m_ops.begin(), m_ops.end(), key,
      [](const value_type &a, const key_type &b) { return a.first < b; });
}
template <class K>
ManyBodyOperator::const_iterator
ManyBodyOperator::lower_bound(const K &key) const {
  return std::lower_bound(
      m_ops.cbegin(), m_ops.cend(), key,
      [](const value_type &a, const key_type &b) { return a.first < b; });
}

ManyBodyOperator::iterator ManyBodyOperator::upper_bound(const key_type &key) {
  return std::upper_bound(
      m_ops.begin(), m_ops.end(), key,
      [](const key_type &a, const value_type &b) { return a < b.first; });
}
ManyBodyOperator::const_iterator
ManyBodyOperator::upper_bound(const key_type &key) const {
  return std::upper_bound(
      m_ops.cbegin(), m_ops.cend(), key,
      [](const key_type &a, const value_type &b) { return a < b.first; });
}
template <class K>
ManyBodyOperator::iterator ManyBodyOperator::upper_bound(const K &key) {
  return std::upper_bound(
      m_ops.begin(), m_ops.end(), key,
      [](const key_type &a, const value_type &b) { return a < b.first; });
}
template <class K>
ManyBodyOperator::const_iterator
ManyBodyOperator::upper_bound(const K &key) const {
  return std::upper_bound(
      m_ops.cbegin(), m_ops.cend(), key,
      [](const key_type &a, const value_type &b) { return a < b.first; });
}

[[nodiscard]] ManyBodyOperator::size_type
ManyBodyOperator::size() const noexcept {
  return m_ops.size();
}

namespace {
// Build the bitmask (a SlaterDeterminant key) marking the given orbital
// indices.
SlaterKey
build_orbital_mask(const std::vector<size_t> &orbitals) {
  const size_t num_bits = 8 * sizeof(SlaterKey::value_type);
  std::vector<size_t> sorted_orbitals(orbitals);
  std::sort(sorted_orbitals.begin(), sorted_orbitals.end());

  SlaterKey mask;
  SlaterKey::value_type current = 0;
  size_t mask_i = 0;
  for (auto idx : sorted_orbitals) {
    size_t mask_j = idx / num_bits;
    size_t local_idx = (num_bits - 1 - (idx % num_bits));
    while (mask_j > mask_i) {
      mask.push_back(current);
      current = 0;
      mask_i += 1;
    }
    current |=
        (static_cast<SlaterKey::value_type>(1) << local_idx);
  }
  if (current != 0) {
    mask.push_back(current);
  }
  return mask;
}
} // namespace

void ManyBodyOperator::build_restriction_mask(
    const Restrictions &restrictions) noexcept {
  std::vector<SlaterKey> masks;
  std::vector<size_t> min_vals;
  std::vector<size_t> max_vals;
  masks.reserve(restrictions.size());
  min_vals.reserve(restrictions.size());
  max_vals.reserve(restrictions.size());
  for (const auto &restriction : restrictions) {
    masks.push_back(build_orbital_mask(restriction.first));
    min_vals.push_back(restriction.second.first);
    max_vals.push_back(restriction.second.second);
  }

  m_restr_delta_dirty = true;
  this->m_restrictions_mask =
      std::tuple<std::vector<SlaterKey>, std::vector<size_t>,
                 std::vector<size_t>>{std::move(masks), std::move(min_vals),
                                      std::move(max_vals)};
}

void ManyBodyOperator::build_weighted_restriction_mask(
    const WeightedRestrictions &restrictions) noexcept {
  m_restr_delta_dirty = true;
  m_weighted_restrictions_mask.clear();
  m_weighted_restrictions_mask.reserve(restrictions.size());
  for (const auto &restriction : restrictions) {
    std::vector<std::pair<long, SlaterKey>> groups;
    groups.reserve(restriction.first.size());
    for (const auto &[weight, orbitals] : restriction.first) {
      groups.emplace_back(weight, build_orbital_mask(orbitals));
    }
    m_weighted_restrictions_mask.emplace_back(std::move(groups),
                                              restriction.second);
  }
}

bool ManyBodyOperator::state_is_within_restrictions(
    const SlaterKey &state) const noexcept {

  const auto &[masks, min_vals, max_vals] = m_restrictions_mask;
  for (size_t i = 0; i < masks.size(); i++) {
    size_t bit_count = 0;
    const size_t limit = std::min(masks[i].size(), state.size());
    for (size_t j = 0; j < limit; j++) {
      bit_count += set_bits(state[j] & masks[i][j]);
    }
    if (bit_count < min_vals[i] || bit_count > max_vals[i]) {
      return false;
    }
  }

  // Weighted-sum restrictions: sum_w  w * (#occupied orbitals in group w).
  for (const auto &[groups, bounds] : m_weighted_restrictions_mask) {
    long weighted_sum = 0;
    for (const auto &[weight, mask] : groups) {
      size_t bit_count = 0;
      const size_t limit = std::min(mask.size(), state.size());
      for (size_t j = 0; j < limit; j++) {
        bit_count += set_bits(state[j] & mask[j]);
      }
      weighted_sum += weight * static_cast<long>(bit_count);
    }
    if (weighted_sum < bounds.first || weighted_sum > bounds.second) {
      return false;
    }
  }
  return true;
}

namespace {
// boost::unordered_flat_map is an open-addressing (flat) hash map: contiguous
// storage, no per-node allocation, far better cache behavior than
// std::unordered_map for the apply accumulator. boost::hash does not pick up
// the std::hash<SlaterDeterminant> specialization in SlaterDeterminant.h, so
// wrap it explicitly.
struct SlaterKeyHash {
  std::size_t operator()(const SlaterKey &k) const noexcept {
    return std::hash<SlaterKey>{}(k);
  }
};


// Key arena + open-addressing index for the serial block apply's accumulator: the distinct output
// determinants live back to back in ONE `uint64_t` buffer (`n_chunks` per row, in first-seen order), and
// `slots` maps a key's hash to its row. Compared with a `flat_map<SlaterKey, row>` this allocates nothing
// per determinant (the map copied a `std::vector` key on every first sight) and leaves the keys contiguous
// for the finalising sort. Row numbers are first-seen order, exactly as the map's `row_of.size()` was, so the
// per-row `+=` sequences and therefore the sums are unchanged.
class KeyArena {
public:
  KeyArena(std::size_t n_chunks, std::size_t expected_rows) : m_n(n_chunks) {
    std::size_t cap = 16;
    while (cap < expected_rows * 2) {
      cap <<= 1;
    }
    m_slots.assign(cap, EMPTY);
    m_limit = cap / 10 * 7;
    m_data.reserve(expected_rows * n_chunks);
  }

  void swap(KeyArena &o) noexcept {
    std::swap(m_n, o.m_n);
    std::swap(m_rows, o.m_rows);
    std::swap(m_limit, o.m_limit);
    m_data.swap(o.m_data);
    m_slots.swap(o.m_slots);
  }

  std::size_t rows() const noexcept { return m_rows; }
  const uint64_t *row(std::size_t r) const noexcept { return m_data.data() + r * m_n; }

  /** The hash `find_or_insert` uses for `k` (`m_n` chunks); also lets a caller pick a bucket from it. */
  std::size_t hash(const uint64_t *k) const noexcept {
    // Multiply-xorshift mix: one multiply per chunk and a final fold of the high bits into the low ones
    // (the table index is `hash & mask`). Placement only, so it never changes which row a key gets.
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (std::size_t c = 0; c < m_n; ++c) {
      h = (h ^ k[c]) * 0xbf58476d1ce4e5b9ULL;
      h ^= h >> 29;
    }
    h *= 0x94d049bb133111ebULL;
    return static_cast<std::size_t>(h ^ (h >> 32));
  }

  /** Software prefetch of the slot a key with hash `h` starts probing at. */
  void prefetch_slot(std::size_t h) const noexcept { __builtin_prefetch(&m_slots[h & (m_slots.size() - 1)]); }
  /** Row currently in the slot a key with hash `h` starts at, or `EMPTY`; a hint for `prefetch_row`. */
  std::size_t peek(std::size_t h) const noexcept { return m_slots[h & (m_slots.size() - 1)]; }
  void prefetch_row(std::size_t r) const noexcept { __builtin_prefetch(m_data.data() + r * m_n); }
  static constexpr std::size_t none() noexcept { return EMPTY; }

  /** Row of `k` (`m_n` chunks); `inserted` says whether it was appended. */
  std::size_t find_or_insert(const uint64_t *k, bool &inserted) { return find_or_insert(k, hash(k), inserted); }

  std::size_t find_or_insert(const uint64_t *k, std::size_t h, bool &inserted) {
    if (m_rows + 1 > m_limit) {
      grow();
    }
    const std::size_t mask = m_slots.size() - 1;
    std::size_t pos = h & mask;
    while (true) {
      const std::size_t r = m_slots[pos];
      if (r == EMPTY) {
        const std::size_t nr = m_rows++;
        m_data.insert(m_data.end(), k, k + m_n);
        m_slots[pos] = nr;
        inserted = true;
        return nr;
      }
      if (equal_row(k, m_data.data() + r * m_n)) {
        inserted = false;
        return r;
      }
      pos = (pos + 1) & mask;
    }
  }

private:
  static constexpr std::size_t EMPTY = ~static_cast<std::size_t>(0);
  std::size_t m_n;
  std::size_t m_rows{0};
  std::size_t m_limit{0}; // grow when the next insert would pass this many rows (load 0.7)
  std::vector<uint64_t> m_data;
  std::vector<std::size_t> m_slots;

  bool equal_row(const uint64_t *a, const uint64_t *b) const noexcept {
    if (m_n == 2) {
      return ((a[0] ^ b[0]) | (a[1] ^ b[1])) == 0;
    }
    if (m_n == 1) {
      return a[0] == b[0];
    }
    for (std::size_t c = 0; c < m_n; ++c) {
      if (a[c] != b[c]) {
        return false;
      }
    }
    return true;
  }

  void grow() {
    std::vector<std::size_t> bigger(m_slots.size() * 2, EMPTY);
    const std::size_t mask = bigger.size() - 1;
    for (std::size_t r = 0; r < m_rows; ++r) {
      std::size_t pos = hash(row(r)) & mask;
      while (bigger[pos] != EMPTY) {
        pos = (pos + 1) & mask;
      }
      bigger[pos] = r;
    }
    m_slots.swap(bigger);
    m_limit = m_slots.size() / 10 * 7;
  }
};

// Emissions of one input row queued before they are probed (a full queue is flushed early, order kept).
constexpr std::size_t kEmitQueueCap = 64;

// The accumulator an input row's emissions go to: a `KeyArena` plus its row-major amplitudes. `hash` is
// computed once per emission and reused by the prefetch passes and the real probe.
struct BlockAccum {
  BlockAccum(std::size_t n_chunks, std::size_t expected_rows) : arena(n_chunks, expected_rows) {}
  KeyArena arena;
  std::vector<ManyBodyBlockState::Value> acc; // row-major, arena.rows() * p
};

struct SerialAccum {
  BlockAccum &ba;
  std::size_t p;
  std::size_t hash(const uint64_t *k) const noexcept { return ba.arena.hash(k); }
  void prefetch_slot(std::size_t h) const noexcept { ba.arena.prefetch_slot(h); }
  void prefetch_row(std::size_t h) const noexcept {
    const std::size_t r = ba.arena.peek(h);
    if (r != KeyArena::none()) {
      ba.arena.prefetch_row(r);
      __builtin_prefetch(ba.acc.data() + r * p);
    }
  }
  ManyBodyBlockState::Value *locate(const uint64_t *k, std::size_t h) const {
    bool inserted = false;
    const std::size_t row = ba.arena.find_or_insert(k, h, inserted);
    if (inserted) {
      ba.acc.resize(ba.acc.size() + p);
    }
    return ba.acc.data() + row * p;
  }
};

// One thread's accumulators, one per output bucket; a key's bucket is a function of its hash alone (bits that
// the table index does not use), so every thread sends a determinant to the same bucket.
struct BucketedAccum {
  BlockAccum *buckets;
  std::uint32_t num_buckets;
  std::size_t p;
  std::size_t hash(const uint64_t *k) const noexcept { return buckets[0].arena.hash(k); }
  BlockAccum &bucket_of(std::size_t h) const noexcept {
    return buckets[((h >> 32) * static_cast<uint64_t>(num_buckets)) >> 32];
  }
  void prefetch_slot(std::size_t h) const noexcept { bucket_of(h).arena.prefetch_slot(h); }
  void prefetch_row(std::size_t h) const noexcept {
    BlockAccum &ba = bucket_of(h);
    const std::size_t r = ba.arena.peek(h);
    if (r != KeyArena::none()) {
      ba.arena.prefetch_row(r);
      __builtin_prefetch(ba.acc.data() + r * p);
    }
  }
  ManyBodyBlockState::Value *locate(const uint64_t *k, std::size_t h) const {
    BlockAccum &ba = bucket_of(h);
    bool inserted = false;
    const std::size_t row = ba.arena.find_or_insert(k, h, inserted);
    if (inserted) {
      ba.acc.resize(ba.acc.size() + p);
    }
    return ba.acc.data() + row * p;
  }
};

#if defined(PARALLEL)
// Maximum threads the apply path may use. Prefer OMP_NUM_THREADS (the cores the
// user requested for *this* MPI task) so one rank per task never oversubscribes
// the node; fall back to a single thread only when unset. Resolved once.
unsigned int apply_thread_cap() {
  static const unsigned int cap = []() -> unsigned int {
    if (const char *s = std::getenv("OMP_NUM_THREADS")) {
      char *end = nullptr;
      const long v = std::strtol(s, &end, 10);
      if (end != s && v > 0) {
        return static_cast<unsigned int>(v);
      }
    }
    return 1u;
  }();
  return cap;
}
#endif
} // namespace

// True when the extension was compiled with the opt-in threaded apply
// (IMPURITYMODEL_PARALLEL=1 at install time). Exposed to Python so tests can
// choose exact vs tolerance assertions: the threaded merge changes the
// duplicate-accumulation order, so bit-for-bit equality is a serial-build
// property (same as for the scalar threaded apply).
bool apply_parallel_build() noexcept {
#if defined(PARALLEL)
  return true;
#else
  return false;
#endif
}

[[nodiscard]] std::vector<std::complex<double>>
ManyBodyOperator::diagonal(const ManyBodyBlockState &block) const {
  // The diagonal half of apply(), lifted out: the same firing test, over the diagonal terms only, and the same
  // sums in the same order. Serial on purpose -- there is no accumulator and no hashing, and it replaces an
  // apply() whose output was 10x the rows anyone read.
  if (m_flat_dirty) {
    build_flat_representation();
  }
  std::vector<std::complex<double>> out(block.rows(), {0.0, 0.0});
  if (block.rows() == 0) {
    return out;
  }
  const std::size_t nc = block.key_store().chunks();
  if (m_fire_nc != nc) {
    build_fire_masks(nc);
  }
  const FireFn fire_fn = fire_kernel(nc);
  const bool check_restrictions = !std::get<0>(m_restrictions_mask).empty() ||
                                  !m_weighted_restrictions_mask.empty();
  std::vector<uint8_t> flags(m_only_dens_tpad);
  std::vector<uint64_t> words(m_only_dens_tpad / 64);
  SLATER scratch;
  // The block keeps its keys in ONE flat buffer, so `key(r)` materializes. Copy the
  // view into a scratch key declared outside the loop instead: `assign` into existing
  // capacity does not allocate, while `key(r)` per row would.
  SLATER slater;
  for (std::size_t r = 0; r < block.rows(); ++r) {
    const auto kv = block.key_view(r);
    slater.assign(kv.data(), kv.data() + kv.size());
    if (check_restrictions && !state_is_within_restrictions(slater)) {
      continue; // a diagonal term leads back to this row, which the restrictions exclude
    }
    // Density terms first, summed exactly as `apply`'s row kernel sums them: the firing ones in term order, two
    // alternating chains per 64-term word of the full term list, chains added at the end. Then the other diagonal
    // strings in term order. `apply` on {D: 1} reproduces this bit for bit, which candidate ranking relies on.
    fire_fn(slater.data(), nc, m_only_dens_occ.data(), m_only_dens_vac.data(), m_only_dens_tpad, flags.data(),
            words.data());
    double re[2] = {0.0, 0.0};
    double im[2] = {0.0, 0.0};
    std::size_t word = ~static_cast<std::size_t>(0);
    std::size_t in_word = 0;
    for (std::size_t w = 0; w < words.size(); ++w) {
      for (uint64_t fired = words[w]; fired != 0; fired &= fired - 1) {
        const std::size_t t = m_only_dens_term[w * 64 + static_cast<std::size_t>(__builtin_ctzll(fired))];
        if (t / 64 != word) {
          word = t / 64;
          in_word = 0;
        }
        re[in_word & 1] += m_dens_re[t];
        im[in_word & 1] += m_dens_im[t];
        ++in_word;
      }
    }
    std::complex<double> diag_accum{0.0, 0.0};
    const std::complex<double> dsum(re[0] + re[1], im[0] + im[1]);
    if (dsum != std::complex<double>(0.0, 0.0)) {
      diag_accum += dsum;
    }
    for (const std::size_t op_idx : m_other_diagonal) {
      scratch = slater;
      double sign = 1;
      for (size_t i = m_flat_offsets[op_idx]; i < m_flat_offsets[op_idx + 1] && sign != 0; i++) {
        const int64_t idx = m_flat_indices[i];
        sign *= idx >= 0 ? create(scratch, static_cast<size_t>(idx))
                         : annihilate(scratch, static_cast<size_t>(-(idx + 1)));
      }
      if (sign != 0) {
        diag_accum += m_flat_coeffs[op_idx] * sign;
      }
    }
    out[r] = diag_accum;
  }
  return out;
}

[[nodiscard]] ManyBodyBlockState
ManyBodyOperator::apply(const ManyBodyBlockState &block, double cutoff,
                        const KeyBloom *keep) const {
  // Block variant of the serial apply above: one pass over the shared support,
  // per-(determinant, term) work done once, p amplitudes emitted per hit. The
  // accumulator maps out-determinant -> row index of a growing row-major buffer
  // (one hash op per (det, term) instead of p). Per-column arithmetic mirrors
  // the scalar path exactly: same term order, same += sequence per column.
  if (m_flat_dirty) {
    build_flat_representation();
  }
  const std::size_t p = block.width();
  const double cutoff2 = cutoff * cutoff;
  const bool check_restrictions = !std::get<0>(m_restrictions_mask).empty() ||
                                  !m_weighted_restrictions_mask.empty();
  if (check_restrictions && m_restr_delta_dirty) {
    build_restriction_deltas();
  }
  const std::size_t n_forms = m_restr_forms.size();
  // The row's restriction values, and whether the row itself is inside every bound. An output's value is
  // the row's plus the term's constant delta, so no popcount pass runs per emitted determinant.
  const auto row_restrictions = [&](const SlaterKey &state, long *row_val) {
    bool ok = true;
    for (std::size_t f = 0; f < n_forms; f++) {
      long v = 0;
      for (const auto &[weight, mask] : m_restr_forms[f]) {
        std::size_t bits = 0;
        const std::size_t limit = std::min(mask.size(), state.size());
        for (std::size_t j = 0; j < limit; j++) {
          bits += set_bits(state[j] & mask[j]);
        }
        v += weight * static_cast<long>(bits);
      }
      row_val[f] = v;
      ok = ok && v >= m_restr_bounds[f].first && v <= m_restr_bounds[f].second;
    }
    return ok;
  };
  const auto output_ok = [&](std::size_t op_idx, bool row_ok, const long *row_val) {
    if (m_restr_term_neutral[op_idx]) {
      return row_ok;
    }
    const long *delta = m_restr_term_delta.data() + op_idx * n_forms;
    for (std::size_t f = 0; f < n_forms; f++) {
      const long v = row_val[f] + delta[f];
      if (v < m_restr_bounds[f].first || v > m_restr_bounds[f].second) {
        return false;
      }
    }
    return true;
  };
  if (block.rows() == 0) {
    return ManyBodyBlockState(p); // nothing to apply; do not disturb the firing-mask cache
  }
  const std::size_t fire_nc = block.key_store().chunks();
  if (m_fire_nc != fire_nc) {
    build_fire_masks(fire_nc);
  }
  const std::size_t n_terms = m_flat_coeffs.size();
  const std::size_t tpad = m_fire_tpad;
  const FireFn fire_fn = fire_kernel(fire_nc);
  // The caller's keep filter: an out-determinant it rules out is never emitted.
  const auto kept = [keep](const SlaterKey &k) {
    return keep == nullptr || keep->may_contain(k.data(), k.size());
  };

  // Distinct out-determinants in a flat key arena (see `KeyArena`) plus the row-major amplitudes.
  const std::size_t n_chunks = block.key_store().chunks();
  BlockAccum serial_accum(n_chunks, block.rows());
  KeyArena &arena = serial_accum.arena;
  std::vector<ManyBodyBlockState::Value> &acc = serial_accum.acc;
  acc.reserve(block.rows() * p);

  // Per-thread scratch of the row kernel.
  struct RowScratch {
    RowScratch(std::size_t width, std::size_t forms, std::size_t padded_terms, std::size_t nc)
        : row_val(forms), diag_accum(width), flags(padded_terms), words(padded_terms / 64),
          q_keys(kEmitQueueCap * nc), q_coef(kEmitQueueCap), q_diag(kEmitQueueCap), q_hash(kEmitQueueCap) {}
    std::size_t q_n{0};
    std::vector<uint64_t> q_keys;                        // queued emissions: the key (nc words) ...
    std::vector<std::complex<double>> q_coef;            // ... the coefficient multiplying the row's amplitudes ...
    std::vector<uint8_t> q_diag;                         // ... and whether it is the row's own diagonal entry
    std::vector<std::size_t> q_hash;
    std::vector<long> row_val;
    std::vector<ManyBodyBlockState::Value> diag_accum;
    std::vector<uint8_t> flags;
    std::vector<uint64_t> words;
    SlaterKey slater;
    SlaterKey out_sd;
  };

  // One input row: sweep the firing test over every term, then visit only the terms that fire, in term order
  // (so every output row sees the same `+=` sequence as a visit of all terms would give). `emit` is the accumulator
  // adaptor (`SerialAccum` / `BucketedAccum`). Shared by the serial and the threaded path; it touches only
  // `sc` and read-only operator state, so threads may run it concurrently.
  const auto process_row = [&](std::size_t r, RowScratch &sc, auto &&emit) {
    SlaterKey &slater = sc.slater;
    SlaterKey &out_sd = sc.out_sd;
    // The block keeps its keys in ONE flat buffer, so `key(r)` materializes. Copy the view into the scratch
    // key instead: `assign` into existing capacity does not allocate, while `key(r)` per row would.
    const auto kv = block.key_view(r);
    slater.assign(kv.data(), kv.data() + kv.size());
    const ManyBodyBlockState::ConstRow amp = block.row(r);
    out_sd = slater;
    const bool row_ok = check_restrictions ? row_restrictions(slater, sc.row_val.data()) : true;
    std::fill(sc.diag_accum.begin(), sc.diag_accum.end(), ManyBodyBlockState::Value{0.0, 0.0});
    // Emissions are queued and flushed in three passes (hash + prefetch the slot, prefetch the key and amplitude
    // rows the slot names, then the real probe and accumulate), so the ~20 random table accesses of one input row
    // overlap instead of each waiting on the last. The real probes run in emission order, so every output row sees
    // the same `+=` sequence, and the prefetches are hints only.
    const auto flush = [&]() {
      for (std::size_t i = 0; i < sc.q_n; ++i) {
        sc.q_hash[i] = emit.hash(sc.q_keys.data() + i * fire_nc);
        emit.prefetch_slot(sc.q_hash[i]);
      }
      for (std::size_t i = 0; i < sc.q_n; ++i) {
        emit.prefetch_row(sc.q_hash[i]);
      }
      for (std::size_t i = 0; i < sc.q_n; ++i) {
        ManyBodyBlockState::Value *dst = emit.locate(sc.q_keys.data() + i * fire_nc, sc.q_hash[i]);
        if (sc.q_diag[i]) {
          for (std::size_t c = 0; c < p; ++c) {
            dst[c] += sc.diag_accum[c];
          }
        } else {
          const std::complex<double> coeff = sc.q_coef[i];
          for (std::size_t c = 0; c < p; ++c) {
            dst[c] += coeff * amp[c];
          }
        }
      }
      sc.q_n = 0;
    };
    const auto queue = [&](const SlaterKey &k, std::complex<double> coeff, bool diag) {
      if (sc.q_n == kEmitQueueCap) {
        flush();
      }
      std::copy(k.data(), k.data() + fire_nc, sc.q_keys.data() + sc.q_n * fire_nc);
      sc.q_coef[sc.q_n] = coeff;
      sc.q_diag[sc.q_n] = diag ? 1 : 0;
      ++sc.q_n;
    };
    fire_fn(slater.data(), fire_nc, m_fire_occ.data(), m_fire_vac.data(), tpad, sc.flags.data(), sc.words.data());
    // Diagonal contribution of the firing density terms: sum their coefficients first (two independent chains
    // each for the real and imaginary parts), multiply by the row's amplitudes once. This reassociates the
    // diagonal sum relative to adding coeff * amp term by term (equal to rounding).
    double re0 = 0.0, re1 = 0.0, im0 = 0.0, im1 = 0.0;
    for (std::size_t w = 0; w < tpad / 64; ++w) {
      uint64_t dword = sc.words[w] & m_dens_words[w];
      sc.words[w] &= ~m_dens_words[w];
      while (dword != 0) {
        const std::size_t t0 = w * 64 + static_cast<std::size_t>(__builtin_ctzll(dword));
        dword &= dword - 1;
        re0 += m_dens_re[t0];
        im0 += m_dens_im[t0];
        if (dword == 0) {
          break;
        }
        const std::size_t t1 = w * 64 + static_cast<std::size_t>(__builtin_ctzll(dword));
        dword &= dword - 1;
        re1 += m_dens_re[t1];
        im1 += m_dens_im[t1];
      }
    }
    if (row_ok) {
      const std::complex<double> dsum(re0 + re1, im0 + im1);
      if (dsum != std::complex<double>(0.0, 0.0)) {
        for (std::size_t c = 0; c < p; ++c) {
          sc.diag_accum[c] += dsum * amp[c];
        }
      }
    }
    for (std::size_t w = 0; w < tpad / 64; ++w) {
      uint64_t word = sc.words[w];
      while (word != 0) {
        const std::size_t op_idx = w * 64 + static_cast<std::size_t>(__builtin_ctzll(word));
        word &= word - 1;
        assert(op_idx < n_terms);
        const uint8_t kind = m_term_kind[op_idx];
        if (kind == 3) { // one-body hop c^d_i c_j: j occupied and i empty, as the firing test established
          const size_t ob_i = m_onebody_i[op_idx];
          const size_t ob_j = m_onebody_j[op_idx];
          const uint64_t *between = m_between_flat.data() + op_idx * fire_nc;
          int parity = 0;
          for (std::size_t j = 0; j < fire_nc; ++j) {
            parity += set_bits(slater[j] & between[j]);
          }
          const double sgn = (parity & 1) ? -1.0 : 1.0;
          toggle_bit(out_sd, ob_j); // remove j
          toggle_bit(out_sd, ob_i); // add i
          if ((!check_restrictions || output_ok(op_idx, row_ok, sc.row_val.data())) && kept(out_sd)) {
            queue(out_sd, m_flat_coeffs[op_idx] * sgn, false);
          }
          toggle_bit(out_sd, ob_j); // restore scratch
          toggle_bit(out_sd, ob_i);
          continue;
        }
        double sign = 1;
        const size_t start_idx = m_flat_offsets[op_idx];
        const size_t end_idx = m_flat_offsets[op_idx + 1];
        const auto coeff = m_flat_coeffs[op_idx];
        size_t i = start_idx;
        for (; i < end_idx; i++) {
          const int64_t idx = m_flat_indices[i];
          const int s = idx >= 0 ? create(out_sd, static_cast<size_t>(idx))
                                 : annihilate(out_sd, static_cast<size_t>(-(idx + 1)));
          if (s == 0) {
            sign = 0;
            break;
          }
          sign *= s;
        }
        if (sign != 0 && (!check_restrictions || output_ok(op_idx, row_ok, sc.row_val.data()))) {
          const auto scaled = coeff * sign;
          if (kind == 1) {
            // out_sd == slater here (occupation conserved).
            for (std::size_t c = 0; c < p; ++c) {
              sc.diag_accum[c] += scaled * amp[c];
            }
          } else if (kept(out_sd)) {
            queue(out_sd, scaled, false);
          }
        }
        for (size_t j = start_idx; j < i; j++) {
          const int64_t idx = m_flat_indices[j];
          toggle_bit(out_sd, idx >= 0 ? static_cast<size_t>(idx) : static_cast<size_t>(-(idx + 1)));
        }
      }
    }
    bool any_diag = false;
    for (std::size_t c = 0; c < p; ++c) {
      if (sc.diag_accum[c] != ManyBodyBlockState::Value(0.0, 0.0)) {
        any_diag = true;
        break;
      }
    }
    if (any_diag && kept(slater)) {
      queue(slater, std::complex<double>(0.0, 0.0), true);
    }
    flush();
  };

#if defined(PARALLEL)
  // Threaded block apply (Phase 2.5): partition the input ROWS across threads,
  // one block accumulator per (thread, bucket) pair, lock-free per-bucket merge
  // — the same structure as the scalar threaded apply above. Each row carries
  // ~p times the scalar work, so the per-thread workload floor shrinks
  // accordingly.
  constexpr size_t MIN_SD_PER_THREAD = 256;
  const size_t min_rows_per_thread =
      std::max<size_t>(1, MIN_SD_PER_THREAD / std::max<size_t>(1, p));
  const unsigned int hw = apply_thread_cap();
  const unsigned int want = static_cast<unsigned int>(
      std::max<size_t>(1, block.rows() / min_rows_per_thread));
  const unsigned int num_threads = std::max(1u, std::min(hw, want));
  if (num_threads > 1) {
    using BucketAcc = BlockAccum;
    const unsigned int num_buckets = num_threads;
    std::vector<BucketAcc> local_buckets(static_cast<size_t>(num_threads) * num_buckets, BucketAcc(n_chunks, 16));
    std::vector<std::thread> threads;
    const size_t chunk_size = (block.rows() + num_threads - 1) / num_threads;
    for (unsigned int t = 0; t < num_threads; t++) {
      const size_t start_row = t * chunk_size;
      const size_t end_row = std::min(start_row + chunk_size, block.rows());
      if (start_row >= block.rows()) {
        break;
      }
      threads.push_back(std::thread([&, t, start_row, end_row]() {
        BucketAcc *buckets =
            &local_buckets[static_cast<size_t>(t) * num_buckets];
        const BucketedAccum emit_t{buckets, num_buckets, p};
        RowScratch sc(p, n_forms, tpad, fire_nc);
        for (std::size_t r = start_row; r < end_row; ++r) {
          process_row(r, sc, emit_t);
        }
      }));
    }
    for (auto &thread : threads) {
      if (thread.joinable()) {
        thread.join();
      }
    }

    // Lock-free per-bucket merge (disjoint key sets); threads iterate the
    // compute threads in index order, then apply the whole-row cutoff. Each bucket keeps its
    // surviving keys flat (`n_chunks` words per row), in first-seen order.
    std::vector<std::vector<uint64_t>> bucket_keys(num_buckets);
    std::vector<std::vector<ManyBodyBlockState::Value>> bucket_amps(
        num_buckets);
    std::vector<std::thread> merge_threads;
    for (unsigned int b = 0; b < num_buckets; b++) {
      merge_threads.push_back(std::thread([&, b]() {
        BucketAcc macc(n_chunks, 16);
        for (unsigned int t = 0; t < num_threads; t++) {
          BucketAcc &src =
              local_buckets[static_cast<size_t>(t) * num_buckets + b];
          for (std::size_t row = 0; row < src.arena.rows(); ++row) {
            bool inserted = false;
            const std::size_t mrow =
                macc.arena.find_or_insert(src.arena.row(row), inserted);
            if (inserted) {
              macc.acc.resize(macc.acc.size() + p);
            }
            ManyBodyBlockState::Value *dst = macc.acc.data() + mrow * p;
            const ManyBodyBlockState::Value *add = src.acc.data() + row * p;
            for (std::size_t c = 0; c < p; ++c) {
              dst[c] += add[c];
            }
          }
          // Release this source the moment it has been merged, instead of holding
          // all `num_threads^2` of them until the function returns. Merge thread `b`
          // owns column `b` of `local_buckets` exclusively -- every other merge
          // thread touches a different column -- so this is disjoint, not shared.
          // Swapping against an empty container, rather than clear(), is what
          // actually returns the capacity: nothing in this layer has a
          // shrink_to_fit and clear() keeps the high-water allocation.
          BucketAcc(n_chunks, 16).arena.swap(src.arena);
          std::vector<ManyBodyBlockState::Value>().swap(src.acc);
        }
        auto &okeys = bucket_keys[b];
        auto &oamps = bucket_amps[b];
        for (std::size_t row = 0; row < macc.arena.rows(); ++row) {
          const ManyBodyBlockState::Value *src_row = macc.acc.data() + row * p;
          for (std::size_t c = 0; c < p; ++c) {
            if (std::norm(src_row[c]) > cutoff2) {
              okeys.insert(okeys.end(), macc.arena.row(row),
                           macc.arena.row(row) + n_chunks);
              oamps.insert(oamps.end(), src_row, src_row + p);
              break;
            }
          }
        }
      }));
    }
    for (auto &thread : merge_threads) {
      if (thread.joinable()) {
        thread.join();
      }
    }

    // Assemble: one permutation sort over (bucket, row) references comparing the flat keys in
    // place, gathered straight into the block's flat key buffer.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> order;
    for (unsigned int b = 0; b < num_buckets; b++) {
      const std::size_t n_b = bucket_keys[b].size() / n_chunks;
      for (std::size_t i = 0; i < n_b; ++i) {
        order.emplace_back(static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(i));
      }
    }
    const auto key_at = [&](const std::pair<std::uint32_t, std::uint32_t> &ref) {
      return bucket_keys[ref.first].data() + static_cast<std::size_t>(ref.second) * n_chunks;
    };
    std::sort(order.begin(), order.end(), [&](const auto &a, const auto &b) {
      return FlatKeyStore::less(key_at(a), n_chunks, key_at(b), n_chunks);
    });
    FlatKeyStore out_keys;
    std::vector<ManyBodyBlockState::Value> amps;
    amps.reserve(order.size() * p);
    if (!order.empty()) {
      out_keys.set_chunks(n_chunks);
      out_keys.reserve_rows(order.size());
    }
    for (const auto &ref : order) {
      out_keys.push_back(key_at(ref), n_chunks);
      const ManyBodyBlockState::Value *src_row =
          bucket_amps[ref.first].data() + static_cast<std::size_t>(ref.second) * p;
      amps.insert(amps.end(), src_row, src_row + p);
    }
    return ManyBodyBlockState(std::move(out_keys), std::move(amps), p);
  }
#endif

  RowScratch sc(p, n_forms, tpad, fire_nc);
  const SerialAccum emit_s{serial_accum, p};
  // When the operator can map a determinant to itself (a density or a diagonal string), most input rows come
  // back as output rows. Put the input keys into the arena first, in block order: arena rows [0, n_in) are then
  // the (sorted, unique) input keys and the finishing sort only has to order the rows beyond them. Row numbers
  // only; the `+=` sequence of every output row is unchanged. An input row nothing writes to stays 0 and is
  // dropped by the survivors scan below.
  std::size_t n_in = 0;
  for (std::size_t t = 0; t < n_terms && n_in == 0; ++t) {
    if (m_term_kind[t] == 1 || m_term_kind[t] == 2) {
      n_in = block.rows();
    }
  }
  if (n_in != 0) {
    for (std::size_t r = 0; r < n_in; ++r) {
      bool inserted = false;
      arena.find_or_insert(block.key_view(r).data(), inserted);
      assert(inserted && arena.rows() == r + 1);
    }
    acc.resize(n_in * p);
  }
  for (std::size_t r = 0; r < block.rows(); ++r) {
    process_row(r, sc, emit_s);
  }

  // Keep rows where ANY column survives the cutoff, then sort by determinant to
  // establish the container's sorted-unique invariant. The sort permutes row numbers and compares
  // contiguous arena rows (no pointer chasing through per-key heap vectors); the survivors are gathered
  // straight into a flat key buffer.
  std::vector<std::uint32_t> survivors;
  survivors.reserve(arena.rows());
  for (std::size_t row = 0; row < arena.rows(); ++row) {
    const ManyBodyBlockState::Value *src = acc.data() + row * p;
    for (std::size_t c = 0; c < p; ++c) {
      if (std::norm(src[c]) > cutoff2) {
        survivors.push_back(static_cast<std::uint32_t>(row));
        break;
      }
    }
  }
  const auto row_less = [&arena, n_chunks](std::uint32_t a, std::uint32_t b) {
    return FlatKeyStore::less(arena.row(a), n_chunks, arena.row(b), n_chunks);
  };
  // Survivors are in row order, so those from the (already sorted) input rows come first.
  const auto split = std::partition_point(survivors.begin(), survivors.end(),
                                          [n_in](std::uint32_t r) { return r < n_in; });
  std::sort(split, survivors.end(), row_less);
  std::inplace_merge(survivors.begin(), split, survivors.end(), row_less);

  FlatKeyStore keys;
  std::vector<ManyBodyBlockState::Value> amps;
  amps.reserve(survivors.size() * p);
  if (!survivors.empty()) {
    keys.set_chunks(n_chunks);
    keys.reserve_rows(survivors.size());
  }
  for (const std::uint32_t row : survivors) {
    keys.push_back(arena.row(row), n_chunks);
    const ManyBodyBlockState::Value *src = acc.data() + static_cast<std::size_t>(row) * p;
    amps.insert(amps.end(), src, src + p);
  }
  return ManyBodyBlockState(std::move(keys), std::move(amps), p);
}

ManyBodyOperator &
ManyBodyOperator::operator+=(const ManyBodyOperator &other) noexcept {
  m_flat_dirty = true;
  // Merging two canonical term sets keeps the result canonical: no term string
  // changes, and equal keys are combined in place.
  m_canonical = m_canonical && other.m_canonical;
  if (m_ops.empty()) {
    m_ops = other.m_ops;
    return *this;
  }
  auto current = m_ops.begin();
  for (const auto &op : other.m_ops) {
    current = find(current, m_ops.end(), op.first);
    if (current == m_ops.end() || current->first != op.first) {
      current = m_ops.emplace(current, op);
    } else {
      current->second += op.second;
    }
  }

  return *this;
}

ManyBodyOperator &
ManyBodyOperator::operator-=(const ManyBodyOperator &other) noexcept {
  m_flat_dirty = true;
  m_canonical = m_canonical && other.m_canonical;
  if (m_ops.empty()) {
    m_ops = other.m_ops;
    for (auto &op : m_ops) {
      op.second = -op.second;
    }
    return *this;
  }
  auto current = m_ops.begin();
  for (const auto &op : other.m_ops) {
    current = find(current, m_ops.end(), op.first);
    if (current == m_ops.end() || current->first != op.first) {
      current = m_ops.emplace(current, op.first, -op.second);
    } else {
      current->second -= op.second;
    }
  }
  return *this;
}

ManyBodyOperator &ManyBodyOperator::operator*=(const ManyBodyOperator &other) {
  m_flat_dirty = true;
  // An empty operator is the ZERO operator (the identity is the empty *term*,
  // {} -> 1), so either factor being empty annihilates the product.
  if (m_ops.empty() || other.m_ops.empty()) {
    m_ops.clear();
    m_canonical = true;
    return *this;
  }
  std::vector<value_type> combined;
  combined.reserve(m_ops.size() * other.m_ops.size());
  for (const auto &left : m_ops) {
    for (const auto &right : other.m_ops) {
      key_type ops;
      ops.reserve(left.first.size() + right.first.size());
      // Terms are stored rightmost-first, i.e. in the order apply() runs them,
      // so composing A*B (act with B, then with A) lays down B's string first.
      ops.insert(ops.end(), right.first.begin(), right.first.end());
      ops.insert(ops.end(), left.first.begin(), left.first.end());
      combined.emplace_back(std::move(ops), left.second * right.second);
    }
  }
  m_ops = std::move(combined);
  // Restores the sorted/merged storage invariant AND collapses the product:
  // concatenated strings are generally not in normal order, and this is where
  // Pauli-vanishing and contracting pairs cancel.
  canonicalize();
  return *this;
}

ManyBodyOperator ManyBodyOperator::power(unsigned n) const {
  ManyBodyOperator res;
  res.set_constant(mapped_type{1.0, 0.0}); // n == 0 -> identity
  for (unsigned k = 0; k < n; k++) {
    res *= *this;
  }
  return res;
}

ManyBodyOperator::mapped_type ManyBodyOperator::constant() const noexcept {
  // The empty key sorts before every other term, so this is the front element
  // whenever a constant is present at all.
  if (!m_ops.empty() && m_ops.front().first.empty()) {
    return m_ops.front().second;
  }
  return mapped_type{0.0, 0.0};
}

void ManyBodyOperator::set_constant(mapped_type c) noexcept {
  m_flat_dirty = true;
  const bool have = !m_ops.empty() && m_ops.front().first.empty();
  const bool want = c != mapped_type{0.0, 0.0};
  if (have && want) {
    m_ops.front().second = c;
  } else if (have) {
    m_ops.erase(m_ops.begin());
  } else if (want) {
    m_ops.emplace(m_ops.begin(), key_type{}, c);
  }
  // m_canonical is deliberately left alone: the empty term is canonical and is
  // written at the front, which is exactly where the ordering puts it.
}

ManyBodyOperator &ManyBodyOperator::operator+=(mapped_type s) noexcept {
  set_constant(constant() + s);
  return *this;
}

ManyBodyOperator &ManyBodyOperator::operator-=(mapped_type s) noexcept {
  set_constant(constant() - s);
  return *this;
}

ManyBodyOperator &ManyBodyOperator::operator*=(mapped_type s) noexcept {
  m_flat_dirty = true;
  for (auto &p : m_ops) {
    p.second *= s;
  }
  return *this;
}

ManyBodyOperator &ManyBodyOperator::operator/=(mapped_type s) noexcept {
  m_flat_dirty = true;
  for (auto &p : m_ops) {
    p.second /= s;
  }
  return *this;
}

ManyBodyOperator ManyBodyOperator::operator-() const noexcept {
  ManyBodyOperator res(*this);
  for (auto &p : res.m_ops) {
    p.second = -p.second;
  }
  return res;
}

void ManyBodyOperator::set_normal_ordering(bool enable) noexcept {
  if (enable != m_normal_order) {
    m_normal_order = enable;
    m_flat_dirty = true;
  }
}

bool ManyBodyOperator::normal_ordering() const noexcept {
  return m_normal_order;
}

ManyBodyOperator::size_type ManyBodyOperator::num_flat_terms() const {
  if (m_flat_dirty) {
    build_flat_representation();
  }
  return m_flat_coeffs.size();
}

namespace {
using Term = std::pair<std::vector<int64_t>, std::complex<double>>;

// Rewrite one operator string (in product / left-to-right reading order) into a
// list of normal-ordered terms (creations before annihilations, each group
// ascending in orbital) using the fermionic anticommutators:
//   c_p c^d_q = delta_pq - c^d_q c_p   (contraction when p == q)
//   c^d_p c^d_q = -c^d_q c^d_p,  c_p c_q = -c_q c_p   (p != q; equal-orbital
//   pair = 0).
// The recursion fixes the leftmost out-of-order adjacent pair and terminates
// because each swap reduces the inversion count and each contraction shortens
// the term.
void normal_order_recurse(std::vector<int64_t> ops, std::complex<double> coeff,
                          std::vector<Term> &out) {
  for (size_t k = 0; k + 1 < ops.size(); k++) {
    const int64_t a = ops[k];
    const int64_t b = ops[k + 1];
    const bool a_create = a >= 0;
    const bool b_create = b >= 0;
    const int64_t a_orb = a_create ? a : -(a + 1);
    const int64_t b_orb = b_create ? b : -(b + 1);

    // Pauli: two adjacent same-type operators on the same orbital annihilate
    // the term.
    if (a_create == b_create && a_orb == b_orb) {
      return;
    }

    const int rank_a = a_create ? 0 : 1; // creations sort before annihilations
    const int rank_b = b_create ? 0 : 1;
    bool inverted;
    if (rank_a != rank_b) {
      inverted = rank_a > rank_b; // annihilation sitting left of a creation
    } else {
      inverted = a_orb > b_orb; // same type, orbital out of ascending order
    }
    if (!inverted) {
      continue;
    }

    if (rank_a == 1 && rank_b == 0) {
      // c_{a_orb} c^d_{b_orb}: contraction (only if same orbital) +
      // anticommuted term.
      if (a_orb == b_orb) {
        std::vector<int64_t> contracted;
        contracted.reserve(ops.size() - 2);
        for (size_t m = 0; m < ops.size(); m++) {
          if (m != k && m != k + 1) {
            contracted.push_back(ops[m]);
          }
        }
        normal_order_recurse(std::move(contracted), coeff, out);
      }
    }
    std::vector<int64_t> swapped = ops;
    std::swap(swapped[k], swapped[k + 1]);
    normal_order_recurse(std::move(swapped), -coeff, out);
    return; // the recursive calls finish ordering the rest
  }
  out.emplace_back(std::move(ops), coeff);
}

// Build the list of terms apply() flattens: the raw operator terms, or their
// normal- ordered expansion (merged, with zero/Pauli terms dropped) when normal
// ordering is on.
std::vector<Term>
collect_flat_terms(const std::vector<ManyBodyOperator::value_type> &m_ops,
                   bool normal_order) {
  std::vector<Term> terms;
  if (!normal_order) {
    terms.reserve(m_ops.size());
    for (const auto &op : m_ops) {
      terms.emplace_back(op.first, op.second);
    }
    return terms;
  }

  std::vector<Term> expanded;
  for (const auto &op : m_ops) {
    // m_ops stores operators rightmost-first (apply order); reverse to product
    // order.
    std::vector<int64_t> product(op.first.rbegin(), op.first.rend());
    normal_order_recurse(std::move(product), op.second, expanded);
  }
  // Back to apply/stored order, then merge identical terms and drop ~zero
  // coefficients.
  for (auto &[ops, c] : expanded) {
    std::reverse(ops.begin(), ops.end());
  }
  std::sort(expanded.begin(), expanded.end(),
            [](const Term &x, const Term &y) { return x.first < y.first; });
  for (auto &[ops, c] : expanded) {
    if (!terms.empty() && terms.back().first == ops) {
      terms.back().second += c;
    } else {
      terms.emplace_back(std::move(ops), c);
    }
  }
  terms.erase(
      std::remove_if(terms.begin(), terms.end(),
                     [](const Term &t) { return std::norm(t.second) < 1e-24; }),
      terms.end());
  return terms;
}
} // namespace

void ManyBodyOperator::canonicalize() {
  // collect_flat_terms already does the whole job: it normal-orders every term
  // string, sorts by key, merges terms equal up to ordering and drops the ones
  // whose coefficient cancelled. Its Term type is layout-identical to
  // value_type, so the result is the new m_ops.
  m_ops = collect_flat_terms(m_ops, true);
  m_canonical = true;
  m_flat_dirty = true;
}

bool ManyBodyOperator::is_canonical() const noexcept { return m_canonical; }

void ManyBodyOperator::build_fire_masks(std::size_t n_chunks) const {
  const std::size_t n_terms = m_flat_coeffs.size();
  const std::size_t num_bits = 8 * sizeof(SlaterKey::value_type);
  const std::size_t tpad = (n_terms + 63) / 64 * 64;
  m_fire_tpad = tpad;
  m_fire_occ.assign(tpad * n_chunks, 0);
  m_fire_vac.assign(tpad * n_chunks, 0);
  m_term_kind.assign(tpad, 0);
  m_between_flat.assign(n_terms * n_chunks, 0);
  m_dens_re.assign(tpad, 0.0);
  m_dens_im.assign(tpad, 0.0);
  m_dens_words.assign(tpad / 64, 0);
  const auto kill = [&](std::size_t t) {
    for (std::size_t c = 0; c < n_chunks; c++) {
      m_fire_occ[c * tpad + t] = 0;
      m_fire_vac[c * tpad + t] = 0;
    }
    m_fire_occ[t] = ~static_cast<uint64_t>(0); // word 0, term t: contradicts the vacancy requirement below
    m_fire_vac[t] = ~static_cast<uint64_t>(0);
  };
  const auto bit_of = [&](std::size_t o) {
    return static_cast<uint64_t>(1) << (num_bits - 1 - (o % num_bits));
  };
  struct Touch {
    std::size_t orbital;
    bool occupied; // occupation after the operators seen so far
  };
  std::vector<Touch> touched;
  for (std::size_t t = n_terms; t < tpad; t++) {
    kill(t); // padding never fires
  }
  for (std::size_t t = 0; t < n_terms; t++) {
    if (m_flat_density[t]) {
      m_term_kind[t] = 2;
      m_dens_re[t] = m_density_coeff[t].real();
      m_dens_im[t] = m_density_coeff[t].imag();
      m_dens_words[t / 64] |= static_cast<uint64_t>(1) << (t % 64);
      const SlaterKey &mask = m_density_mask[t];
      bool live = true;
      for (std::size_t j = 0; j < mask.size(); j++) {
        if (j < n_chunks) {
          m_fire_occ[j * tpad + t] = mask[j];
        } else if (mask[j] != 0) {
          live = false;
        }
      }
      if (!live) {
        kill(t);
      }
      continue;
    }
    if (m_flat_onebody[t]) {
      m_term_kind[t] = 3;
      const std::size_t oi = m_onebody_i[t];
      const std::size_t oj = m_onebody_j[t];
      if (oi / num_bits >= n_chunks || oj / num_bits >= n_chunks) {
        kill(t); // create()/annihilate() return 0 for an orbital beyond the determinant
        continue;
      }
      m_fire_occ[(oj / num_bits) * tpad + t] |= bit_of(oj);
      m_fire_vac[(oi / num_bits) * tpad + t] |= bit_of(oi);
      const SlaterKey &between = m_onebody_between[t];
      for (std::size_t j = 0; j < between.size() && j < n_chunks; j++) {
        m_between_flat[t * n_chunks + j] = between[j];
      }
      continue;
    }
    m_term_kind[t] = m_flat_diagonal[t] ? 1 : 0;
    touched.clear();
    bool live = true;
    for (std::size_t i = m_flat_offsets[t]; i < m_flat_offsets[t + 1] && live; i++) {
      const int64_t idx = m_flat_indices[i];
      const bool is_create = idx >= 0;
      const std::size_t o = is_create ? static_cast<std::size_t>(idx) : static_cast<std::size_t>(-(idx + 1));
      if (o / num_bits >= n_chunks) {
        live = false;
        break;
      }
      const auto it = std::find_if(touched.begin(), touched.end(), [o](const Touch &x) { return x.orbital == o; });
      if (it == touched.end()) {
        (is_create ? m_fire_vac : m_fire_occ)[(o / num_bits) * tpad + t] |= bit_of(o);
        touched.push_back({o, is_create});
      } else {
        if (it->occupied == is_create) { // create onto an occupied orbital / annihilate an empty one
          live = false;
        }
        it->occupied = is_create;
      }
    }
    if (!live) {
      kill(t);
    }
  }
  m_only_dens_term.clear();
  m_other_diagonal.clear();
  for (std::size_t t = 0; t < n_terms; t++) {
    if (m_flat_density[t]) {
      m_only_dens_term.push_back(t);
    } else if (m_flat_diagonal[t]) {
      m_other_diagonal.push_back(t);
    }
  }
  const std::size_t n_dens = m_only_dens_term.size();
  m_only_dens_tpad = (n_dens + 63) / 64 * 64;
  m_only_dens_occ.assign(m_only_dens_tpad * n_chunks, ~static_cast<uint64_t>(0)); // the padding contradicts itself:
  m_only_dens_vac.assign(m_only_dens_tpad * n_chunks, ~static_cast<uint64_t>(0)); // it never fires
  for (std::size_t c = 0; c < n_chunks; c++) {
    for (std::size_t k = 0; k < n_dens; k++) {
      m_only_dens_occ[c * m_only_dens_tpad + k] = m_fire_occ[c * tpad + m_only_dens_term[k]];
      m_only_dens_vac[c * m_only_dens_tpad + k] = m_fire_vac[c * tpad + m_only_dens_term[k]];
    }
  }
  m_fire_nc = n_chunks;
}

void ManyBodyOperator::build_restriction_deltas() const {
  m_restr_forms.clear();
  m_restr_bounds.clear();
  const auto &[masks, min_vals, max_vals] = m_restrictions_mask;
  for (size_t i = 0; i < masks.size(); i++) {
    m_restr_forms.push_back({{1L, masks[i]}});
    m_restr_bounds.emplace_back(static_cast<long>(min_vals[i]),
                                static_cast<long>(max_vals[i]));
  }
  for (const auto &[groups, bounds] : m_weighted_restrictions_mask) {
    m_restr_forms.push_back(groups);
    m_restr_bounds.push_back(bounds);
  }
  const size_t n_terms = m_flat_coeffs.size();
  const size_t K = m_restr_forms.size();
  m_restr_term_delta.assign(n_terms * K, 0);
  m_restr_term_neutral.assign(n_terms, 1);
  const size_t num_bits = 8 * sizeof(SlaterKey::value_type);
  // Weight of one orbital in form f: the sum of the weights of the groups whose mask contains it.
  const auto orbital_weight = [&](size_t f, size_t o) {
    const size_t chunk = o / num_bits;
    const auto bit = static_cast<SlaterKey::value_type>(1) << (num_bits - 1 - (o % num_bits));
    long w = 0;
    for (const auto &[weight, mask] : m_restr_forms[f]) {
      if (chunk < mask.size() && (mask[chunk] & bit)) {
        w += weight;
      }
    }
    return w;
  };
  for (size_t t = 0; t < n_terms; t++) {
    for (size_t i = m_flat_offsets[t]; i < m_flat_offsets[t + 1]; i++) {
      const int64_t idx = m_flat_indices[i];
      const long step = idx >= 0 ? 1 : -1;
      const size_t o = idx >= 0 ? static_cast<size_t>(idx) : static_cast<size_t>(-(idx + 1));
      for (size_t f = 0; f < K; f++) {
        m_restr_term_delta[t * K + f] += step * orbital_weight(f, o);
      }
    }
    for (size_t f = 0; f < K; f++) {
      if (m_restr_term_delta[t * K + f] != 0) {
        m_restr_term_neutral[t] = 0;
      }
    }
  }
  m_restr_delta_dirty = false;
}

void ManyBodyOperator::build_flat_representation() const {
  if (!m_flat_dirty)
    return;
  m_restr_delta_dirty = true;
  m_fire_nc = 0;
  m_flat_indices.clear();
  m_flat_offsets.clear();
  m_flat_coeffs.clear();
  m_flat_diagonal.clear();
  m_flat_density.clear();
  m_density_mask.clear();
  m_density_coeff.clear();
  m_flat_onebody.clear();
  m_onebody_i.clear();
  m_onebody_j.clear();
  m_onebody_between.clear();

  // Canonical storage is already normal-ordered and merged, so the flat rep is
  // a plain copy and the (potentially expensive) anticommutator recursion is
  // skipped. It only has work to do for terms injected through the raw
  // mutators.
  const std::vector<Term> terms =
      collect_flat_terms(m_ops, m_normal_order && !m_canonical);

  m_flat_offsets.push_back(0);
  std::vector<int64_t> creators;     // reused scratch
  std::vector<int64_t> annihilators; // reused scratch
  for (const auto &op : terms) {
    const auto &indices = op.first;
    m_flat_indices.insert(m_flat_indices.end(), indices.begin(), indices.end());
    m_flat_offsets.push_back(m_flat_indices.size());
    m_flat_coeffs.push_back(op.second);

    // Diagonal classification (Phase 2a): equal created/annihilated orbital
    // multisets <=> every orbital's occupation is conserved <=> diagonal. The
    // empty (constant) term has both multisets empty, so it is diagonal.
    creators.clear();
    annihilators.clear();
    for (int64_t idx : indices) {
      if (idx >= 0) {
        creators.push_back(idx);
      } else {
        annihilators.push_back(-(idx + 1));
      }
    }
    std::sort(creators.begin(), creators.end());
    std::sort(annihilators.begin(), annihilators.end());
    const bool diagonal = (creators == annihilators);
    m_flat_diagonal.push_back(diagonal ? 1 : 0);

    // Pure-number-product fast path (Phase 2b). Require balanced (== diagonal)
    // and all-distinct orbitals, then *probe*: apply the term to a determinant
    // with exactly the involved orbitals occupied. A nonzero sign proves the
    // term is a pure product of number operators (n_i, n_i n_j, ...) with an
    // occupancy-independent constant sign; anything that needs an empty orbital
    // (e.g. c_i c^d_i = 1 - n_i) fails the probe and is left to the general
    // diagonal path. So correctness never depends on this firing.
    bool all_distinct = true;
    for (size_t k = 1; k < creators.size() && all_distinct; k++) {
      if (creators[k] == creators[k - 1]) {
        all_distinct = false;
      }
    }
    bool is_density = diagonal && all_distinct;
    SlaterKey mask; // occupancy mask over the involved orbitals
    std::complex<double> signed_coeff{0.0, 0.0};
    if (is_density) {
      const size_t num_bits = 8 * sizeof(SlaterKey::value_type);
      for (int64_t o : creators) {
        const size_t chunk = static_cast<size_t>(o) / num_bits;
        const size_t bit = num_bits - 1 - (static_cast<size_t>(o) % num_bits);
        if (chunk >= mask.size()) {
          mask.resize(chunk + 1, 0);
        }
        mask[chunk] |= static_cast<SlaterKey::value_type>(1)
                       << bit;
      }
      SlaterKey probe = mask; // involved orbitals occupied
      double sign = 1;
      for (int64_t idx : indices) {
        const int s = idx >= 0
                          ? create(probe, static_cast<size_t>(idx))
                          : annihilate(probe, static_cast<size_t>(-(idx + 1)));
        if (s == 0) {
          sign = 0;
          break;
        }
        sign *= s;
      }
      if (sign == 0) {
        is_density =
            false; // not a pure n-product; defer to general diagonal path
      } else {
        signed_coeff = op.second * sign;
      }
    }
    m_flat_density.push_back(is_density ? 1 : 0);
    m_density_mask.push_back(std::move(mask));
    m_density_coeff.push_back(signed_coeff);

    // Off-diagonal one-body hop c^d_i c_j (i != j): exactly one creator and one
    // annihilator on different orbitals (Phase 2c). Precompute the between-mask
    // so the fermion sign is one popcount at apply time.
    const bool is_onebody = !diagonal && creators.size() == 1 &&
                            annihilators.size() == 1 &&
                            creators[0] != annihilators[0];
    size_t ob_i = 0;
    size_t ob_j = 0;
    SlaterKey between;
    if (is_onebody) {
      ob_i = static_cast<size_t>(creators[0]);     // created orbital
      ob_j = static_cast<size_t>(annihilators[0]); // annihilated orbital
      const size_t num_bits = 8 * sizeof(SlaterKey::value_type);
      const size_t lo = std::min(ob_i, ob_j);
      const size_t hi = std::max(ob_i, ob_j);
      for (size_t o = lo + 1; o < hi; o++) {
        const size_t chunk = o / num_bits;
        const size_t bit = num_bits - 1 - (o % num_bits);
        if (chunk >= between.size()) {
          between.resize(chunk + 1, 0);
        }
        between[chunk] |= static_cast<SlaterKey::value_type>(1)
                          << bit;
      }
    }
    m_flat_onebody.push_back(is_onebody ? 1 : 0);
    m_onebody_i.push_back(ob_i);
    m_onebody_j.push_back(ob_j);
    m_onebody_between.push_back(std::move(between));
  }
  m_flat_dirty = false;
}

void ManyBodyOperator::prune(double tol) noexcept {
  const double tol2 = tol * tol;
  m_ops.erase(std::remove_if(m_ops.begin(), m_ops.end(),
                             [tol2](const value_type &t) {
                               return std::norm(t.second) <= tol2;
                             }),
              m_ops.end());
  m_flat_dirty = true;
  // Dropping terms cannot disturb the ordering of the ones that remain.
}

ManyBodyOperator ManyBodyOperator::adjoint() const {
  std::vector<value_type> terms;
  terms.reserve(m_ops.size());
  for (const auto &[ops, coeff] : m_ops) {
    key_type dag;
    dag.reserve(ops.size());
    // (o_n ... o_1)^dagger = o_1^dagger ... o_n^dagger: reverse the string and
    // dagger each factor. In the index encoding (i >= 0 creates orbital i,
    // i < 0 annihilates orbital -(i+1)) daggering is -(i+1) either way, since
    // that maps create(i) <-> annihilate(i) involutively.
    for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
      dag.push_back(-(*it + 1));
    }
    terms.emplace_back(std::move(dag), std::conj(coeff));
  }
  return ManyBodyOperator{std::move(terms)};
}

bool ManyBodyOperator::is_hermitian(double tol) const {
  return approx_equal(adjoint(), tol);
}

ManyBodyOperator ManyBodyOperator::hermitian_part() const {
  ManyBodyOperator res = *this;
  res += adjoint();
  res *= mapped_type{0.5, 0.0};
  return res;
}

std::vector<int64_t> ManyBodyOperator::orbitals() const {
  std::vector<int64_t> orbs;
  for (const auto &[ops, coeff] : m_ops) {
    for (int64_t idx : ops) {
      orbs.push_back(idx >= 0 ? idx : -(idx + 1));
    }
  }
  std::sort(orbs.begin(), orbs.end());
  orbs.erase(std::unique(orbs.begin(), orbs.end()), orbs.end());
  return orbs;
}

size_t ManyBodyOperator::body_rank() const noexcept {
  size_t rank = 0;
  for (const auto &[ops, coeff] : m_ops) {
    rank = std::max(rank, (ops.size() + 1) / 2);
  }
  return rank;
}

bool ManyBodyOperator::approx_equal(const ManyBodyOperator &other,
                                    double tol) const {
  // Both sides are sorted by key, so walk them together and treat a key present
  // on only one side as having coefficient zero on the other.
  const double tol2 = tol * tol;
  auto a = m_ops.cbegin();
  auto b = other.m_ops.cbegin();
  while (a != m_ops.cend() || b != other.m_ops.cend()) {
    if (b == other.m_ops.cend() || (a != m_ops.cend() && a->first < b->first)) {
      if (std::norm(a->second) > tol2) {
        return false;
      }
      ++a;
    } else if (a == m_ops.cend() || b->first < a->first) {
      if (std::norm(b->second) > tol2) {
        return false;
      }
      ++b;
    } else {
      if (std::norm(a->second - b->second) > tol2) {
        return false;
      }
      ++a;
      ++b;
    }
  }
  return true;
}

namespace {
// Orbital support of one term, precomputed once per term instead of per pair.
struct TermSupport {
  // Cheap reject mask: bit (orbital % 64). Two terms sharing an orbital always
  // share that bit, so a zero AND proves the supports are disjoint; the reverse
  // can alias (orbitals 64 apart), which is why a nonzero AND falls through to
  // the exact test rather than concluding anything.
  uint64_t signature;
  std::vector<int64_t> orbitals; // sorted, unique
  size_t length;                 // number of ladder operators in the string
};

TermSupport make_support(const ManyBodyOperator::key_type &ops) {
  TermSupport s;
  s.signature = 0;
  s.length = ops.size();
  s.orbitals.reserve(ops.size());
  for (int64_t idx : ops) {
    const int64_t orb = idx >= 0 ? idx : -(idx + 1);
    s.signature |= (uint64_t{1} << (static_cast<uint64_t>(orb) & 63U));
    s.orbitals.push_back(orb);
  }
  std::sort(s.orbitals.begin(), s.orbitals.end());
  s.orbitals.erase(std::unique(s.orbitals.begin(), s.orbitals.end()),
                   s.orbitals.end());
  return s;
}

bool supports_disjoint(const TermSupport &a, const TermSupport &b) noexcept {
  if ((a.signature & b.signature) == 0) {
    return true;
  }
  // Exact merge of two sorted orbital lists; stops at the first shared orbital.
  size_t i = 0;
  size_t j = 0;
  while (i < a.orbitals.size() && j < b.orbitals.size()) {
    if (a.orbitals[i] < b.orbitals[j]) {
      i++;
    } else if (b.orbitals[j] < a.orbitals[i]) {
      j++;
    } else {
      return false;
    }
  }
  return true;
}

// Shared engine for [A,B] (anti == false) and {A,B} (anti == true).
ManyBodyOperator bracket(const ManyBodyOperator &A, const ManyBodyOperator &B,
                         bool anti) {
  if (A.empty() || B.empty()) {
    return ManyBodyOperator{};
  }
  std::vector<TermSupport> support_a;
  std::vector<TermSupport> support_b;
  support_a.reserve(A.size());
  support_b.reserve(B.size());
  for (const auto &t : A) {
    support_a.push_back(make_support(t.first));
  }
  for (const auto &t : B) {
    support_b.push_back(make_support(t.first));
  }

  const ManyBodyOperator::mapped_type second_sign =
      anti ? ManyBodyOperator::mapped_type{1.0, 0.0}
           : ManyBodyOperator::mapped_type{-1.0, 0.0};

  std::vector<ManyBodyOperator::value_type> terms;
  size_t ia = 0;
  for (const auto &a : A) {
    size_t ib = 0;
    for (const auto &b : B) {
      const TermSupport &sa = support_a[ia];
      const TermSupport &sb = support_b[ib];
      ib++;
      // Disjoint strings obey a b = (-1)^(len_a * len_b) b a, so the pair's two
      // orderings either cancel or reinforce depending on that parity alone.
      // Skipping is exact: it drops only pairs contributing identically zero.
      if (supports_disjoint(sa, sb)) {
        const bool both_odd = (sa.length % 2 == 1) && (sb.length % 2 == 1);
        if (anti ? both_odd : !both_odd) {
          continue;
        }
      }
      const ManyBodyOperator::mapped_type coeff = a.second * b.second;
      // Stored order is apply order (rightmost first), so A*B lays down B's
      // string first, and B*A lays down A's first.
      ManyBodyOperator::key_type ab;
      ab.reserve(a.first.size() + b.first.size());
      ab.insert(ab.end(), b.first.begin(), b.first.end());
      ab.insert(ab.end(), a.first.begin(), a.first.end());
      terms.emplace_back(std::move(ab), coeff);

      ManyBodyOperator::key_type ba;
      ba.reserve(a.first.size() + b.first.size());
      ba.insert(ba.end(), a.first.begin(), a.first.end());
      ba.insert(ba.end(), b.first.begin(), b.first.end());
      terms.emplace_back(std::move(ba), second_sign * coeff);
    }
    ia++;
  }
  // One canonicalization over the combined term list: the two orderings of a
  // pair only cancel once they are both in normal form, so building the
  // products separately and subtracting would leave the cancellation undone.
  return ManyBodyOperator{std::move(terms)};
}
} // namespace

ManyBodyOperator commutator(const ManyBodyOperator &A,
                            const ManyBodyOperator &B) {
  return bracket(A, B, false);
}

ManyBodyOperator anticommutator(const ManyBodyOperator &A,
                                const ManyBodyOperator &B) {
  return bracket(A, B, true);
}
