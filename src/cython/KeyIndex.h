#ifndef KEYINDEX_H
#define KEYINDEX_H

// Determinants in a hash table that numbers them 0, 1, 2, ... in the order in which they are added.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace key_index {

using Word = std::uint64_t;
using Row = std::uint32_t; // numbers determinants

template <int W> struct Key {
  Word w[W];
  bool operator==(const Key &o) const {
    bool same = true;
    for (int j = 0; j < W; ++j) same &= w[j] == o.w[j];
    return same;
  }
  bool any() const {
    Word a = 0;
    for (int j = 0; j < W; ++j) a |= w[j];
    return a != 0;
  }
  Word hash() const {
    Word h = 0;
    for (int j = 0; j < W; ++j) {
      h = (h ^ w[j]) * 0x9E3779B97F4A7C15ULL;
      h ^= h >> 32;
    }
    h *= 0xD6E8FEB86659FD93ULL; // a determinant may have high bits only, and a table reads the low ones
    return h ^ (h >> 32);
  }
};

template <int W> class KeyTable {
public:
  static constexpr Row kAbsent = ~Row{0};

  explicit KeyTable(std::size_t expected = 0) {
    std::size_t slots = 64;
    while (3 * slots < 4 * expected) slots *= 2;
    m_slots.assign(slots, Slot{0, 0});
    m_mask = slots - 1;
    keys.reserve(expected);
  }
  // The number of `key`, which is keys.size() - 1 afterwards if it is new.
  Row number(const Key<W> &key, Word hash) {
    const Slot *slot = locate(key, hash);
    if (slot->number != 0) return slot->number - 1;
    if (keys.size() >= 0x7FFFFFFE) throw std::domain_error("too many determinants on one rank");
    keys.push_back(key);
    m_slots[static_cast<std::size_t>(slot - m_slots.data())] = {static_cast<Row>(keys.size()), tag_of(hash)};
    if (4 * keys.size() > 3 * m_mask) grow();
    return static_cast<Row>(keys.size() - 1);
  }
  Row find(const Key<W> &key, Word hash) const { return locate(key, hash)->number - 1; } // 0 - 1: kAbsent
  // Calls visit(i, key, hash) for the n keys key_of(i), having fetched what a look at the table will read.
  template <class KeyOf, class Visit> void each(std::size_t n, const KeyOf &key_of, const Visit &visit) const {
    constexpr std::size_t kAhead = 16;
    Key<W> key[kAhead];
    Word hash[kAhead];
    for (std::size_t begin = 0; begin < n; begin += kAhead) {
      const std::size_t m = std::min(kAhead, n - begin);
      for (std::size_t i = 0; i < m; ++i) {
        key[i] = key_of(begin + i);
        hash[i] = key[i].hash();
        prefetch(hash[i]);
      }
      for (std::size_t i = 0; i < m; ++i) {
        const Row number = m_slots[hash[i] & m_mask].number;
        if (number != 0) __builtin_prefetch(&keys[number - 1]);
      }
      for (std::size_t i = 0; i < m; ++i) visit(begin + i, key[i], hash[i]);
    }
  }
  void prefetch(Word hash) const { __builtin_prefetch(&m_slots[hash & m_mask]); }
  std::size_t bytes() const { return m_slots.capacity() * sizeof(Slot) + keys.capacity() * sizeof(Key<W>); }

  std::vector<Key<W>> keys; // in the order of their numbers

private:
  struct Slot {
    Row number; // plus one; 0: empty
    std::uint32_t tag;
  };
  static std::uint32_t tag_of(Word hash) { return static_cast<std::uint32_t>(hash >> 32); }
  // The slot of `key`, or the empty one where it belongs.
  const Slot *locate(const Key<W> &key, Word hash) const {
    const std::uint32_t tag = tag_of(hash);
    for (Word i = hash & m_mask;; i = (i + 1) & m_mask) {
      const Slot &s = m_slots[i];
      if (s.number == 0 || (s.tag == tag && keys[s.number - 1] == key)) return &s;
    }
  }
  void grow() {
    const std::size_t slots = 2 * m_slots.size();
    std::vector<Slot>().swap(m_slots); // the keys are enough to fill the new one
    m_slots.assign(slots, Slot{0, 0});
    m_mask = slots - 1;
    for (std::size_t n = 0; n < keys.size(); ++n) {
      const Word hash = keys[n].hash();
      Word i = hash & m_mask;
      while (m_slots[i].number != 0) i = (i + 1) & m_mask;
      m_slots[i] = {static_cast<Row>(n + 1), tag_of(hash)};
    }
  }
  std::vector<Slot> m_slots;
  Word m_mask{0};
};

// The same for determinants packed back to back, of a length that is known at run time only.
class KeyIndex {
public:
  virtual ~KeyIndex() = default;
  virtual std::size_t size() const = 0;
  virtual std::size_t bytes() const = 0;
  // The numbers of the n determinants in `keys`. `add` gives a new one the next number, for `find` it has number -1.
  virtual void add(const Word *keys, std::size_t n, std::int64_t *numbers) = 0;
  virtual void find(const Word *keys, std::size_t n, std::int64_t *numbers) const = 0;
  // The determinants with these numbers.
  virtual void take(const std::int64_t *numbers, std::size_t n, Word *keys) const = 0;
};

template <int W> class KeyIndexOf final : public KeyIndex { // of at most W words; a table's keys all have W
public:
  explicit KeyIndexOf(std::size_t n_words) : m_words(n_words) {}
  std::size_t size() const override { return m_table.keys.size(); }
  std::size_t bytes() const override { return m_table.bytes(); }
  void add(const Word *keys, std::size_t n, std::int64_t *numbers) override {
    m_table.each(n, loader(keys), [&](std::size_t i, const Key<W> &key, Word hash) {
      numbers[i] = static_cast<std::int64_t>(m_table.number(key, hash));
    });
  }
  void find(const Word *keys, std::size_t n, std::int64_t *numbers) const override {
    m_table.each(n, loader(keys), [&](std::size_t i, const Key<W> &key, Word hash) {
      const Row number = m_table.find(key, hash);
      numbers[i] = number == KeyTable<W>::kAbsent ? -1 : static_cast<std::int64_t>(number);
    });
  }
  void take(const std::int64_t *numbers, std::size_t n, Word *keys) const override {
    for (std::size_t i = 0; i < n; ++i) {
      std::memcpy(keys + words() * i, m_table.keys[static_cast<std::size_t>(numbers[i])].w, words() * sizeof(Word));
    }
  }

private:
  std::size_t words() const { return W <= 4 ? W : m_words; }
  auto loader(const Word *keys) const {
    return [this, keys](std::size_t i) {
      Key<W> key{};
      std::memcpy(key.w, keys + words() * i, words() * sizeof(Word));
      return key;
    };
  }
  std::size_t m_words;
  KeyTable<W> m_table;
};

inline std::unique_ptr<KeyIndex> make_key_index(std::size_t n_words) {
  switch (n_words) {
  case 1: return std::make_unique<KeyIndexOf<1>>(n_words);
  case 2: return std::make_unique<KeyIndexOf<2>>(n_words);
  case 3: return std::make_unique<KeyIndexOf<3>>(n_words);
  case 4: return std::make_unique<KeyIndexOf<4>>(n_words);
  default: break;
  }
  if (n_words == 0 || n_words > 32) throw std::domain_error("determinants have 1 to 32 words");
  return std::make_unique<KeyIndexOf<32>>(n_words);
}

} // namespace key_index
#endif
