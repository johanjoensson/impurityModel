#ifndef VALUETABLE_H
#define VALUETABLE_H

#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// The distinct values of a matrix, numbered in the order they came. Two values are the same when their bits are, so a
// value read back is the one that was put in, and a NaN is one value like any other.
class ValueTable {
public:
  using Value = std::complex<double>;

  ValueTable() : slots_(64, kEmpty) {}

  std::uint32_t number(const Value &value) {
    std::uint64_t bits[2];
    std::memcpy(bits, &value, sizeof bits);
    std::size_t at = slot(bits);
    for (; slots_[at] != kEmpty; at = (at + 1) & (slots_.size() - 1)) {
      if (std::memcmp(&values_[slots_[at]], bits, sizeof bits) == 0) {
        return slots_[at];
      }
    }
    if (values_.size() >= kEmpty) {
      throw std::length_error("a matrix with more than 2^32 - 1 different values");
    }
    const std::uint32_t added = static_cast<std::uint32_t>(values_.size());
    values_.push_back(value);
    slots_[at] = added;
    if (2 * values_.size() > slots_.size()) {
      grow();
    }
    return added;
  }

  std::size_t size() const { return values_.size(); }
  const Value *data() const { return values_.data(); }
  std::size_t bytes() const {
    return values_.capacity() * sizeof(Value) + slots_.capacity() * sizeof(std::uint32_t);
  }

private:
  static constexpr std::uint32_t kEmpty = 0xffffffffu;

  std::size_t slot(const std::uint64_t (&bits)[2]) const {
    std::uint64_t h = (bits[0] ^ (bits[1] * 0x9e3779b97f4a7c15ull)) * 0xbf58476d1ce4e5b9ull;
    h ^= h >> 32;
    h *= 0x94d049bb133111ebull;
    return static_cast<std::size_t>(h ^ (h >> 29)) & (slots_.size() - 1);
  }

  void grow() {
    std::vector<std::uint32_t> old(2 * slots_.size(), kEmpty);
    old.swap(slots_);
    for (std::size_t i = 0; i < values_.size(); ++i) {
      std::uint64_t bits[2];
      std::memcpy(bits, &values_[i], sizeof bits);
      std::size_t at = slot(bits);
      while (slots_[at] != kEmpty) {
        at = (at + 1) & (slots_.size() - 1);
      }
      slots_[at] = static_cast<std::uint32_t>(i);
    }
  }

  std::vector<Value> values_;
  std::vector<std::uint32_t> slots_;
};

#endif
