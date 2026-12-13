#ifndef LIBGSP_RANDOM_H
#define LIBGSP_RANDOM_H
#pragma once

// Deterministic pseudo-random numbers.
//
// gsp::DeterministicRandom is a small SplitMix64 generator that is seeded from a list of integer keys. The
// numbers it produces depend only on those keys, never on the platform, the standard library or the number of
// threads, so a sequence can be regenerated identically whenever it is needed again (for example a random
// basis that must be the same in every pass over a matrix, or one stream per row that must not depend on
// which thread handles the row). std::normal_distribution and friends do not give that guarantee: their
// output differs between standard library implementations.
//
//   DeterministicRandom rng({seed, row});   // one independent stream per (seed, row)
//   rng.uniform();                          // double in [0, 1)
//   rng.sign();                             // +1.0 or -1.0
//   rng.normal();                           // standard normal (Box-Muller, the spare value is kept)
//   rng.next();                             // raw 64 bits
//
// Not cryptographically secure, and not thread-safe: use one object per thread. Header-only.

#include <cmath>
#include <cstdint>
#include <initializer_list>

namespace gsp {

class DeterministicRandom {
public:
    // Mixes every key into the state, in order: {a, b} and {b, a} give different streams.
    DeterministicRandom(std::initializer_list<std::uint64_t> key) : s_(0x853c49e6748fea9bULL) {
        for (std::uint64_t k : key) {
            s_ ^= k + 0x9e3779b97f4a7c15ULL + (s_ << 6) + (s_ >> 2);
            next();
        }
    }

    std::uint64_t next() {
        std::uint64_t z = (s_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // [0, 1) with 53 random bits
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }

    double sign() { return (next() & 1ULL) ? 1.0 : -1.0; }

    double normal() {
        if (have_) {
            have_ = false;
            return spare_;
        }
        constexpr double pi = 3.14159265358979323846;
        const double u1 = 1.0 - uniform(), u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1)), a = 2.0 * pi * u2;
        spare_ = r * std::sin(a);
        have_ = true;
        return r * std::cos(a);
    }

private:
    std::uint64_t s_;
    double spare_ = 0.0;
    bool have_ = false;
};

}  // namespace gsp

#endif  // LIBGSP_RANDOM_H
