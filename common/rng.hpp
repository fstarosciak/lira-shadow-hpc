#pragma once
// Deterministic, independent random streams for each (purpose, model) pair.
// This way model no. 7 gets the same initial weights and the same data subset
// regardless of whether we train it sequentially (v0), on another thread (v1), or on GPU.
// This allows comparing versions against each other 1:1.

#include <cstdint>
#include <random>

enum class RngPurpose : uint32_t {
  kSplit = 1,       // split of the dataset into the LiRA pool and test
  kMembership = 2,  // which pool samples are members of a given model
  kTrain = 3,       // weight initialization + batch shuffling
};

inline std::mt19937_64 make_rng(uint64_t seed, RngPurpose purpose, uint32_t id) {
  // seed_seq mixes all the ingredients, so adjacent ids give uncorrelated streams.
  std::seed_seq seq{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32),
                    static_cast<uint32_t>(purpose), id};
  return std::mt19937_64(seq);
}
