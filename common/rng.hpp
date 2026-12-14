#pragma once
// Deterministyczne, niezależne strumienie losowe dla każdej pary (cel, model).
// Dzięki temu model nr 7 dostaje te same wagi startowe i ten sam podzbiór danych
// niezależnie od tego, czy trenujemy go sekwencyjnie (v0), na innym wątku (v1), czy na GPU.
// To pozwala porównywać wersje między sobą 1:1.

#include <cstdint>
#include <random>

enum class RngPurpose : uint32_t {
  kSplit = 1,       // podział zbioru na pulę LiRA i test
  kMembership = 2,  // które próbki z puli są członkami danego modelu
  kTrain = 3,       // inicjalizacja wag + tasowanie batchy
};

inline std::mt19937_64 make_rng(uint64_t seed, RngPurpose purpose, uint32_t id) {
  // seed_seq miesza wszystkie składniki, więc sąsiednie id dają nieskorelowane strumienie.
  std::seed_seq seq{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32),
                    static_cast<uint32_t>(purpose), id};
  return std::mt19937_64(seq);
}
