#pragma once
// Minimalny "framework" testowy: CHECK zlicza błędy zamiast przerywać,
// żeby jeden przebieg pokazał wszystkie problemy. Kod wyjścia != 0 przy błędzie (dla ctest).
// Nie używamy assert(), bo w buildzie Release (NDEBUG) jest wyłączany.

#include <cmath>
#include <cstdio>

inline int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "%s:%d: CHECK nie przeszedł: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                  \
    }                                                                                \
  } while (0)

// Porównanie z tolerancją względną (z dolnym progiem 1, żeby wartości ~0 nie wybuchały).
#define CHECK_CLOSE(a, b, rel_tol)                                                        \
  do {                                                                                    \
    const double a_ = (a), b_ = (b);                                                      \
    const double scale_ = std::fmax(1.0, std::fmax(std::fabs(a_), std::fabs(b_)));        \
    if (std::fabs(a_ - b_) > (rel_tol) * scale_) {                                        \
      std::fprintf(stderr, "%s:%d: CHECK_CLOSE nie przeszedł: %s=%g vs %s=%g\n", __FILE__, \
                   __LINE__, #a, a_, #b, b_);                                             \
      ++g_failures;                                                                       \
    }                                                                                     \
  } while (0)

inline int finish_tests(const char* name) {
  if (g_failures > 0) {
    std::printf("%s: %d błędów\n", name, g_failures);
    return 1;
  }
  std::printf("%s: OK\n", name);
  return 0;
}
