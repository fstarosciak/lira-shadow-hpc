#pragma once
// Minimal test "framework": CHECK counts errors instead of aborting,
// so a single run shows all problems. Exit code != 0 on failure (for ctest).
// We don't use assert(), because it is disabled in Release builds (NDEBUG).

#include <cmath>
#include <cstdio>

inline int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                  \
    }                                                                                \
  } while (0)

// Comparison with relative tolerance (with a floor of 1 so that ~0 values don't blow up).
#define CHECK_CLOSE(a, b, rel_tol)                                                        \
  do {                                                                                    \
    const double a_ = (a), b_ = (b);                                                      \
    const double scale_ = std::fmax(1.0, std::fmax(std::fabs(a_), std::fabs(b_)));        \
    if (std::fabs(a_ - b_) > (rel_tol) * scale_) {                                        \
      std::fprintf(stderr, "%s:%d: CHECK_CLOSE failed: %s=%g vs %s=%g\n", __FILE__, \
                   __LINE__, #a, a_, #b, b_);                                             \
      ++g_failures;                                                                       \
    }                                                                                     \
  } while (0)

inline int finish_tests(const char* name) {
  if (g_failures > 0) {
    std::printf("%s: %d failures\n", name, g_failures);
    return 1;
  }
  std::printf("%s: OK\n", name);
  return 0;
}
