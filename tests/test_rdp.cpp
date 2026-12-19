// Test accountanta RDP: sanity + monotoniczność (więcej kroków / mniejszy σ / większe q → większe ε).

#include <algorithm>
#include <cmath>

#include "check.hpp"
#include "rdp.hpp"

// Dla q=1 sampled Gaussian redukuje się do zwykłego mechanizmu Gaussa:
// RDP(alpha) = steps * alpha / (2*sigma^2). To niezależna referencja dla accountanta.
double gaussian_reference(double sigma, long steps, double delta) {
  double best = 1e300;
  const double log_delta = std::log(1.0 / delta);
  for (int alpha = 2; alpha <= 64; ++alpha) {
    const double rdp = steps * alpha / (2.0 * sigma * sigma);
    best = std::min(best, rdp + log_delta / (alpha - 1.0));
  }
  return best;
}

int main() {
  const double q = 0.01, sigma = 1.0, delta = 1e-5;
  const double eps = rdp_epsilon(q, sigma, 1000, delta);
  CHECK(std::isfinite(eps) && eps > 0.0 && eps < 20.0);  // rząd wielkości jak w TF Privacy

  // Regression: konwersja RDP -> (epsilon, delta) musi dzielić także składnik z kroków.
  CHECK_CLOSE(rdp_epsilon(1.0, 1.0, 1, 1e-5), gaussian_reference(1.0, 1, 1e-5), 1e-8);
  CHECK_CLOSE(rdp_epsilon(1.0, 2.0, 7, 1e-5), gaussian_reference(2.0, 7, 1e-5), 1e-8);
  // Niezależnie policzona suma momentów dla q<1 (Python, double, te same rzędy 2..64).
  CHECK_CLOSE(rdp_epsilon(0.01, 1.0, 1000, 1e-5), 2.538347545458927, 1e-8);

  // monotoniczność
  CHECK(rdp_epsilon(q, sigma, 2000, delta) > eps);          // więcej kroków → większe ε
  CHECK(rdp_epsilon(q, 2.0, 1000, delta) < eps);             // większy szum → mniejsze ε
  CHECK(rdp_epsilon(0.02, sigma, 1000, delta) > eps);        // większe q → większe ε
  CHECK(rdp_epsilon(q, sigma, 1000, 1e-6) > rdp_epsilon(q, sigma, 1000, 1e-5));  // mniejsze δ → większe ε

  // przypadki brzegowe
  CHECK(rdp_epsilon(1.0, 10.0, 1, 1e-5) < 5.0);  // pełny batch, duży szum, 1 krok → małe ε
  bool thrown = false;
  try {
    rdp_epsilon(0.0, sigma, 1000, delta);
  } catch (...) {
    thrown = true;
  }
  CHECK(thrown);
  return finish_tests("test_rdp");
}
