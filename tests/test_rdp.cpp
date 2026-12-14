// Test accountanta RDP: sanity + monotoniczność (więcej kroków / mniejszy σ / większe q → większe ε).

#include <cmath>

#include "check.hpp"
#include "rdp.hpp"

int main() {
  const double q = 0.01, sigma = 1.0, delta = 1e-5;
  const double eps = rdp_epsilon(q, sigma, 1000, delta);
  CHECK(std::isfinite(eps) && eps > 0.0 && eps < 20.0);  // rząd wielkości jak w TF Privacy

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
