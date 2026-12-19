// RDP accountant test: sanity + monotonicity (more steps / smaller σ / larger q → larger ε).

#include <algorithm>
#include <cmath>

#include "check.hpp"
#include "rdp.hpp"

// For q=1 sampled Gaussian reduces to the plain Gaussian mechanism:
// RDP(alpha) = steps * alpha / (2*sigma^2). This is an independent reference for the accountant.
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
  CHECK(std::isfinite(eps) && eps > 0.0 && eps < 20.0);  // order of magnitude as in TF Privacy

  // Regression: RDP -> (epsilon, delta) conversion must also divide the steps component.
  CHECK_CLOSE(rdp_epsilon(1.0, 1.0, 1, 1e-5), gaussian_reference(1.0, 1, 1e-5), 1e-8);
  CHECK_CLOSE(rdp_epsilon(1.0, 2.0, 7, 1e-5), gaussian_reference(2.0, 7, 1e-5), 1e-8);
  // Independently computed sum of moments for q<1 (Python, double, same orders 2..64).
  CHECK_CLOSE(rdp_epsilon(0.01, 1.0, 1000, 1e-5), 2.538347545458927, 1e-8);

  // monotonicity
  CHECK(rdp_epsilon(q, sigma, 2000, delta) > eps);          // more steps → larger ε
  CHECK(rdp_epsilon(q, 2.0, 1000, delta) < eps);             // more noise → smaller ε
  CHECK(rdp_epsilon(0.02, sigma, 1000, delta) > eps);        // larger q → larger ε
  CHECK(rdp_epsilon(q, sigma, 1000, 1e-6) > rdp_epsilon(q, sigma, 1000, 1e-5));  // smaller δ → larger ε

  // edge cases
  CHECK(rdp_epsilon(1.0, 10.0, 1, 1e-5) < 5.0);  // full batch, large noise, 1 step → small ε
  bool thrown = false;
  try {
    rdp_epsilon(0.0, sigma, 1000, delta);
  } catch (...) {
    thrown = true;
  }
  CHECK(thrown);
  return finish_tests("test_rdp");
}
