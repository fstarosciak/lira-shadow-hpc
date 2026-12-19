#include "rdp.hpp"

#include <cmath>
#include <stdexcept>

namespace {

// log C(n, k) przez lgamma (stabilne dla dużych α).
double log_binom(int n, int k) {
  return std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0);
}

// logsumexp listy wartości log-terminów.
double logsumexp(const double* vals, int n) {
  double m = vals[0];
  for (int i = 1; i < n; ++i) m = std::fmax(m, vals[i]);
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += std::exp(vals[i] - m);
  return m + std::log(s);
}

}  // namespace

double rdp_epsilon(double q, double sigma, long steps, double delta, int max_order) {
  if (q <= 0.0 || q > 1.0) throw std::invalid_argument("q poza (0,1]");
  if (sigma <= 0.0) throw std::invalid_argument("sigma <= 0");
  if (steps <= 0) throw std::invalid_argument("steps <= 0");
  if (delta <= 0.0 || delta >= 1.0) throw std::invalid_argument("delta poza (0,1)");

  const double log_delta = std::log(1.0 / delta);
  double best = 1e300;
  double* terms = new double[max_order + 1];
  for (int alpha = 2; alpha <= max_order; ++alpha) {
    for (int k = 0; k <= alpha; ++k) {
      // Uwaga: 0 * log(0) daje NaN — stąd warunki zamiast mnożenia przez log(0) przy q=1.
      const double log_q = k > 0 ? k * std::log(q) : 0.0;
      const double log_1mq = (alpha - k) > 0 ? (alpha - k) * std::log1p(-q) : 0.0;
      const double log_coef = log_binom(alpha, k) + log_q + log_1mq;
      // k(k-1)/(2σ²) — dla k=0,1 daje 0
      terms[k] = log_coef + (k * (k - 1.0)) / (2.0 * sigma * sigma);
    }
    const double log_a = logsumexp(terms, alpha + 1);
    // log_a jest logarytmem momentu, a RDP dla jednego kroku to log_a / (alpha - 1).
    // Po złożeniu steps kroków konwersja do (epsilon, delta) dzieli więc cały licznik.
    const double eps = (steps * log_a + log_delta) / (alpha - 1.0);
    best = std::fmin(best, eps);
  }
  delete[] terms;
  return best;
}
