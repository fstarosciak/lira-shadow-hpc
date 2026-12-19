#pragma once
// Accountant RDP (Renyi Differential Privacy) dla Poisson-subsampled Gaussian mechanism
// — moments accountant wg Abadi et al. 2016 (tak jak w TF Privacy):
//   log A_α = log Σ_{k=0}^{α} C(α,k) q^k (1-q)^{α-k} exp(k(k-1) / (2σ²))
//   ε = min_α [ (steps · log A_α + log(1/δ)) / (α-1) ]
// Zwraca ε dla zadanych (q, σ, liczba kroków, δ). Czysty C++, bez CUDA.

// q = sampling rate (batch / N), sigma = noise multiplier, steps = liczba kroków SGD,
// delta = targetowe δ. max_order = maksymalny rząd RDP (domyślnie 64).
double rdp_epsilon(double q, double sigma, long steps, double delta, int max_order = 64);
