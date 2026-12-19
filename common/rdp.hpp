#pragma once
// RDP accountant (Renyi Differential Privacy) for the Poisson-subsampled Gaussian mechanism
// — moments accountant per Abadi et al. 2016 (as in TF Privacy):
//   log A_α = log Σ_{k=0}^{α} C(α,k) q^k (1-q)^{α-k} exp(k(k-1) / (2σ²))
//   ε = min_α [ (steps · log A_α + log(1/δ)) / (α-1) ]
// Returns ε for the given (q, σ, number of steps, δ). Pure C++, no CUDA.

// q = sampling rate (batch / N), sigma = noise multiplier, steps = number of SGD steps,
// delta = target δ. max_order = maximum RDP order (default 64).
double rdp_epsilon(double q, double sigma, long steps, double delta, int max_order = 64);
