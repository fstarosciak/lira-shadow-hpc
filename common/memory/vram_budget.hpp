#pragma once
// VRAM budget: pure functions computing how much GPU memory a configuration occupies
// (without allocating anything) — so one can first compute, then decide
// how many shadow models fit at once in the available VRAM (goal: ~7.5 GB on a GTX 1070 8 GB).

#include <cstddef>
#include <vector>

// Bytes for the parameters (and the same amount for the gradient) of a model with the given dimensions.
inline size_t mlp_param_bytes(const std::vector<int>& dims) {
  size_t n = 0;
  for (size_t l = 0; l + 1 < dims.size(); ++l)
    n += (size_t)dims[l] * dims[l + 1] + dims[l + 1];  // W_l + b_l
  return n * sizeof(float);
}

// Bytes for one model's workspace at batch max_batch: activations + deltas + labels.
inline size_t mlp_workspace_bytes(const std::vector<int>& dims, int max_batch) {
  size_t act = 0, delta = 0;
  for (size_t l = 0; l < dims.size(); ++l) act += (size_t)max_batch * dims[l];
  for (size_t l = 0; l + 1 < dims.size(); ++l) delta += (size_t)max_batch * dims[l + 1];
  return (act + delta) * sizeof(float) + (size_t)max_batch * sizeof(int);
}

// Bytes for the input batch buffer (float) — in batched multi-model each model has its own.
inline size_t batch_input_bytes(const std::vector<int>& dims, int max_batch) {
  return (size_t)max_batch * dims[0] * sizeof(float) + (size_t)max_batch * sizeof(int);
}

// Exact batched path budget: params+grad, act+delta+labels, norm2+clip, loss,
// pointer/dimension arrays and 256 B alignment for 11 allocations. The input is already in act[0],
// so we do not count it a second time; streams only add two X+Y stagings.
inline size_t mlp_batched_per_model_bytes(const std::vector<int>& dims, int max_batch,
                                          bool use_streams = false) {
  const size_t per_model = 2 * mlp_param_bytes(dims) + mlp_workspace_bytes(dims, max_batch) +
                           (size_t)max_batch * 2 * sizeof(float) + sizeof(float) +
                           (use_streams ? 2 * batch_input_bytes(dims, max_batch) : 0);
  return per_model;
}

inline size_t mlp_batched_fixed_bytes(const std::vector<int>& dims, bool use_streams = false) {
  const size_t L = dims.size() - 1;
  return 2 * L * sizeof(void*) + (L + 1) * sizeof(int) +
         256 * (11 + (use_streams ? 4 : 0));
}

inline size_t mlp_batched_arena_bytes(const std::vector<int>& dims, int n_models, int max_batch,
                                      bool use_streams = false) {
  if (n_models <= 0 || max_batch <= 0 || dims.size() < 2) return 0;
  return mlp_batched_fixed_bytes(dims, use_streams) +
         (size_t)n_models * mlp_batched_per_model_bytes(dims, max_batch, use_streams);
}

// Maximum number of models for the same formula that Arena reserves (without the system margin).
inline int max_models_in_budget(size_t budget_bytes, const std::vector<int>& dims, int max_batch,
                                bool use_streams = false) {
  const size_t fixed = mlp_batched_fixed_bytes(dims, use_streams);
  const size_t per_model = mlp_batched_per_model_bytes(dims, max_batch, use_streams);
  if (per_model == 0 || budget_bytes <= fixed) return 0;
  return static_cast<int>((budget_bytes - fixed) / per_model);
}
