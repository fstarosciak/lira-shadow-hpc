// Raport VRAM z cudaMemGetInfo + wypis budżetu dla konfiguracji.

#include <cstdio>

#include "../cuda_check.cuh"
#include "vram_budget.hpp"

void vram_report(size_t* free_bytes, size_t* total_bytes) {
  CUDA_CHECK(cudaMemGetInfo(free_bytes, total_bytes));
}

void print_vram_budget(const char* version, size_t free_bytes, size_t total_bytes,
                       const std::vector<int>& dims, int max_batch, int n_models) {
  const size_t per_model = 2 * mlp_param_bytes(dims) + mlp_workspace_bytes(dims, max_batch) +
                           batch_input_bytes(dims, max_batch);
  const int fits = max_models_in_budget(free_bytes, dims, max_batch);
  std::printf("[%s] VRAM: %.2f / %.2f GB wolne; per model %.2f MB; models=%d użyje %.2f MB; "
              "zmieści się max %d modeli\n",
              version, free_bytes / 1e9, total_bytes / 1e9, per_model / 1e6, n_models,
              n_models * per_model / 1e6, fits);
}
