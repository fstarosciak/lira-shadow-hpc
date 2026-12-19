// Raport VRAM z cudaMemGetInfo + wypis budżetu dla konfiguracji.

#include <cstdio>

#include "../cuda_check.cuh"
#include "vram_budget.hpp"

void vram_report(size_t* free_bytes, size_t* total_bytes) {
  CUDA_CHECK(cudaMemGetInfo(free_bytes, total_bytes));
}

void print_vram_budget(const char* version, size_t free_bytes, size_t total_bytes,
                       const std::vector<int>& dims, int max_batch, int n_models,
                       bool use_streams) {
  const size_t per_model = mlp_batched_per_model_bytes(dims, max_batch, use_streams);
  const size_t required = mlp_batched_arena_bytes(dims, n_models, max_batch, use_streams);
  const int fits = max_models_in_budget(free_bytes, dims, max_batch, use_streams);
  std::printf("[%s] VRAM: wolne %.2f GB / całkowite %.2f GB; per model %.2f MB; models=%d arena %.2f MB; "
              "zmieści się max %d modeli\n",
              version, free_bytes / 1e9, total_bytes / 1e9, per_model / 1e6, n_models,
              required / 1e6, fits);
}
