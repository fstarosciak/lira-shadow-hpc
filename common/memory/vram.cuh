#pragma once
// VRAM report interface (implementation in vram.cu — requires the CUDA runtime).

#include <cstddef>
#include <vector>

void vram_report(size_t* free_bytes, size_t* total_bytes);
void print_vram_budget(const char* version, size_t free_bytes, size_t total_bytes,
                       const std::vector<int>& dims, int max_batch, int n_models,
                       bool use_streams = false);
