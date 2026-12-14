// Testy budżetu VRAM (czyste funkcje, bez GPU) + arena na CPU nie testowana tutaj
// (arena wymaga CUDA — patrz test_cuda_memory.cu).

#include <vector>

#include "check.hpp"
#include "../common/memory/vram_budget.hpp"

int main() {
  const std::vector<int> dims{600, 256, 100};
  // Mlp 600-256-100: W0 600*256 + b0 256 + W1 256*100 + b1 100 = 179 556 floatów
  CHECK(mlp_param_bytes(dims) == 179556 * sizeof(float));

  // Workspace przy batch=128: act = 128*(600+256+100), delta = 128*(256+100), labels 128 int
  const size_t expect_ws =
      (128 * (600 + 256 + 100) + 128 * (256 + 100)) * sizeof(float) + 128 * sizeof(int);
  CHECK(mlp_workspace_bytes(dims, 128) == expect_ws);

  // Budżet 7.5 GB, batch 128: per_model = 2*param + ws + batch
  const size_t per_model =
      2 * mlp_param_bytes(dims) + mlp_workspace_bytes(dims, 128) + batch_input_bytes(dims, 128);
  const size_t budget = (size_t)(7.5e9);
  CHECK(max_models_in_budget(budget, dims, 128) == (int)(budget / per_model));
  CHECK(max_models_in_budget(0, dims, 128) == 0);
  CHECK(max_models_in_budget(per_model - 1, dims, 128) == 0);
  CHECK(max_models_in_budget(per_model, dims, 128) == 1);
  return finish_tests("test_memory");
}
