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

  // Batched arena: wejście jest w act[0], więc nie ma drugiego batch_input_bytes.
  // Dopiero norm2+clip, loss, metadane i wyrównania są doliczane osobno.
  const size_t per_model = 2 * mlp_param_bytes(dims) + expect_ws +
                           128 * 2 * sizeof(float) + sizeof(float);
  const size_t fixed = 2 * 2 * sizeof(void*) + 3 * sizeof(int) + 256 * 11;
  const size_t budget = (size_t)(7.5e9);
  CHECK(mlp_batched_per_model_bytes(dims, 128) == per_model);
  CHECK(mlp_batched_arena_bytes(dims, 3, 128) == fixed + 3 * per_model);
  CHECK(max_models_in_budget(budget, dims, 128) == (int)((budget - fixed) / per_model));
  CHECK(max_models_in_budget(0, dims, 128) == 0);
  CHECK(max_models_in_budget(fixed + per_model - 1, dims, 128) == 0);
  CHECK(max_models_in_budget(fixed + per_model, dims, 128) == 1);

  const size_t stream_per_model = per_model + 2 * batch_input_bytes(dims, 128);
  const size_t stream_fixed = fixed + 256 * 4;
  CHECK(mlp_batched_arena_bytes(dims, 3, 128, true) ==
        stream_fixed + 3 * stream_per_model);
  CHECK(max_models_in_budget(stream_fixed + stream_per_model, dims, 128, true) == 1);
  return finish_tests("test_memory");
}
