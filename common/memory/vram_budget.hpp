#pragma once
// Budżet VRAM: czyste funkcje liczące, ile pamięci GPU zajmuje konfiguracja
// (bez alokowania czegokolwiek) — można więc najpierw policzyć, a potem zdecydować,
// ile modeli shadow zmieści się naraz w dostępnym VRAM (cel: ~7.5 GB na GTX 1070 8 GB).

#include <cstddef>
#include <vector>

// Bajty na parametry (i tyle samo na gradient) modelu o danych wymiarach.
inline size_t mlp_param_bytes(const std::vector<int>& dims) {
  size_t n = 0;
  for (size_t l = 0; l + 1 < dims.size(); ++l)
    n += (size_t)dims[l] * dims[l + 1] + dims[l + 1];  // W_l + b_l
  return n * sizeof(float);
}

// Bajty na workspace jednego modelu przy batchu max_batch: aktywacje + delty + etykiety.
inline size_t mlp_workspace_bytes(const std::vector<int>& dims, int max_batch) {
  size_t act = 0, delta = 0;
  for (size_t l = 0; l < dims.size(); ++l) act += (size_t)max_batch * dims[l];
  for (size_t l = 0; l + 1 < dims.size(); ++l) delta += (size_t)max_batch * dims[l + 1];
  return (act + delta) * sizeof(float) + (size_t)max_batch * sizeof(int);
}

// Bajty na bufor batcha wejściowego (float) — w batched multi-model każdy model ma własny.
inline size_t batch_input_bytes(const std::vector<int>& dims, int max_batch) {
  return (size_t)max_batch * dims[0] * sizeof(float) + (size_t)max_batch * sizeof(int);
}

// Maksymalna liczba modeli, które zmieszczą się w budżecie (bez marginesu na system).
inline int max_models_in_budget(size_t budget_bytes, const std::vector<int>& dims, int max_batch) {
  const size_t per_model = 2 * mlp_param_bytes(dims)  // params + grad
                           + mlp_workspace_bytes(dims, max_batch) + batch_input_bytes(dims, max_batch);
  if (per_model == 0) return 0;
  return static_cast<int>(budget_bytes / per_model);
}
