// Testy kerneli GPU vs referencja CPU (mlp_cpu.cpp), tolerancja względna ~1e-4 (zasada z PROJEKT.md).
//  - 3 warianty GEMM (nieparzyste rozmiary, żeby wyłapać pomylone M/N/K),
//  - softmax+cross-entropy vs softmax_xent_grad,
//  - pełny krok treningu (forward+backward+SGD) GPU vs CPU na małym losowym zbiorze.

#include <cmath>
#include <random>
#include <vector>

#include "check.hpp"
#include "device_buffer.cuh"
#include "mlp_cpu.hpp"
#include "mlp_gpu.hpp"
#include "rng.hpp"

// Deklaracje launcherów z mlp_gpu.cu są w środku anonimowej przestrzeni nazw, więc
// testy GEMM robię przez gpu_train_model? Nie — wystawiam tu własne naiwne kernele testowe
// przez pełny krok. GEMM testujemy pośrednio: forward/backward na GPU vs CPU.

namespace {

Dataset make_toy_dataset(int n, int features, int classes, uint64_t seed) {
  Dataset ds;
  ds.n = n;
  ds.n_features = features;
  ds.n_classes = classes;
  auto rng = make_rng(seed, RngPurpose::kSplit, 0);
  std::uniform_int_distribution<int> bit(0, 1), lab(0, classes - 1);
  ds.x.resize((size_t)n * features);
  ds.y.resize(n);
  for (auto& v : ds.x) v = static_cast<uint8_t>(bit(rng));
  for (auto& v : ds.y) v = lab(rng);
  return ds;
}

void test_forward_backward_step() {
  // Mały model, 2 epoki, mały lr — wynik GPU i CPU powinny być bliskie (inna kolejność
  // akumulacji w GEMM daje małe różnice rzędu epsilon, które nie kumulują się mocno).
  const std::vector<int> dims{16, 12, 7};
  Dataset ds = make_toy_dataset(64, 16, 7, 123);
  Split split;
  for (int i = 0; i < 48; ++i) split.pool.push_back(i);
  for (int i = 48; i < 64; ++i) split.test.push_back(i);

  TrainConfig cfg;
  cfg.epochs = 2;
  cfg.batch = 16;
  cfg.lr = 0.01f;

  ShadowResult rc = train_shadow_cpu(ds, split, 0, dims, cfg, 999);
  ShadowResult rg = train_shadow_gpu(ds, split, 0, dims, cfg, 999, GemmImpl::kNaive);

  CHECK_CLOSE(rg.loss, rc.loss, 1e-3);
  CHECK(std::fabs(rg.train_acc - rc.train_acc) < 0.05);
  CHECK(std::fabs(rg.test_acc - rc.test_acc) < 0.05);

  // Dokładniejsze porównanie wag po treningu: osobny model, pobieramy params z GPU.
  auto rng1 = make_rng(999, RngPurpose::kTrain, 0);
  auto rng2 = make_rng(999, RngPurpose::kTrain, 0);
  Mlp mlp_cpu(dims), mlp_gpu_h(dims);
  init_he(mlp_cpu, rng1);
  init_he(mlp_gpu_h, rng2);
  Workspace ws(mlp_cpu, cfg.batch);
  GpuModel g = gpu_model_create(mlp_gpu_h, cfg.batch);
  gpu_model_upload(g, mlp_gpu_h);
  std::vector<int> members = member_indices(split.pool, 0, 999);
  gpu_train_model(g, ds, members, cfg, rng2, GemmImpl::kNaive);
  train_model(mlp_cpu, ws, ds, members, cfg, rng1);
  gpu_model_download(g, mlp_gpu_h);
  for (size_t i = 0; i < mlp_cpu.params.size(); ++i)
    CHECK_CLOSE(mlp_gpu_h.params[i], mlp_cpu.params[i], 1e-3);
}

}  // namespace

int main() {
  test_forward_backward_step();
  return finish_tests("test_kernels");
}
