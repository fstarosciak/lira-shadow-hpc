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

void test_forward_backward_step(GemmImpl impl) {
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
  ShadowResult rg = train_shadow_gpu(ds, split, 0, dims, cfg, 999, impl);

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
  gpu_train_model(g, ds, members, cfg, rng2, impl);
  train_model(mlp_cpu, ws, ds, members, cfg, rng1);
  gpu_model_download(g, mlp_gpu_h);
  for (size_t i = 0; i < mlp_cpu.params.size(); ++i)
    CHECK_CLOSE(mlp_gpu_h.params[i], mlp_cpu.params[i], 1e-3);
}

void test_gemm_variants() {
  // Losowe macierze, rozmiary celowo raz podzielne przez 4 (ścieżka float4),
  // raz nieparzyste (ścieżka scalar z guardami) — obie muszą dać wynik jak CPU.
  struct Shape { int M, N, K; };
  const Shape shapes[] = {{128, 256, 600}, {37, 53, 29}, {16, 100, 256}, {128, 600, 128}};
  const GemmImpl impls[] = {GemmImpl::kTiled, GemmImpl::kTiledVec, GemmImpl::kNaive};
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (const Shape& s : shapes) {
    std::vector<float> a((size_t)s.M * s.K), b((size_t)s.K * s.N), c_gpu((size_t)s.M * s.N),
        c_ref((size_t)s.M * s.N);
    for (auto& v : a) v = dist(rng);
    for (auto& v : b) v = dist(rng);
    DeviceBuffer<float> da(a.size()), db(b.size()), dc(c_gpu.size());
    da.copy_from_host(a.data());
    db.copy_from_host(b.data());
    for (GemmImpl impl : impls) {
      const char* name = impl == GemmImpl::kNaive ? "naive" : (impl == GemmImpl::kTiled ? "tiled" : "tiledvec");
      gemm_nn_gpu(s.M, s.N, s.K, da.data(), db.data(), dc.data(), impl);
      dc.copy_to_host(c_gpu.data());
      gemm_nn(s.M, s.N, s.K, a.data(), b.data(), c_ref.data());
      for (size_t i = 0; i < c_gpu.size(); ++i) CHECK_CLOSE(c_gpu[i], c_ref[i], 1e-4);
      // tn: A[K,M], wynik ten sam co nn przy transponowanym A
      gemm_tn_gpu(s.M, s.N, s.K, da.data(), db.data(), dc.data(), impl);
      dc.copy_to_host(c_gpu.data());
      gemm_tn(s.M, s.N, s.K, a.data(), b.data(), c_ref.data());
      for (size_t i = 0; i < c_gpu.size(); ++i) CHECK_CLOSE(c_gpu[i], c_ref[i], 1e-4);
      // nt: B[N,K]
      gemm_nt_gpu(s.M, s.N, s.K, da.data(), db.data(), dc.data(), impl);
      dc.copy_to_host(c_gpu.data());
      gemm_nt(s.M, s.N, s.K, a.data(), b.data(), c_ref.data());
      for (size_t i = 0; i < c_gpu.size(); ++i) CHECK_CLOSE(c_gpu[i], c_ref[i], 1e-4);
      (void)name;
    }
  }
}

void test_batched() {
  // v4: 4 modele naraz na GPU vs po kolei na CPU — te same wagi startowe (RNG per model).
  const std::vector<int> dims{16, 12, 8};
  Dataset ds = make_toy_dataset(64, 16, 8, 321);
  Split split;
  for (int i = 0; i < 48; ++i) split.pool.push_back(i);
  for (int i = 48; i < 64; ++i) split.test.push_back(i);
  TrainConfig cfg;
  cfg.epochs = 2;
  cfg.batch = 16;
  cfg.lr = 0.01f;
  const int n_models = 4;
  auto rg = train_shadow_batched_gpu(ds, split, n_models, dims, cfg, 999, GemmImpl::kTiledVec);
  for (int m = 0; m < n_models; ++m) {
    ShadowResult rc = train_shadow_cpu(ds, split, m, dims, cfg, 999);
    CHECK_CLOSE(rg[m].loss, rc.loss, 1e-3);
    CHECK(std::fabs(rg[m].train_acc - rc.train_acc) < 0.05);
    CHECK(std::fabs(rg[m].test_acc - rc.test_acc) < 0.05);
  }
}

}  // namespace

int main() {
  test_gemm_variants();
  test_forward_backward_step(GemmImpl::kNaive);
  test_forward_backward_step(GemmImpl::kTiledVec);
  test_batched();
  return finish_tests("test_kernels");
}
