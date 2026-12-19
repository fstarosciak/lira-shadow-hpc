// Testy kerneli GPU vs referencja CPU (mlp_cpu.cpp), tolerancja względna ~1e-4 (zasada z PROJEKT.md).
//  - 3 warianty GEMM (nieparzyste rozmiary, żeby wyłapać pomylone M/N/K),
//  - softmax+cross-entropy vs softmax_xent_grad,
//  - pełny krok treningu (forward+backward+SGD) GPU vs CPU na małym losowym zbiorze.

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "check.hpp"
#include "device_buffer.cuh"
#include "mlp_cpu.hpp"
#include "mlp_gpu.hpp"
#include "rng.hpp"

// Launchery GEMM są publiczne w mlp_gpu.hpp: test_gemm_variants wywołuje je bezpośrednio,
// a testy forward/backward sprawdzają dodatkowo pełny krok treningu względem CPU.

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

void test_ghost_norm() {
  // Ghost norm vs jawny iloczyn zewnętrzny per próbka (CPU): g_i^W = a_i ⊗ δ_i,
  // ||g_i^W||² = Σ_{p,q} (a_p·δ_q)², plus bias ||δ_i||². Per model i próbka.
  const std::vector<int> dims{4, 3, 2};
  const int L = 2, B = 3, n_models = 2;
  std::mt19937_64 rng(55);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  size_t act_total = 0, delta_total = 0;
  std::vector<size_t> act_off(L + 1), delta_off(L);
  for (int l = 0; l <= L; ++l) {
    act_off[l] = act_total;
    act_total += (size_t)B * dims[l];
  }
  for (int l = 0; l < L; ++l) {
    delta_off[l] = delta_total;
    delta_total += (size_t)B * dims[l + 1];
  }
  std::vector<float> act_h((size_t)n_models * act_total), delta_h((size_t)n_models * delta_total);
  for (auto& v : act_h) v = dist(rng);
  for (auto& v : delta_h) v = dist(rng);

  DeviceBuffer<float> act_d(act_h.size()), delta_d(delta_h.size());
  act_d.copy_from_host(act_h.data());
  delta_d.copy_from_host(delta_h.data());
  std::vector<const float*> ap(L), dp(L);
  for (int l = 0; l < L; ++l) {
    ap[l] = act_d.data() + act_off[l];
    dp[l] = delta_d.data() + delta_off[l];
  }
  DeviceBuffer<const float*> ap_d(L), dp_d(L);
  DeviceBuffer<int> dims_d(L + 1);
  ap_d.copy_from_host(ap.data());
  dp_d.copy_from_host(dp.data());
  dims_d.copy_from_host(dims.data());
  DeviceBuffer<float> norm2_d((size_t)n_models * B);

  gpu_ghost_norm2(ap_d.data(), dp_d.data(), dims_d.data(), L, n_models, B, act_total, delta_total,
                  norm2_d.data());
  std::vector<float> norm2_h((size_t)n_models * B);
  norm2_d.copy_to_host(norm2_h.data());

  for (int m = 0; m < n_models; ++m)
    for (int i = 0; i < B; ++i) {
      double expect = 0.0;
      for (int l = 0; l < L; ++l) {
        const float* a = act_h.data() + (size_t)m * act_total + act_off[l] + (size_t)i * dims[l];
        const float* d = delta_h.data() + (size_t)m * delta_total + delta_off[l] + (size_t)i * dims[l + 1];
        // jawny iloczyn zewnętrzny: Σ_{p,q} (a_p d_q)²
        for (int p = 0; p < dims[l]; ++p)
          for (int q = 0; q < dims[l + 1]; ++q) expect += (double)(a[p] * d[q]) * (a[p] * d[q]);
        for (int q = 0; q < dims[l + 1]; ++q) expect += (double)d[q] * d[q];  // bias
      }
      CHECK_CLOSE(norm2_h[(size_t)m * B + i], expect, 1e-4);
    }
}

void test_dp_clipping_matches_cpu() {
  // Porównanie całego treningu z niezależną referencją CPU. noise=0 izoluje clipping;
  // mały C wymusza aktywny clipping, a dwie epoki sprawdzają także kolejne batche.
  const std::vector<int> dims{600, 256, 100};
  Dataset ds = make_toy_dataset(32, 600, 100, 321);
  Split split;
  for (int i = 0; i < 24; ++i) split.pool.push_back(i);
  for (int i = 24; i < 32; ++i) split.test.push_back(i);
  TrainConfig cfg;
  cfg.epochs = 2;
  cfg.batch = 4;
  cfg.lr = 0.05f;
  cfg.dp = true;
  cfg.noise_multiplier = 0.0f;
  cfg.clip_norm = 0.01f;
  const uint64_t seed = 999;
  const int model_id = 0;

  std::vector<int> members = member_indices(split.pool, model_id, seed);
  auto rng = make_rng(seed, RngPurpose::kTrain, model_id);
  Mlp cpu(dims);
  init_he(cpu, rng);
  Workspace ws(cpu, cfg.batch);
  const float cpu_loss = train_model(cpu, ws, ds, members, cfg, rng);

  std::vector<float> gpu_params;
  const auto gpu = train_shadow_batched_gpu_ids(ds, split, std::vector<int>{model_id}, dims, cfg,
                                                seed, GemmImpl::kTiledVec, false, &gpu_params);
  CHECK(gpu_params.size() == cpu.params.size());
  if (gpu_params.size() != cpu.params.size()) return;
  CHECK_CLOSE(gpu[0].loss, cpu_loss, 1e-5);
  double max_abs_diff = 0.0;
  for (size_t i = 0; i < cpu.params.size(); ++i) {
    max_abs_diff = std::max(max_abs_diff, static_cast<double>(std::fabs(gpu_params[i] - cpu.params[i])));
    CHECK_CLOSE(gpu_params[i], cpu.params[i], 1e-5);
  }
  std::printf("DP clipping max_abs_diff=%g\n", max_abs_diff);
  CHECK(max_abs_diff < 1e-5);
}

void test_dp_noise_steps() {
  constexpr int n = 32;
  constexpr int n_models = 2;
  DeviceBuffer<float> d(n * n_models);
  std::vector<float> zeros(n * n_models, 0.0f), first(n * n_models), repeated(n * n_models),
      next(n * n_models);

  d.copy_from_host(zeros.data());
  gpu_add_noise(d.data(), n, n_models, 0.1f, 1234, 0);
  d.copy_to_host(first.data());
  d.copy_from_host(zeros.data());
  gpu_add_noise(d.data(), n, n_models, 0.1f, 1234, 0);
  d.copy_to_host(repeated.data());
  d.copy_from_host(zeros.data());
  gpu_add_noise(d.data(), n, n_models, 0.1f, 1234, 1);
  d.copy_to_host(next.data());

  bool same_step_repeats = true;
  bool next_step_differs = false;
  for (int i = 0; i < n * n_models; ++i) {
    same_step_repeats = same_step_repeats && first[i] == repeated[i];
    next_step_differs = next_step_differs || first[i] != next[i];
    CHECK(std::isfinite(next[i]));
  }
  CHECK(same_step_repeats);
  CHECK(next_step_differs);
}

void test_streams_match_sync() {
  const std::vector<int> dims{4, 3, 2};
  Dataset ds = make_toy_dataset(40, 4, 2, 321);
  Split split;
  for (int i = 0; i < 30; ++i) split.pool.push_back(i);
  for (int i = 30; i < 40; ++i) split.test.push_back(i);
  const std::vector<int> ids{0, 1};
  const uint64_t seed = 999;

  for (int dp_mode = 0; dp_mode < 2; ++dp_mode) {
    TrainConfig cfg;
    cfg.epochs = 3;
    cfg.batch = 4;  // 15 członków -> ostatni batch ma 3 próbki
    cfg.lr = 0.05f;
    cfg.evaluate = false;
    cfg.dp = dp_mode != 0;
    cfg.noise_multiplier = cfg.dp ? 0.2f : 0.0f;
    cfg.clip_norm = 0.05f;
    std::vector<float> sync_params, stream_params;
    GpuRunMetrics sync_metrics, stream_metrics;
    const auto sync = train_shadow_batched_gpu_ids(ds, split, ids, dims, cfg, seed,
                                                   GemmImpl::kTiledVec, false, &sync_params,
                                                   &sync_metrics);
    const auto stream = train_shadow_batched_gpu_ids(ds, split, ids, dims, cfg, seed,
                                                     GemmImpl::kTiledVec, true, &stream_params,
                                                     &stream_metrics);
    CHECK(sync_params.size() == stream_params.size());
    if (sync_params.size() != stream_params.size()) continue;
    for (size_t m = 0; m < sync.size(); ++m) CHECK_CLOSE(stream[m].loss, sync[m].loss, 1e-5);
    for (size_t i = 0; i < sync_params.size(); ++i)
      CHECK_CLOSE(stream_params[i], sync_params[i], 1e-5);

    // Niezależne wyliczenie bajtów: 15 członków/model/epokę, 4 batche (ostatni ma 3),
    // setup H2D, początkowe wagi H2D, loss D2H co batch i końcowe wagi D2H.
    const int L = static_cast<int>(dims.size()) - 1;
    size_t param_stride = 0;
    for (int l = 0; l < L; ++l)
      param_stride += (size_t)dims[l] * dims[l + 1] + dims[l + 1];
    const size_t member_count = split.pool.size() / 2;
    const size_t sample_bytes = (size_t)dims[0] * sizeof(float) + sizeof(int32_t);
    const size_t epoch_batch_bytes = ids.size() * member_count * sample_bytes;
    const int batches_per_epoch = (member_count + cfg.batch - 1) / cfg.batch;
    const size_t setup_h2d = 2 * L * sizeof(const float*) + (L + 1) * sizeof(int) +
                             ids.size() * param_stride * sizeof(float);
    const uint64_t expected_h2d = epoch_batch_bytes * cfg.epochs + setup_h2d;
    const uint64_t expected_d2h = ids.size() * param_stride * sizeof(float) +
                                  (uint64_t)batches_per_epoch * cfg.epochs * ids.size() *
                                      sizeof(float);
    const uint64_t expected_d2d = epoch_batch_bytes * cfg.epochs;
    CHECK(sync_metrics.h2d_bytes == expected_h2d);
    CHECK(stream_metrics.h2d_bytes == expected_h2d);
    CHECK(sync_metrics.d2h_bytes == expected_d2h);
    CHECK(stream_metrics.d2h_bytes == expected_d2h);
    CHECK(sync_metrics.d2d_bytes == 0);
    CHECK(stream_metrics.d2d_bytes == expected_d2d);
    CHECK(sync_metrics.vram_total_bytes > 0);
    CHECK(stream_metrics.vram_total_bytes > 0);
    CHECK(sync_metrics.arena_used_bytes <= sync_metrics.arena_capacity_bytes);
    CHECK(stream_metrics.arena_used_bytes <= stream_metrics.arena_capacity_bytes);
    CHECK(stream_metrics.arena_capacity_bytes > sync_metrics.arena_capacity_bytes);
  }
}

void test_dp_training_runs() {
  // End-to-end sanity: DP-SGD (szum + clip) daje skończony loss i wyniki inne niż bez DP.
  const std::vector<int> dims{16, 12, 8};
  Dataset ds = make_toy_dataset(64, 16, 8, 321);
  Split split;
  for (int i = 0; i < 48; ++i) split.pool.push_back(i);
  for (int i = 48; i < 64; ++i) split.test.push_back(i);
  TrainConfig cfg;
  cfg.epochs = 2;
  cfg.batch = 16;
  cfg.lr = 0.05f;
  auto plain = train_shadow_batched_gpu(ds, split, 2, dims, cfg, 999, GemmImpl::kTiledVec);
  cfg.dp = true;
  cfg.noise_multiplier = 1.0f;
  cfg.clip_norm = 0.5f;
  auto dp = train_shadow_batched_gpu(ds, split, 2, dims, cfg, 999, GemmImpl::kTiledVec);
  for (int m = 0; m < 2; ++m) {
    CHECK(std::isfinite(dp[m].loss));
    CHECK(dp[m].loss != plain[m].loss);  // szum faktycznie zmienia wynik
    CHECK(dp[m].train_acc >= 0.0 && dp[m].train_acc <= 1.0);
  }
}

}  // namespace

int main() {
  test_gemm_variants();
  test_forward_backward_step(GemmImpl::kNaive);
  test_forward_backward_step(GemmImpl::kTiledVec);
  test_batched();
  test_ghost_norm();
  test_dp_clipping_matches_cpu();
  test_dp_noise_steps();
  test_streams_match_sync();
  test_dp_training_runs();
  return finish_tests("test_kernels");
}
