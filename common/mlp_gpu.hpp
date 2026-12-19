#pragma once
// Trening MLP na GPU. v2 = naiwne kernele (jeden wątek na element wyjściowy GEMM).
// Kolejne wersje zmieniają tylko implementację GEMM (GemmImpl) i epilogi —
// logika treningu i konwencje (z mlp_cpu.hpp) zostają takie same.

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "dataset.hpp"
#include "device_buffer.cuh"
#include "memory/arena.cuh"
#include "mlp_cpu.hpp"

// Wariant implementacji GEMM: v2 używa kNaive, v3 dokłada kafelkowanie (kTiled/kTiledVec).
enum class GemmImpl { kNaive, kTiled, kTiledVec };

// Pomiar nie zmienia algorytmu: liczniki opisują kopie zgłoszone do CUDA, a VRAM jest
// różnicą cudaMemGetInfo przed/po alokacji aren (nie mylić z bajtami samej aren). Czasy
// PCIe mierzy osobny tools/pcie_bench, żeby eventy nie serializowały pipeline'u treningu.
// Metryki wypełnia batched path używany w M4; starsze API pojedynczego modelu ich nie przyjmuje.
struct GpuRunMetrics {
  int n_models = 0;
  int max_batch = 0;
  int use_streams = 0;
  size_t vram_total_bytes = 0;
  size_t vram_free_before_bytes = 0;
  size_t vram_free_after_bytes = 0;
  size_t arena_capacity_bytes = 0;
  size_t arena_used_bytes = 0;
  uint64_t h2d_bytes = 0;
  uint64_t d2h_bytes = 0;
  uint64_t d2d_bytes = 0;  // staging → aktywacje; to nie jest ruch PCIe
};

void print_gpu_metrics(const char* version, const GpuRunMetrics& metrics);

// Model na GPU: parametry/gradient/aktywacje/delty w osobnych buforach urządzenia.
// Offsety warstw liczone tak samo jak w Mlp/Workspace, żeby układ pamięci był spójny.
struct GpuModel {
  std::vector<int> dims;
  int max_batch = 0;
  std::vector<size_t> w_off, b_off;      // offsety w params/grad (jak Mlp)
  std::vector<size_t> act_off;            // offsety w act: act_off[l] = start aktywacji warstwy l
  std::vector<size_t> delta_off;          // offsety w delta
  DeviceBuffer<float> params;
  DeviceBuffer<float> grad;
  DeviceBuffer<float> act;                // [sum_l max_batch*dims[l]]
  DeviceBuffer<float> delta;              // [sum_l max_batch*dims[l+1]]
  DeviceBuffer<int32_t> labels;           // [max_batch]
  DeviceBuffer<float> loss;               // [1] — bufor na sumę loss z kernela softmax
};

// Tworzy bufory na podstawie hostowego modelu (wymiarów). max_batch = rozmiar batcha.
GpuModel gpu_model_create(const Mlp& host, int max_batch);
void gpu_model_upload(GpuModel& g, const Mlp& host);   // params host → device
void gpu_model_download(const GpuModel& g, Mlp& host);  // params device → host

// Mirror train_model z mlp_cpu.cpp: mini-batch SGD na GPU. Zwraca średni loss z ostatniej epoki.
// impl wybiera wariant kerneli GEMM (v2: kNaive, v3: kTiled/kTiledVec).
float gpu_train_model(GpuModel& g, const Dataset& ds, std::vector<int> train_idx,
                      const TrainConfig& cfg, std::mt19937_64& rng, GemmImpl impl);

// Pojedyncze GEMM na GPU (konwencje jak w mlp_cpu.cpp). Eksponowane, żeby testować
// i benchmarkować kernele bezpośrednio.
void gemm_nn_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl);
void gemm_tn_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl);
void gemm_nt_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl);

// Pomiar GFLOP/s dla wariantu GEMM ('n'=nn, 't'=tn, 'n'->nt jako 'x') na losowych danych.
// Zwraca GFLOP/s (2*M*N*K / czas). reps = liczba powtórzeń po rozgrzewce.
double bench_gemm_gpu(char variant, GemmImpl impl, int M, int N, int K, int reps);

// Mirror train_shadow_cpu: pełny eksperyment dla jednego modelu shadow (GPU).
ShadowResult train_shadow_gpu(const Dataset& ds, const Split& split, int model_id,
                              const std::vector<int>& dims, const TrainConfig& cfg, uint64_t seed,
                              GemmImpl impl);

// v4: batched multi-model — n_models modeli w jednym launchu kerneli (blockIdx.z = model),
// bufory w jednej arenie. Fused epilog (bias+ReLU w GEMM).
struct BatchedGpuModels {
  std::vector<int> dims;
  int n_models = 0;
  int max_batch = 0;
  std::vector<size_t> w_off, b_off, act_off, delta_off;
  size_t param_stride = 0;  // rozmiar params jednego modelu
  size_t act_stride = 0;    // rozmiar act jednego modelu
  size_t delta_stride = 0;
  float* params = nullptr;   // [n_models][param_stride] — w arenie
  float* grad = nullptr;
  float* act = nullptr;      // [n_models][act_stride]
  float* delta = nullptr;
  int32_t* labels = nullptr;  // [n_models][max_batch]
  float* loss = nullptr;      // [n_models]
  // bufory DP-SGD (v5)
  float* norm2 = nullptr;     // [n_models][max_batch] — ||g_i||² per próbka
  float* clip = nullptr;      // [n_models][max_batch] — c_i
  const float** act_ptrs = nullptr;    // [L] wskaźniki device (do kernela norm)
  const float** delta_ptrs = nullptr;  // [L]
  int* dims_dev = nullptr;             // [L+1]
};

BatchedGpuModels batched_gpu_create(const Mlp& proto, int n_models, int max_batch, Arena& arena,
                                    GpuRunMetrics* metrics = nullptr);

// Trenuje n_models modeli shadow jednocześnie na GPU. Wyniki per model jak w v0/v2/v3.
std::vector<ShadowResult> train_shadow_batched_gpu(const Dataset& ds, const Split& split,
                                                   int n_models, const std::vector<int>& dims,
                                                   const TrainConfig& cfg, uint64_t seed,
                                                   GemmImpl impl, GpuRunMetrics* metrics = nullptr);

// v6: jak train_shadow_batched_gpu, ale dla wskazanej listy modeli (do podziału CPU/GPU)
// i opcjonalnie z pinned memory + 2 streamami + double buffering (overlap H2D z compute).
// Zwraca wyniki w kolejności model_ids. Metryki są opcjonalne także przy out_params.
std::vector<ShadowResult> train_shadow_batched_gpu_ids(const Dataset& ds, const Split& split,
                                                       const std::vector<int>& model_ids,
                                                       const std::vector<int>& dims,
                                                       const TrainConfig& cfg, uint64_t seed,
                                                       GemmImpl impl, bool use_streams,
                                                       std::vector<float>* out_params = nullptr,
                                                       GpuRunMetrics* metrics = nullptr);

// Dodaje świeży szum Gaussa do gradientu; step to numer kroku optymalizacji.
// Eksponowane także dla testu powtarzalności i różnicy między kolejnymi krokami.
void gpu_add_noise(float* grad, int n, int n_models, float sigma_c, uint64_t seed, uint64_t step);

// Ghost norm (DP-SGD): norm2[m*B+i] = ||g_i||² = Σ_l (||a_i^l||²·||δ_i^l||² + ||δ_i^l||²).
// Eksponowane dla testów (test_kernels porównuje z jawnym iloczynem zewnętrznym na CPU).
void gpu_ghost_norm2(const float* const* act_ptrs, const float* const* delta_ptrs,
                     const int* dims_dev, int L, int n_models, int B, size_t act_stride,
                     size_t delta_stride, float* norm2);
