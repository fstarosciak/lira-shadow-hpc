#pragma once
// MLP training on GPU. v2 = naive kernels (one thread per GEMM output element).
// Later versions change only the GEMM implementation (GemmImpl) and the epilogues —
// the training logic and conventions (from mlp_cpu.hpp) stay the same.

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "dataset.hpp"
#include "device_buffer.cuh"
#include "memory/arena.cuh"
#include "mlp_cpu.hpp"

// GEMM implementation variant: v2 uses kNaive, v3 adds tiling (kTiled/kTiledVec).
enum class GemmImpl { kNaive, kTiled, kTiledVec };

// Measurement does not change the algorithm: the counters describe copies reported to CUDA, and VRAM
// is the difference of cudaMemGetInfo before/after arena allocation (not to be confused with the
// arena's own bytes). PCIe times are measured by a separate tools/pcie_bench so that events do not
// serialize the training pipeline. Metrics are filled by the batched path; the older single-model
// API does not accept them.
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
  uint64_t d2d_bytes = 0;  // staging → activations; this is not PCIe traffic
};

void print_gpu_metrics(const char* version, const GpuRunMetrics& metrics);

// Model on GPU: parameters/gradient/activations/deltas in separate device buffers.
// Layer offsets computed the same way as in Mlp/Workspace, so that the memory layout is consistent.
struct GpuModel {
  std::vector<int> dims;
  int max_batch = 0;
  std::vector<size_t> w_off, b_off;      // offsets in params/grad (like Mlp)
  std::vector<size_t> act_off;            // offsets in act: act_off[l] = start of layer l activations
  std::vector<size_t> delta_off;          // offsets in delta
  DeviceBuffer<float> params;
  DeviceBuffer<float> grad;
  DeviceBuffer<float> act;                // [sum_l max_batch*dims[l]]
  DeviceBuffer<float> delta;              // [sum_l max_batch*dims[l+1]]
  DeviceBuffer<int32_t> labels;           // [max_batch]
  DeviceBuffer<float> loss;               // [1] — buffer for the loss sum from the softmax kernel
};

// Creates buffers based on the host model (dimensions). max_batch = batch size.
GpuModel gpu_model_create(const Mlp& host, int max_batch);
void gpu_model_upload(GpuModel& g, const Mlp& host);   // params host → device
void gpu_model_download(const GpuModel& g, Mlp& host);  // params device → host

// Mirror of train_model from mlp_cpu.cpp: mini-batch SGD on GPU. Returns the mean loss from the last epoch.
// impl selects the GEMM kernel variant (v2: kNaive, v3: kTiled/kTiledVec).
float gpu_train_model(GpuModel& g, const Dataset& ds, std::vector<int> train_idx,
                      const TrainConfig& cfg, std::mt19937_64& rng, GemmImpl impl);

// Single GEMM on GPU (conventions as in mlp_cpu.cpp). Exposed so that the kernels can be tested
// and benchmarked directly.
void gemm_nn_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl);
void gemm_tn_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl);
void gemm_nt_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl);

// GFLOP/s measurement for a GEMM variant ('n'=nn, 't'=tn, 'n'->nt as 'x') on random data.
// Returns GFLOP/s (2*M*N*K / time). reps = number of repetitions after warmup.
double bench_gemm_gpu(char variant, GemmImpl impl, int M, int N, int K, int reps);

// Mirror of train_shadow_cpu: full experiment for one shadow model (GPU).
ShadowResult train_shadow_gpu(const Dataset& ds, const Split& split, int model_id,
                              const std::vector<int>& dims, const TrainConfig& cfg, uint64_t seed,
                              GemmImpl impl);

// v4: batched multi-model — n_models models in a single kernel launch (blockIdx.z = model),
// buffers in one arena. Fused epilogue (bias+ReLU in GEMM).
struct BatchedGpuModels {
  std::vector<int> dims;
  int n_models = 0;
  int max_batch = 0;
  std::vector<size_t> w_off, b_off, act_off, delta_off;
  size_t param_stride = 0;  // size of one model's params
  size_t act_stride = 0;    // size of one model's act
  size_t delta_stride = 0;
  float* params = nullptr;   // [n_models][param_stride] — in the arena
  float* grad = nullptr;
  float* act = nullptr;      // [n_models][act_stride]
  float* delta = nullptr;
  int32_t* labels = nullptr;  // [n_models][max_batch]
  float* loss = nullptr;      // [n_models]
  // DP-SGD buffers (v5)
  float* norm2 = nullptr;     // [n_models][max_batch] — ||g_i||² per sample
  float* clip = nullptr;      // [n_models][max_batch] — c_i
  const float** act_ptrs = nullptr;    // [L] device pointers (for the norm kernel)
  const float** delta_ptrs = nullptr;  // [L]
  int* dims_dev = nullptr;             // [L+1]
};

BatchedGpuModels batched_gpu_create(const Mlp& proto, int n_models, int max_batch, Arena& arena,
                                    GpuRunMetrics* metrics = nullptr);

// Trains n_models shadow models simultaneously on GPU. Per-model results as in v0/v2/v3.
std::vector<ShadowResult> train_shadow_batched_gpu(const Dataset& ds, const Split& split,
                                                   int n_models, const std::vector<int>& dims,
                                                   const TrainConfig& cfg, uint64_t seed,
                                                   GemmImpl impl, GpuRunMetrics* metrics = nullptr);

// v6: like train_shadow_batched_gpu, but for a specified list of models (for CPU/GPU splitting)
// and optionally with pinned memory + 2 streams + double buffering (overlap of H2D with compute).
// Returns results in model_ids order. Metrics are optional also when out_params is used.
std::vector<ShadowResult> train_shadow_batched_gpu_ids(const Dataset& ds, const Split& split,
                                                       const std::vector<int>& model_ids,
                                                       const std::vector<int>& dims,
                                                       const TrainConfig& cfg, uint64_t seed,
                                                       GemmImpl impl, bool use_streams,
                                                       std::vector<float>* out_params = nullptr,
                                                       GpuRunMetrics* metrics = nullptr);

// Adds fresh Gaussian noise to the gradient; step is the optimization step number.
// Also exposed for the reproducibility test and for the difference between consecutive steps.
void gpu_add_noise(float* grad, int n, int n_models, float sigma_c, uint64_t seed, uint64_t step);

// Ghost norm (DP-SGD): norm2[m*B+i] = ||g_i||² = Σ_l (||a_i^l||²·||δ_i^l||² + ||δ_i^l||²).
// Exposed for tests (test_kernels compares against an explicit outer product on CPU).
void gpu_ghost_norm2(const float* const* act_ptrs, const float* const* delta_ptrs,
                     const int* dims_dev, int L, int n_models, int B, size_t act_stride,
                     size_t delta_stride, float* norm2);
