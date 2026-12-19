#pragma once
// MLP on CPU: forward, backward, SGD. This is the REFERENCE — every GPU kernel is compared against this code.
// That is why the priority is readability, not speed.
//
// Conventions (shared across the whole project, the GPU uses them too):
//  - all matrices row-major,
//  - layer l: input dims[l], output dims[l+1]; W_l has shape [dims[l] x dims[l+1]],
//    so forward is plain Z = A·W (no transposition),
//  - hidden layers: ReLU; last: logits → softmax + cross-entropy.

#include <cstdint>
#include <random>
#include <vector>

#include "dataset.hpp"

// ---------- GEMM (C is overwritten) ----------
// Three variants, because that is what training needs:
//   forward:  Z  = A · W        → gemm_nn
//   backward: dW = Aᵀ · dZ      → gemm_tn
//             dA = dZ · Wᵀ      → gemm_nt
// int indices: the largest matrix here has ~10^5 elements, far from 2^31.
void gemm_nn(int M, int N, int K, const float* A, const float* B, float* C);  // A[MxK]·B[KxN]
void gemm_tn(int M, int N, int K, const float* A, const float* B, float* C);  // A[KxM]ᵀ·B[KxN]
void gemm_nt(int M, int N, int K, const float* A, const float* B, float* C);  // A[MxK]·B[NxK]ᵀ

// ---------- Model ----------
// All parameters in ONE contiguous vector: the SGD update (and later the DP-SGD noise) is a single
// loop, and copying the model to the GPU is one memcpy. The gradient has an identical layout.
struct Mlp {
  explicit Mlp(std::vector<int> layer_dims);

  int num_layers() const { return static_cast<int>(dims.size()) - 1; }
  float* W(int l) { return params.data() + w_off[l]; }
  const float* W(int l) const { return params.data() + w_off[l]; }
  float* b(int l) { return params.data() + b_off[l]; }
  const float* b(int l) const { return params.data() + b_off[l]; }

  std::vector<int> dims;         // e.g. {600, 256, 100}
  std::vector<float> params;     // [W_0, b_0, W_1, b_1, ...]
  std::vector<size_t> w_off;     // offset of W_l in params
  std::vector<size_t> b_off;     // offset of b_l in params
};

// He init (N(0, 2/fan_in)) — standard for ReLU, keeps activation variance across layers.
void init_he(Mlp& mlp, std::mt19937_64& rng);

// Buffers for one training step. Allocated ONCE before training — there are no allocations in the loop.
struct Workspace {
  Workspace(const Mlp& mlp, int max_batch);

  int max_batch;
  std::vector<std::vector<float>> act;    // act[l]: [max_batch x dims[l]]; act[0] = batch input
  std::vector<std::vector<float>> delta;  // delta[l]: dLoss/dZ of layer l, [max_batch x dims[l+1]]
  std::vector<float> grad;                // same layout as Mlp::params
  std::vector<int32_t> labels;            // [max_batch]
};

// Training steps for a batch of size B <= ws.max_batch (act[0] and labels must be filled).
void forward(const Mlp& mlp, Workspace& ws, int B);
float softmax_xent_grad(const Mlp& mlp, Workspace& ws, int B);  // returns mean loss, computes last-layer delta
void backward(const Mlp& mlp, Workspace& ws, int B);             // fills ws.grad
void sgd_step(Mlp& mlp, const std::vector<float>& grad, float lr);

// Fraction of correctly classified samples with the given indices.
double accuracy(const Mlp& mlp, Workspace& ws, const Dataset& ds, const std::vector<int>& idx);

// ---------- Training ----------
struct TrainConfig {
  int epochs = 30;
  int batch = 128;
  float lr = 0.05f;
  bool verbose = false;  // print loss after each epoch
  bool evaluate = true;  // false in benchmarks: RESULT then measures training only, without accuracy
  // DP-SGD (v5): per-sample clipping + Gaussian noise. Disabled by default (plain SGD).
  bool dp = false;
  float noise_multiplier = 1.0f;  // σ (multiple of clip C)
  float clip_norm = 1.0f;         // C
};

// Mini-batch SGD. Returns the mean loss from the last epoch.
float train_model(Mlp& mlp, Workspace& ws, const Dataset& ds, std::vector<int> train_idx,
                  const TrainConfig& cfg, std::mt19937_64& rng);

struct ShadowResult {
  float loss = 0.0f;
  double train_acc = 0.0;
  double test_acc = 0.0;
};

// Trains one shadow model from scratch: draws members from the pool, initializes weights, trains, measures.
// All state is local → calls for different model_id can safely be run in parallel.
ShadowResult train_shadow_cpu(const Dataset& ds, const Split& split, int model_id,
                              const std::vector<int>& dims, const TrainConfig& cfg, uint64_t seed);
