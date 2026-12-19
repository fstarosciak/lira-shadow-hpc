#pragma once
// MLP na CPU: forward, backward, SGD. To jest REFERENCJA — każdy kernel GPU porównujemy z tym kodem.
// Dlatego priorytetem jest czytelność, nie szybkość.
//
// Konwencje (wspólne dla całego projektu, GPU też ich używa):
//  - wszystkie macierze row-major,
//  - warstwa l: wejście dims[l], wyjście dims[l+1]; W_l ma kształt [dims[l] x dims[l+1]],
//    więc forward to zwykłe Z = A·W (bez transpozycji),
//  - warstwy ukryte: ReLU; ostatnia: logity → softmax + cross-entropy.

#include <cstdint>
#include <random>
#include <vector>

#include "dataset.hpp"

// ---------- GEMM (C jest nadpisywane) ----------
// Trzy warianty, bo tyle potrzebuje trening:
//   forward:  Z  = A · W        → gemm_nn
//   backward: dW = Aᵀ · dZ      → gemm_tn
//             dA = dZ · Wᵀ      → gemm_nt
// Indeksy int: największa macierz tutaj ma ~10^5 elementów, daleko od 2^31.
void gemm_nn(int M, int N, int K, const float* A, const float* B, float* C);  // A[MxK]·B[KxN]
void gemm_tn(int M, int N, int K, const float* A, const float* B, float* C);  // A[KxM]ᵀ·B[KxN]
void gemm_nt(int M, int N, int K, const float* A, const float* B, float* C);  // A[MxK]·B[NxK]ᵀ

// ---------- Model ----------
// Wszystkie parametry w JEDNYM ciągłym wektorze: update SGD (i później szum DP-SGD) to jedna
// pętla, a kopia modelu na GPU to jeden memcpy. Gradient ma identyczny układ.
struct Mlp {
  explicit Mlp(std::vector<int> layer_dims);

  int num_layers() const { return static_cast<int>(dims.size()) - 1; }
  float* W(int l) { return params.data() + w_off[l]; }
  const float* W(int l) const { return params.data() + w_off[l]; }
  float* b(int l) { return params.data() + b_off[l]; }
  const float* b(int l) const { return params.data() + b_off[l]; }

  std::vector<int> dims;         // np. {600, 256, 100}
  std::vector<float> params;     // [W_0, b_0, W_1, b_1, ...]
  std::vector<size_t> w_off;     // offset W_l w params
  std::vector<size_t> b_off;     // offset b_l w params
};

// He init (N(0, 2/fan_in)) — standard dla ReLU, utrzymuje wariancję aktywacji między warstwami.
void init_he(Mlp& mlp, std::mt19937_64& rng);

// Bufory na jeden krok treningu. Alokowane RAZ przed treningiem — w pętli nie ma alokacji.
struct Workspace {
  Workspace(const Mlp& mlp, int max_batch);

  int max_batch;
  std::vector<std::vector<float>> act;    // act[l]: [max_batch x dims[l]]; act[0] = wejście batcha
  std::vector<std::vector<float>> delta;  // delta[l]: dLoss/dZ warstwy l, [max_batch x dims[l+1]]
  std::vector<float> grad;                // ten sam układ co Mlp::params
  std::vector<int32_t> labels;            // [max_batch]
};

// Kroki treningu dla batcha o rozmiarze B <= ws.max_batch (act[0] i labels muszą być wypełnione).
void forward(const Mlp& mlp, Workspace& ws, int B);
float softmax_xent_grad(const Mlp& mlp, Workspace& ws, int B);  // zwraca średni loss, liczy delta ostatniej warstwy
void backward(const Mlp& mlp, Workspace& ws, int B);             // wypełnia ws.grad
void sgd_step(Mlp& mlp, const std::vector<float>& grad, float lr);

// Odsetek poprawnie sklasyfikowanych próbek o podanych indeksach.
double accuracy(const Mlp& mlp, Workspace& ws, const Dataset& ds, const std::vector<int>& idx);

// ---------- Trening ----------
struct TrainConfig {
  int epochs = 30;
  int batch = 128;
  float lr = 0.05f;
  bool verbose = false;  // wypisuj loss po każdej epoce
  bool evaluate = true;  // false w benchmarkach: RESULT mierzy wtedy sam trening, bez accuracy
  // DP-SGD (v5): clipping per-sample + szum gaussowski. Domyślnie wyłączone (zwykły SGD).
  bool dp = false;
  float noise_multiplier = 1.0f;  // σ (krotność clipa C)
  float clip_norm = 1.0f;         // C
};

// Mini-batch SGD. Zwraca średni loss z ostatniej epoki.
float train_model(Mlp& mlp, Workspace& ws, const Dataset& ds, std::vector<int> train_idx,
                  const TrainConfig& cfg, std::mt19937_64& rng);

struct ShadowResult {
  float loss = 0.0f;
  double train_acc = 0.0;
  double test_acc = 0.0;
};

// Trenuje jeden model shadow od zera: losuje członków z puli, inicjalizuje wagi, trenuje, mierzy.
// Cały stan jest lokalny → wywołania dla różnych model_id można bezpiecznie puścić równolegle.
ShadowResult train_shadow_cpu(const Dataset& ds, const Split& split, int model_id,
                              const std::vector<int>& dims, const TrainConfig& cfg, uint64_t seed);
