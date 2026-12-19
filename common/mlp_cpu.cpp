#include "mlp_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

#include "rng.hpp"

// ---------- GEMM ----------
// Kolejność pętli dobrana tak, żeby najgłębsza pętla szła po CIĄGŁEJ pamięci (wiersz B i C).
// Wtedy dostęp jest sekwencyjny (dobry dla cache) i kompilator wektoryzuje ją (SIMD).

void gemm_nn(int M, int N, int K, const float* A, const float* B, float* C) {
  std::fill(C, C + M * N, 0.0f);
  for (int i = 0; i < M; ++i) {
    float* c_row = C + i * N;
    for (int k = 0; k < K; ++k) {
      const float a = A[i * K + k];
      const float* b_row = B + k * N;
      for (int j = 0; j < N; ++j) c_row[j] += a * b_row[j];
    }
  }
}

void gemm_tn(int M, int N, int K, const float* A, const float* B, float* C) {
  // C[i][j] = Σ_k A[k][i] · B[k][j] — pętla po k na zewnątrz, bo A jest "transponowane".
  std::fill(C, C + M * N, 0.0f);
  for (int k = 0; k < K; ++k) {
    const float* b_row = B + k * N;
    for (int i = 0; i < M; ++i) {
      const float a = A[k * M + i];
      float* c_row = C + i * N;
      for (int j = 0; j < N; ++j) c_row[j] += a * b_row[j];
    }
  }
}

void gemm_nt(int M, int N, int K, const float* A, const float* B, float* C) {
  // C[i][j] = Σ_k A[i][k] · B[j][k] — iloczyn skalarny dwóch wierszy, oba ciągłe w pamięci.
  for (int i = 0; i < M; ++i) {
    const float* a_row = A + i * K;
    for (int j = 0; j < N; ++j) {
      const float* b_row = B + j * K;
      float sum = 0.0f;
      for (int k = 0; k < K; ++k) sum += a_row[k] * b_row[k];
      C[i * N + j] = sum;
    }
  }
}

// ---------- Model ----------

Mlp::Mlp(std::vector<int> layer_dims) : dims(std::move(layer_dims)) {
  if (dims.size() < 2) throw std::invalid_argument("MLP potrzebuje co najmniej 2 wymiarów");
  size_t offset = 0;
  for (int l = 0; l < num_layers(); ++l) {
    if (dims[l] <= 0 || dims[l + 1] <= 0) throw std::invalid_argument("wymiar warstwy <= 0");
    w_off.push_back(offset);
    offset += static_cast<size_t>(dims[l]) * dims[l + 1];
    b_off.push_back(offset);
    offset += dims[l + 1];
  }
  params.assign(offset, 0.0f);
}

void init_he(Mlp& mlp, std::mt19937_64& rng) {
  for (int l = 0; l < mlp.num_layers(); ++l) {
    const int fan_in = mlp.dims[l];
    std::normal_distribution<float> dist(0.0f, std::sqrt(2.0f / fan_in));
    float* w = mlp.W(l);
    for (int i = 0; i < fan_in * mlp.dims[l + 1]; ++i) w[i] = dist(rng);
    std::fill(mlp.b(l), mlp.b(l) + mlp.dims[l + 1], 0.0f);
  }
}

Workspace::Workspace(const Mlp& mlp, int max_batch_size)
    : max_batch(max_batch_size), grad(mlp.params.size()), labels(max_batch_size) {
  const int L = mlp.num_layers();
  act.resize(L + 1);
  delta.resize(L);
  for (int l = 0; l <= L; ++l) act[l].resize(static_cast<size_t>(max_batch) * mlp.dims[l]);
  for (int l = 0; l < L; ++l) delta[l].resize(static_cast<size_t>(max_batch) * mlp.dims[l + 1]);
}

void forward(const Mlp& mlp, Workspace& ws, int B) {
  const int L = mlp.num_layers();
  for (int l = 0; l < L; ++l) {
    const int in = mlp.dims[l];
    const int out = mlp.dims[l + 1];
    float* z = ws.act[l + 1].data();
    gemm_nn(B, out, in, ws.act[l].data(), mlp.W(l), z);  // Z = A · W
    const float* bias = mlp.b(l);
    const bool relu = (l < L - 1);  // ostatnia warstwa zostaje jako logity
    for (int i = 0; i < B; ++i) {
      for (int j = 0; j < out; ++j) {
        float v = z[i * out + j] + bias[j];
        z[i * out + j] = relu ? std::max(v, 0.0f) : v;
      }
    }
  }
}

float softmax_xent_grad(const Mlp& mlp, Workspace& ws, int B) {
  // Dla softmax + cross-entropy gradient po logitach ma prostą postać: dL/dz = (p - onehot) / B.
  // Dzielimy przez B, bo loss to średnia po batchu.
  const int L = mlp.num_layers();
  const int C = mlp.dims[L];
  const float* logits = ws.act[L].data();
  float* d = ws.delta[L - 1].data();
  double loss_sum = 0.0;
  for (int i = 0; i < B; ++i) {
    const float* z = logits + i * C;
    // Odejmujemy max przed exp — stabilność numeryczna (bez tego exp(100) = inf).
    const float z_max = *std::max_element(z, z + C);
    float sum_exp = 0.0f;
    for (int j = 0; j < C; ++j) sum_exp += std::exp(z[j] - z_max);
    const int y = ws.labels[i];
    loss_sum += std::log(sum_exp) - (z[y] - z_max);  // -log softmax(z)_y
    for (int j = 0; j < C; ++j) {
      const float p = std::exp(z[j] - z_max) / sum_exp;
      d[i * C + j] = (p - (j == y ? 1.0f : 0.0f)) / B;
    }
  }
  return static_cast<float>(loss_sum / B);
}

void backward(const Mlp& mlp, Workspace& ws, int B) {
  for (int l = mlp.num_layers() - 1; l >= 0; --l) {
    const int in = mlp.dims[l];
    const int out = mlp.dims[l + 1];
    const float* d = ws.delta[l].data();
    float* dW = ws.grad.data() + mlp.w_off[l];
    float* db = ws.grad.data() + mlp.b_off[l];

    gemm_tn(in, out, B, ws.act[l].data(), d, dW);  // dW = Aᵀ · dZ

    // db = suma dZ po batchu. Zerowanie pętlą, nie std::fill: przy -O3 gcc 13 nie umie udowodnić,
    // że out > 0, i zgłasza fałszywe -Wstringop-overflow dla fill(db, db + out).
    for (int j = 0; j < out; ++j) db[j] = 0.0f;
    for (int i = 0; i < B; ++i)
      for (int j = 0; j < out; ++j) db[j] += d[i * out + j];

    if (l > 0) {
      // dA = dZ · Wᵀ, potem pochodna ReLU. act[l] = ReLU(z), więc act > 0 ⇔ z > 0
      // → nie musimy osobno przechowywać z.
      float* d_prev = ws.delta[l - 1].data();
      gemm_nt(B, in, out, d, mlp.W(l), d_prev);
      const float* a = ws.act[l].data();
      for (int i = 0; i < B * in; ++i) {
        if (a[i] <= 0.0f) d_prev[i] = 0.0f;
      }
    }
  }
}

namespace {

// DP wymaga normy ze wszystkich warstw przed clippingiem. Najpierw liczymy same delty;
// gradienty policzymy dopiero po przeskalowaniu delt przez wspólny współczynnik c_i.
void backward_deltas_for_dp(const Mlp& mlp, Workspace& ws, int B) {
  for (int l = mlp.num_layers() - 1; l > 0; --l) {
    const int in = mlp.dims[l];
    const int out = mlp.dims[l + 1];
    float* d_prev = ws.delta[l - 1].data();
    gemm_nt(B, in, out, ws.delta[l].data(), mlp.W(l), d_prev);
    const float* a = ws.act[l].data();
    for (int i = 0; i < B * in; ++i) {
      if (a[i] <= 0.0f) d_prev[i] = 0.0f;
    }
  }
}

void gradients_from_deltas_for_dp(const Mlp& mlp, Workspace& ws, int B) {
  for (int l = mlp.num_layers() - 1; l >= 0; --l) {
    const int in = mlp.dims[l];
    const int out = mlp.dims[l + 1];
    const float* d = ws.delta[l].data();
    gemm_tn(in, out, B, ws.act[l].data(), d, ws.grad.data() + mlp.w_off[l]);
    float* db = ws.grad.data() + mlp.b_off[l];
    for (int j = 0; j < out; ++j) db[j] = 0.0f;
    for (int i = 0; i < B; ++i)
      for (int j = 0; j < out; ++j) db[j] += d[i * out + j];
  }
}

void backward_dp(const Mlp& mlp, Workspace& ws, int B, const TrainConfig& cfg,
                 std::mt19937_64& rng) {
  backward_deltas_for_dp(mlp, ws, B);

  // delta zawiera już dzielenie przez B (gradient średni). Dlatego norma prawdziwego
  // gradientu per próbka to B*sqrt(norm2), a próg w jednostkach delta to C/B.
  for (int i = 0; i < B; ++i) {
    double norm2 = 0.0;
    for (int l = 0; l < mlp.num_layers(); ++l) {
      const int in = mlp.dims[l];
      const int out = mlp.dims[l + 1];
      const float* a = ws.act[l].data() + static_cast<size_t>(i) * in;
      const float* d = ws.delta[l].data() + static_cast<size_t>(i) * out;
      double sa = 0.0, sd = 0.0;
      for (int j = 0; j < in; ++j) sa += static_cast<double>(a[j]) * a[j];
      for (int j = 0; j < out; ++j) sd += static_cast<double>(d[j]) * d[j];
      norm2 += sa * sd + sd;  // W: ||a||^2*||delta||^2; b: ||delta||^2
    }
    const double norm = B * std::sqrt(norm2);
    const float clip = norm > 0.0 ? static_cast<float>(std::min(1.0, cfg.clip_norm / norm)) : 1.0f;
    for (int l = 0; l < mlp.num_layers(); ++l) {
      const int out = mlp.dims[l + 1];
      float* d = ws.delta[l].data() + static_cast<size_t>(i) * out;
      for (int j = 0; j < out; ++j) d[j] *= clip;
    }
  }

  gradients_from_deltas_for_dp(mlp, ws, B);

  // Szum jest dodawany do średniego gradientu i musi być świeży w każdym kroku.
  if (cfg.noise_multiplier > 0.0f) {
    std::normal_distribution<float> noise(
        0.0f, cfg.noise_multiplier * cfg.clip_norm / static_cast<float>(B));
    for (float& g : ws.grad) g += noise(rng);
  }
}

}  // namespace

void sgd_step(Mlp& mlp, const std::vector<float>& grad, float lr) {
  for (size_t i = 0; i < mlp.params.size(); ++i) mlp.params[i] -= lr * grad[i];
}

double accuracy(const Mlp& mlp, Workspace& ws, const Dataset& ds, const std::vector<int>& idx) {
  if (idx.empty()) return 0.0;
  const int L = mlp.num_layers();
  const int C = mlp.dims[L];
  size_t correct = 0;
  for (size_t start = 0; start < idx.size(); start += ws.max_batch) {
    const int B = static_cast<int>(std::min<size_t>(ws.max_batch, idx.size() - start));
    gather_batch(ds, idx.data() + start, B, ws.act[0].data(), ws.labels.data());
    forward(mlp, ws, B);
    for (int i = 0; i < B; ++i) {
      const float* z = ws.act[L].data() + i * C;
      const int pred = static_cast<int>(std::max_element(z, z + C) - z);
      if (pred == ws.labels[i]) ++correct;
    }
  }
  return static_cast<double>(correct) / idx.size();
}

// ---------- Trening ----------

float train_model(Mlp& mlp, Workspace& ws, const Dataset& ds, std::vector<int> train_idx,
                  const TrainConfig& cfg, std::mt19937_64& rng) {
  if (train_idx.empty()) throw std::invalid_argument("pusty zbiór treningowy");
  if (cfg.dp && (cfg.clip_norm <= 0.0f || cfg.noise_multiplier < 0.0f))
    throw std::invalid_argument("DP wymaga clip > 0 i noise >= 0");
  float epoch_loss = 0.0f;
  for (int epoch = 0; epoch < cfg.epochs; ++epoch) {
    std::shuffle(train_idx.begin(), train_idx.end(), rng);  // nowa kolejność batchy co epokę
    double loss_sum = 0.0;
    for (size_t start = 0; start < train_idx.size(); start += cfg.batch) {
      // Ostatni batch może być mniejszy — wszystkie funkcje przyjmują B, więc nic nie gubimy.
      const int B = static_cast<int>(std::min<size_t>(cfg.batch, train_idx.size() - start));
      gather_batch(ds, train_idx.data() + start, B, ws.act[0].data(), ws.labels.data());
      forward(mlp, ws, B);
      loss_sum += static_cast<double>(softmax_xent_grad(mlp, ws, B)) * B;
      if (cfg.dp)
        backward_dp(mlp, ws, B, cfg, rng);
      else
        backward(mlp, ws, B);
      sgd_step(mlp, ws.grad, cfg.lr);
    }
    epoch_loss = static_cast<float>(loss_sum / train_idx.size());
    if (cfg.verbose) std::printf("  epoch %3d  loss %.4f\n", epoch + 1, epoch_loss);
  }
  return epoch_loss;
}

ShadowResult train_shadow_cpu(const Dataset& ds, const Split& split, int model_id,
                              const std::vector<int>& dims, const TrainConfig& cfg, uint64_t seed) {
  const std::vector<int> members = member_indices(split.pool, model_id, seed);
  auto rng = make_rng(seed, RngPurpose::kTrain, static_cast<uint32_t>(model_id));

  Mlp mlp(dims);
  init_he(mlp, rng);
  Workspace ws(mlp, cfg.batch);

  ShadowResult r;
  r.loss = train_model(mlp, ws, ds, members, cfg, rng);
  if (cfg.evaluate) {
    r.train_acc = accuracy(mlp, ws, ds, members);
    r.test_acc = accuracy(mlp, ws, ds, split.test);
  }
  return r;
}
