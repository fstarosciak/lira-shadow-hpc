// Testy referencyjnego MLP na CPU. Skoro to on będzie wzorcem dla kerneli GPU,
// sam musi być sprawdzony niezależnie: GEMM z definicji, backward numerycznie.

#include <cmath>
#include <random>
#include <vector>

#include "check.hpp"
#include "mlp_cpu.hpp"
#include "rng.hpp"

static std::vector<float> random_vec(size_t n, std::mt19937_64& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

// Każdy wariant GEMM vs wzór z definicji, na niekwadratowych macierzach
// (kwadratowe ukryłyby pomylone M/N/K).
static void test_gemm() {
  std::mt19937_64 rng(1);
  const int M = 5, N = 7, K = 3;
  const std::vector<float> A = random_vec(M * K, rng);   // [MxK], jako Aᵀ: [KxM]
  const std::vector<float> B = random_vec(K * N, rng);   // [KxN], jako Bᵀ: [NxK]
  std::vector<float> C(M * N);

  gemm_nn(M, N, K, A.data(), B.data(), C.data());
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      double ref = 0;
      for (int k = 0; k < K; ++k) ref += A[i * K + k] * B[k * N + j];
      CHECK_CLOSE(C[i * N + j], ref, 1e-5);
    }

  gemm_tn(M, N, K, A.data(), B.data(), C.data());  // A traktowane jako [KxM]
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      double ref = 0;
      for (int k = 0; k < K; ++k) ref += A[k * M + i] * B[k * N + j];
      CHECK_CLOSE(C[i * N + j], ref, 1e-5);
    }

  gemm_nt(M, N, K, A.data(), B.data(), C.data());  // B traktowane jako [NxK]
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      double ref = 0;
      for (int k = 0; k < K; ++k) ref += A[i * K + k] * B[j * K + k];
      CHECK_CLOSE(C[i * N + j], ref, 1e-5);
    }
}

// Gradient check: pochodna z backward vs różnica centralna (L(p+ε) - L(p-ε)) / 2ε.
// Sprawdza każdy parametr sieci 2-warstwowej, więc obejmuje wszystkie ścieżki backward.
static void test_gradient_check() {
  std::mt19937_64 rng(7);
  Mlp mlp({7, 5, 4});
  init_he(mlp, rng);
  // Niezerowe biasy — żeby gradient biasów był testowany w nietrywialnym punkcie.
  for (int l = 0; l < mlp.num_layers(); ++l)
    for (int j = 0; j < mlp.dims[l + 1]; ++j) mlp.b(l)[j] = 0.1f * (j + 1);

  const int B = 3;
  Workspace ws(mlp, B);
  ws.act[0] = random_vec(B * 7, rng);
  ws.labels = {0, 3, 1};

  forward(mlp, ws, B);
  softmax_xent_grad(mlp, ws, B);
  backward(mlp, ws, B);
  const std::vector<float> analytic = ws.grad;

  auto loss_at = [&]() {
    forward(mlp, ws, B);
    return static_cast<double>(softmax_xent_grad(mlp, ws, B));
  };
  // ε = 1e-2: przy float mniejsze ε daje duży błąd zaokrąglenia w różnicy L(p+ε) - L(p-ε).
  const float eps = 1e-2f;
  for (size_t p = 0; p < mlp.params.size(); ++p) {
    const float orig = mlp.params[p];
    mlp.params[p] = orig + eps;
    const double loss_plus = loss_at();
    mlp.params[p] = orig - eps;
    const double loss_minus = loss_at();
    mlp.params[p] = orig;
    const double numeric = (loss_plus - loss_minus) / (2.0 * eps);
    CHECK_CLOSE(analytic[p], numeric, 2e-3);
  }
}

// Sanity treningu: sieć musi zapamiętać małe zbiory z losowymi etykietami (overfit).
// Jeśli tego nie potrafi, coś jest zepsute w forward/backward/SGD.
static void test_overfit_small() {
  std::mt19937_64 rng(3);
  Dataset ds;
  ds.n = 64;
  ds.n_features = 20;
  ds.n_classes = 4;
  std::bernoulli_distribution bit(0.5);
  std::uniform_int_distribution<int> cls(0, 3);
  for (int i = 0; i < ds.n * ds.n_features; ++i) ds.x.push_back(bit(rng) ? 1 : 0);
  for (int i = 0; i < ds.n; ++i) ds.y.push_back(cls(rng));
  std::vector<int> idx(ds.n);
  for (int i = 0; i < ds.n; ++i) idx[i] = i;

  Mlp mlp({20, 64, 4});
  init_he(mlp, rng);
  TrainConfig cfg;
  cfg.epochs = 300;
  cfg.batch = 16;
  cfg.lr = 0.1f;
  Workspace ws(mlp, cfg.batch);

  const double acc_before = accuracy(mlp, ws, ds, idx);
  const float loss = train_model(mlp, ws, ds, idx, cfg, rng);
  const double acc_after = accuracy(mlp, ws, ds, idx);
  std::printf("  overfit: acc %.2f -> %.2f, loss %.4f\n", acc_before, acc_after, loss);
  CHECK(acc_after >= 0.98);
  CHECK(loss < 0.1f);
}

int main() {
  test_gemm();
  test_gradient_check();
  test_overfit_small();
  return finish_tests("test_mlp_cpu");
}
