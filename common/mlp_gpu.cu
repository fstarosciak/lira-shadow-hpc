// Kernale CUDA dla MLP + pętla treningu na GPU (v2 = naiwne GEMM).
// Konwencje identyczne jak w mlp_cpu.cpp: row-major, W_l [in x out], forward Z = A·W.

#include "mlp_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "cuda_check.cuh"
#include "rng.hpp"

namespace {

// ---------- naiwne GEMM (v2) ----------
// Jeden wątek na element C. C[i,j] = suma_k op(A)[i,k] * op(B)[k,j].
// To celowo wolne (każdy wątek czyta całe wiersze z global memory) — baseline do profilowania.

__global__ void gemm_nn_naive_kernel(int M, int N, int K, const float* A, const float* B,
                                     float* C) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= M || j >= N) return;
  float sum = 0.0f;
  for (int k = 0; k < K; ++k) sum += A[(size_t)i * K + k] * B[(size_t)k * N + j];
  C[(size_t)i * N + j] = sum;
}

__global__ void gemm_tn_naive_kernel(int M, int N, int K, const float* A, const float* B,
                                     float* C) {
  // A ma kształt [K x M] (transponowane), B [K x N].
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= M || j >= N) return;
  float sum = 0.0f;
  for (int k = 0; k < K; ++k) sum += A[(size_t)k * M + i] * B[(size_t)k * N + j];
  C[(size_t)i * N + j] = sum;
}

__global__ void gemm_nt_naive_kernel(int M, int N, int K, const float* A, const float* B,
                                     float* C) {
  // B ma kształt [N x K] (transponowane): C[i,j] = iloczyn skalarny A[i,:] i B[j,:].
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= M || j >= N) return;
  float sum = 0.0f;
  for (int k = 0; k < K; ++k) sum += A[(size_t)i * K + k] * B[(size_t)j * K + k];
  C[(size_t)i * N + j] = sum;
}

// ---------- pozostałe naiwne kernele ----------

// z[i,j] += bias[j]; opcjonalnie ReLU (dla warstw ukrytych).
__global__ void bias_relu_kernel(float* z, const float* bias, int B, int out, int relu) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * out) return;
  const int j = idx % out;
  const float v = z[idx] + bias[j];
  z[idx] = relu ? fmaxf(v, 0.0f) : v;
}

// Softmax + cross-entropy + gradient po logitach: jeden blok na próbkę.
// delta[i,j] = (p_j - onehot)/B; loss próbki dopisywany atomicAdd do loss_out.
__global__ void softmax_xent_kernel(const float* logits, const int32_t* labels, float* delta,
                                    float* loss_out, int B, int C) {
  extern __shared__ float smem[];  // [C] = cache logitów, [blockDim.x] = bufor redukcji
  float* red = smem + C;
  const int i = blockIdx.x;
  if (i >= B) return;
  const float* z = logits + (size_t)i * C;
  float* d = delta + (size_t)i * C;
  for (int j = threadIdx.x; j < C; j += blockDim.x) smem[j] = z[j];
  __syncthreads();

  // max po wierszu (stabilność numeryczna exp, jak w wersji CPU)
  float lmax = -3.4e38f;
  for (int j = threadIdx.x; j < C; j += blockDim.x) lmax = fmaxf(lmax, smem[j]);
  red[threadIdx.x] = lmax;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + off]);
    __syncthreads();
  }
  const float zmax = red[0];
  __syncthreads();

  // sum_exp; exp zapisujemy z powrotem do smem, żeby drugi raz nie liczyć
  float lsum = 0.0f;
  for (int j = threadIdx.x; j < C; j += blockDim.x) {
    const float e = expf(smem[j] - zmax);
    smem[j] = e;
    lsum += e;
  }
  red[threadIdx.x] = lsum;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
    __syncthreads();
  }
  const float sum = red[0];

  const int y = labels[i];
  if (threadIdx.x == 0) atomicAdd(loss_out, logf(sum) - (z[y] - zmax));
  for (int j = threadIdx.x; j < C; j += blockDim.x)
    d[j] = (smem[j] / sum - (j == y ? 1.0f : 0.0f)) / B;
}

// db[j] = suma_i delta[i,j] — jeden wątek na kolumnę (naiwna redukcja po batchu).
__global__ void db_reduce_kernel(const float* delta, float* db, int B, int out) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= out) return;
  float s = 0.0f;
  for (int i = 0; i < B; ++i) s += delta[(size_t)i * out + j];
  db[j] = s;
}

// Maska ReLU w backward: act[l] = ReLU(z), więc act > 0 ⇔ z > 0 (nie trzymamy osobno z).
__global__ void relu_mask_kernel(float* d_prev, const float* act, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && act[i] <= 0.0f) d_prev[i] = 0.0f;
}

// Update SGD: params[i] -= lr * grad[i].
__global__ void sgd_kernel(float* params, const float* grad, int n, float lr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) params[i] -= lr * grad[i];
}

// ---------- launchery ----------

inline dim3 block2d() { return dim3(16, 16); }
inline dim3 grid2d(int N, int M) { return dim3((N + 15) / 16, (M + 15) / 16); }

void gemm_nn_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl) {
  // kTiled/kTiledVec dochodzą w v3 — dispatch jest w jednym miejscu, żeby wersje
  // różniły się tylko tym przełącznikiem.
  if (impl == GemmImpl::kNaive)
    gemm_nn_naive_kernel<<<grid2d(N, M), block2d()>>>(M, N, K, A, B, C);
  else
    gemm_nn_naive_kernel<<<grid2d(N, M), block2d()>>>(M, N, K, A, B, C);
  CUDA_CHECK(cudaGetLastError());
}

void gemm_tn_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl) {
  gemm_tn_naive_kernel<<<grid2d(N, M), block2d()>>>(M, N, K, A, B, C);
  CUDA_CHECK(cudaGetLastError());
}

void gemm_nt_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl) {
  gemm_nt_naive_kernel<<<grid2d(N, M), block2d()>>>(M, N, K, A, B, C);
  CUDA_CHECK(cudaGetLastError());
}

void forward_gpu(GpuModel& g, int B, GemmImpl impl) {
  const int L = static_cast<int>(g.dims.size()) - 1;
  for (int l = 0; l < L; ++l) {
    const int in = g.dims[l];
    const int out = g.dims[l + 1];
    float* z = g.act.data() + g.act_off[l + 1];
    gemm_nn_gpu(B, out, in, g.act.data() + g.act_off[l], g.params.data() + g.w_off[l], z, impl);
    const int relu = (l < L - 1) ? 1 : 0;  // ostatnia warstwa = logity, bez ReLU
    bias_relu_kernel<<<(B * out + 255) / 256, 256>>>(z, g.params.data() + g.b_off[l], B, out, relu);
    CUDA_CHECK(cudaGetLastError());
  }
}

void backward_gpu(GpuModel& g, int B, GemmImpl impl) {
  const int L = static_cast<int>(g.dims.size()) - 1;
  for (int l = L - 1; l >= 0; --l) {
    const int in = g.dims[l];
    const int out = g.dims[l + 1];
    const float* a = g.act.data() + g.act_off[l];
    const float* d = g.delta.data() + g.delta_off[l];
    float* dW = g.grad.data() + g.w_off[l];
    float* db = g.grad.data() + g.b_off[l];

    gemm_tn_gpu(in, out, B, a, d, dW, impl);  // dW = Aᵀ · dZ
    db_reduce_kernel<<<(out + 255) / 256, 256>>>(d, db, B, out);
    CUDA_CHECK(cudaGetLastError());

    if (l > 0) {
      float* d_prev = g.delta.data() + g.delta_off[l - 1];
      gemm_nt_gpu(B, in, out, d, g.params.data() + g.w_off[l], d_prev, impl);  // dA = dZ · Wᵀ
      relu_mask_kernel<<<(B * in + 255) / 256, 256>>>(d_prev, g.act.data() + g.act_off[l], B * in);
      CUDA_CHECK(cudaGetLastError());
    }
  }
}

}  // namespace

// ---------- GpuModel ----------

GpuModel gpu_model_create(const Mlp& host, int max_batch) {
  GpuModel g;
  g.dims = host.dims;
  g.max_batch = max_batch;
  g.w_off = host.w_off;
  g.b_off = host.b_off;

  size_t act_bytes = 0, delta_bytes = 0;
  const int L = host.num_layers();
  for (int l = 0; l <= L; ++l) {
    g.act_off.push_back(act_bytes);
    act_bytes += (size_t)max_batch * host.dims[l];
  }
  for (int l = 0; l < L; ++l) {
    g.delta_off.push_back(delta_bytes);
    delta_bytes += (size_t)max_batch * host.dims[l + 1];
  }

  g.params = DeviceBuffer<float>(host.params.size());
  g.grad = DeviceBuffer<float>(host.params.size());
  g.act = DeviceBuffer<float>(act_bytes);
  g.delta = DeviceBuffer<float>(delta_bytes);
  g.labels = DeviceBuffer<int32_t>(max_batch);
  g.loss = DeviceBuffer<float>(1);
  return g;
}

void gpu_model_upload(GpuModel& g, const Mlp& host) { g.params.copy_from_host(host.params.data()); }

void gpu_model_download(const GpuModel& g, Mlp& host) { g.params.copy_to_host(host.params.data()); }

// ---------- trening ----------

float gpu_train_model(GpuModel& g, const Dataset& ds, std::vector<int> train_idx,
                      const TrainConfig& cfg, std::mt19937_64& rng, GemmImpl impl) {
  if (train_idx.empty()) throw std::invalid_argument("pusty zbiór treningowy");
  const int L = static_cast<int>(g.dims.size()) - 1;
  const int F = g.dims[0];
  const int C = g.dims[L];
  const int n_params = static_cast<int>(g.b_off.back() + (size_t)g.dims[L]);  // rozmiar params

  // Bufory hosta na batch — w v2 kopiujemy każdy batch H2D synchronicznie (wolne,
  // pinned + podwójne buforowanie dochodzą w v6).
  std::vector<float> hx((size_t)cfg.batch * F);
  std::vector<int32_t> hy(cfg.batch);

  float epoch_loss = 0.0f;
  for (int epoch = 0; epoch < cfg.epochs; ++epoch) {
    std::shuffle(train_idx.begin(), train_idx.end(), rng);
    double loss_sum = 0.0;
    for (size_t start = 0; start < train_idx.size(); start += cfg.batch) {
      const int B = static_cast<int>(std::min<size_t>(cfg.batch, train_idx.size() - start));
      gather_batch(ds, train_idx.data() + start, B, hx.data(), hy.data());
      CUDA_CHECK(cudaMemcpy(g.act.data() + g.act_off[0], hx.data(), (size_t)B * F * sizeof(float),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(g.labels.data(), hy.data(), (size_t)B * sizeof(int32_t),
                            cudaMemcpyHostToDevice));

      forward_gpu(g, B, impl);

      CUDA_CHECK(cudaMemset(g.loss.data(), 0, sizeof(float)));
      softmax_xent_kernel<<<B, 128, (C + 128) * sizeof(float)>>>(
          g.act.data() + g.act_off[L], g.labels.data(), g.delta.data() + g.delta_off[L - 1],
          g.loss.data(), B, C);
      CUDA_CHECK(cudaGetLastError());
      float batch_loss = 0.0f;
      CUDA_CHECK(cudaMemcpy(&batch_loss, g.loss.data(), sizeof(float), cudaMemcpyDeviceToHost));
      // batch_loss to już SUMA loss po próbkach batcha (atomicAdd w kernelu), więc bez *B
      loss_sum += static_cast<double>(batch_loss);

      backward_gpu(g, B, impl);
      sgd_kernel<<<(n_params + 255) / 256, 256>>>(g.params.data(), g.grad.data(), n_params, cfg.lr);
      CUDA_CHECK(cudaGetLastError());
    }
    epoch_loss = static_cast<float>(loss_sum / train_idx.size());
    if (cfg.verbose) std::printf("  epoch %3d  loss %.4f\n", epoch + 1, epoch_loss);
  }
  return epoch_loss;
}

ShadowResult train_shadow_gpu(const Dataset& ds, const Split& split, int model_id,
                              const std::vector<int>& dims, const TrainConfig& cfg, uint64_t seed,
                              GemmImpl impl) {
  const std::vector<int> members = member_indices(split.pool, model_id, seed);
  auto rng = make_rng(seed, RngPurpose::kTrain, static_cast<uint32_t>(model_id));

  Mlp mlp(dims);
  init_he(mlp, rng);  // ten sam strumień co w CPU → identyczna inicjalizacja
  GpuModel g = gpu_model_create(mlp, cfg.batch);
  gpu_model_upload(g, mlp);

  ShadowResult r;
  r.loss = gpu_train_model(g, ds, members, cfg, rng, impl);

  // Accuracy liczymy na CPU (referencja) — kopiujemy wytrenowane wagi z GPU na host.
  gpu_model_download(g, mlp);
  Workspace ws(mlp, cfg.batch);
  r.train_acc = accuracy(mlp, ws, ds, members);
  r.test_acc = accuracy(mlp, ws, ds, split.test);
  return r;
}
