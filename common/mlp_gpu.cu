// CUDA kernels for MLP + training loop on GPU (v2 = naive GEMM).
// Conventions identical to mlp_cpu.cpp: row-major, W_l [in x out], forward Z = A·W.

#include "mlp_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <curand_kernel.h>

#include "cuda_check.cuh"
#include "gpu_timer.cuh"
#include "memory/vram.cuh"
#include "memory/vram_budget.hpp"
#include "rng.hpp"

void print_gpu_metrics(const char* version, const GpuRunMetrics& m) {
  std::printf("GPU_METRICS,%s,%d,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", version,
              m.n_models, m.max_batch, m.use_streams,
              static_cast<unsigned long long>(m.vram_total_bytes),
              static_cast<unsigned long long>(m.vram_free_before_bytes),
              static_cast<unsigned long long>(m.vram_free_after_bytes),
              static_cast<unsigned long long>(m.arena_capacity_bytes),
              static_cast<unsigned long long>(m.arena_used_bytes),
              static_cast<unsigned long long>(m.h2d_bytes),
              static_cast<unsigned long long>(m.d2h_bytes),
              static_cast<unsigned long long>(m.d2d_bytes));
}

// GEMM launchers are defined below (after the kernels) — forward declarations for forward/backward.
void gemm_nn_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl);
void gemm_tn_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl);
void gemm_nt_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl);

namespace {

// ---------- naive GEMM (v2) ----------
// One thread per C element. C[i,j] = sum_k op(A)[i,k] * op(B)[k,j].
// Deliberately slow (each thread reads entire rows from global memory) — baseline for profiling.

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
  // A has shape [K x M] (transposed), B [K x N].
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= M || j >= N) return;
  float sum = 0.0f;
  for (int k = 0; k < K; ++k) sum += A[(size_t)k * M + i] * B[(size_t)k * N + j];
  C[(size_t)i * N + j] = sum;
}

__global__ void gemm_nt_naive_kernel(int M, int N, int K, const float* A, const float* B,
                                     float* C) {
  // B has shape [N x K] (transposed): C[i,j] = dot product of A[i,:] and B[j,:].
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= M || j >= N) return;
  float sum = 0.0f;
  for (int k = 0; k < K; ++k) sum += A[(size_t)i * K + k] * B[(size_t)j * K + k];
  C[(size_t)i * N + j] = sum;
}

// ---------- remaining naive kernels ----------

// z[i,j] += bias[j]; optional ReLU (for hidden layers).
__global__ void bias_relu_kernel(float* z, const float* bias, int B, int out, int relu) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= B * out) return;
  const int j = idx % out;
  const float v = z[idx] + bias[j];
  z[idx] = relu ? fmaxf(v, 0.0f) : v;
}

// Softmax + cross-entropy + gradient w.r.t. logits: one block per sample.
// delta[i,j] = (p_j - onehot)/B; sample loss added to loss_out via atomicAdd.
__global__ void softmax_xent_kernel(const float* logits, const int32_t* labels, float* delta,
                                    float* loss_out, int B, int C) {
  extern __shared__ float smem[];  // [C] = logit cache, [blockDim.x] = reduction buffer
  float* red = smem + C;
  const int i = blockIdx.x;
  if (i >= B) return;
  const float* z = logits + (size_t)i * C;
  float* d = delta + (size_t)i * C;
  for (int j = threadIdx.x; j < C; j += blockDim.x) smem[j] = z[j];
  __syncthreads();

  // max over the row (numerical stability of exp, as in the CPU version)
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

  // sum_exp; we write exp back to smem so we don't compute it a second time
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

// db[j] = sum_i delta[i,j] — one thread per column (naive reduction over the batch).
__global__ void db_reduce_kernel(const float* delta, float* db, int B, int out) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= out) return;
  float s = 0.0f;
  for (int i = 0; i < B; ++i) s += delta[(size_t)i * out + j];
  db[j] = s;
}

// ReLU mask in backward: act[l] = ReLU(z), so act > 0 ⇔ z > 0 (we don't store z separately).
__global__ void relu_mask_kernel(float* d_prev, const float* act, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && act[i] <= 0.0f) d_prev[i] = 0.0f;
}

// SGD update: params[i] -= lr * grad[i].
__global__ void sgd_kernel(float* params, const float* grad, int n, float lr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) params[i] -= lr * grad[i];
}

// ---------- tiled GEMM (v3) ----------
// C[M,N] = op(A)[M,K] · op(B)[K,N]; TA: A[K,M], TB: B[N,K] (both row-major).
// Tile 64x64, TK=16, thread computes a 4x4 micro-tile (register blocking) → 256-thread block.
// Shared memory with +1 padding against bank conflicts. VEC: float4 global→shared,
// requires the "contiguous" dimension to be divisible by 4 (checked on the host, otherwise scalar).
template <bool TA, bool TB, bool VEC>
__global__ void gemm_tiled_kernel(int M, int N, int K, const float* A, const float* B, float* C) {
  constexpr int TM = 64, TN = 64, TK = 16, RM = 4, RN = 4;
  __shared__ float As[TM][TK + 1];
  __shared__ float Bs[TK][TN + 1];
  const int tx = threadIdx.x % (TN / RN);  // 0..15
  const int ty = threadIdx.x / (TN / RN);  // 0..15
  const int i0 = blockIdx.y * TM;
  const int j0 = blockIdx.x * TN;
  float acc[RM][RN];
#pragma unroll
  for (int r = 0; r < RM; ++r)
    for (int s = 0; s < RN; ++s) acc[r][s] = 0.0f;

  const int l = threadIdx.x;  // 0..255
  // Each thread loads 4 elements of tile A and 4 of tile B (1024 = 256*4).
  // The mapping depends on which A/B dimension is contiguous in memory (TA/TB),
  // because only then does float4 make sense.
  for (int k0 = 0; k0 < K; k0 += TK) {
    if constexpr (!TA) {
      // A[M,K]: row r_a, 4 consecutive k
      const int r_a = l / 4, c_a = (l % 4) * 4;
      if constexpr (VEC) {
        if (i0 + r_a < M && k0 + c_a + 3 < K) {
          const float4 v = *reinterpret_cast<const float4*>(A + (size_t)(i0 + r_a) * K + k0 + c_a);
          As[r_a][c_a] = v.x; As[r_a][c_a + 1] = v.y; As[r_a][c_a + 2] = v.z; As[r_a][c_a + 3] = v.w;
        } else {
          for (int t = 0; t < 4; ++t)
            As[r_a][c_a + t] = (i0 + r_a < M && k0 + c_a + t < K) ? A[(size_t)(i0 + r_a) * K + k0 + c_a + t] : 0.0f;
        }
      } else {
        for (int t = 0; t < 4; ++t)
          As[r_a][c_a + t] = (i0 + r_a < M && k0 + c_a + t < K) ? A[(size_t)(i0 + r_a) * K + k0 + c_a + t] : 0.0f;
      }
    } else {
      // A[K,M] (transposed): op(A)[i][k] = A[k*M+i]; 4 consecutive i for fixed k
      const int k_a = l / 16, i_a = (l % 16) * 4;
      if constexpr (VEC) {
        if (k0 + k_a < K && i0 + i_a + 3 < M) {
          const float4 v = *reinterpret_cast<const float4*>(A + (size_t)(k0 + k_a) * M + i0 + i_a);
          As[i_a][k_a] = v.x; As[i_a + 1][k_a] = v.y; As[i_a + 2][k_a] = v.z; As[i_a + 3][k_a] = v.w;
        } else {
          for (int t = 0; t < 4; ++t)
            As[i_a + t][k_a] = (k0 + k_a < K && i0 + i_a + t < M) ? A[(size_t)(k0 + k_a) * M + i0 + i_a + t] : 0.0f;
        }
      } else {
        for (int t = 0; t < 4; ++t)
          As[i_a + t][k_a] = (k0 + k_a < K && i0 + i_a + t < M) ? A[(size_t)(k0 + k_a) * M + i0 + i_a + t] : 0.0f;
      }
    }
    if constexpr (!TB) {
      // B[K,N]: row k_b, 4 consecutive j
      const int k_b = l / 16, j_b = (l % 16) * 4;
      if constexpr (VEC) {
        if (k0 + k_b < K && j0 + j_b + 3 < N) {
          const float4 v = *reinterpret_cast<const float4*>(B + (size_t)(k0 + k_b) * N + j0 + j_b);
          Bs[k_b][j_b] = v.x; Bs[k_b][j_b + 1] = v.y; Bs[k_b][j_b + 2] = v.z; Bs[k_b][j_b + 3] = v.w;
        } else {
          for (int t = 0; t < 4; ++t)
            Bs[k_b][j_b + t] = (k0 + k_b < K && j0 + j_b + t < N) ? B[(size_t)(k0 + k_b) * N + j0 + j_b + t] : 0.0f;
        }
      } else {
        for (int t = 0; t < 4; ++t)
          Bs[k_b][j_b + t] = (k0 + k_b < K && j0 + j_b + t < N) ? B[(size_t)(k0 + k_b) * N + j0 + j_b + t] : 0.0f;
      }
    } else {
      // B[N,K] (transposed): op(B)[k][j] = B[j*K+k]; 4 consecutive k for fixed j
      const int j_b = l / 4, k_b = (l % 4) * 4;
      if constexpr (VEC) {
        if (j0 + j_b < N && k0 + k_b + 3 < K) {
          const float4 v = *reinterpret_cast<const float4*>(B + (size_t)(j0 + j_b) * K + k0 + k_b);
          Bs[k_b][j_b] = v.x; Bs[k_b + 1][j_b] = v.y; Bs[k_b + 2][j_b] = v.z; Bs[k_b + 3][j_b] = v.w;
        } else {
          for (int t = 0; t < 4; ++t)
            Bs[k_b + t][j_b] = (j0 + j_b < N && k0 + k_b + t < K) ? B[(size_t)(j0 + j_b) * K + k0 + k_b + t] : 0.0f;
        }
      } else {
        for (int t = 0; t < 4; ++t)
          Bs[k_b + t][j_b] = (j0 + j_b < N && k0 + k_b + t < K) ? B[(size_t)(j0 + j_b) * K + k0 + k_b + t] : 0.0f;
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TK; ++k) {
      float a[RM], b[RN];
#pragma unroll
      for (int r = 0; r < RM; ++r) a[r] = As[ty * RM + r][k];
#pragma unroll
      for (int s = 0; s < RN; ++s) b[s] = Bs[k][tx * RN + s];
#pragma unroll
      for (int r = 0; r < RM; ++r)
#pragma unroll
        for (int s = 0; s < RN; ++s) acc[r][s] += a[r] * b[s];
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int i = i0 + ty * RM + r;
    if (i >= M) continue;
    if constexpr (VEC) {
      if (j0 + tx * RN + 3 < N) {
        float4 v;
        v.x = acc[r][0]; v.y = acc[r][1]; v.z = acc[r][2]; v.w = acc[r][3];
        *reinterpret_cast<float4*>(C + (size_t)i * N + j0 + tx * RN) = v;
        continue;
      }
    }
#pragma unroll
    for (int s = 0; s < RN; ++s) {
      const int j = j0 + tx * RN + s;
      if (j < N) C[(size_t)i * N + j] = acc[r][s];
    }
  }
}

template <bool TA, bool TB>
static void gemm_tiled_launch(int M, int N, int K, const float* A, const float* B, float* C,
                              bool vec) {
  const dim3 block(256);
  const dim3 grid((N + 63) / 64, (M + 63) / 64);
  if (vec)
    gemm_tiled_kernel<TA, TB, true><<<grid, block>>>(M, N, K, A, B, C);
  else
    gemm_tiled_kernel<TA, TB, false><<<grid, block>>>(M, N, K, A, B, C);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

// ---------- launchers (public API) ----------

inline dim3 block2d() { return dim3(16, 16); }
inline dim3 grid2d(int N, int M) { return dim3((N + 15) / 16, (M + 15) / 16); }

void gemm_nn_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl) {
  if (impl == GemmImpl::kNaive) {
    gemm_nn_naive_kernel<<<grid2d(N, M), block2d()>>>(M, N, K, A, B, C);
    CUDA_CHECK(cudaGetLastError());
  } else {
    // float4 over K (A rows) and over N (B and C rows)
    const bool vec = impl == GemmImpl::kTiledVec && K % 4 == 0 && N % 4 == 0;
    gemm_tiled_launch<false, false>(M, N, K, A, B, C, vec);
  }
}

void gemm_tn_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl) {
  if (impl == GemmImpl::kNaive) {
    gemm_tn_naive_kernel<<<grid2d(N, M), block2d()>>>(M, N, K, A, B, C);
    CUDA_CHECK(cudaGetLastError());
  } else {
    // A[K,M]: float4 over M; B and C over N
    const bool vec = impl == GemmImpl::kTiledVec && M % 4 == 0 && N % 4 == 0;
    gemm_tiled_launch<true, false>(M, N, K, A, B, C, vec);
  }
}

void gemm_nt_gpu(int M, int N, int K, const float* A, const float* B, float* C, GemmImpl impl) {
  if (impl == GemmImpl::kNaive) {
    gemm_nt_naive_kernel<<<grid2d(N, M), block2d()>>>(M, N, K, A, B, C);
    CUDA_CHECK(cudaGetLastError());
  } else {
    // A[M,K] and B[N,K]: float4 over K; C over N
    const bool vec = impl == GemmImpl::kTiledVec && K % 4 == 0 && N % 4 == 0;
    gemm_tiled_launch<false, true>(M, N, K, A, B, C, vec);
  }
}

double bench_gemm_gpu(char variant, GemmImpl impl, int M, int N, int K, int reps) {
  std::mt19937_64 rng(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> ha((size_t)M * K), hb((size_t)K * N), hc((size_t)M * N, 0.0f);
  for (auto& v : ha) v = dist(rng);
  for (auto& v : hb) v = dist(rng);
  DeviceBuffer<float> da((size_t)M * K), db((size_t)K * N), dc((size_t)M * N);
  da.copy_from_host(ha.data());
  db.copy_from_host(hb.data());

  auto launch = [&]() {
    if (variant == 'f')  // nn
      gemm_nn_gpu(M, N, K, da.data(), db.data(), dc.data(), impl);
    else if (variant == 't')  // tn: A treated as [K,M]
      gemm_tn_gpu(M, N, K, da.data(), db.data(), dc.data(), impl);
    else  // 'x': nt: B treated as [N,K]
      gemm_nt_gpu(M, N, K, da.data(), db.data(), dc.data(), impl);
  };
  launch();  // warmup
  GpuTimer timer;
  timer.start();
  for (int r = 0; r < reps; ++r) launch();
  const float ms = timer.stop_ms();
  return 2.0 * M * N * K / (ms / 1000.0) / 1e9;
}

void forward_gpu(GpuModel& g, int B, GemmImpl impl) {
  const int L = static_cast<int>(g.dims.size()) - 1;
  for (int l = 0; l < L; ++l) {
    const int in = g.dims[l];
    const int out = g.dims[l + 1];
    float* z = g.act.data() + g.act_off[l + 1];
    gemm_nn_gpu(B, out, in, g.act.data() + g.act_off[l], g.params.data() + g.w_off[l], z, impl);
    const int relu = (l < L - 1) ? 1 : 0;  // last layer = logits, no ReLU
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

// ---------- training ----------

float gpu_train_model(GpuModel& g, const Dataset& ds, std::vector<int> train_idx,
                      const TrainConfig& cfg, std::mt19937_64& rng, GemmImpl impl) {
  if (train_idx.empty()) throw std::invalid_argument("empty training set");
  if (cfg.dp)
    throw std::invalid_argument("gpu_train_model does not support DP; use train_shadow_gpu or the batched version");
  const int L = static_cast<int>(g.dims.size()) - 1;
  const int F = g.dims[0];
  const int C = g.dims[L];
  const int n_params = static_cast<int>(g.b_off.back() + (size_t)g.dims[L]);  // params size

  // Host buffers for the batch — in v2 we copy each batch H2D synchronously (slow,
  // pinned + double buffering arrive in v6).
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
      // batch_loss is already the SUM of loss over the batch samples (atomicAdd in the kernel), so no *B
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

// ---------- batched multi-model (v4) ----------
// All models in ONE launch: blockIdx.z = model. Weights/activations/deltas
// of all models live in contiguous buffers [model][...], stride per model.
// FUSE: the GEMM epilogue adds bias and does ReLU right away (v4) — fewer kernels,
// less traffic through global memory.

template <bool TA, bool TB, bool VEC, bool FUSE>
__global__ void gemm_tiled_batched_kernel(int M, int N, int K, const float* A, const float* B,
                                          float* C, int n_models, size_t a_stride,
                                          size_t b_stride, size_t c_stride, const float* bias,
                                          size_t bias_stride, int relu) {
  constexpr int TM = 64, TN = 64, TK = 16, RM = 4, RN = 4;
  __shared__ float As[TM][TK + 1];
  __shared__ float Bs[TK][TN + 1];
  const int m = blockIdx.z;
  const float* Am = A + (size_t)m * a_stride;
  const float* Bm = B + (size_t)m * b_stride;
  float* Cm = C + (size_t)m * c_stride;
  const int tx = threadIdx.x % (TN / RN);
  const int ty = threadIdx.x / (TN / RN);
  const int i0 = blockIdx.y * TM;
  const int j0 = blockIdx.x * TN;
  float acc[RM][RN];
#pragma unroll
  for (int r = 0; r < RM; ++r)
    for (int s = 0; s < RN; ++s) acc[r][s] = 0.0f;

  const int l = threadIdx.x;
  for (int k0 = 0; k0 < K; k0 += TK) {
    if constexpr (!TA) {
      const int r_a = l / 4, c_a = (l % 4) * 4;
      if constexpr (VEC) {
        if (i0 + r_a < M && k0 + c_a + 3 < K) {
          const float4 v = *reinterpret_cast<const float4*>(Am + (size_t)(i0 + r_a) * K + k0 + c_a);
          As[r_a][c_a] = v.x; As[r_a][c_a + 1] = v.y; As[r_a][c_a + 2] = v.z; As[r_a][c_a + 3] = v.w;
        } else {
          for (int t = 0; t < 4; ++t)
            As[r_a][c_a + t] = (i0 + r_a < M && k0 + c_a + t < K) ? Am[(size_t)(i0 + r_a) * K + k0 + c_a + t] : 0.0f;
        }
      } else {
        for (int t = 0; t < 4; ++t)
          As[r_a][c_a + t] = (i0 + r_a < M && k0 + c_a + t < K) ? Am[(size_t)(i0 + r_a) * K + k0 + c_a + t] : 0.0f;
      }
    } else {
      const int k_a = l / 16, i_a = (l % 16) * 4;
      if constexpr (VEC) {
        if (k0 + k_a < K && i0 + i_a + 3 < M) {
          const float4 v = *reinterpret_cast<const float4*>(Am + (size_t)(k0 + k_a) * M + i0 + i_a);
          As[i_a][k_a] = v.x; As[i_a + 1][k_a] = v.y; As[i_a + 2][k_a] = v.z; As[i_a + 3][k_a] = v.w;
        } else {
          for (int t = 0; t < 4; ++t)
            As[i_a + t][k_a] = (k0 + k_a < K && i0 + i_a + t < M) ? Am[(size_t)(k0 + k_a) * M + i0 + i_a + t] : 0.0f;
        }
      } else {
        for (int t = 0; t < 4; ++t)
          As[i_a + t][k_a] = (k0 + k_a < K && i0 + i_a + t < M) ? Am[(size_t)(k0 + k_a) * M + i0 + i_a + t] : 0.0f;
      }
    }
    if constexpr (!TB) {
      const int k_b = l / 16, j_b = (l % 16) * 4;
      if constexpr (VEC) {
        if (k0 + k_b < K && j0 + j_b + 3 < N) {
          const float4 v = *reinterpret_cast<const float4*>(Bm + (size_t)(k0 + k_b) * N + j0 + j_b);
          Bs[k_b][j_b] = v.x; Bs[k_b][j_b + 1] = v.y; Bs[k_b][j_b + 2] = v.z; Bs[k_b][j_b + 3] = v.w;
        } else {
          for (int t = 0; t < 4; ++t)
            Bs[k_b][j_b + t] = (k0 + k_b < K && j0 + j_b + t < N) ? Bm[(size_t)(k0 + k_b) * N + j0 + j_b + t] : 0.0f;
        }
      } else {
        for (int t = 0; t < 4; ++t)
          Bs[k_b][j_b + t] = (k0 + k_b < K && j0 + j_b + t < N) ? Bm[(size_t)(k0 + k_b) * N + j0 + j_b + t] : 0.0f;
      }
    } else {
      const int j_b = l / 4, k_b = (l % 4) * 4;
      if constexpr (VEC) {
        if (j0 + j_b < N && k0 + k_b + 3 < K) {
          const float4 v = *reinterpret_cast<const float4*>(Bm + (size_t)(j0 + j_b) * K + k0 + k_b);
          Bs[k_b][j_b] = v.x; Bs[k_b + 1][j_b] = v.y; Bs[k_b + 2][j_b] = v.z; Bs[k_b + 3][j_b] = v.w;
        } else {
          for (int t = 0; t < 4; ++t)
            Bs[k_b + t][j_b] = (j0 + j_b < N && k0 + k_b + t < K) ? Bm[(size_t)(j0 + j_b) * K + k0 + k_b + t] : 0.0f;
        }
      } else {
        for (int t = 0; t < 4; ++t)
          Bs[k_b + t][j_b] = (j0 + j_b < N && k0 + k_b + t < K) ? Bm[(size_t)(j0 + j_b) * K + k0 + k_b + t] : 0.0f;
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TK; ++k) {
      float a[RM], b[RN];
#pragma unroll
      for (int r = 0; r < RM; ++r) a[r] = As[ty * RM + r][k];
#pragma unroll
      for (int s = 0; s < RN; ++s) b[s] = Bs[k][tx * RN + s];
#pragma unroll
      for (int r = 0; r < RM; ++r)
#pragma unroll
        for (int s = 0; s < RN; ++s) acc[r][s] += a[r] * b[s];
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int i = i0 + ty * RM + r;
    if (i >= M) continue;
#pragma unroll
    for (int s = 0; s < RN; ++s) {
      const int j = j0 + tx * RN + s;
      if (j >= N) continue;
      float v = acc[r][s];
      if constexpr (FUSE) {
        // epilogue: bias per model + optional ReLU — no separate kernel
        v += bias[(size_t)m * bias_stride + j];
        if (relu) v = fmaxf(v, 0.0f);
      }
      Cm[(size_t)i * N + j] = v;
    }
  }
}

template <bool TA, bool TB, bool FUSE>
static void gemm_tiled_batched_launch(int n_models, size_t a_stride, size_t b_stride,
                                      size_t c_stride, int M, int N, int K, const float* A,
                                      const float* B, float* C, const float* bias,
                                      size_t bias_stride, bool relu, bool vec) {
  const dim3 block(256);
  const dim3 grid((N + 63) / 64, (M + 63) / 64, n_models);
  if (vec)
    gemm_tiled_batched_kernel<TA, TB, true, FUSE><<<grid, block>>>(
        M, N, K, A, B, C, n_models, a_stride, b_stride, c_stride, bias, bias_stride, relu ? 1 : 0);
  else
    gemm_tiled_batched_kernel<TA, TB, false, FUSE><<<grid, block>>>(
        M, N, K, A, B, C, n_models, a_stride, b_stride, c_stride, bias, bias_stride, relu ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
}

// Batched equivalents of the remaining kernels: model = blockIdx.y (or flattened into 1D).

__global__ void softmax_xent_batched_kernel(const float* logits, const int32_t* labels,
                                            float* delta, float* loss_out, int B, int C,
                                            size_t logit_stride, size_t label_stride,
                                            size_t delta_stride) {
  extern __shared__ float smem[];
  float* red = smem + C;
  const int i = blockIdx.x;   // sample
  const int m = blockIdx.y;   // model
  if (i >= B) return;
  const float* z = logits + (size_t)m * logit_stride + (size_t)i * C;
  float* d = delta + (size_t)m * delta_stride + (size_t)i * C;
  for (int j = threadIdx.x; j < C; j += blockDim.x) smem[j] = z[j];
  __syncthreads();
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
  const int y = labels[(size_t)m * label_stride + i];
  if (threadIdx.x == 0) atomicAdd(loss_out + m, logf(sum) - (z[y] - zmax));
  for (int j = threadIdx.x; j < C; j += blockDim.x)
    d[j] = (smem[j] / sum - (j == y ? 1.0f : 0.0f)) / B;
}

__global__ void db_reduce_batched_kernel(const float* delta, float* db, int B, int out,
                                         size_t delta_stride, size_t db_stride) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (j >= out) return;
  const float* d = delta + (size_t)m * delta_stride;
  float s = 0.0f;
  for (int i = 0; i < B; ++i) s += d[(size_t)i * out + j];
  db[(size_t)m * db_stride + j] = s;
}

__global__ void relu_mask_batched_kernel(float* d_prev, const float* act, int n, int n_models,
                                         size_t d_stride, size_t a_stride) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_models * n) return;  // exact guard (gridDim*blockDim may be larger)
  const int m = idx / n;  // model
  const int i = idx % n;
  const float a = act[(size_t)m * a_stride + i];
  if (a <= 0.0f) d_prev[(size_t)m * d_stride + i] = 0.0f;
}

__global__ void sgd_batched_kernel(float* params, const float* grad, int n, int n_models,
                                   size_t stride, float lr) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_models * n) return;  // exact guard (gridDim*blockDim may be larger)
  const size_t base = (size_t)(idx / n) * stride;
  const int i = idx % n;
  params[base + i] -= lr * grad[base + i];
}

// ---------- DP-SGD (v5: ghost norm + fused clip/noise) ----------
// Per-sample gradient norm WITHOUT materializing per-sample gradients ("ghost norm"):
// for a dense layer g_i = a_i ⊗ δ_i (outer product), so
//   ||g_i^W||² = ||a_i||² · ||δ_i||²,   ||g_i^b||² = ||δ_i||².
// Total norm = sum over layers. One block per (model, sample).

__global__ void per_sample_norm2_kernel(const float* const* act_ptrs, const float* const* delta_ptrs,
                                        const int* dims, int L, int B, size_t act_stride,
                                        size_t delta_stride, float* norm2) {
  extern __shared__ float red[];  // [2 * blockDim.x]
  const int i = blockIdx.x;  // sample
  const int m = blockIdx.y;  // model
  if (i >= B) return;
  float total = 0.0f;
  for (int l = 0; l < L; ++l) {
    const float* a = act_ptrs[l] + (size_t)m * act_stride + (size_t)i * dims[l];
    const float* d = delta_ptrs[l] + (size_t)m * delta_stride + (size_t)i * dims[l + 1];
    float sa = 0.0f, sd = 0.0f;
    for (int j = threadIdx.x; j < dims[l]; j += blockDim.x) sa += a[j] * a[j];
    for (int j = threadIdx.x; j < dims[l + 1]; j += blockDim.x) sd += d[j] * d[j];
    red[threadIdx.x] = sa;
    red[blockDim.x + threadIdx.x] = sd;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
      if (threadIdx.x < off) {
        red[threadIdx.x] += red[threadIdx.x + off];
        red[blockDim.x + threadIdx.x] += red[blockDim.x + threadIdx.x + off];
      }
      __syncthreads();
    }
    total += red[0] * red[blockDim.x] + red[blockDim.x];  // ||a||²·||δ||² + ||δ||²
    __syncthreads();
  }
  if (threadIdx.x == 0) norm2[(size_t)m * B + i] = total;
}

// Clipping factor: c_i = min(1, C / ||g_i||).
__global__ void clip_factor_kernel(const float* norm2, float* clip, int n, float C) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float nrm = sqrtf(norm2[idx]);
  clip[idx] = (nrm > 0.0f) ? fminf(1.0f, C / nrm) : 1.0f;
}

// Scaling δ_i by c_i (per layer, per model).
__global__ void scale_delta_kernel(float* delta, const float* clip, int B, int out, int n_models,
                                   size_t delta_stride) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int per_model = B * out;
  if (idx >= n_models * per_model) return;
  const int m = idx / per_model;
  const int rem = idx % per_model;
  const int i = rem / out;
  delta[(size_t)m * delta_stride + rem] *= clip[(size_t)m * B + i];
}

// Gaussian noise N(0, (σC)²) added to the gradient — Philox state per thread (cuRAND, allowed).
__global__ void add_noise_kernel(float* grad, int n, int n_models, float sigma_c,
                                 unsigned long long seed) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_models * n) return;
  curandStatePhilox4_32_10_t st;
  curand_init(seed, idx, 0, &st);
  grad[idx] += sigma_c * curand_normal(&st);
}

void gpu_add_noise(float* grad, int n, int n_models, float sigma_c, uint64_t seed, uint64_t step) {
  // Philox gets a different seed for each step; idx still separates the parameter streams.
  const uint64_t noise_seed = seed ^ 0x9e3779b97f4a7c15ULL ^
                              (static_cast<uint64_t>(step) * 0xbf58476d1ce4e5b9ULL);
  add_noise_kernel<<<(n_models * n + 255) / 256, 256>>>(grad, n, n_models, sigma_c, noise_seed);
  CUDA_CHECK(cudaGetLastError());
}

void gpu_ghost_norm2(const float* const* act_ptrs, const float* const* delta_ptrs,
                     const int* dims_dev, int L, int n_models, int B, size_t act_stride,
                     size_t delta_stride, float* norm2) {
  per_sample_norm2_kernel<<<dim3(B, n_models), 128, 2 * 128 * sizeof(float)>>>(
      act_ptrs, delta_ptrs, dims_dev, L, B, act_stride, delta_stride, norm2);
  CUDA_CHECK(cudaGetLastError());
}

// ---------- BatchedGpuModels + training many models at once ----------

BatchedGpuModels batched_gpu_create(const Mlp& proto, int n_models, int max_batch, Arena& arena,
                                    GpuRunMetrics* metrics) {
  BatchedGpuModels g;
  g.dims = proto.dims;
  g.n_models = n_models;
  g.max_batch = max_batch;
  g.w_off = proto.w_off;
  g.b_off = proto.b_off;
  g.param_stride = proto.params.size();

  size_t act_total = 0, delta_total = 0;
  const int L = proto.num_layers();
  for (int l = 0; l <= L; ++l) {
    g.act_off.push_back(act_total);
    act_total += (size_t)max_batch * proto.dims[l];
  }
  for (int l = 0; l < L; ++l) {
    g.delta_off.push_back(delta_total);
    delta_total += (size_t)max_batch * proto.dims[l + 1];
  }
  g.act_stride = act_total;
  g.delta_stride = delta_total;

  // All buffers from one arena — one allocation instead of 6*n_models cudaMalloc.
  g.params = arena.alloc<float>((size_t)n_models * g.param_stride);
  g.grad = arena.alloc<float>((size_t)n_models * g.param_stride);
  g.act = arena.alloc<float>((size_t)n_models * act_total);
  g.delta = arena.alloc<float>((size_t)n_models * delta_total);
  g.labels = arena.alloc<int32_t>((size_t)n_models * max_batch);
  g.loss = arena.alloc<float>(n_models);
  g.norm2 = arena.alloc<float>((size_t)n_models * max_batch);
  g.clip = arena.alloc<float>((size_t)n_models * max_batch);

  // Pointer and dimension arrays on device (for the per-sample norm kernel) — small, in the arena.
  std::vector<const float*> ap(L), dp(L);
  for (int l = 0; l < L; ++l) {
    ap[l] = g.act + g.act_off[l];
    dp[l] = g.delta + g.delta_off[l];
  }
  g.act_ptrs = arena.alloc<const float*>(L);
  g.delta_ptrs = arena.alloc<const float*>(L);
  g.dims_dev = arena.alloc<int>(L + 1);
  CUDA_CHECK(cudaMemcpy(g.act_ptrs, ap.data(), L * sizeof(const float*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(g.delta_ptrs, dp.data(), L * sizeof(const float*), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(g.dims_dev, proto.dims.data(), (L + 1) * sizeof(int), cudaMemcpyHostToDevice));
  if (metrics)
    metrics->h2d_bytes += 2 * L * sizeof(const float*) + (L + 1) * sizeof(int);
  return g;
}

std::vector<ShadowResult> train_shadow_batched_gpu_ids(const Dataset& ds, const Split& split,
                                                       const std::vector<int>& model_ids,
                                                       const std::vector<int>& dims,
                                                       const TrainConfig& cfg, uint64_t seed,
                                                       GemmImpl impl, bool use_streams,
                                                       std::vector<float>* out_params,
                                                       GpuRunMetrics* metrics) {
  const int n_models = static_cast<int>(model_ids.size());
  const int L = static_cast<int>(dims.size()) - 1;
  const int F = dims[0];
  const int C = dims[L];
  if (cfg.dp && (cfg.clip_norm <= 0.0f || cfg.noise_multiplier < 0.0f))
    throw std::invalid_argument("DP requires clip > 0 and noise >= 0");
  if (metrics) {
    *metrics = GpuRunMetrics{};
    metrics->n_models = n_models;
    metrics->max_batch = cfg.batch;
    metrics->use_streams = use_streams ? 1 : 0;
  }

  // Host: initialize each model with its own stream (as in v0/v2/v3 — same weights).
  Mlp proto(dims);
  std::vector<std::vector<int>> members(n_models);
  std::vector<std::mt19937_64> rngs;
  std::vector<float> host_params((size_t)n_models * proto.params.size());
  for (int m = 0; m < n_models; ++m) {
    members[m] = member_indices(split.pool, model_ids[m], seed);
    rngs.emplace_back(make_rng(seed, RngPurpose::kTrain, static_cast<uint32_t>(model_ids[m])));
    Mlp mlp(dims);
    init_he(mlp, rngs.back());
    std::copy(mlp.params.begin(), mlp.params.end(), host_params.begin() + (size_t)m * proto.params.size());
  }

  // One formula for VRAM reservation and reporting; the input already belongs to act[0].
  const size_t arena_bytes = mlp_batched_arena_bytes(dims, n_models, cfg.batch, use_streams);
  size_t vram_free_before = 0, vram_free_after = 0, vram_total = 0;
  if (metrics) vram_report(&vram_free_before, &vram_total);
  Arena arena(arena_bytes);
  if (metrics) {
    vram_report(&vram_free_after, &vram_total);
    metrics->vram_total_bytes = vram_total;
    metrics->vram_free_before_bytes = vram_free_before;
    metrics->vram_free_after_bytes = vram_free_after;
    metrics->arena_capacity_bytes = arena.capacity();
  }
  BatchedGpuModels g = batched_gpu_create(proto, n_models, cfg.batch, arena, metrics);
  CUDA_CHECK(cudaMemcpy(g.params, host_params.data(), host_params.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  if (metrics) metrics->h2d_bytes += host_params.size() * sizeof(float);

  std::vector<std::vector<float>> hx(n_models, std::vector<float>((size_t)cfg.batch * F));
  std::vector<std::vector<int32_t>> hy(n_models, std::vector<int32_t>(cfg.batch));

  // v6: pinned host + 2 streams + double buffering. A separate staging area on the GPU is
  // necessary: async H2D into g.act would overwrite the input read by the current compute.
  float* pinned_x[2] = {nullptr, nullptr};
  int32_t* pinned_y[2] = {nullptr, nullptr};
  float* staged_x[2] = {nullptr, nullptr};
  int32_t* staged_y[2] = {nullptr, nullptr};
  cudaStream_t copy_stream[2] = {nullptr, nullptr};
  cudaEvent_t copy_done[2] = {nullptr, nullptr};
  cudaEvent_t compute_done[2] = {nullptr, nullptr};
  if (use_streams) {
    for (int b = 0; b < 2; ++b) {
      staged_x[b] = arena.alloc<float>((size_t)n_models * cfg.batch * F);
      staged_y[b] = arena.alloc<int32_t>((size_t)n_models * cfg.batch);
      CUDA_CHECK(cudaMallocHost(&pinned_x[b], (size_t)n_models * cfg.batch * F * sizeof(float)));
      CUDA_CHECK(cudaMallocHost(&pinned_y[b], (size_t)n_models * cfg.batch * sizeof(int32_t)));
      CUDA_CHECK(cudaStreamCreate(&copy_stream[b]));
      CUDA_CHECK(cudaEventCreate(&copy_done[b]));
      CUDA_CHECK(cudaEventCreate(&compute_done[b]));
      // Empty events at start: the first prefetch has no predecessor to wait for.
      CUDA_CHECK(cudaEventRecord(copy_done[b], nullptr));
      CUDA_CHECK(cudaEventRecord(compute_done[b], nullptr));
    }
  }
  if (metrics) metrics->arena_used_bytes = arena.used();

  // Prepare the batch into the pinned/staging buffer. Events protect against buffer reuse
  // before the old H2D and the old compute have finished.
  auto prefetch = [&](int batch_index, int buf) {
    const size_t start = static_cast<size_t>(batch_index) * cfg.batch;
    const int B = static_cast<int>(std::min<size_t>(cfg.batch, members[0].size() - start));
    CUDA_CHECK(cudaEventSynchronize(compute_done[buf]));
    CUDA_CHECK(cudaEventSynchronize(copy_done[buf]));
    for (int m = 0; m < n_models; ++m) {
      gather_batch(ds, members[m].data() + start, B, pinned_x[buf] + (size_t)m * cfg.batch * F,
                   pinned_y[buf] + (size_t)m * cfg.batch);
    }
    for (int m = 0; m < n_models; ++m) {
      const size_t x_bytes = (size_t)B * F * sizeof(float);
      const size_t y_bytes = (size_t)B * sizeof(int32_t);
      CUDA_CHECK(cudaMemcpyAsync(staged_x[buf] + (size_t)m * cfg.batch * F,
                                 pinned_x[buf] + (size_t)m * cfg.batch * F,
                                 x_bytes, cudaMemcpyHostToDevice, copy_stream[buf]));
      CUDA_CHECK(cudaMemcpyAsync(staged_y[buf] + (size_t)m * cfg.batch,
                                 pinned_y[buf] + (size_t)m * cfg.batch,
                                 y_bytes, cudaMemcpyHostToDevice, copy_stream[buf]));
      if (metrics) metrics->h2d_bytes += x_bytes + y_bytes;
    }
    CUDA_CHECK(cudaEventRecord(copy_done[buf], copy_stream[buf]));
  };

  // Move the ready staging into the actual input only in the default stream; stream
  // ordering guarantees that the previous compute finished reading g.act before this swap.
  auto load_current = [&](int batch_index, int buf) {
    const size_t start = static_cast<size_t>(batch_index) * cfg.batch;
    const int B = static_cast<int>(std::min<size_t>(cfg.batch, members[0].size() - start));
    CUDA_CHECK(cudaStreamWaitEvent(nullptr, copy_done[buf]));
    for (int m = 0; m < n_models; ++m) {
      const size_t x_bytes = (size_t)B * F * sizeof(float);
      const size_t y_bytes = (size_t)B * sizeof(int32_t);
      CUDA_CHECK(cudaMemcpyAsync(g.act + (size_t)m * g.act_stride + g.act_off[0],
                                 staged_x[buf] + (size_t)m * cfg.batch * F,
                                 x_bytes, cudaMemcpyDeviceToDevice, nullptr));
      CUDA_CHECK(cudaMemcpyAsync(g.labels + (size_t)m * cfg.batch,
                                 staged_y[buf] + (size_t)m * cfg.batch,
                                 y_bytes, cudaMemcpyDeviceToDevice, nullptr));
      if (metrics) metrics->d2d_bytes += x_bytes + y_bytes;
    }
  };

  std::vector<ShadowResult> results(n_models);
  std::vector<double> loss_sum(n_models, 0.0);
  std::vector<float> lhost(n_models);  // one D2H buffer for loss, no allocation in the batch loop
  uint64_t dp_step = 0;  // optimization step number; the noise seed must change every batch
  for (int epoch = 0; epoch < cfg.epochs; ++epoch) {
    std::fill(loss_sum.begin(), loss_sum.end(), 0.0);
    for (int m = 0; m < n_models; ++m) std::shuffle(members[m].begin(), members[m].end(), rngs[m]);
    const int n_batches = static_cast<int>((members[0].size() + cfg.batch - 1) / cfg.batch);
    if (use_streams) {
      prefetch(0, 0);
      load_current(0, 0);
    }
    for (size_t start = 0; start < members[0].size(); start += cfg.batch) {
      const int B = static_cast<int>(std::min<size_t>(cfg.batch, members[0].size() - start));
      const int batch_index = static_cast<int>(start / cfg.batch);
      const int buf = batch_index % 2;
      if (!use_streams) {
        for (int m = 0; m < n_models; ++m) {
          gather_batch(ds, members[m].data() + start, B, hx[m].data(), hy[m].data());
          const size_t x_bytes = (size_t)B * F * sizeof(float);
          const size_t y_bytes = (size_t)B * sizeof(int32_t);
          CUDA_CHECK(cudaMemcpy(g.act + (size_t)m * g.act_stride + g.act_off[0], hx[m].data(),
                                x_bytes, cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemcpy(g.labels + (size_t)m * cfg.batch, hy[m].data(),
                                y_bytes, cudaMemcpyHostToDevice));
          if (metrics) metrics->h2d_bytes += x_bytes + y_bytes;
        }
      }
      // forward: GEMM + bias + ReLU in one kernel (FUSE)
      for (int l = 0; l < L; ++l) {
        const int in = dims[l], out = dims[l + 1];
        const bool vec = impl == GemmImpl::kTiledVec && in % 4 == 0 && out % 4 == 0;
        gemm_tiled_batched_launch<false, false, true>(
            n_models, g.act_stride, g.param_stride, g.act_stride, B, out, in,
            g.act + g.act_off[l], g.params + g.w_off[l], g.act + g.act_off[l + 1],
            g.params + g.b_off[l], g.param_stride, l < L - 1, vec);
      }
      CUDA_CHECK(cudaMemset(g.loss, 0, n_models * sizeof(float)));
      softmax_xent_batched_kernel<<<dim3(B, n_models), 128, (C + 128) * sizeof(float)>>>(
          g.act + g.act_off[L], g.labels, g.delta + g.delta_off[L - 1], g.loss, B, C,
          g.act_stride, cfg.batch, g.delta_stride);
      CUDA_CHECK(cudaGetLastError());

      if (cfg.dp) {
        // First we compute ALL deltas without computing gradients. The ghost norm can
        // only be formed now — earlier, the deltas of the earlier layers would be stale.
        for (int l = L - 1; l > 0; --l) {
          const int in = dims[l], out = dims[l + 1];
          const bool vec_nt = impl == GemmImpl::kTiledVec && out % 4 == 0 && in % 4 == 0;
          gemm_tiled_batched_launch<false, true, false>(
              n_models, g.delta_stride, g.param_stride, g.delta_stride, B, in, out,
              g.delta + g.delta_off[l], g.params + g.w_off[l], g.delta + g.delta_off[l - 1],
              nullptr, 0, false, vec_nt);
          relu_mask_batched_kernel<<<(n_models * B * in + 255) / 256, 256>>>(
              g.delta + g.delta_off[l - 1], g.act + g.act_off[l], B * in, n_models, g.delta_stride,
              g.act_stride);
          CUDA_CHECK(cudaGetLastError());
        }

        per_sample_norm2_kernel<<<dim3(B, n_models), 128, 2 * 128 * sizeof(float)>>>(
            g.act_ptrs, g.delta_ptrs, g.dims_dev, L, B, g.act_stride, g.delta_stride, g.norm2);
        CUDA_CHECK(cudaGetLastError());
        // delta contains /B, so the norm from the kernel is B times smaller than the
        // true per-sample gradient norm. The threshold in delta units is therefore C/B.
        clip_factor_kernel<<<(n_models * B + 255) / 256, 256>>>(
            g.norm2, g.clip, n_models * B, cfg.clip_norm / static_cast<float>(B));
        CUDA_CHECK(cudaGetLastError());
        for (int l = 0; l < L; ++l) {
          const int out = dims[l + 1];
          scale_delta_kernel<<<(n_models * B * out + 255) / 256, 256>>>(
              g.delta + g.delta_off[l], g.clip, B, out, n_models, g.delta_stride);
          CUDA_CHECK(cudaGetLastError());
        }

        // Gradients are computed only from the rescaled deltas. All deltas have the
        // same c_i, so this is equivalent to clipping each per-sample gradient.
        for (int l = L - 1; l >= 0; --l) {
          const int in = dims[l], out = dims[l + 1];
          const bool vec_tn = impl == GemmImpl::kTiledVec && in % 4 == 0 && out % 4 == 0;
          gemm_tiled_batched_launch<true, false, false>(
              n_models, g.act_stride, g.delta_stride, g.param_stride, in, out, B,
              g.act + g.act_off[l], g.delta + g.delta_off[l], g.grad + g.w_off[l], nullptr, 0, false, vec_tn);
          db_reduce_batched_kernel<<<dim3((out + 255) / 256, n_models), 256>>>(
              g.delta + g.delta_off[l], g.grad + g.b_off[l], B, out, g.delta_stride, g.param_stride);
          CUDA_CHECK(cudaGetLastError());
        }
      } else {
        // Plain backward without DP keeps the existing fused order.
        for (int l = L - 1; l >= 0; --l) {
          const int in = dims[l], out = dims[l + 1];
          const bool vec_tn = impl == GemmImpl::kTiledVec && in % 4 == 0 && out % 4 == 0;
          gemm_tiled_batched_launch<true, false, false>(
              n_models, g.act_stride, g.delta_stride, g.param_stride, in, out, B,
              g.act + g.act_off[l], g.delta + g.delta_off[l], g.grad + g.w_off[l], nullptr, 0, false, vec_tn);
          db_reduce_batched_kernel<<<dim3((out + 255) / 256, n_models), 256>>>(
              g.delta + g.delta_off[l], g.grad + g.b_off[l], B, out, g.delta_stride, g.param_stride);
          CUDA_CHECK(cudaGetLastError());
          if (l > 0) {
            const bool vec_nt = impl == GemmImpl::kTiledVec && out % 4 == 0 && in % 4 == 0;
            gemm_tiled_batched_launch<false, true, false>(
                n_models, g.delta_stride, g.param_stride, g.delta_stride, B, in, out,
                g.delta + g.delta_off[l], g.params + g.w_off[l], g.delta + g.delta_off[l - 1],
                nullptr, 0, false, vec_nt);
            relu_mask_batched_kernel<<<(n_models * B * in + 255) / 256, 256>>>(
                g.delta + g.delta_off[l - 1], g.act + g.act_off[l], B * in, n_models, g.delta_stride,
                g.act_stride);
            CUDA_CHECK(cudaGetLastError());
          }
        }
      }
      // DP-SGD: noise on the mean gradient (delta has /B), so the stddev is σC/B.
      // The seed depends on the optimization step: the same seed for the whole run gives
      // reproducibility, but consecutive batches get different, independent noise values.
      if (cfg.dp) {
        gpu_add_noise(g.grad, (int)g.param_stride, n_models,
                      cfg.noise_multiplier * cfg.clip_norm / B, seed, dp_step);
        ++dp_step;
      }
      sgd_batched_kernel<<<(n_models * (int)g.param_stride + 255) / 256, 256>>>(
          g.params, g.grad, (int)g.param_stride, n_models, g.param_stride, cfg.lr);
      CUDA_CHECK(cudaGetLastError());
      if (use_streams) {
        // The compute-end event is recorded asynchronously. The next prefetch
        // starts before the synchronizing loss read, so H2D can overlap compute.
        CUDA_CHECK(cudaEventRecord(compute_done[buf], nullptr));
        if (batch_index + 1 < n_batches) {
          const int next = (batch_index + 1) % 2;
          prefetch(batch_index + 1, next);
          load_current(batch_index + 1, next);
        }
      }
      // loss per model is the sum over the batch samples (atomicAdd in the kernel)
      CUDA_CHECK(cudaMemcpy(lhost.data(), g.loss, n_models * sizeof(float), cudaMemcpyDeviceToHost));
      if (metrics) metrics->d2h_bytes += n_models * sizeof(float);
      for (int m = 0; m < n_models; ++m) loss_sum[m] += lhost[m];
    }
    // mean epoch loss = sum over all samples / model dataset size
    for (int m = 0; m < n_models; ++m) results[m].loss = static_cast<float>(loss_sum[m] / members[m].size());
    if (cfg.verbose) std::printf("  epoch %3d  loss[0] %.4f\n", epoch + 1, results[0].loss);
  }

  // Per-model accuracy on CPU (reference) after downloading the weights.
  std::vector<float> back((size_t)n_models * g.param_stride);
  CUDA_CHECK(cudaMemcpy(back.data(), g.params, back.size() * sizeof(float), cudaMemcpyDeviceToHost));
  if (metrics) metrics->d2h_bytes += back.size() * sizeof(float);
  if (out_params) *out_params = back;  // e.g. for LiRA scoring in v6
  if (cfg.evaluate) {
    for (int m = 0; m < n_models; ++m) {
      Mlp mlp(dims);
      std::copy(back.begin() + (size_t)m * g.param_stride,
                back.begin() + (size_t)(m + 1) * g.param_stride, mlp.params.begin());
      Workspace ws(mlp, cfg.batch);
      results[m].train_acc = accuracy(mlp, ws, ds, members[m]);
      results[m].test_acc = accuracy(mlp, ws, ds, split.test);
    }
  }
  if (use_streams) {
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    for (int b = 0; b < 2; ++b) {
      CUDA_CHECK(cudaStreamSynchronize(copy_stream[b]));
      CUDA_CHECK(cudaEventDestroy(compute_done[b]));
      CUDA_CHECK(cudaEventDestroy(copy_done[b]));
      CUDA_CHECK(cudaStreamDestroy(copy_stream[b]));
      CUDA_CHECK(cudaFreeHost(pinned_x[b]));
      CUDA_CHECK(cudaFreeHost(pinned_y[b]));
    }
  }
  return results;
}

std::vector<ShadowResult> train_shadow_batched_gpu(const Dataset& ds, const Split& split,
                                                   int n_models, const std::vector<int>& dims,
                                                   const TrainConfig& cfg, uint64_t seed,
                                                   GemmImpl impl, GpuRunMetrics* metrics) {
  std::vector<int> ids(n_models);
  for (int m = 0; m < n_models; ++m) ids[m] = m;
  return train_shadow_batched_gpu_ids(ds, split, ids, dims, cfg, seed, impl, false, nullptr,
                                      metrics);
}

ShadowResult train_shadow_gpu(const Dataset& ds, const Split& split, int model_id,
                              const std::vector<int>& dims, const TrainConfig& cfg, uint64_t seed,
                              GemmImpl impl) {
  // The older single-model API had no DP buffers. We delegate DP to the correct
  // batched path instead of silently training with plain SGD.
  if (cfg.dp) {
    const std::vector<int> ids{model_id};
    return train_shadow_batched_gpu_ids(ds, split, ids, dims, cfg, seed, impl, false, nullptr).at(0);
  }
  const std::vector<int> members = member_indices(split.pool, model_id, seed);
  auto rng = make_rng(seed, RngPurpose::kTrain, static_cast<uint32_t>(model_id));

  Mlp mlp(dims);
  init_he(mlp, rng);  // same stream as on CPU → identical initialization
  GpuModel g = gpu_model_create(mlp, cfg.batch);
  gpu_model_upload(g, mlp);

  ShadowResult r;
  r.loss = gpu_train_model(g, ds, members, cfg, rng, impl);

  // Accuracy is computed on CPU (reference) — we copy the trained weights from GPU to host.
  gpu_model_download(g, mlp);
  if (cfg.evaluate) {
    Workspace ws(mlp, cfg.batch);
    r.train_acc = accuracy(mlp, ws, ds, members);
    r.test_acc = accuracy(mlp, ws, ds, split.test);
  }
  return r;
}
