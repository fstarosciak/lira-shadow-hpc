// v5 — DP-SGD on GPU (batched like v4): ghost norm (without materializing per-sample gradients)
// + fused clip + Gaussian noise (cuRAND Philox) + update. Epsilon computed by the RDP accountant.
// Usage: ./v5 --models 8 --epochs 30 --dp 1 --noise 1.0 --clip 1.0

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

#include "args.hpp"
#include "cuda_check.cuh"
#include "dataset.hpp"
#include "experiment.hpp"
#include "memory/vram.cuh"
#include "mlp_gpu.hpp"
#include "rdp.hpp"
#include "timer.hpp"

int main(int argc, char** argv) {
  try {
    const Experiment e = parse_experiment(Args(argc, argv));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    CpuTimer load_timer;
    const Dataset ds = load_purchase100(e.data_path);
    const Split split = make_split(ds.n, e.pool_size, e.test_size, e.seed);
    print_experiment("v5", e, ds);
    std::printf("[v5] GPU: %s, data loading: %.2f s, dp=%d noise=%.2f clip=%.2f\n", prop.name,
                load_timer.seconds(), (int)e.train.dp, e.train.noise_multiplier, e.train.clip_norm);
    if (e.train.dp) {
      const int train_size = e.pool_size / 2;
      const int accounting_batch = std::min(e.train.batch, train_size);
      const double q = static_cast<double>(accounting_batch) / train_size;
      const long steps = static_cast<long>(e.train.epochs) *
                         ((train_size + accounting_batch - 1) / accounting_batch);
      if (e.train.noise_multiplier == 0.0f) {
        std::printf("[v5] RDP accountant: q=%.4f sigma=0 steps=%ld -> epsilon=inf (no noise)\n", q,
                    steps);
      } else {
        const double eps = rdp_epsilon(q, e.train.noise_multiplier, steps, 1e-5);
        // Training uses shuffled mini-batches; the Poisson accountant is an approximation.
        std::printf("[v5] RDP accountant: q=%.4f sigma=%.2f steps=%ld -> epsilon=%.2f "
                    "(delta=1e-5, poisson-approx)\n",
                    q, e.train.noise_multiplier, steps, eps);
      }
    }

    const std::vector<int> dims = model_dims(e, ds);
    size_t vram_free = 0, vram_total = 0;
    vram_report(&vram_free, &vram_total);
    print_vram_budget("v5", vram_free, vram_total, dims, e.train.batch, e.n_models);

    std::vector<ShadowResult> results(e.n_models);
    CpuTimer train_timer;
    GpuRunMetrics metrics;
    results = train_shadow_batched_gpu(ds, split, e.n_models, dims, e.train, e.seed,
                                       GemmImpl::kTiledVec, &metrics);
    print_gpu_metrics("v5", metrics);
    print_results("v5", results, 1, train_timer.seconds());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
