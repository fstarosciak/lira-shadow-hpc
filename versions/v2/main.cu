// v2 — naive GPU baseline: same steps as v0, but forward/backward/SGD as naive
// CUDA kernels (one thread per GEMM element, synchronous batch memcpy).
// Goal of v2: correctness vs CPU (tests) + Nsight profile as a reference point for v3.

#include <cstdio>
#include <exception>
#include <vector>

#include "args.hpp"
#include "cuda_check.cuh"
#include "dataset.hpp"
#include "experiment.hpp"
#include "mlp_gpu.hpp"
#include "timer.hpp"

int main(int argc, char** argv) {
  try {
    const Experiment e = parse_experiment(Args(argc, argv));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    CpuTimer load_timer;
    const Dataset ds = load_purchase100(e.data_path);
    const Split split = make_split(ds.n, e.pool_size, e.test_size, e.seed);
    print_experiment("v2", e, ds);
    std::printf("[v2] GPU: %s (sm_%d%d, %d SM), data loading: %.2f s\n", prop.name,
                prop.major, prop.minor, prop.multiProcessorCount, load_timer.seconds());

    const std::vector<int> dims = model_dims(e, ds);
    std::vector<ShadowResult> results(e.n_models);

    CpuTimer train_timer;
    for (int m = 0; m < e.n_models; ++m) {
      TrainConfig cfg = e.train;
      cfg.verbose = cfg.verbose && m == 0;
      results[m] = train_shadow_gpu(ds, split, m, dims, cfg, e.seed, GemmImpl::kNaive);
    }
    print_results("v2", results, 1, train_timer.seconds());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
