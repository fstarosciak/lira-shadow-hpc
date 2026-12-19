// v4 — batched multi-model: wszystkie modele shadow w jednym launchu kerneli
// (blockIdx.z = model), wagi w ciągłym buforze, bufory z jednej areny (T2.2),
// fused epilog bias+ReLU w GEMM (T2.5). Wyniki muszą zgadzać się z v0/v2/v3.

#include <cstdio>
#include <exception>
#include <vector>

#include "args.hpp"
#include "cuda_check.cuh"
#include "dataset.hpp"
#include "experiment.hpp"
#include "memory/vram.cuh"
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
    print_experiment("v4", e, ds);
    std::printf("[v4] GPU: %s (sm_%d%d, %d SM), wczytanie danych: %.2f s\n", prop.name,
                prop.major, prop.minor, prop.multiProcessorCount, load_timer.seconds());

    const std::vector<int> dims = model_dims(e, ds);
    size_t vram_free = 0, vram_total = 0;
    vram_report(&vram_free, &vram_total);
    print_vram_budget("v4", vram_free, vram_total, dims, e.train.batch, e.n_models);

    std::vector<ShadowResult> results(e.n_models);
    CpuTimer train_timer;
    TrainConfig cfg = e.train;
    cfg.verbose = cfg.verbose;  // loss[0] per epoka
    GpuRunMetrics metrics;
    results = train_shadow_batched_gpu(ds, split, e.n_models, dims, cfg, e.seed,
                                       GemmImpl::kTiledVec, &metrics);
    print_gpu_metrics("v4", metrics);
    print_results("v4", results, 1, train_timer.seconds());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "błąd: %s\n", ex.what());
    return 1;
  }
}
