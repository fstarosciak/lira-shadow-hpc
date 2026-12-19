// v3 — kafelkowany GEMM na GPU (shared memory 64x64x16, register blocking 4x4,
// opcjonalnie float4). Domyślnie trenuje z GemmImpl::kTiledVec; `--bench 1` drukuje
// tabelę GFLOP/s (naiwny vs kafelkowany vs kafelkowany+float4) dla kształtów z treningu.

#include <cstdio>
#include <exception>
#include <vector>

#include "args.hpp"
#include "cuda_check.cuh"
#include "dataset.hpp"
#include "experiment.hpp"
#include "mlp_gpu.hpp"
#include "timer.hpp"

static const char* impl_name(GemmImpl impl) {
  switch (impl) {
    case GemmImpl::kNaive: return "naive";
    case GemmImpl::kTiled: return "tiled";
    case GemmImpl::kTiledVec: return "tiledvec";
  }
  return "?";
}

static void run_bench() {
  // Kształty występujące w treningu MLP 600-256-100 przy batch=128:
  //   forward:  (B, 256, 600) i (B, 100, 256)
  //   dW:       (600, 256, B) tn, (256, 100, B) tn
  //   dA:       (B, 600, 256) nt, (B, 256, 100) nt
  struct Shape { char variant; int M, N, K; };
  const Shape shapes[] = {
      {'f', 128, 256, 600}, {'f', 128, 100, 256}, {'t', 600, 256, 128},
      {'t', 256, 100, 128}, {'x', 128, 600, 256}, {'x', 128, 256, 100},
  };
  const GemmImpl impls[] = {GemmImpl::kNaive, GemmImpl::kTiled, GemmImpl::kTiledVec};
  std::printf("BENCH,variant,impl,M,N,K,gflops\n");
  for (const Shape& s : shapes)
    for (GemmImpl impl : impls) {
      const double g = bench_gemm_gpu(s.variant, impl, s.M, s.N, s.K, 50);
      std::printf("BENCH,%c,%s,%d,%d,%d,%.6f\n", s.variant, impl_name(impl), s.M, s.N, s.K, g);
    }
}

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const Experiment e = parse_experiment(args, {"bench"});
    if (args.get_int("bench", 0) != 0) {
      run_bench();
      return 0;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    CpuTimer load_timer;
    const Dataset ds = load_purchase100(e.data_path);
    const Split split = make_split(ds.n, e.pool_size, e.test_size, e.seed);
    print_experiment("v3", e, ds);
    std::printf("[v3] GPU: %s (sm_%d%d, %d SM), wczytanie danych: %.2f s\n", prop.name,
                prop.major, prop.minor, prop.multiProcessorCount, load_timer.seconds());

    const std::vector<int> dims = model_dims(e, ds);
    std::vector<ShadowResult> results(e.n_models);

    CpuTimer train_timer;
    for (int m = 0; m < e.n_models; ++m) {
      TrainConfig cfg = e.train;
      cfg.verbose = cfg.verbose && m == 0;
      results[m] = train_shadow_gpu(ds, split, m, dims, cfg, e.seed, GemmImpl::kTiledVec);
    }
    print_results("v3", results, 1, train_timer.seconds());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "błąd: %s\n", ex.what());
    return 1;
  }
}
