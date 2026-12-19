// v1 — OpenMP: many shadow models trained in parallel, one model per thread.
// The only change vs v0 is `#pragma omp parallel for` over the model loop.
//
// Why we parallelize across models, not inside GEMM:
//  - models are completely independent (separate weights, separate buffers) → zero synchronization,
//  - MLP matrices are small (128x600x256), so splitting one GEMM across threads would add large
//    overhead relative to the work; with hundreds of models, "outside" parallelism is natural.
// Results are identical to v0 (RNG per model), regardless of thread count.

#include <omp.h>

#include <cstdio>
#include <exception>
#include <vector>

#include "args.hpp"
#include "dataset.hpp"
#include "experiment.hpp"
#include "mlp_cpu.hpp"
#include "timer.hpp"

int main(int argc, char** argv) {
  try {
    const Experiment e = parse_experiment(Args(argc, argv));

    CpuTimer load_timer;
    const Dataset ds = load_purchase100(e.data_path);
    const Split split = make_split(ds.n, e.pool_size, e.test_size, e.seed);
    print_experiment("v1", e, ds);
    std::printf("[v1] data loading: %.2f s, OpenMP threads: %d\n", load_timer.seconds(),
                omp_get_max_threads());

    const std::vector<int> dims = model_dims(e, ds);
    std::vector<ShadowResult> results(e.n_models);

    CpuTimer train_timer;
    // schedule(dynamic): a free thread takes the next model — balances the load when the number
    // of models does not divide evenly by the thread count. Negligible overhead (1 model = seconds of work).
    // `ds` and `split` are read-only, each thread writes to its own results[m] → no races.
#pragma omp parallel for schedule(dynamic)
    for (int m = 0; m < e.n_models; ++m) {
      TrainConfig cfg = e.train;
      cfg.verbose = false;  // printf from multiple threads would interleave
      results[m] = train_shadow_cpu(ds, split, m, dims, cfg, e.seed);
    }
    print_results("v1", results, omp_get_max_threads(), train_timer.seconds());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
