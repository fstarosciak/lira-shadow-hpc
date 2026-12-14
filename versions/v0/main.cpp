// v0 — sekwencyjny baseline na CPU: modele shadow trenowane jeden po drugim, jeden wątek.
// Punkt odniesienia dla poprawności (krzywa loss/accuracy) i dla speedupu kolejnych wersji.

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
    print_experiment("v0", e, ds);
    std::printf("[v0] wczytanie danych: %.2f s\n", load_timer.seconds());

    const std::vector<int> dims = model_dims(e, ds);
    std::vector<ShadowResult> results(e.n_models);

    CpuTimer train_timer;
    for (int m = 0; m < e.n_models; ++m) {
      TrainConfig cfg = e.train;
      cfg.verbose = cfg.verbose && m == 0;  // krzywą loss pokazujemy tylko dla pierwszego modelu
      results[m] = train_shadow_cpu(ds, split, m, dims, cfg, e.seed);
    }
    print_results("v0", results, 1, train_timer.seconds());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "błąd: %s\n", ex.what());
    return 1;
  }
}
