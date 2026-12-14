// v1 — OpenMP: wiele modeli shadow trenowanych równolegle, jeden model na wątek.
// Jedyna zmiana względem v0 to `#pragma omp parallel for` nad pętlą modeli.
//
// Dlaczego zrównoleglamy po modelach, a nie wewnątrz GEMM:
//  - modele są całkowicie niezależne (osobne wagi, osobne bufory) → zero synchronizacji,
//  - macierze MLP są małe (128x600x256), więc dzielenie jednego GEMM na wątki dałoby duży
//    narzut względem pracy; przy setkach modeli równoległość "z zewnątrz" jest naturalna.
// Wyniki są identyczne jak w v0 (RNG per model), niezależnie od liczby wątków.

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
    std::printf("[v1] wczytanie danych: %.2f s, wątki OpenMP: %d\n", load_timer.seconds(),
                omp_get_max_threads());

    const std::vector<int> dims = model_dims(e, ds);
    std::vector<ShadowResult> results(e.n_models);

    CpuTimer train_timer;
    // schedule(dynamic): wolny wątek bierze następny model — wyrównuje obciążenie, gdy liczba
    // modeli nie dzieli się równo przez liczbę wątków. Narzut znikomy (1 model = sekundy pracy).
    // `ds` i `split` są tylko czytane, każdy wątek pisze do własnego results[m] → brak wyścigów.
#pragma omp parallel for schedule(dynamic)
    for (int m = 0; m < e.n_models; ++m) {
      TrainConfig cfg = e.train;
      cfg.verbose = false;  // printf z wielu wątków by się przeplatał
      results[m] = train_shadow_cpu(ds, split, m, dims, cfg, e.seed);
    }
    print_results("v1", results, omp_get_max_threads(), train_timer.seconds());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "błąd: %s\n", ex.what());
    return 1;
  }
}
