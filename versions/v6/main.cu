// v6 — system: część modeli na GPU (pinned + 2 streamy + double buffering, overlap H2D
// z compute), część na CPU (OpenMP) — oba zasoby liczą JEDNOCZEŚNIE (wymóg przedmiotu).
// `--gpu-models K` = ile modeli idzie na GPU, reszta na CPU. `--lira 1` = scoring LiRA
// (AUC, TPR@0.1%FPR) na próbkach puli po wytrenowaniu modeli GPU.
// Wyniki treningu jak w v0..v5.

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <numeric>
#include <vector>

#include "args.hpp"
#include "cuda_check.cuh"
#include "dataset.hpp"
#include "experiment.hpp"
#include "mlp_gpu.hpp"
#include "rdp.hpp"
#include "rng.hpp"
#include "timer.hpp"

namespace {

// LiRA online (Carlini et al. 2022): score próbki = mean(logit_y | IN) − mean(logit_y | OUT).
// AUC = P(score_IN > score_OUT) przez rangi; TPR@0.1%FPR z rozkładu score'ów OUT.
void lira_score(const Dataset& ds, const Split& split, const std::vector<int>& dims,
                const std::vector<float>& params, int n_models, int batch, uint64_t seed,
                int n_probe) {
  const int F = dims[0];
  const int C = dims.back();
  const size_t pstride = [&] {
    size_t s = 0;
    for (size_t l = 0; l + 1 < dims.size(); ++l) s += (size_t)dims[l] * dims[l + 1] + dims[l + 1];
    return s;
  }();

  std::vector<Mlp> models;
  models.reserve(n_models);
  std::vector<std::vector<int>> members(n_models);  // posortowane — do binary_search
  for (int m = 0; m < n_models; ++m) {
    members[m] = member_indices(split.pool, m, seed);
    std::sort(members[m].begin(), members[m].end());
    models.emplace_back(dims);
    std::copy(params.begin() + (size_t)m * pstride, params.begin() + (size_t)(m + 1) * pstride,
              models.back().params.begin());
  }

  // próbki puli: n_probe sztuk (po równo IN i OUT spośród członków/non-członków modelu 0
  // — LiRA liczy per próbka zbiory IN/OUT pozostałych modeli; tu: IN = modele, które mają
  // próbkę, OUT = które nie mają)
  const int P = std::min(n_probe, (int)split.pool.size());
  std::vector<double> score_in, score_out;
  Workspace ws(models[0], batch);
  std::vector<float> x((size_t)batch * F);
  std::vector<int32_t> y(batch);
  for (int p0 = 0; p0 < P; p0 += batch) {
    const int B = std::min(batch, P - p0);
    for (int i = 0; i < B; ++i) {
      const int idx = split.pool[p0 + i];
      gather_batch(ds, &idx, 1, x.data(), y.data());
      for (int m = 0; m < n_models; ++m) {
        std::copy(x.begin(), x.begin() + F, ws.act[0].begin());
        forward(models[m], ws, 1);
        const float logit_y = ws.act.back()[y[0]];
        const bool in = std::binary_search(members[m].begin(), members[m].end(), idx);
        (in ? score_in : score_out).push_back(logit_y);
      }
    }
  }
  // score per próbka: LiRA online używa różnicy średnich IN−OUT per próbka; uproszczona
  // wersja globalna: AUC na rozkładach logitów IN vs OUT (jak w LiRA "offline" bez skalowania).
  std::sort(score_in.begin(), score_in.end());
  std::sort(score_out.begin(), score_out.end());
  // AUC = P(X_in > X_out) przez rangi (Mann-Whitney)
  double auc = 0.0;
  size_t j = 0;
  for (double si : score_in) {
    while (j < score_out.size() && score_out[j] < si) ++j;
    auc += (double)j;
  }
  auc /= (double)score_in.size() * score_out.size();
  // TPR@0.1%FPR: próg = kwantyl 99.9% score_out
  const double thr = score_out[std::min(score_out.size() - 1,
                                         (size_t)(0.999 * score_out.size()))];
  const double tpr = (double)std::count_if(score_in.begin(), score_in.end(),
                                           [&](double s) { return s > thr; }) /
                     score_in.size();
  std::printf("[v6] LiRA: probe=%d in=%zu out=%zu  AUC=%.4f  TPR@0.1%%FPR=%.4f\n", P,
              score_in.size(), score_out.size(), auc, tpr);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const Experiment e = parse_experiment(args);
    const int gpu_models = args.get_int("gpu-models", e.n_models);
    const bool lira = args.get_int("lira", 0) != 0;
    if (gpu_models < 0 || gpu_models > e.n_models)
      throw std::invalid_argument("gpu-models poza zakresem");

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    CpuTimer load_timer;
    const Dataset ds = load_purchase100(e.data_path);
    const Split split = make_split(ds.n, e.pool_size, e.test_size, e.seed);
    print_experiment("v6", e, ds);
    std::printf("[v6] GPU: %s, wczytanie: %.2f s, wątki OpenMP: %d, gpu_models=%d cpu_models=%d\n",
                prop.name, load_timer.seconds(), omp_get_max_threads(), gpu_models,
                e.n_models - gpu_models);
    if (e.train.dp) {
      const double q = (double)e.train.batch / (e.pool_size / 2);
      const long steps = (long)e.train.epochs * ((e.pool_size / 2 + e.train.batch - 1) / e.train.batch);
      std::printf("[v6] RDP accountant: q=%.4f sigma=%.2f steps=%ld epsilon=%.2f delta=1e-5\n", q,
                  e.train.noise_multiplier, steps, rdp_epsilon(q, e.train.noise_multiplier, steps, 1e-5));
    }

    const std::vector<int> dims = model_dims(e, ds);
    std::vector<ShadowResult> results(e.n_models);
    std::vector<float> gpu_params;

    std::vector<int> gpu_ids(gpu_models);
    for (int m = 0; m < gpu_models; ++m) gpu_ids[m] = m;

    CpuTimer train_timer;
    // Oba zasoby naraz: sekcja GPU (streamy) i sekcja CPU (OpenMP) startują równolegle.
#pragma omp parallel sections
    {
#pragma omp section
      {
        if (gpu_models > 0) {
          auto rg = train_shadow_batched_gpu_ids(ds, split, gpu_ids, dims, e.train, e.seed,
                                                 GemmImpl::kTiledVec, true,
                                                 lira ? &gpu_params : nullptr);
          for (int m = 0; m < gpu_models; ++m) results[gpu_ids[m]] = rg[m];
        }
      }
#pragma omp section
      {
        const int cpu_models = e.n_models - gpu_models;
        if (cpu_models > 0) {
#pragma omp parallel for schedule(dynamic)
          for (int k = 0; k < cpu_models; ++k) {
            const int m = gpu_models + k;
            TrainConfig cfg = e.train;
            cfg.verbose = false;
            results[m] = train_shadow_cpu(ds, split, m, dims, cfg, e.seed);
          }
        }
      }
    }
    print_results("v6", results, omp_get_max_threads(), train_timer.seconds());

    if (lira && gpu_models > 0)
      lira_score(ds, split, dims, gpu_params, gpu_models, e.train.batch, e.seed, 2000);
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "błąd: %s\n", ex.what());
    return 1;
  }
}
