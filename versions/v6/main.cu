// v6 — system: some models on GPU (pinned + 2 streams + double buffering, H2D overlap
// with compute), some on CPU (OpenMP) — both resources compute SIMULTANEOUSLY (course requirement).
// `--gpu-models K` = how many models go to GPU, the rest to CPU. `--lira 1` = leave-one-out
// LiRA (AUC, TPR@0.1%FPR) on `--probe N` pool samples; requires all models on GPU,
// because scoring needs each model's weights. `--streams 0` disables the H2D/compute pipeline.
// Training results as in v0..v5.

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <numeric>
#include <stdexcept>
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

constexpr double kPi = 3.14159265358979323846;

double log_gaussian_pdf(double x, double mean, double variance) {
  return -0.5 * std::log(2.0 * kPi * variance) -
         (x - mean) * (x - mean) / (2.0 * variance);
}

void fit_gaussian(const std::vector<double>& values, double& mean, double& variance) {
  mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  variance = 0.0;
  for (double v : values) variance += (v - mean) * (v - mean);
  variance /= values.size();
  // With a small number of shadow models the variance can come out zero; the floor prevents inf/NaN.
  variance = std::max(variance, 1e-6);
}

// Online LiRA in the leave-one-out variant over shadow models. For a target (model, sample)
// we build the IN/OUT distributions exclusively from the REMAINING models, and the score is
// the log-likelihood ratio of the true-class logit. The label is the sample's membership in the target.
void lira_score(const Dataset& ds, const Split& split, const std::vector<int>& dims,
                const std::vector<float>& params, int n_models, int batch, uint64_t seed,
                int n_probe) {
  if (n_models < 4) throw std::invalid_argument("LiRA leave-one-out requires at least 4 models");
  if (n_probe <= 0) throw std::invalid_argument("probe must be > 0");
  const size_t pstride = [&] {
    size_t s = 0;
    for (size_t l = 0; l + 1 < dims.size(); ++l) s += (size_t)dims[l] * dims[l + 1] + dims[l + 1];
    return s;
  }();
  if (params.size() != static_cast<size_t>(n_models) * pstride)
    throw std::invalid_argument("LiRA: model weight size mismatch");

  std::vector<Mlp> models;
  models.reserve(n_models);
  std::vector<std::vector<int>> members(n_models);  // sorted — for binary_search
  for (int m = 0; m < n_models; ++m) {
    members[m] = member_indices(split.pool, m, seed);
    std::sort(members[m].begin(), members[m].end());
    models.emplace_back(dims);
    std::copy(params.begin() + (size_t)m * pstride, params.begin() + (size_t)(m + 1) * pstride,
              models.back().params.begin());
  }

  const int P = std::min(n_probe, static_cast<int>(split.pool.size()));
  std::vector<std::vector<float>> logits(n_models, std::vector<float>(P));
  std::vector<std::vector<uint8_t>> is_member(n_models, std::vector<uint8_t>(P));
  Workspace ws(models[0], batch);
  for (int p = 0; p < P; ++p) {
    const int idx = split.pool[p];
    gather_batch(ds, &idx, 1, ws.act[0].data(), ws.labels.data());
    for (int m = 0; m < n_models; ++m) {
      is_member[m][p] = std::binary_search(members[m].begin(), members[m].end(), idx) ? 1 : 0;
      forward(models[m], ws, 1);
      logits[m][p] = ws.act.back()[ws.labels[0]];
    }
  }

  std::vector<double> score_in, score_out, in_values, out_values;
  in_values.reserve(n_models);
  out_values.reserve(n_models);
  for (int target = 0; target < n_models; ++target) {
    for (int p = 0; p < P; ++p) {
      in_values.clear();
      out_values.clear();
      for (int k = 0; k < n_models; ++k) {
        if (k == target) continue;  // leave-one-out: target does not build its own distributions
        if (is_member[k][p])
          in_values.push_back(logits[k][p]);
        else
          out_values.push_back(logits[k][p]);
      }
      // With a small number of models we allow a single observation; fit_gaussian then applies
      // an explicit variance floor. Empty groups cannot be used for scoring.
      if (in_values.empty() || out_values.empty()) continue;
      double mean_in, var_in, mean_out, var_out;
      fit_gaussian(in_values, mean_in, var_in);
      fit_gaussian(out_values, mean_out, var_out);
      const double target_logit = logits[target][p];
      const double score = log_gaussian_pdf(target_logit, mean_in, var_in) -
                           log_gaussian_pdf(target_logit, mean_out, var_out);
      if (is_member[target][p])
        score_in.push_back(score);
      else
        score_out.push_back(score);
    }
  }
  if (score_in.empty() || score_out.empty())
    throw std::runtime_error("LiRA: too few models/samples to build IN/OUT distributions");

  std::sort(score_in.begin(), score_in.end());
  std::sort(score_out.begin(), score_out.end());
  // Mann–Whitney AUC with correct tie handling (0.5 for a tied pair).
  double auc = 0.0;
  for (double si : score_in) {
    const auto lo = std::lower_bound(score_out.begin(), score_out.end(), si);
    const auto hi = std::upper_bound(score_out.begin(), score_out.end(), si);
    auc += static_cast<double>(lo - score_out.begin()) + 0.5 * static_cast<double>(hi - lo);
  }
  auc /= static_cast<double>(score_in.size()) * score_out.size();
  // TPR@0.1%FPR: the threshold is the 99.9% quantile of OUT sample scores.
  const size_t qindex = std::min(
      score_out.size() - 1,
      static_cast<size_t>(0.999 * static_cast<double>(score_out.size() - 1)));
  const double thr = score_out[qindex];
  const double tpr = static_cast<double>(std::count_if(score_in.begin(), score_in.end(),
                                                       [&](double s) { return s > thr; })) /
                     score_in.size();
  std::printf("[v6] LiRA: probe=%d models=%d in=%zu out=%zu  AUC=%.4f  TPR@0.1%%FPR=%.4f\n", P,
              n_models, score_in.size(), score_out.size(), auc, tpr);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    const Experiment e = parse_experiment(args, {"gpu-models", "lira", "probe", "streams"});
    const int gpu_models = args.get_int("gpu-models", e.n_models);
    const bool lira = args.get_int("lira", 0) != 0;
    const bool use_streams = args.get_int("streams", 1) != 0;
    const int probe = args.get_int("probe", 2000);
    if (gpu_models < 0 || gpu_models > e.n_models)
      throw std::invalid_argument("gpu-models out of range");
    if (probe <= 0) throw std::invalid_argument("probe must be > 0");
    if (lira && gpu_models != e.n_models)
      throw std::invalid_argument("--lira 1 requires all models on GPU (--gpu-models = --models)");
    if (lira && e.n_models < 4)
      throw std::invalid_argument("--lira 1 requires at least 4 models");

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    CpuTimer load_timer;
    const Dataset ds = load_purchase100(e.data_path);
    const Split split = make_split(ds.n, e.pool_size, e.test_size, e.seed);
    print_experiment("v6", e, ds);
    std::printf("[v6] GPU: %s, loading: %.2f s, OpenMP threads: %d, gpu_models=%d cpu_models=%d\n",
                prop.name, load_timer.seconds(), omp_get_max_threads(), gpu_models,
                e.n_models - gpu_models);
    if (e.train.dp) {
      const int train_size = e.pool_size / 2;
      const int accounting_batch = std::min(e.train.batch, train_size);
      const double q = static_cast<double>(accounting_batch) / train_size;
      const long steps = static_cast<long>(e.train.epochs) *
                         ((train_size + accounting_batch - 1) / accounting_batch);
      if (e.train.noise_multiplier == 0.0f) {
        std::printf("[v6] RDP accountant: q=%.4f sigma=0 steps=%ld epsilon=inf (no noise)\n", q,
                    steps);
      } else {
        const double eps = rdp_epsilon(q, e.train.noise_multiplier, steps, 1e-5);
        // Training uses shuffled mini-batches; the Poisson accountant is an approximation.
        std::printf("[v6] RDP accountant: q=%.4f sigma=%.2f steps=%ld epsilon=%.2f "
                    "delta=1e-5 poisson-approx\n",
                    q, e.train.noise_multiplier, steps, eps);
      }
    }

    const std::vector<int> dims = model_dims(e, ds);
    std::vector<ShadowResult> results(e.n_models);
    std::vector<float> gpu_params;
    GpuRunMetrics gpu_metrics;

    std::vector<int> gpu_ids(gpu_models);
    for (int m = 0; m < gpu_models; ++m) gpu_ids[m] = m;

    CpuTimer train_timer;
    // Both resources at once: the GPU section (streams) and the CPU section (OpenMP) start in parallel.
#pragma omp parallel sections
    {
#pragma omp section
      {
        if (gpu_models > 0) {
          auto rg = train_shadow_batched_gpu_ids(ds, split, gpu_ids, dims, e.train, e.seed,
                                                 GemmImpl::kTiledVec, use_streams,
                                                 lira ? &gpu_params : nullptr, &gpu_metrics);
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
    if (gpu_models > 0) print_gpu_metrics("v6", gpu_metrics);
    print_results("v6", results, omp_get_max_threads(), train_timer.seconds());

    if (lira)
      lira_score(ds, split, dims, gpu_params, gpu_models, e.train.batch, e.seed, probe);
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
