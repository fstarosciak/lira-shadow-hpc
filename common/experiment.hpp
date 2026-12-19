#pragma once
// Shared configuration and reporting for all versions (v0..vN), so that each version
// differs only in what actually changes (the computation method), not in argument parsing.

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "args.hpp"
#include "dataset.hpp"
#include "mlp_cpu.hpp"

struct Experiment {
  std::string data_path;
  int n_models = 0;
  int pool_size = 0;  // each model trains on half of the pool
  int test_size = 0;
  std::vector<int> hidden;  // hidden layer widths, e.g. {256} or {512,256}
  TrainConfig train;
  uint64_t seed = 0;
};

inline Experiment parse_experiment(const Args& args, std::initializer_list<const char*> extra = {}) {
  args.reject_unknown({"data", "models", "pool", "test", "hidden", "epochs", "batch", "lr",
                       "verbose", "eval", "dp", "noise", "clip", "seed"},
                      extra);
  Experiment e;
  e.data_path = args.get("data", "data/dataset_purchase");
  e.n_models = args.get_int("models", 4);
  e.pool_size = args.get_int("pool", 20000);
  e.test_size = args.get_int("test", 5000);
  e.hidden = args.get_int_list("hidden", "256");
  e.train.epochs = args.get_int("epochs", 30);
  e.train.batch = args.get_int("batch", 128);
  e.train.lr = args.get_float("lr", 0.05f);
  e.train.verbose = args.get_int("verbose", 0) != 0;
  e.train.evaluate = args.get_int("eval", 1) != 0;
  e.train.dp = args.get_int("dp", 0) != 0;
  e.train.noise_multiplier = args.get_float("noise", 1.0f);
  e.train.clip_norm = args.get_float("clip", 1.0f);
  e.seed = static_cast<uint64_t>(args.get_int("seed", 42));

  // Validation here, not in the loop: an exception thrown inside `omp parallel` terminates
  // the program (std::terminate), so bad parameters must be caught before the parallel region.
  bool ok = e.n_models > 0 && e.pool_size >= 2 && e.test_size > 0 && e.train.epochs >= 0 &&
            e.train.batch > 0 && e.train.lr > 0.0f && !e.hidden.empty() &&
            (!e.train.dp || (e.train.epochs > 0 && e.train.noise_multiplier >= 0.0f &&
                             e.train.clip_norm > 0.0f));
  for (int h : e.hidden) ok = ok && h > 0;
  if (!ok) throw std::invalid_argument("invalid experiment parameters");
  return e;
}

// {n_features, hidden..., n_classes}
inline std::vector<int> model_dims(const Experiment& e, const Dataset& ds) {
  std::vector<int> dims{ds.n_features};
  dims.insert(dims.end(), e.hidden.begin(), e.hidden.end());
  dims.push_back(ds.n_classes);
  return dims;
}

inline void print_experiment(const char* version, const Experiment& e, const Dataset& ds) {
  std::printf("[%s] data=%s (n=%d, features=%d, classes=%d)\n", version, e.data_path.c_str(),
              ds.n, ds.n_features, ds.n_classes);
  std::printf("[%s] models=%d pool=%d test=%d dims=", version, e.n_models, e.pool_size,
              e.test_size);
  for (int d : model_dims(e, ds)) std::printf("%d ", d);
  std::printf("epochs=%d batch=%d lr=%g seed=%llu eval=%d dp=%d\n", e.train.epochs, e.train.batch,
              e.train.lr, static_cast<unsigned long long>(e.seed), static_cast<int>(e.train.evaluate),
              static_cast<int>(e.train.dp));
}

// The last `RESULT,...` line is for scripts in bench/ (easy to extract with grep).
inline void print_results(const char* version, const std::vector<ShadowResult>& results,
                          int threads, double train_seconds) {
  for (size_t m = 0; m < results.size(); ++m) {
    const ShadowResult& r = results[m];
    std::printf("model %3zu  loss %.4f  train_acc %.4f  test_acc %.4f\n", m, r.loss, r.train_acc,
                r.test_acc);
  }
  std::printf("[%s] training: %.2f s (%.2f s / model)\n", version, train_seconds,
              train_seconds / results.size());
  std::printf("RESULT,%s,%zu,%d,%.6f\n", version, results.size(), threads, train_seconds);
}
