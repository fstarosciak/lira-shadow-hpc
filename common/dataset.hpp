#pragma once
// Purchase-100: 197,324 samples, 600 binary features, 100 classes.
// Features are stored as uint8 (0/1) and converted to float only when assembling a batch:
// the whole dataset as float is ~470 MB, as uint8 ~118 MB.

#include <cstdint>
#include <string>
#include <vector>

struct Dataset {
  int n = 0;           // number of samples
  int n_features = 0;  // 600
  int n_classes = 0;   // 100
  std::vector<uint8_t> x;  // [n x n_features], row-major, values 0/1
  std::vector<int32_t> y;  // [n], labels 0..n_classes-1
};

// Parses the original CSV ("label 1..100, 600 features"). Slow (~a few s), we do it once.
Dataset load_purchase100_csv(const std::string& csv_path);

// Binary cache: header + raw arrays. Load < 1 s.
void save_cache(const Dataset& ds, const std::string& cache_path);
Dataset load_cache(const std::string& cache_path);

// Uses the cache `<csv_path>.bin`; if it does not exist — parses the CSV and creates the cache.
// After changing the CSV file, the .bin must be deleted manually.
Dataset load_purchase100(const std::string& csv_path);

// Copies samples with indices idx[0..B) into the batch buffer (features as float).
void gather_batch(const Dataset& ds, const int* idx, int batch, float* x_out, int32_t* y_out);

// Split for LiRA (Carlini et al. 2022):
//  - pool: candidate samples; each shadow model trains on a random half of the pool,
//    so for every sample we have models that saw it (IN) and models that did not (OUT),
//  - test: samples no model sees — used to measure accuracy.
struct Split {
  std::vector<int> pool;
  std::vector<int> test;
};
Split make_split(int n, int pool_size, int test_size, uint64_t seed);

// Indices (in Dataset) of the training samples of model `model_id`: a random half of the pool.
// Deterministic — the LiRA attack will reproduce membership from (seed, model_id) alone.
std::vector<int> member_indices(const std::vector<int>& pool, int model_id, uint64_t seed);
