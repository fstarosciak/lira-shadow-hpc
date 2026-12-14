#include "dataset.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>

#include "rng.hpp"

namespace {

// Nagłówek pliku cache. magic chroni przed wczytaniem przypadkowego pliku.
struct CacheHeader {
  char magic[8];
  int32_t n;
  int32_t n_features;
  int32_t n_classes;
};
constexpr char kMagic[8] = "P100v1";

// Parsuje "63,0,1,0,..." do `row`. Ręcznie (strtol), bo stringstream jest kilka razy wolniejszy.
void parse_csv_ints(const std::string& line, std::vector<int>& row) {
  row.clear();
  const char* p = line.c_str();
  while (true) {
    char* end = nullptr;
    const long value = std::strtol(p, &end, 10);
    if (end == p) throw std::runtime_error("niepoprawny wiersz CSV: " + line.substr(0, 40));
    row.push_back(static_cast<int>(value));
    p = end;
    if (*p == ',') {
      ++p;
    } else if (*p == '\0' || *p == '\r') {  // \r: plik z końcami linii Windows
      return;
    } else {
      throw std::runtime_error("nieoczekiwany znak w CSV: " + line.substr(0, 40));
    }
  }
}

}  // namespace

Dataset load_purchase100_csv(const std::string& csv_path) {
  std::ifstream in(csv_path);
  if (!in) throw std::runtime_error("nie mogę otworzyć " + csv_path);

  Dataset ds;
  std::string line;
  std::vector<int> row;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    parse_csv_ints(line, row);
    const int n_features = static_cast<int>(row.size()) - 1;
    if (ds.n == 0) ds.n_features = n_features;
    if (n_features != ds.n_features || n_features <= 0) {
      throw std::runtime_error("różna liczba kolumn w wierszu " + std::to_string(ds.n + 1));
    }
    // W pliku etykiety są 1..100, u nas 0..99 (indeks wyjścia sieci).
    ds.y.push_back(row[0] - 1);
    for (int j = 1; j <= n_features; ++j) {
      if (row[j] != 0 && row[j] != 1) throw std::runtime_error("cecha nie jest binarna");
      ds.x.push_back(static_cast<uint8_t>(row[j]));
    }
    ++ds.n;
  }
  if (ds.n == 0) throw std::runtime_error("pusty plik " + csv_path);

  const auto [min_it, max_it] = std::minmax_element(ds.y.begin(), ds.y.end());
  if (*min_it < 0) throw std::runtime_error("etykieta < 1 w pliku CSV");
  ds.n_classes = *max_it + 1;
  return ds;
}

void save_cache(const Dataset& ds, const std::string& cache_path) {
  std::ofstream out(cache_path, std::ios::binary);
  if (!out) throw std::runtime_error("nie mogę zapisać " + cache_path);
  CacheHeader h{};
  std::memcpy(h.magic, kMagic, sizeof(kMagic));
  h.n = ds.n;
  h.n_features = ds.n_features;
  h.n_classes = ds.n_classes;
  out.write(reinterpret_cast<const char*>(&h), sizeof(h));
  out.write(reinterpret_cast<const char*>(ds.x.data()), static_cast<std::streamsize>(ds.x.size()));
  out.write(reinterpret_cast<const char*>(ds.y.data()),
            static_cast<std::streamsize>(ds.y.size() * sizeof(int32_t)));
  if (!out) throw std::runtime_error("błąd zapisu " + cache_path);
}

Dataset load_cache(const std::string& cache_path) {
  std::ifstream in(cache_path, std::ios::binary);
  if (!in) throw std::runtime_error("nie mogę otworzyć " + cache_path);
  CacheHeader h{};
  in.read(reinterpret_cast<char*>(&h), sizeof(h));
  if (!in || std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0 || h.n <= 0 ||
      h.n_features <= 0 || h.n_classes <= 0) {
    throw std::runtime_error("niepoprawny plik cache " + cache_path);
  }
  Dataset ds;
  ds.n = h.n;
  ds.n_features = h.n_features;
  ds.n_classes = h.n_classes;
  ds.x.resize(static_cast<size_t>(ds.n) * ds.n_features);
  ds.y.resize(ds.n);
  in.read(reinterpret_cast<char*>(ds.x.data()), static_cast<std::streamsize>(ds.x.size()));
  in.read(reinterpret_cast<char*>(ds.y.data()),
          static_cast<std::streamsize>(ds.y.size() * sizeof(int32_t)));
  if (!in) throw std::runtime_error("ucięty plik cache " + cache_path);
  return ds;
}

Dataset load_purchase100(const std::string& csv_path) {
  const std::string cache_path = csv_path + ".bin";
  if (std::filesystem::exists(cache_path)) return load_cache(cache_path);
  Dataset ds = load_purchase100_csv(csv_path);
  save_cache(ds, cache_path);
  return ds;
}

void gather_batch(const Dataset& ds, const int* idx, int batch, float* x_out, int32_t* y_out) {
  const size_t f = ds.n_features;
  for (int i = 0; i < batch; ++i) {
    const uint8_t* src = ds.x.data() + static_cast<size_t>(idx[i]) * f;
    float* dst = x_out + static_cast<size_t>(i) * f;
    for (size_t j = 0; j < f; ++j) dst[j] = src[j];
    y_out[i] = ds.y[idx[i]];
  }
}

Split make_split(int n, int pool_size, int test_size, uint64_t seed) {
  if (pool_size <= 0 || test_size <= 0 || pool_size + test_size > n) {
    throw std::runtime_error("pool + test musi być w zakresie 1.." + std::to_string(n));
  }
  std::vector<int> all(n);
  std::iota(all.begin(), all.end(), 0);
  auto rng = make_rng(seed, RngPurpose::kSplit, 0);
  std::shuffle(all.begin(), all.end(), rng);

  Split split;
  split.pool.assign(all.begin(), all.begin() + pool_size);
  split.test.assign(all.begin() + pool_size, all.begin() + pool_size + test_size);
  return split;
}

std::vector<int> member_indices(const std::vector<int>& pool, int model_id, uint64_t seed) {
  std::vector<int> members = pool;
  auto rng = make_rng(seed, RngPurpose::kMembership, static_cast<uint32_t>(model_id));
  std::shuffle(members.begin(), members.end(), rng);
  members.resize(pool.size() / 2);
  return members;
}
