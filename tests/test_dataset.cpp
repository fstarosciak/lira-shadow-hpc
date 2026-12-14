// Testy loadera Purchase-100 na małym sztucznym pliku (nie wymagają pobrania danych).

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <vector>

#include "check.hpp"
#include "dataset.hpp"

namespace fs = std::filesystem;

static void test_csv_and_cache() {
  const fs::path csv = fs::temp_directory_path() / "p100_test.csv";
  {
    std::ofstream out(csv);
    out << "1,0,1,1,0\n"
        << "3,1,1,0,0\r\n"  // koniec linii z Windows też ma działać
        << "2,0,0,0,1\n";
  }
  const Dataset ds = load_purchase100_csv(csv.string());
  CHECK(ds.n == 3);
  CHECK(ds.n_features == 4);
  CHECK(ds.n_classes == 3);
  CHECK((ds.y == std::vector<int32_t>{0, 2, 1}));  // etykiety przesunięte 1..3 → 0..2
  CHECK((ds.x == std::vector<uint8_t>{0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1}));

  const fs::path cache = fs::temp_directory_path() / "p100_test.bin";
  save_cache(ds, cache.string());
  const Dataset back = load_cache(cache.string());
  CHECK(back.n == ds.n && back.n_features == ds.n_features && back.n_classes == ds.n_classes);
  CHECK(back.x == ds.x && back.y == ds.y);

  int32_t y[2];
  float x[8];
  const int idx[2] = {2, 0};
  gather_batch(ds, idx, 2, x, y);
  CHECK(y[0] == 1 && y[1] == 0);
  CHECK(x[3] == 1.0f && x[4] == 0.0f && x[5] == 1.0f);

  fs::remove(csv);
  fs::remove(cache);
}

static void test_split_and_membership() {
  const Split s = make_split(1000, 400, 100, 42);
  CHECK(s.pool.size() == 400 && s.test.size() == 100);
  std::set<int> pool(s.pool.begin(), s.pool.end());
  CHECK(pool.size() == 400);  // bez duplikatów
  for (int t : s.test) CHECK(pool.count(t) == 0);  // test rozłączny z pulą

  const std::vector<int> m0 = member_indices(s.pool, 0, 42);
  const std::vector<int> m1 = member_indices(s.pool, 1, 42);
  CHECK(m0.size() == 200);
  for (int i : m0) CHECK(pool.count(i) == 1);
  CHECK(m0 == member_indices(s.pool, 0, 42));  // deterministyczne
  CHECK(m0 != m1);                             // różne modele → różne podzbiory
}

int main() {
  test_csv_and_cache();
  test_split_and_membership();
  return finish_tests("test_dataset");
}
