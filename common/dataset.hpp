#pragma once
// Purchase-100: 197 324 próbek, 600 cech binarnych, 100 klas.
// Cechy trzymamy jako uint8 (0/1), a na float zamieniamy dopiero przy składaniu batcha:
// cały zbiór jako float to ~470 MB, a jako uint8 ~118 MB.

#include <cstdint>
#include <string>
#include <vector>

struct Dataset {
  int n = 0;           // liczba próbek
  int n_features = 0;  // 600
  int n_classes = 0;   // 100
  std::vector<uint8_t> x;  // [n x n_features], row-major, wartości 0/1
  std::vector<int32_t> y;  // [n], etykiety 0..n_classes-1
};

// Parsuje oryginalny CSV ("etykieta 1..100, 600 cech"). Wolne (~kilka s), robimy to raz.
Dataset load_purchase100_csv(const std::string& csv_path);

// Binarny cache: nagłówek + surowe tablice. Wczytanie < 1 s.
void save_cache(const Dataset& ds, const std::string& cache_path);
Dataset load_cache(const std::string& cache_path);

// Używa cache `<csv_path>.bin`, a jeśli go nie ma — parsuje CSV i tworzy cache.
// Po zmianie pliku CSV trzeba ręcznie usunąć .bin.
Dataset load_purchase100(const std::string& csv_path);

// Kopiuje próbki o indeksach idx[0..B) do bufora batcha (cechy jako float).
void gather_batch(const Dataset& ds, const int* idx, int batch, float* x_out, int32_t* y_out);

// Podział pod LiRA (Carlini i in. 2022):
//  - pool: próbki-kandydaci; każdy model shadow trenuje na losowej połowie puli,
//    więc dla każdej próbki mamy modele, które ją widziały (IN) i które nie (OUT),
//  - test: próbki, których nie widzi żaden model — do mierzenia accuracy.
struct Split {
  std::vector<int> pool;
  std::vector<int> test;
};
Split make_split(int n, int pool_size, int test_size, uint64_t seed);

// Indeksy (w Dataset) próbek treningowych modelu `model_id`: losowa połowa puli.
// Deterministyczne — atak LiRA odtworzy przynależność z samego (seed, model_id).
std::vector<int> member_indices(const std::vector<int>& pool, int model_id, uint64_t seed);
