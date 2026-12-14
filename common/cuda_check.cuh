#pragma once
// Każde wywołanie CUDA API przechodzi przez CUDA_CHECK (zasada z PROJEKT.md, sekcja 2).
// Błąd CUDA jest dla nas zawsze fatalny → wypisujemy plik:linia i kończymy program.
// Po uruchomieniu kernela: CUDA_CHECK(cudaGetLastError()) łapie błędy konfiguracji launcha.

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    const cudaError_t err_ = (call);                                           \
    if (err_ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__,  \
                   cudaGetErrorString(err_), #call);                           \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)
