// Test arena allocatora na GPU: wyrównanie 256 B, reset, zachodzenie alokacji.

#include <cstdint>

#include "check.hpp"
#include "../common/memory/arena.cuh"
#include "../common/cuda_check.cuh"

__global__ void write_pattern(float* p, int n, float v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}

int main() {
  Arena arena(1 << 20);  // 1 MB
  CHECK(arena.capacity() == (1 << 20));
  CHECK(arena.used() == 0);

  float* a = arena.alloc<float>(100);
  float* b = arena.alloc<float>(3);
  // wyrównanie 256 B: różnica adresów musi być wielokrotnością 256
  CHECK((reinterpret_cast<uintptr_t>(b) - reinterpret_cast<uintptr_t>(a)) % 256 == 0);
  CHECK(arena.used() >= 100 * sizeof(float) + 3 * sizeof(float));

  write_pattern<<<1, 128>>>(a, 100, 7.0f);
  write_pattern<<<1, 128>>>(b, 3, 9.0f);
  CUDA_CHECK(cudaGetLastError());
  float ha[100], hb[3];
  CUDA_CHECK(cudaMemcpy(ha, a, sizeof(ha), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hb, b, sizeof(hb), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 100; ++i) CHECK(ha[i] == 7.0f);
  for (int i = 0; i < 3; ++i) CHECK(hb[i] == 9.0f);

  arena.reset();
  CHECK(arena.used() == 0);
  float* c = arena.alloc<float>(10);
  CHECK(c == a);  // po resecie pierwsza alokacja wraca na ten sam adres

  // Przepełnienie: więcej niż pojemność musi zakończyć program — testujemy tylko
  // że małe alokacje mieszczą się, duża wychodzi poza zakres ręcznie:
  Arena small(512);
  small.alloc<float>(128);  // 512 B — jeszcze OK
  CHECK(small.used() == 512);
  return finish_tests("test_cuda_memory");
}
