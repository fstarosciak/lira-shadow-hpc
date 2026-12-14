// T0.1 — sprawdzenie środowiska na PC: GPU widoczne, kernel się wykonuje, OpenMP widzi rdzenie.

#include <omp.h>

#include <cstdio>
#include <vector>

#include "cuda_check.cuh"
#include "device_buffer.cuh"

__global__ void write_thread_ids(int* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = i;
}

int main() {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("GPU: %s, sm_%d%d, %.1f GiB VRAM, %d SM (urządzeń: %d)\n", prop.name, prop.major,
              prop.minor, prop.totalGlobalMem / double(1 << 30), prop.multiProcessorCount,
              device_count);
  if (prop.major * 10 + prop.minor != 61) {
    std::printf("UWAGA: build jest pod sm_61 (GTX 1070), a to GPU ma inną architekturę\n");
  }

  // Uruchamiamy prawdziwy kernel i sprawdzamy wynik — sama nazwa GPU nie dowodzi,
  // że kod skompilowany pod sm_61 faktycznie się wykonuje.
  const int n = 1000;
  DeviceBuffer<int> d_out(n);
  write_thread_ids<<<(n + 255) / 256, 256>>>(d_out.data(), n);
  CUDA_CHECK(cudaGetLastError());
  std::vector<int> out(n);
  d_out.copy_to_host(out.data());
  bool ok = true;
  for (int i = 0; i < n; ++i) ok = ok && out[i] == i;
  std::printf("Kernel: %s\n", ok ? "OK" : "BŁĄD");

  std::printf("OpenMP: %d wątków\n", omp_get_max_threads());
  return ok ? 0 : 1;
}
