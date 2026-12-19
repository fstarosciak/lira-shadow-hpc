// T0.1 — environment check on PC: GPU visible, kernel executes, OpenMP sees the cores.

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
  std::printf("GPU: %s, sm_%d%d, %.1f GiB VRAM, %d SM (devices: %d)\n", prop.name, prop.major,
              prop.minor, prop.totalGlobalMem / double(1 << 30), prop.multiProcessorCount,
              device_count);
  if (prop.major * 10 + prop.minor != 61) {
    std::printf("WARNING: build is for sm_61 (GTX 1070), but this GPU has a different architecture\n");
  }

  // We run a real kernel and check the result — the GPU name alone does not prove
  // that code compiled for sm_61 actually executes.
  const int n = 1000;
  DeviceBuffer<int> d_out(n);
  write_thread_ids<<<(n + 255) / 256, 256>>>(d_out.data(), n);
  CUDA_CHECK(cudaGetLastError());
  std::vector<int> out(n);
  d_out.copy_to_host(out.data());
  bool ok = true;
  for (int i = 0; i < n; ++i) ok = ok && out[i] == i;
  std::printf("Kernel: %s\n", ok ? "OK" : "ERROR");

  std::printf("OpenMP: %d threads\n", omp_get_max_threads());
  return ok ? 0 : 1;
}
