// T0.2 — CUDA utilities tests: DeviceBuffer (copies, moves), GpuTimer, CUDA_CHECK.

#include <utility>
#include <vector>

#include "check.hpp"
#include "cuda_check.cuh"
#include "device_buffer.cuh"
#include "gpu_timer.cuh"

__global__ void scale(float* x, int n, float factor) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= factor;
}

static void test_roundtrip_and_kernel() {
  const int n = 1 << 20;
  std::vector<float> host(n);
  for (int i = 0; i < n; ++i) host[i] = static_cast<float>(i);

  DeviceBuffer<float> d(n);
  CHECK(d.size() == static_cast<size_t>(n) && d.bytes() == n * sizeof(float));
  d.copy_from_host(host.data());

  GpuTimer timer;
  timer.start();
  scale<<<(n + 255) / 256, 256>>>(d.data(), n, 2.0f);
  CUDA_CHECK(cudaGetLastError());
  const float ms = timer.stop_ms();
  CHECK(ms >= 0.0f);

  std::vector<float> back(n);
  d.copy_to_host(back.data());
  for (int i = 0; i < n; ++i) CHECK(back[i] == 2.0f * i);
}

static void test_move() {
  DeviceBuffer<int> a(16);
  int* raw = a.data();
  DeviceBuffer<int> b(std::move(a));
  CHECK(b.data() == raw && b.size() == 16);
  CHECK(a.data() == nullptr && a.size() == 0);  // NOLINT: intentionally checking post-move state

  DeviceBuffer<int> c(4);
  c = std::move(b);
  CHECK(c.data() == raw && c.size() == 16);
}

int main() {
  test_roundtrip_and_kernel();
  test_move();
  return finish_tests("test_cuda_common");
}
