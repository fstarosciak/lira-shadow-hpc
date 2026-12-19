// PCIe microbenchmark: pinned host ↔ device, one transfer per measurement and events on the stream.
// It is not wired into training, so it does not serialize its pipeline or change RESULT.

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "args.hpp"
#include "cuda_check.cuh"

namespace {

void run_direction(const std::string& direction, void* host, void* device, size_t bytes, int reps) {
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr, stop = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  auto copy = [&]() {
    if (direction == "h2d") {
      CUDA_CHECK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream));
    }
  };

  copy();  // warmup: driver and pinned-page initialization outside the measured reps
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (int rep = 1; rep <= reps; ++rep) {
    CUDA_CHECK(cudaEventRecord(start, stream));
    copy();
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    const double seconds = ms / 1000.0;
    if (seconds <= 0.0) throw std::runtime_error("cudaEvent gave a non-positive transfer time");
    std::printf("PCIE,%s,%zu,%d,%.9f,%.6f\n", direction.c_str(), bytes, rep, seconds,
                static_cast<double>(bytes) / seconds / 1e9);
  }

  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv);
    args.reject_unknown({"bytes", "reps", "direction"});
    const int bytes_arg = args.get_int("bytes", 1 << 20);
    const int reps = args.get_int("reps", 10);
    const std::string direction = args.get("direction", "both");
    if (bytes_arg <= 0 || reps <= 0)
      throw std::invalid_argument("bytes and reps must be > 0");
    if (direction != "h2d" && direction != "d2h" && direction != "both")
      throw std::invalid_argument("direction must be h2d, d2h or both");
    const size_t bytes = static_cast<size_t>(bytes_arg);

    void* host = nullptr;
    void* device = nullptr;
    CUDA_CHECK(cudaMallocHost(&host, bytes));
    CUDA_CHECK(cudaMalloc(&device, bytes));
    std::memset(host, 0x5a, bytes);  // we physically touch the pages before the warmup
    CUDA_CHECK(cudaMemset(device, 0, bytes));

    std::printf("PCIE,direction,bytes,rep,time_s,bandwidth_gb_s\n");
    if (direction == "h2d" || direction == "both") run_direction("h2d", host, device, bytes, reps);
    if (direction == "d2h" || direction == "both") run_direction("d2h", host, device, bytes, reps);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFreeHost(host));
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
