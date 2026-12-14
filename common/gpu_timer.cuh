#pragma once
// Pomiar czasu na GPU przez cudaEvent. Zegar CPU nie nadaje się do mierzenia kerneli,
// bo launch jest asynchroniczny — CPU wraca od razu, a kernel liczy się dalej.
// Eventy są rejestrowane w strumieniu GPU, więc mierzą faktyczny czas wykonania na urządzeniu.

#include "cuda_check.cuh"

class GpuTimer {
 public:
  GpuTimer() {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
  }
  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }
  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

  void start(cudaStream_t stream = nullptr) { CUDA_CHECK(cudaEventRecord(start_, stream)); }

  // Czeka na zakończenie pracy do eventu stop i zwraca czas w milisekundach.
  float stop_ms(cudaStream_t stream = nullptr) {
    CUDA_CHECK(cudaEventRecord(stop_, stream));
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
};
