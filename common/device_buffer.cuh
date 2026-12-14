#pragma once
// RAII dla pamięci GPU: cudaMalloc w konstruktorze, cudaFree w destruktorze.
// Dzięki temu nie ma wycieków przy wczesnym return/wyjątku, a własność bufora jest jawna
// (można go przenieść, nie można skopiować — kopia oznaczałaby podwójne cudaFree).
// Bufory tworzymy PRZED pętlą treningową, nigdy w niej (zasada z PROJEKT.md).

#include <cstddef>
#include <utility>

#include "cuda_check.cuh"

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(size_t count) : count_(count) {
    if (count_ > 0) CUDA_CHECK(cudaMalloc(&ptr_, bytes()));
  }

  // Destruktor nie może kończyć programu ani rzucać, więc bez CUDA_CHECK.
  ~DeviceBuffer() { cudaFree(ptr_); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    std::swap(ptr_, other.ptr_);  // stary bufor zwolni destruktor `other`
    std::swap(count_, other.count_);
    return *this;
  }

  T* data() { return ptr_; }
  const T* data() const { return ptr_; }
  size_t size() const { return count_; }
  size_t bytes() const { return count_ * sizeof(T); }

  // Kopie synchroniczne — wystarczą na start; asynchroniczne (streamy) dochodzą w v6.
  void copy_from_host(const T* src) {
    CUDA_CHECK(cudaMemcpy(ptr_, src, bytes(), cudaMemcpyHostToDevice));
  }
  void copy_to_host(T* dst) const {
    CUDA_CHECK(cudaMemcpy(dst, ptr_, bytes(), cudaMemcpyDeviceToHost));
  }

 private:
  T* ptr_ = nullptr;
  size_t count_ = 0;
};
