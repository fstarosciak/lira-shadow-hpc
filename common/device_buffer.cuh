#pragma once
// RAII for GPU memory: cudaMalloc in the constructor, cudaFree in the destructor.
// This way there are no leaks on early return/exception, and buffer ownership is explicit
// (it can be moved, not copied — a copy would mean a double cudaFree).
// Buffers are created BEFORE the training loop, never inside it.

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

  // The destructor must not terminate the program or throw, hence no CUDA_CHECK.
  ~DeviceBuffer() { cudaFree(ptr_); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    std::swap(ptr_, other.ptr_);  // the old buffer will be freed by `other`'s destructor
    std::swap(count_, other.count_);
    return *this;
  }

  T* data() { return ptr_; }
  const T* data() const { return ptr_; }
  size_t size() const { return count_; }
  size_t bytes() const { return count_ * sizeof(T); }

  // Synchronous copies — sufficient for now; asynchronous ones (streams) come in v6.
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
