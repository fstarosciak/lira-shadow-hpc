#pragma once
// GPU arena allocator: ONE big cudaMalloc at startup, then a bump-pointer
// with 256 B alignment (alignment required by float4 and modern kernels).
// reset() returns to the beginning — ideal for an epoch: workspace buffers live only within an epoch.
// Rule: no cudaMalloc/cudaFree in the training loop.

#include <cstddef>

#include "../cuda_check.cuh"

class Arena {
 public:
  explicit Arena(size_t bytes) : capacity_(bytes) {
    if (capacity_ > 0) CUDA_CHECK(cudaMalloc(&base_, capacity_));
  }
  ~Arena() { cudaFree(base_); }  // the destructor must not throw
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  // Returns a device pointer or fails when it does not fit (we enforce the budget ourselves).
  void* allocate(size_t bytes) {
    const size_t aligned = (used_ + 255) & ~size_t(255);  // 256 B alignment
    if (aligned + bytes > capacity_) {
      std::fprintf(stderr, "Arena: out of space (requested %zu, free %zu)\n", bytes,
                   capacity_ - aligned);
      std::exit(EXIT_FAILURE);
    }
    void* p = base_ + aligned;
    used_ = aligned + bytes;
    return p;
  }

  template <typename T>
  T* alloc(size_t count) {
    return static_cast<T*>(allocate(count * sizeof(T)));
  }

  void reset() { used_ = 0; }
  size_t used() const { return used_; }
  size_t capacity() const { return capacity_; }
  char* base() const { return base_; }

 private:
  char* base_ = nullptr;
  size_t capacity_ = 0;
  size_t used_ = 0;
};
