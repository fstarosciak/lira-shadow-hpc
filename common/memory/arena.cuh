#pragma once
// Arena allocator GPU: JEDEN duży cudaMalloc na starcie, potem bump-pointer
// z wyrównaniem do 256 B (alignment wymagany przez float4 i współczesne kernele).
// reset() wraca na początek — idealne na epokę: bufory workspace żyją tylko w epoce.
// Zasada z PROJEKT.md: żadnych cudaMalloc/cudaFree w pętli treningowej.

#include <cstddef>

#include "../cuda_check.cuh"

class Arena {
 public:
  explicit Arena(size_t bytes) : capacity_(bytes) {
    if (capacity_ > 0) CUDA_CHECK(cudaMalloc(&base_, capacity_));
  }
  ~Arena() { cudaFree(base_); }  // destruktor nie może rzucać
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  // Zwraca wskaźnik device lub rzuca, gdy się nie zmieściło (budżet pilnujemy sami).
  void* allocate(size_t bytes) {
    const size_t aligned = (used_ + 255) & ~size_t(255);  // wyrównanie 256 B
    if (aligned + bytes > capacity_) {
      std::fprintf(stderr, "Arena: brak miejsca (chciano %zu, wolne %zu)\n", bytes,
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
