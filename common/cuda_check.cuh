#pragma once
// Every CUDA API call goes through CUDA_CHECK.
// A CUDA error is always fatal for us → we print file:line and terminate the program.
// After a kernel launch: CUDA_CHECK(cudaGetLastError()) catches launch configuration errors.

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    const cudaError_t err_ = (call);                                           \
    if (err_ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__,  \
                   cudaGetErrorString(err_), #call);                           \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)
