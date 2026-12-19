cmake_minimum_required(VERSION 3.18)  # 3.18: CMAKE_CUDA_ARCHITECTURES support

# Compiler settings must be BEFORE project(), because project() detects them.
# CUDA 12.4 (server) supports gcc ≤ 13, and the default gcc on Debian 13 is 14 → we force g++-13.
# We also compile C++ with g++-13 so the whole project builds with one compiler.
set(CMAKE_CXX_COMPILER g++-13 CACHE STRING "")
set(CMAKE_CUDA_HOST_COMPILER g++-13 CACHE STRING "")
set(CMAKE_CUDA_ARCHITECTURES 61 CACHE STRING "")  # GTX 1070 = Pascal, compute capability 6.1

project(shadow_hpc LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # Release = -O3 -DNDEBUG; measurements always on Release
endif()
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")
# -lineinfo: SASS → source line mapping in Nsight Compute, without slowing down the code (unlike -G).
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>")

find_package(OpenMP REQUIRED)

# ---------- common CPU code ----------
add_library(common STATIC common/dataset.cpp common/mlp_cpu.cpp common/rdp.cpp)
target_include_directories(common PUBLIC common)

# ---------- common GPU code ----------
add_library(common_gpu STATIC common/mlp_gpu.cu common/memory/vram.cu)
target_include_directories(common_gpu PUBLIC common)
target_link_libraries(common_gpu PUBLIC common curand)

# ---------- versions ----------
add_executable(v0 versions/v0/main.cpp)
target_link_libraries(v0 PRIVATE common)

add_executable(v1 versions/v1/main.cpp)
target_link_libraries(v1 PRIVATE common OpenMP::OpenMP_CXX)

add_executable(v2 versions/v2/main.cu)
target_link_libraries(v2 PRIVATE common common_gpu)

add_executable(v3 versions/v3/main.cu)
target_link_libraries(v3 PRIVATE common common_gpu)

add_executable(v4 versions/v4/main.cu)
target_link_libraries(v4 PRIVATE common common_gpu)

add_executable(v5 versions/v5/main.cu)
target_link_libraries(v5 PRIVATE common common_gpu)

add_executable(v6 versions/v6/main.cu)
target_link_libraries(v6 PRIVATE common common_gpu OpenMP::OpenMP_CXX)
target_compile_options(v6 PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>")

# ---------- tools ----------
add_executable(hello tools/hello.cu)
target_include_directories(hello PRIVATE common)
# The OpenMP::OpenMP_CXX target gives compile flags only to C++ files, so for .cu
# we pass -fopenmp to the host compiler manually (linking comes from the target).
target_compile_options(hello PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>")
target_link_libraries(hello PRIVATE OpenMP::OpenMP_CXX)

add_executable(pcie_bench tools/pcie_bench.cu)
target_include_directories(pcie_bench PRIVATE common)

# ---------- tests (ctest) ----------
enable_testing()
foreach(t test_dataset test_mlp_cpu test_memory test_rdp test_args)
  add_executable(${t} tests/${t}.cpp)
  target_link_libraries(${t} PRIVATE common)
  add_test(NAME ${t} COMMAND ${t})
endforeach()

add_executable(test_cuda_common tests/test_cuda_common.cu)
target_include_directories(test_cuda_common PRIVATE common)
add_test(NAME test_cuda_common COMMAND test_cuda_common)

add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE common common_gpu)
add_test(NAME test_kernels COMMAND test_kernels)

add_executable(test_cuda_memory tests/test_cuda_memory.cu)
target_link_libraries(test_cuda_memory PRIVATE common common_gpu)
add_test(NAME test_cuda_memory COMMAND test_cuda_memory)
