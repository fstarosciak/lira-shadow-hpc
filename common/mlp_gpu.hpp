#pragma once
// Trening MLP na GPU. v2 = naiwne kernele (jeden wątek na element wyjściowy GEMM).
// Kolejne wersje zmieniają tylko implementację GEMM (GemmImpl) i epilogi —
// logika treningu i konwencje (z mlp_cpu.hpp) zostają takie same.

#include <cstdint>
#include <random>
#include <vector>

#include "dataset.hpp"
#include "device_buffer.cuh"
#include "mlp_cpu.hpp"

// Wariant implementacji GEMM: v2 używa kNaive, v3 dokłada kafelkowanie (kTiled/kTiledVec).
enum class GemmImpl { kNaive, kTiled, kTiledVec };

// Model na GPU: parametry/gradient/aktywacje/delty w osobnych buforach urządzenia.
// Offsety warstw liczone tak samo jak w Mlp/Workspace, żeby układ pamięci był spójny.
struct GpuModel {
  std::vector<int> dims;
  int max_batch = 0;
  std::vector<size_t> w_off, b_off;      // offsety w params/grad (jak Mlp)
  std::vector<size_t> act_off;            // offsety w act: act_off[l] = start aktywacji warstwy l
  std::vector<size_t> delta_off;          // offsety w delta
  DeviceBuffer<float> params;
  DeviceBuffer<float> grad;
  DeviceBuffer<float> act;                // [sum_l max_batch*dims[l]]
  DeviceBuffer<float> delta;              // [sum_l max_batch*dims[l+1]]
  DeviceBuffer<int32_t> labels;           // [max_batch]
  DeviceBuffer<float> loss;               // [1] — bufor na sumę loss z kernela softmax
};

// Tworzy bufory na podstawie hostowego modelu (wymiarów). max_batch = rozmiar batcha.
GpuModel gpu_model_create(const Mlp& host, int max_batch);
void gpu_model_upload(GpuModel& g, const Mlp& host);   // params host → device
void gpu_model_download(const GpuModel& g, Mlp& host);  // params device → host

// Mirror train_model z mlp_cpu.cpp: mini-batch SGD na GPU. Zwraca średni loss z ostatniej epoki.
// impl wybiera wariant kerneli GEMM (v2: kNaive).
float gpu_train_model(GpuModel& g, const Dataset& ds, std::vector<int> train_idx,
                      const TrainConfig& cfg, std::mt19937_64& rng, GemmImpl impl);

// Mirror train_shadow_cpu: pełny eksperyment dla jednego modelu shadow (GPU).
ShadowResult train_shadow_gpu(const Dataset& ds, const Split& split, int model_id,
                              const std::vector<int>& dims, const TrainConfig& cfg, uint64_t seed,
                              GemmImpl impl);
