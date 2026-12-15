# lira-shadow-hpc

Training hundreds of small **shadow MLP models with DP-SGD** on a single GPU — the workload
behind a **LiRA membership-inference attack** on Purchase-100. The ML is only the load: the
project itself is **HPC** — hand-written CUDA kernels (GEMM, fused epilogues, DP-SGD clipping
and noising) and deliberate GPU memory management (arena allocator, VRAM budgeting, batched
multi-model execution, pinned memory + streams).

Target hardware: **NVIDIA GTX 1070 (Pascal, sm_61, 8 GB)** + 8-core Ryzen 7 2700, Debian 13,
CUDA 12.4, g++-13. No cuBLAS/cuDNN/CUTLASS — everything on the compute path is our own kernels;
cuRAND is used only for DP noise, OpenMP for the CPU side.

## Versions

Each `versions/vN/` is one iteration (`main` + `NOTES.md` with profile → bottleneck → decision →
result). All GPU versions are validated against the CPU reference (`common/mlp_cpu.cpp`)
within fp32 tolerance.

| Version | What | Result |
| - | - | - |
| `v0` | Sequential CPU MLP training (reference) | loss 4.45 → 0.32, test acc 0.70, 18.4 s/model |
| `v1` | OpenMP, one model per thread | speedup 5.47 @ 8 threads (`results/scaling_v1.csv`) |
| `v2` | Naive GPU kernels (1 thread per GEMM element) | matches v0; Nsight timeline in `results/` |
| `v3` | Tiled GEMM 64×64×16, register blocking 4×4, `float4` | up to 17× faster GEMM (`results/gemm_bench_v3.csv`), 0.82 s/model |
| `v4` | Batched multi-model GEMM (`blockIdx.z` = model), arena allocator, fused bias+ReLU | 32 models × 30 epochs in 22.3 s |
| `v5` | DP-SGD: ghost per-sample norms (no materialized per-sample grads), fused clip + Gaussian noise, RDP accountant | σ=1.0 → ε=7.8, acc 0.06; σ=0.5 → ε=32, acc 0.27 |
| `v6` | CPU+GPU concurrently, pinned memory + 2 streams + double buffering, LiRA scoring (AUC, TPR@0.1%FPR) | LiRA AUC 0.55 with 8 models |

## Build

```bash
cmake -S . -B build        # requires g++-13 and nvcc; targets sm_61
cmake  - build build -j
ctest  - test-dir build  - output-on-failure
```

## Run

```bash
./build/hello                                  # GPU sanity check
./build/v0  - models 4  - verbose 1              # CPU baseline
./build/v3  - models 8  - epochs 30              # optimized GPU, one model at a time
./build/v4  - models 32  - epochs 30             # batched multi-model
./build/v5  - models 8  - epochs 30  - dp 1  - noise 1.0  - clip 1.0   # DP-SGD + ε
./build/v6  - models 8  - epochs 30  - gpu-models 4  - lira 1          # CPU+GPU split + LiRA
./build/v3  - bench 1                           # GEMM GFLOP/s table (BENCH,... CSV lines)
```

Common flags: ` - models N  - hidden 256  - epochs 30  - batch 128  - lr 0.05  - pool 20000
 - test 5000  - seed 42  - verbose 1` (` - dp 1  - noise σ  - clip C` for DP-SGD,
` - gpu-models K` for the CPU/GPU split in v6). The last output line is
`RESULT,version,models,threads,seconds` for benchmark scripts.

## Data

`data/get_data.sh` downloads Purchase-100 (197,324 samples × 600 binary features × 100 classes).
The loader caches a binary copy next to the CSV; raw data is not committed.

## Layout

```
common/          dataset loader, CPU MLP (reference), RNG, timers, CUDA_CHECK, DeviceBuffer,
                 GPU kernels + training (mlp_gpu), arena allocator + VRAM budget (memory/), RDP accountant
versions/v0..v6/ one directory per iteration, each with NOTES.md
tests/           ctest suites (kernels vs CPU, DP ghost norm, RDP accountant, arena)
bench/           benchmark scripts → results/*.csv
tools/           hello.cu (environment check)
results/         benchmark CSVs (committed), profiler reports (local only)
```

## Tests

`ctest` runs 7 suites: dataset parsing, CPU MLP + gradient check, memory budget formulas,
RDP accountant, CUDA utilities, arena allocator, and GPU kernels vs CPU (GEMM variants,
full training step, batched multi-model, DP ghost norm, DP training sanity).
