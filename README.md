# lira-shadow-hpc

Training small **shadow MLP models with DP-SGD** on one GPU — the workload behind a **LiRA
membership-inference attack** on Purchase-100. The ML is only the load: the project itself is
**HPC** — hand-written CUDA kernels (GEMM, fused epilogues, DP-SGD clipping and noising) and
deliberate GPU memory management (arena allocator, VRAM budgeting, batched multi-model execution,
pinned memory + streams).

Target hardware: **NVIDIA GTX 1070 (Pascal, sm_61, 8 GB)** + 8-core/16-thread Ryzen 7 2700,
Debian 13, CUDA 12.4, g++-13. No cuBLAS/cuDNN/CUTLASS/PyTorch; cuRAND is used only for DP noise,
OpenMP for the CPU side.

> **Current status (2026-12-19):** all ten M4 raw series completed on the server with 10 independent
> repetitions per configuration (1,210 raw data rows; 1,220 lines including 10 headers).
> `results/m4_validation.csv` records the successful
> completeness checks. Current CSVs, plots and the 10-page report were regenerated from these runs.
> See `M4_Badania.md` for methodology and limitations and `docs/raport.pdf` for the report.
> **The report author field still must be filled in before submission.**

## Current M4 highlights

Values are medians over 10 runs; the report and `results/m4_*_summary.csv` include sample standard
deviations and exact configurations.

| Experiment | Current result |
|---|---|
| Stream pipeline, 8 models × 10 epochs, pool 8000 | 0.3797 s vs 0.4459 s sync — **14.8% shorter time** |
| CPU/GPU split, 8 models × 5 epochs, pool 4000 | best tested: 8 GPU + 0 CPU, 0.1750 s; CPU-only 5.7455 s |
| CPU strong scaling | 6.03× at 8 threads (75.3% efficiency), 7.16× at 16 (44.7%) |
| PCIe pinned microbenchmark | max median 13.12 GB/s H2D and 13.48 GB/s D2H |
| GEMM `tiledvec` | best 40.34 GFLOP/s = **0.62% of theoretical FP32 peak**; the 50–60% goal was not met |
| DP+LiRA sweep | AUC medians 0.5031–0.5048 over ε 2.38–1691.88; no monotonic privacy/utility trade-off visible |

These are measurements for this GPU and these configurations, not universal claims. In particular,
the LiRA models have low utility and the result must not be presented as proof of general LiRA
resistance. The Poisson accountant remains an approximation for shuffled minibatches.

## Versions

Each `versions/vN/` is one iteration (`main` + `NOTES.md` with profile → bottleneck → decision →
result). GPU versions are validated against the CPU reference (`common/mlp_cpu.cpp`) within fp32
tolerance. Numbers in older iteration notes are historical unless explicitly marked as current M4.

| Version | What |
|---|---|
| `v0` | Sequential CPU MLP training (reference) |
| `v1` | OpenMP, one model per thread |
| `v2` | Naive GPU kernels (1 thread per GEMM element) |
| `v3` | Tiled GEMM 64×64×16, register blocking 4×4, `float4` |
| `v4` | Batched multi-model GEMM (`blockIdx.z` = model), arena allocator, fused bias+ReLU |
| `v5` | Corrected DP-SGD: all deltas before ghost norm, `C/B` threshold, fresh per-step Philox noise, corrected RDP |
| `v6` | CPU+GPU, pinned memory + two GPU staging buffers + streams, leave-one-out LiRA with `--probe` |

## Build

```bash
cmake -S . -B build        # requires g++-13 and nvcc; targets sm_61
cmake --build build -j
ctest --test-dir build --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/test_kernels
compute-sanitizer --tool racecheck --error-exitcode 99 ./build/test_kernels
```

## Run

```bash
./build/hello                                  # GPU sanity check
./build/v0 --models 4 --verbose 1              # CPU baseline
./build/v3 --models 8 --epochs 30              # optimized GPU, one model at a time
./build/v4 --models 32 --epochs 30             # batched multi-model + GPU_METRICS
./build/v5 --models 8 --epochs 30 --dp 1 --noise 1.0 --clip 1.0   # DP-SGD + ε
./build/v6 --models 8 --epochs 30 --gpu-models 4          # CPU+GPU split
./build/v6 --models 8 --gpu-models 8 --epochs 30 --lira 1 --probe 2000  # LiRA (all GPU)
./build/v3 --bench 1                           # GEMM GFLOP/s table (BENCH,... CSV lines)
./build/pcie_bench --bytes 1048576 --reps 10 --direction both
```

Common flags: `--models N --hidden 256 --epochs 30 --batch 128 --lr 0.05 --pool 20000
--test 5000 --seed 42 --verbose 1 --eval 1` (`--eval 0` excludes accuracy from benchmark timings;
`--dp 1 --noise σ --clip C` for DP-SGD, `--gpu-models K` for the CPU/GPU split in v6,
`--streams 0/1` for the H2D pipeline, `--probe N` for LiRA). `RESULT` keeps its original five fields:
`RESULT,version,models,threads,seconds`. Batched v4/v5/v6 additionally emit `GPU_METRICS` with VRAM
and H2D/D2H/D2D byte counters. PCIe timing is measured separately so its events do not serialize
training.

## Reproduce M4

Run on the server from the project root:

```bash
export PATH="$HOME/.local/bin:$PATH"
REPS=10 bash bench/run_m4.sh
```

Each benchmark writes a temporary raw CSV and renames it only after complete success, so an
interrupted rerun does not destroy the previous complete raw series. Then run locally:

```bash
python3 bench/analyze_m4.py results docs
(cd docs && tectonic raport.tex)
```

The analysis refuses publication unless all ten raw files exist, every configuration has at least 10
unique repetitions, seeds are unique where applicable, and sync/stream byte counters match. Artifacts
are generated in a temporary directory before publication. `bench/plots.py` is a compatibility entry
point to the same analysis.

## Data

`data/get_data.sh` downloads Purchase-100 (197,324 samples × 600 binary features × 100 classes).
The loader caches a binary copy next to the CSV; raw data is not committed.

## Layout

```
common/          dataset loader, CPU MLP reference, RNG, timers, CUDA_CHECK, DeviceBuffer,
                 GPU kernels + training, arena allocator + exact VRAM budget, RDP accountant
versions/v0..v6/ one directory per iteration, each with NOTES.md
tests/           8 ctest suites (kernels vs CPU, DP, RDP, arena, transfer counters, arguments)
bench/           raw M4 scripts, orchestrator, validated analysis and plots
tools/           hello.cu and pcie_bench.cu
results/         current raw CSVs (m4_*_raw.csv), summaries, validation, PNGs and selected profiles
docs/            raport.tex, generated m4_results.tex and compiled raport.pdf
backups/         local historical archives (ignored by git; not duplicated in commits)
```

## Tests

`ctest` runs 8 suites: argument parsing, dataset parsing, CPU MLP + gradient check, memory budget
formulas, RDP accountant, CUDA utilities, arena allocator, and GPU kernels vs CPU. GPU tests cover
GEMM variants, full training, batched multi-model, DP clipping vs CPU, fresh noise, stream/sync
weights and losses, partial batches, and independently calculated H2D/D2H/D2D byte totals.
