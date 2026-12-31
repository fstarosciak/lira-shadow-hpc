#!/usr/bin/env python3
"""Validation of raw M4 series, statistics, plots, and LaTeX table.

Usage: python3 bench/analyze_m4.py [results_dir] [tex_dir]
Publishes no result until all series pass validation and all artifacts are
generated. Requires REPS>=10 and unique seeds when present. The generated
LaTeX table (m4_results.tex) goes to results_dir unless tex_dir is given.
"""
import csv
import math
import os
import shutil
import statistics
import sys
import tempfile
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "results")
DOCS = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else RES
MIN_REPS = 10
PEAK_GFLOPS = 6500.0
MEMORY_GBS = 256.0
PCIE_GEN3_X16_GBS = 15.75

SPECS = {
    "scaling_strong": {
        "raw": "m4_scaling_strong_raw.csv", "final_raw": "scaling_v1.csv",
        "groups": ["threads", "models", "pool", "test", "epochs", "batch"],
        "values": ["time_s"],
    },
    "scaling_weak": {
        "raw": "m4_scaling_weak_raw.csv", "final_raw": "scaling_weak_v1.csv",
        "groups": ["threads", "models", "pool", "test", "epochs", "batch"],
        "values": ["time_s"],
    },
    "models": {
        "raw": "m4_models_raw.csv", "final_raw": "models_v4.csv",
        "groups": ["models", "pool", "test", "epochs", "batch"],
        "values": ["time_s"],
    },
    "split": {
        "raw": "m4_split_raw.csv", "final_raw": "split_v6.csv",
        "groups": ["gpu_models", "cpu_models", "models", "pool", "test", "epochs", "batch", "streams"],
        "values": ["time_s"],
    },
    "lira_dp": {
        "raw": "m4_lira_dp_raw.csv", "final_raw": "lira_dp.csv",
        "groups": ["dp", "noise", "lr", "models", "pool", "test", "epochs", "batch", "probe", "streams"],
        "values": ["epsilon", "loss_mean", "train_acc_mean", "test_acc_mean", "auc", "tpr"],
    },
    "gemm": {
        "raw": "m4_gemm_raw.csv", "final_raw": "gemm_bench_v3.csv",
        "groups": ["variant", "impl", "M", "N", "K"], "values": ["gflops"],
    },
    "model_scaling": {
        "raw": "m4_model_scaling_raw.csv",
        "groups": ["scale", "hidden", "depth", "pool", "models", "test", "epochs", "batch"],
        "values": ["time_s"],
    },
    "vram": {
        "raw": "m4_vram_raw.csv",
        "groups": ["models", "hidden", "depth", "pool", "test", "epochs", "batch", "streams"],
        "values": ["time_s", "vram_total_bytes", "vram_free_before_bytes", "vram_free_after_bytes",
                   "vram_free_delta_bytes", "arena_capacity_bytes", "arena_used_bytes",
                   "h2d_bytes", "d2h_bytes", "d2d_bytes"],
    },
    "streams": {
        "raw": "m4_streams_raw.csv",
        "groups": ["models", "hidden", "pool", "test", "epochs", "batch", "streams"],
        "values": ["time_s", "vram_free_before_bytes", "vram_free_after_bytes",
                   "arena_capacity_bytes", "arena_used_bytes", "h2d_bytes", "d2h_bytes", "d2d_bytes"],
    },
    "pcie": {
        "raw": "m4_pcie_raw.csv", "groups": ["direction", "bytes"],
        "values": ["time_s", "bandwidth_gb_s"],
    },
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_rows(name):
    spec = SPECS[name]
    path = os.path.join(RES, spec["raw"])
    require(os.path.isfile(path), f"Missing {path}; old results were not overwritten")
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    require(rows, f"Empty file {path}")
    required = set(spec["groups"] + spec["values"] + ["rep"])
    if name == "vram":
        required.remove("vram_free_delta_bytes")  # derived column, computed below
    require(required.issubset(fields), f"{path}: missing columns {sorted(required - set(fields))}")
    if name == "vram":
        for row in rows:
            delta = int(row["vram_free_before_bytes"]) - int(row["vram_free_after_bytes"])
            require(delta >= 0, f"{path}: negative VRAM delta — possible other process on GPU")
            row["vram_free_delta_bytes"] = str(delta)
    for row in rows:
        if "arena_used_bytes" in row:
            require(int(row["arena_used_bytes"]) <= int(row["arena_capacity_bytes"]),
                    f"{path}: arena used > capacity")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[col] for col in spec["groups"])].append(row)
    for key, group in groups.items():
        require(len(group) >= MIN_REPS,
                f"{path}: configuration {key} has only {len(group)} reps, required {MIN_REPS}")
        reps = [row["rep"] for row in group]
        require(len(set(reps)) == len(reps), f"{path}: duplicate rep in configuration {key}")
        if "seed" in fields:
            seeds = [row["seed"] for row in group]
            require(all(seeds) and len(set(seeds)) == len(seeds),
                    f"{path}: seeds are not unique in configuration {key}")
        for metric in spec["values"]:
            for row in group:
                value = float(row[metric])
                # ε=∞ is a valid result for the non-DP reference and for σ=0 (clipping only).
                if not (metric == "epsilon" and value == math.inf):
                    require(math.isfinite(value), f"{path}: non-finite value {metric} in {key}")
                if metric in {"time_s", "gflops", "bandwidth_gb_s"}:
                    require(value > 0, f"{path}: non-positive value {metric} in {key}")
    return rows, groups


def validate_stream_counters(stream_rows):
    sync = [r for r in stream_rows if r["streams"] == "0"]
    async_rows = [r for r in stream_rows if r["streams"] == "1"]
    require(sync and async_rows, "m4_streams_raw.csv: streams=0 and streams=1 required")
    config_cols = ["models", "hidden", "pool", "test", "epochs", "batch", "seed"]
    async_map = {tuple(r[c] for c in config_cols): r for r in async_rows}
    for row in sync:
        key = tuple(row[c] for c in config_cols)
        other = async_map.get(key)
        require(other is not None, f"Missing paired stream run for seed={row['seed']}")
        for metric in ["h2d_bytes", "d2h_bytes"]:
            require(row[metric] == other[metric], f"Different {metric} sync/stream for seed={row['seed']}")
        require(int(row["d2d_bytes"]) == 0, "Sync should not have D2D staging")
        require(int(other["d2d_bytes"]) > 0, "Pipeline should have D2D staging")


def stats(rows, metric):
    values = [float(row[metric]) for row in rows]
    # statistics.stdev rejects inf; the only infinite metric is ε, which is constant per configuration.
    finite = all(math.isfinite(value) for value in values)
    require(finite or len(set(values)) == 1, f"Non-constant non-finite values of {metric}")
    return {
        "median": statistics.median(values),
        "stddev": statistics.stdev(values) if len(values) > 1 and finite else 0.0,
        "min": min(values), "max": max(values), "reps": len(values),
    }


def stat_map(rows, group_cols, metric):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[col] for col in group_cols)].append(row)
    return {key: stats(group, metric) for key, group in groups.items()}


def number(value):
    return format(float(value), ".12g")


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_summaries(all_rows, all_groups):
    summaries = {}
    combined = []
    validation = []
    for name, spec in SPECS.items():
        output = []
        for key, group in all_groups[name].items():
            base = dict(zip(spec["groups"], key))
            for metric in spec["values"]:
                row = dict(base)
                row.update({"metric": metric})
                row.update({k: number(v) if k != "reps" else v for k, v in stats(group, metric).items()})
                output.append(row)
                combined.append({"series": name, **row})
        summaries[name] = output
        validation.append({
            "series": name, "raw_file": spec["raw"], "rows": len(all_rows[name]),
            "configurations": len(all_groups[name]),
            "min_reps": min(len(group) for group in all_groups[name].values()),
            "status": "OK",
        })
    return summaries, combined, validation


def fixed_config(rows, cols):
    values = {tuple(row[col] for col in cols) for row in rows}
    require(len(values) == 1, f"Plot expects a single configuration for {cols}, found {len(values)}")
    return next(iter(values))


def xy_stats(rows, xcol, metric, transform=None):
    groups = defaultdict(list)
    for row in rows:
        value = float(row[metric])
        groups[float(row[xcol])].append(transform(value, row) if transform else value)
    xs = sorted(groups)
    med, sd = [], []
    for x in xs:
        values = groups[x]
        med.append(statistics.median(values))
        sd.append(statistics.stdev(values) if len(values) > 1 else 0.0)
    return xs, med, sd


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def errorbar(ax, xs, med, sd, label=None):
    ax.errorbar(xs, med, yerr=sd, marker="o", capsize=3, label=label)


def plot_scaling_strong(rows, tmp):
    fixed_config(rows, ["models", "pool", "test", "epochs", "batch"])
    xs, med, sd = xy_stats(rows, "threads", "time_s")
    baseline = med[0]
    speedup = [baseline / value for value in med]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    errorbar(a1, xs, med, sd)
    a1.set(xlabel="Threads", ylabel="Time [s]", title="v1 strong scaling: time")
    a2.plot(xs, speedup, "o-", label="Measured speedup")
    a2.plot(xs, xs, "--", label="Ideal")
    a2.set(xlabel="Threads", ylabel="Speedup", title="Strong scaling: speedup")
    a2.legend()
    save(fig, os.path.join(tmp, "scaling_strong_v1.png"))


def plot_scaling_weak(rows, tmp):
    fixed_config(rows, ["pool", "test", "epochs", "batch"])
    xs, med, sd = xy_stats(rows, "threads", "time_s")
    fig, ax = plt.subplots(figsize=(6, 4))
    errorbar(ax, xs, med, sd, "Measured")
    ax.axhline(med[0], linestyle="--", color="gray", label="1-thread median")
    ax.set(xlabel="Threads (models ∝ threads)", ylabel="Time [s]", title="v1 weak scaling")
    ax.legend()
    save(fig, os.path.join(tmp, "scaling_weak_v1.png"))


def plot_models(rows, tmp):
    fixed_config(rows, ["pool", "test", "epochs", "batch"])
    xs, med, sd = xy_stats(rows, "models", "time_s")
    px, pm, ps = xy_stats(rows, "models", "time_s", lambda value, row: value / float(row["models"]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    errorbar(a1, xs, med, sd)
    a1.set(xlabel="Models", ylabel="Total time [s]", title="v4 batched GPU")
    errorbar(a2, px, pm, ps)
    a2.set(xlabel="Models", ylabel="Time / model [s]", title="Amortized cost")
    save(fig, os.path.join(tmp, "models_v4.png"))


def plot_split(rows, tmp):
    fixed_config(rows, ["models", "pool", "test", "epochs", "batch", "streams"])
    xs, med, sd = xy_stats(rows, "gpu_models", "time_s")
    fig, ax = plt.subplots(figsize=(6, 4))
    errorbar(ax, xs, med, sd)
    best = xs[min(range(len(med)), key=med.__getitem__)]
    ax.axvline(best, linestyle="--", color="gray", label=f"Best median: GPU={best:g}")
    ax.set(xlabel="Models on GPU (rest on CPU)", ylabel="Time [s]", title="v6 CPU+GPU split")
    ax.legend()
    save(fig, os.path.join(tmp, "split_v6.png"))


def lira_configs(rows):
    """LiRA configurations in table order: non-DP reference first, then DP-SGD by increasing σ."""
    groups = defaultdict(list)
    for row in rows:
        groups[(int(row["dp"]), float(row["noise"]), float(row["lr"]))].append(row)
    configs = []
    for (dp, noise, lr), group in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1])):
        if not dp:
            short = "no DP"
        elif noise == 0:
            short = "DP σ=0, clip only"
        else:
            short = f"DP σ={noise:g}"
        configs.append({"dp": dp, "noise": noise, "lr": lr, "short": short,
                        "label": f"{short} (lr {lr:g})", "rows": group,
                        "epsilon": stats(group, "epsilon")["median"]})
    return configs


def plot_lira(rows, tmp):
    configs = lira_configs(rows)
    finite = sorted((c for c in configs if math.isfinite(c["epsilon"])), key=lambda c: c["epsilon"])
    infinite = [c for c in configs if not math.isfinite(c["epsilon"])]
    require(finite, "LiRA series has no configuration with finite epsilon")
    eps = [c["epsilon"] for c in finite]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, metric, title, ylabel in [
        (axes[0], "auc", "LiRA AUC", "AUC"),
        (axes[1], "tpr", "LiRA TPR@0.1% FPR", "TPR"),
        (axes[2], "test_acc_mean", "Utility", "Mean test accuracy"),
    ]:
        med = [stats(c["rows"], metric)["median"] for c in finite]
        sd = [stats(c["rows"], metric)["stddev"] for c in finite]
        errorbar(ax, eps, med, sd, label="DP-SGD (finite ε)")
        # ε=∞ cannot be placed on a log axis, so the references are horizontal lines.
        for c, style in zip(infinite, ["--", ":"]):
            ax.axhline(stats(c["rows"], metric)["median"], linestyle=style, color="gray",
                       label=c["label"] + ", ε=∞")
        if metric == "auc":
            ax.axhline(0.5, linewidth=0.8, color="black", alpha=0.4, label="random guess")
        ax.set(xlabel="ε (RDP, δ=1e-5, Poisson-approx)", ylabel=ylabel, title=title)
        ax.set_xscale("log")
    axes[0].legend(fontsize=8)
    save(fig, os.path.join(tmp, "lira_dp.png"))


def gemm_order(rows):
    shapes, impls = [], []
    for row in rows:
        shape = (row["variant"], int(row["M"]), int(row["N"]), int(row["K"]))
        if shape not in shapes:
            shapes.append(shape)
        if row["impl"] not in impls:
            impls.append(row["impl"])
    return shapes, impls


def plot_gemm(rows, tmp):
    shapes, impls = gemm_order(rows)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    width = 0.8 / len(impls)
    for index, impl in enumerate(impls):
        med, sd = [], []
        for shape in shapes:
            group = [row for row in rows if row["impl"] == impl and
                     (row["variant"], int(row["M"]), int(row["N"]), int(row["K"])) == shape]
            values = [float(row["gflops"]) for row in group]
            med.append(statistics.median(values))
            sd.append(statistics.stdev(values) if len(values) > 1 else 0.0)
        positions = [i + (index - (len(impls) - 1) / 2) * width for i in range(len(shapes))]
        ax.bar(positions, med, width, yerr=sd, capsize=2, label=impl)
    labels = [f"{v}\n{M}×{N}×{K}" for v, M, N, K in shapes]
    ax.set_xticks(range(len(shapes)), labels, fontsize=8)
    ax.set(ylabel="GFLOP/s", title="GEMM on GTX 1070 (median ± SD)")
    ax.legend()
    save(fig, os.path.join(tmp, "gemm_bench.png"))


def plot_roofline(rows, tmp):
    shapes, impls = gemm_order(rows)
    fig, ax = plt.subplots(figsize=(7, 5))
    intensities = []
    for variant, M, N, K in shapes:
        flops = 2.0 * M * N * K
        bytes_min = 4.0 * (M * K + K * N + M * N)
        intensities.append(flops / bytes_min)
    lo, hi = min(intensities) * 0.7, max(intensities) * 1.4
    ridge = PEAK_GFLOPS / MEMORY_GBS
    xs = [lo * (hi / lo) ** (i / 200) for i in range(201)]
    ax.loglog(xs, [min(PEAK_GFLOPS, x * MEMORY_GBS) for x in xs], "k--", label="Theoretical roofline")
    for impl in impls:
        xs_impl, ys_impl = [], []
        for shape, intensity in zip(shapes, intensities):
            group = [row for row in rows if row["impl"] == impl and
                     (row["variant"], int(row["M"]), int(row["N"]), int(row["K"])) == shape]
            xs_impl.append(intensity)
            ys_impl.append(statistics.median(float(row["gflops"]) for row in group))
        ax.loglog(xs_impl, ys_impl, "o-", label=impl)
    ax.axvline(ridge, color="gray", linestyle=":")
    ax.set(xlabel="Arithmetic intensity [FLOP/byte]", ylabel="GFLOP/s",
           title="GEMM roofline: 6.5 TFLOP/s, 256 GB/s")
    ax.legend()
    save(fig, os.path.join(tmp, "m4_roofline.png"))


def plot_model_scaling(rows, tmp):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    settings = [("width", "hidden", "Width"), ("depth", "depth", "Hidden layers"),
                ("pool", "pool", "Pool size")]
    for ax, (scale, xcol, title) in zip(axes, settings):
        subset = [row for row in rows if row["scale"] == scale]
        require(subset, f"Missing series {scale}")
        xs, med, sd = xy_stats(subset, xcol, "time_s")
        errorbar(ax, xs, med, sd)
        ax.set(xlabel=title, ylabel="Time [s]", title=f"Time vs {title.lower()}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
    save(fig, os.path.join(tmp, "m4_model_scaling.png"))


def plot_vram(rows, tmp):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    batches = sorted({int(row["batch"]) for row in rows})
    models = sorted({int(row["models"]) for row in rows})
    for ax, streams in zip(axes, ["0", "1"]):
        for batch in batches:
            subset = [row for row in rows if row["streams"] == streams and int(row["batch"]) == batch]
            observed, capacity, used = [], [], []
            for model in models:
                group = [row for row in subset if int(row["models"]) == model]
                require(group, f"Missing VRAM models={model} batch={batch} streams={streams}")
                observed.append(statistics.median(int(row["vram_free_delta_bytes"]) for row in group) / 2**20)
                capacity.append(statistics.median(int(row["arena_capacity_bytes"]) for row in group) / 2**20)
                used.append(statistics.median(int(row["arena_used_bytes"]) for row in group) / 2**20)
            ax.loglog(models, observed, "o-", label=f"cudaMemGetInfo Δ, B={batch}")
            ax.loglog(models, capacity, "s--", label=f"Arena capacity, B={batch}")
            ax.loglog(models, used, "^:", label=f"Arena used, B={batch}")
        ax.set(xlabel="Models", ylabel="VRAM [MiB]", title=f"streams={streams}")
        ax.set_xticks(models, [str(model) for model in models])
    axes[0].legend(fontsize=7, ncol=2)
    save(fig, os.path.join(tmp, "m4_vram.png"))


def plot_pcie(rows, tmp):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for direction in ["h2d", "d2h"]:
        subset = [row for row in rows if row["direction"] == direction]
        xs, bw, bw_sd = xy_stats(subset, "bytes", "bandwidth_gb_s")
        _, ms, ms_sd = xy_stats(subset, "bytes", "time_s", lambda value, row: value * 1000.0)
        xs_mib = [x / 2**20 for x in xs]
        errorbar(a1, xs_mib, bw, bw_sd, direction.upper())
        errorbar(a2, xs_mib, ms, ms_sd, direction.upper())
    a1.axhline(PCIE_GEN3_X16_GBS, linestyle="--", color="gray", label="PCIe 3.0 x16 theoretical max")
    for ax, ylabel, title in [(a1, "Bandwidth [GB/s]", "Pinned PCIe bandwidth"),
                              (a2, "Time [ms]", "Pinned PCIe transfer time")]:
        ax.set(xlabel="Transfer [MiB]", ylabel=ylabel, title=title)
        ax.set_xscale("log", base=2)
        ax.legend()
    a1.set_yscale("log")
    a2.set_yscale("log")
    save(fig, os.path.join(tmp, "m4_pcie.png"))


def plot_streams(rows, tmp):
    fixed_config(rows, ["models", "hidden", "pool", "test", "epochs", "batch"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    labels, med, sd = [], [], []
    transfer = defaultdict(list)
    for streams, label in [("0", "sync"), ("1", "pipeline")]:
        group = [row for row in rows if row["streams"] == streams]
        values = [float(row["time_s"]) for row in group]
        labels.append(label)
        med.append(statistics.median(values))
        sd.append(statistics.stdev(values) if len(values) > 1 else 0.0)
        for metric in ["h2d_bytes", "d2h_bytes", "d2d_bytes"]:
            transfer[metric].append(statistics.median(int(row[metric]) for row in group) / 2**20)
    a1.bar(labels, med, yerr=sd, capsize=4)
    a1.set(ylabel="Time [s]", title="Training: sync vs pipeline")
    x = range(len(labels))
    width = 0.25
    for index, metric in enumerate(["h2d_bytes", "d2h_bytes", "d2d_bytes"]):
        a2.bar([i + (index - 1) * width for i in x], transfer[metric], width, label=metric)
    a2.set_xticks(list(x), labels)
    a2.set(ylabel="Bytes [MiB]", title="Counted transfers")
    a2.legend()
    save(fig, os.path.join(tmp, "m4_streams.png"))


def tex_escape(text):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(char, char) for char in str(text))


def pm(stat, digits=4):
    return f"${stat['median']:.{digits}g} \\pm {stat['stddev']:.2g}$"


def add_table(lines, caption, headers, rows, size=None):
    require(rows, f"Empty table: {caption}")
    lines.extend(["\\begin{table}[h]", "\\centering"] + ([size] if size else []) +
                 [f"\\caption{{{tex_escape(caption)}}}",
                  "\\begin{tabular}{@{}" + "l" * len(headers) + "@{}}", "\\toprule",
                  " & ".join(tex_escape(header) for header in headers) + " \\\\", "\\midrule"])
    for row in rows:
        lines.append(" & ".join(str(cell) for cell in row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def make_observations(all_rows):
    lines = ["\\subsection{Key observations}", "\\begin{itemize}"]
    stream = stat_map(all_rows["streams"], ["streams"], "time_s")
    if ("0",) in stream and ("1",) in stream:
        sync = stream[("0",)]["median"]
        pipeline = stream[("1",)]["median"]
        reduction = (sync - pipeline) / sync * 100.0
        relation = "shorter" if reduction >= 0 else "longer"
        lines.append(rf"\item Pipeline: sync median ${sync:.4f}$ s, pipeline ${pipeline:.4f}$ s; "
                     rf"pipeline time is ${abs(reduction):.1f}\%$ {relation} (ratio ${sync / pipeline:.3f}$x). "
                     "This is not a measurement of percentage PCIe overlap in the timeline.")

    split = stat_map(all_rows["split"], ["gpu_models"], "time_s")
    if split:
        best = min(split, key=lambda key: split[key]["median"])
        best_time = split[best]["median"]
        if ("0",) in split:
            cpu_time = split[("0",)]["median"]
            ratio = cpu_time / best_time
            cpu_best = int(all_rows["split"][0]["models"]) - int(best[0])
            lines.append(rf"\item Best split in this series: GPU/CPU ${best[0]}$/${cpu_best}$ "
                         rf"at ${best_time:.4f}$ s; CPU-only ${cpu_time:.4f}$ s gives a ratio of ${ratio:.2f}$x. "
                         "The result applies only to the tested workload.")

    strong = stat_map(all_rows["scaling_strong"], ["threads"], "time_s")
    if ("1",) in strong and ("8",) in strong and ("16",) in strong:
        speed8 = strong[("1",)]["median"] / strong[("8",)]["median"]
        speed16 = strong[("1",)]["median"] / strong[("16",)]["median"]
        lines.append(rf"\item Strong scaling: ${speed8:.2f}$x and ${speed8 / 8 * 100:.1f}\%$ efficiency "
                     rf"at 8 threads; ${speed16:.2f}$x and ${speed16 / 16 * 100:.1f}\%$ at 16.")
    weak = stat_map(all_rows["scaling_weak"], ["threads"], "time_s")
    if ("1",) in weak and ("8",) in weak and ("16",) in weak:
        change8 = (weak[("8",)]["median"] / weak[("1",)]["median"] - 1.0) * 100.0
        change16 = (weak[("16",)]["median"] / weak[("8",)]["median"] - 1.0) * 100.0
        lines.append(rf"\item Weak scaling: time grows by ${change8:.1f}\%$ from 1 to 8 threads and by "
                     rf"${change16:.1f}\%$ from 8 to 16, consistent with the transition to SMT.")

    for direction in ["h2d", "d2h"]:
        subset = [row for row in all_rows["pcie"] if row["direction"] == direction]
        bandwidth = stat_map(subset, ["bytes"], "bandwidth_gb_s")
        best = max(bandwidth, key=lambda key: bandwidth[key]["median"])
        value = bandwidth[best]["median"]
        lines.append(rf"\item PCIe {direction.upper()}: maximum median ${value:.2f}$ GB/s at "
                     rf"${int(best[0]) / 2**20:g}$ MiB, i.e. ${value / PCIE_GEN3_X16_GBS * 100:.1f}\%$ "
                     "of the theoretical gen3 x16 maximum.")

    gemm_groups = defaultdict(list)
    for row in all_rows["gemm"]:
        if row["impl"] == "tiledvec":
            key = (row["variant"], row["M"], row["N"], row["K"])
            gemm_groups[key].append(row)
    if gemm_groups:
        best = max(gemm_groups, key=lambda key: stats(gemm_groups[key], "gflops")["median"])
        value = stats(gemm_groups[best], "gflops")["median"]
        lines.append(rf"\item Best tiledvec GEMM: ${value:.2f}$ GFLOP/s, i.e. "
                     rf"${value / PEAK_GFLOPS * 100:.2f}\%$ of the theoretical FP32 peak. The rough target "
                     "50-60\\% was not achieved for these small shapes.")

    configs = lira_configs(all_rows["lira_dp"])
    dp_configs = [c for c in configs if c["dp"]]  # sorted by increasing σ
    if dp_configs:
        auc = [stats(c["rows"], "auc")["median"] for c in dp_configs]
        acc = [stats(c["rows"], "test_acc_mean")["median"] for c in dp_configs]
        monotonic = all(a >= b for a, b in zip(auc, auc[1:])) and all(a >= b for a, b in zip(acc, acc[1:]))
        trend = ("AUC and test accuracy decrease monotonically with growing noise"
                 if monotonic else "the AUC/accuracy medians are not monotonic in the noise")
        line = (rf"\item LiRA/DP-SGD: from $\sigma={dp_configs[0]['noise']:g}$ to "
                rf"$\sigma={dp_configs[-1]['noise']:g}$ the AUC median goes from ${auc[0]:.4f}$ to ${auc[-1]:.4f}$ "
                rf"and test accuracy from ${acc[0]:.4f}$ to ${acc[-1]:.4f}$; {trend}.")
        reference = [c for c in configs if not c["dp"]]
        if reference:
            ref = reference[0]["rows"]
            line += (rf" The non-DP reference reaches AUC ${stats(ref, 'auc')['median']:.4f}$ at test accuracy "
                     rf"${stats(ref, 'test_acc_mean')['median']:.4f}$.")
        lines.append(line + " The result applies to this model, dataset and number of shadow models.")
    lines.append("\\item The arena used/capacity difference is mostly alignment, and the observed delta "
                 "cudaMemGetInfo also includes allocation rounding by the runtime; it is not an exact "
                 "measurement of the process's own VRAM.")
    lines.extend(["\\end{itemize}", ""])
    return lines


def make_tex(all_rows, path):
    lines = [
        "% Generated by bench/analyze_m4.py — do not edit manually.",
        "\\section{Full M4 series results}",
        "\\subsection{Methodology}",
        "\\begin{itemize}",
        "\\item All series have at least 10 independent repetitions; tables report the median $\\pm$ "
        "sample standard deviation.",
        "\\item Timing measurements use \\texttt{eval=0}; DP/LiRA utility comes from a run "
        "with \\texttt{eval=1}.",
        r"\item Data: \texttt{results/}; raw series: \texttt{m4\_*\_raw.csv}; statistics: "
        r"\texttt{m4\_*\_summary.csv}.",
        "\\end{itemize}", "",
    ]
    rows = []
    for scale in ["width", "depth", "pool"]:
        subset = [row for row in all_rows["model_scaling"] if row["scale"] == scale]
        xcol = {"width": "hidden", "depth": "depth", "pool": "pool"}[scale]
        for key, stat in sorted(stat_map(subset, [xcol], "time_s").items(), key=lambda item: float(item[0][0])):
            rows.append([scale, tex_escape(key[0]), pm(stat), f"{stat['reps']}"])
    add_table(lines, "Training time vs width, depth, and pool (v4)",
              ["Series", "Value", "Time [s]", "n"], rows)

    rows = []
    for name, xcol, selected in [
        ("scaling_strong", "threads", {1, 2, 4, 8, 16}),
        ("scaling_weak", "threads", {1, 2, 4, 8, 16}),
        ("models", "models", {1, 8, 32, 128}),
        ("split", "gpu_models", {0, 2, 4, 6, 8}),
    ]:
        for key, stat in sorted(stat_map(all_rows[name], [xcol], "time_s").items(),
                                key=lambda item: float(item[0][0])):
            if int(float(key[0])) in selected:
                rows.append([tex_escape(name), key[0], pm(stat), f"{stat['reps']}"])
    add_table(lines, "Selected CPU and GPU scaling results",
              ["Series", "Configuration", "Time [s]", "n"], rows)

    rows = []
    vram_rows = [row for row in all_rows["vram"] if int(row["batch"]) == 128 and
                 int(row["models"]) in {1, 4, 16}]
    for key in sorted({(row["streams"], int(row["models"])) for row in vram_rows}):
        group = [row for row in vram_rows if row["streams"] == key[0] and int(row["models"]) == key[1]]
        rows.append([key[0], str(key[1]),
                     f"{statistics.median(int(row['arena_used_bytes']) for row in group) / 2**20:.3f}",
                     f"{statistics.median(int(row['arena_capacity_bytes']) for row in group) / 2**20:.3f}",
                     f"{statistics.median(int(row['vram_free_delta_bytes']) for row in group) / 2**20:.3f}"])
    add_table(lines, "VRAM for batch=128: arena used, reservation, and Δ cudaMemGetInfo [MiB]",
              ["Streams", "Models", "Arena used", "Arena capacity", "Observed Δ"], rows)

    rows = []
    for key, stat in sorted(stat_map(all_rows["streams"], ["streams"], "time_s").items()):
        group = [row for row in all_rows["streams"] if row["streams"] == key[0]]
        rows.append([key[0], pm(stat),
                     f"{statistics.median(int(row['h2d_bytes']) for row in group) / 2**20:.3f}",
                     f"{statistics.median(int(row['d2h_bytes']) for row in group) / 2**20:.3f}",
                     f"{statistics.median(int(row['d2d_bytes']) for row in group) / 2**20:.3f}"])
    add_table(lines, "Pipeline v6: time and transfer counters (H2D/D2H/D2D in MiB)",
              ["Streams", "Time [s]", "H2D", "D2H", "D2D"], rows)

    rows = []
    for (direction, size), stat in sorted(stat_map(all_rows["pcie"], ["direction", "bytes"], "bandwidth_gb_s").items(),
                                          key=lambda item: (item[0][0], int(item[0][1]))):
        time_stat = stat_map([row for row in all_rows["pcie"] if row["direction"] == direction and
                              row["bytes"] == size], ["direction", "bytes"], "time_s")[(direction, size)]
        time_ms = {key: value * 1000.0 if key in {"median", "stddev", "min", "max"} else value
                   for key, value in time_stat.items()}
        rows.append([direction.upper(), f"{int(size) / 2**20:g}", pm(time_ms, 3), pm(stat)])
    add_table(lines, "Pinned PCIe: time [ms] and bandwidth [GB/s]",
              ["Direction", "Size [MiB]", "Time", "GB/s"], rows)

    rows = []
    shapes, impls = gemm_order(all_rows["gemm"])
    for shape in shapes:
        variant, M, N, K = shape
        group = [row for row in all_rows["gemm"] if row["impl"] == "tiledvec" and
                 (row["variant"], int(row["M"]), int(row["N"]), int(row["K"])) == shape]
        stat = stats(group, "gflops")
        rows.append([variant, f"{M}×{N}×{K}", pm(stat), f"{100 * stat['median'] / PEAK_GFLOPS:.2f}"])
    add_table(lines, "GEMM tiledvec: performance and percentage of theoretical FP32 peak",
              ["Variant", "M×N×K", "GFLOP/s", "% peak"], rows)

    rows = []
    for c in lira_configs(all_rows["lira_dp"]):
        eps = r"$\infty$" if not math.isfinite(c["epsilon"]) else f"{c['epsilon']:.2f}"
        label = tex_escape(c["short"]).replace("σ", r"$\sigma$")  # Latin Modern has no Greek glyphs
        rows.append([label, f"{c['lr']:g}", eps, pm(stats(c["rows"], "auc"), 3), pm(stats(c["rows"], "tpr"), 3),
                     pm(stats(c["rows"], "train_acc_mean"), 3), pm(stats(c["rows"], "test_acc_mean"), 3)])
    add_table(lines, "DP-SGD and leave-one-out LiRA (Poisson-approx)",
              ["Variant", "lr", "epsilon", "AUC", "TPR@0.1%FPR", "Train acc.", "Test acc."], rows,
              size="\\footnotesize")

    lines.extend(make_observations(all_rows))
    lines.extend(["\\subsection{Roofline and RAM/PRAM interpretation}",
                  "For GEMM I compute intensity as $2MNK/[4(MK+KN+MN)]$, i.e. relative to the minimal "
                  "FP32 traffic; real tiles may read data multiple times. The roofline uses "
                  "theoretical 6.5~TFLOP/s and 256~GB/s, not a declared peak measurement. "
                  "In the CREW PRAM model, $n\\times n$ multiplication has work $O(n^3)$ and span $O(\\log n)$ "
                  "with $O(n^3)$ processors; on the GTX 1070 the limit is 15 SMs, so this is "
                  "a theoretical analysis, not a promise of speedup.", ""])
    with open(path, "w") as handle:
        handle.write("\n".join(lines))


def main():
    require(os.path.isdir(RES), f"Directory {RES} does not exist")
    all_rows, all_groups = {}, {}
    for name in SPECS:
        all_rows[name], all_groups[name] = read_rows(name)
    validate_stream_counters(all_rows["streams"])
    summaries, combined, validation = make_summaries(all_rows, all_groups)
    os.makedirs(DOCS, exist_ok=True)
    require(os.stat(RES).st_dev == os.stat(DOCS).st_dev,
            "results/ and docs/ must be on the same filesystem for safe publication")

    publish = []
    with tempfile.TemporaryDirectory(prefix=".m4_analysis_", dir=RES) as tmp:
        for name, spec in SPECS.items():
            summary_path = os.path.join(tmp, f"summary_{name}.csv")
            fields = spec["groups"] + ["metric", "median", "stddev", "min", "max", "reps"]
            write_csv(summary_path, fields, summaries[name])
            publish.append((summary_path, os.path.join(RES, f"m4_{name}_summary.csv")))
            if "final_raw" in spec:
                raw_copy = os.path.join(tmp, f"raw_{name}.csv")
                shutil.copyfile(os.path.join(RES, spec["raw"]), raw_copy)
                publish.append((raw_copy, os.path.join(RES, spec["final_raw"])))
        combined_path = os.path.join(tmp, "m4_summary.csv")
        combined_fields = ["series"]
        for row in combined:
            for field in row:
                if field not in combined_fields:
                    combined_fields.append(field)
        write_csv(combined_path, combined_fields, combined)
        publish.append((combined_path, os.path.join(RES, "m4_summary.csv")))
        validation_path = os.path.join(tmp, "m4_validation.csv")
        write_csv(validation_path, ["series", "raw_file", "rows", "configurations", "min_reps", "status"], validation)
        publish.append((validation_path, os.path.join(RES, "m4_validation.csv")))

        plot_scaling_strong(all_rows["scaling_strong"], tmp)
        plot_scaling_weak(all_rows["scaling_weak"], tmp)
        plot_models(all_rows["models"], tmp)
        plot_split(all_rows["split"], tmp)
        plot_lira(all_rows["lira_dp"], tmp)
        plot_gemm(all_rows["gemm"], tmp)
        plot_roofline(all_rows["gemm"], tmp)
        plot_model_scaling(all_rows["model_scaling"], tmp)
        plot_vram(all_rows["vram"], tmp)
        plot_pcie(all_rows["pcie"], tmp)
        plot_streams(all_rows["streams"], tmp)
        for filename in ["scaling_strong_v1.png", "scaling_weak_v1.png", "models_v4.png", "split_v6.png",
                         "lira_dp.png", "gemm_bench.png", "m4_roofline.png", "m4_model_scaling.png",
                         "m4_vram.png", "m4_pcie.png", "m4_streams.png"]:
            source = os.path.join(tmp, filename)
            require(os.path.isfile(source), f"{filename} was not generated")
            publish.append((source, os.path.join(RES, filename)))
        tex_path = os.path.join(tmp, "m4_results.tex")
        make_tex(all_rows, tex_path)
        publish.append((tex_path, os.path.join(DOCS, "m4_results.tex")))

        for source, destination in publish:
            os.replace(source, destination)
    print(f"OK: {len(SPECS)} series, >= {MIN_REPS} reps; published {len(publish)} artifacts in {RES}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ANALYSIS ABORTED: {exc}", file=sys.stderr)
        sys.exit(1)
