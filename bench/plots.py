#!/usr/bin/env python3
"""T5.1/T5.2 — wykresy z CSV w results/ do results/*.png.

Użycie: python3 bench/plots.py [results_dir]
Czyta: scaling_v1.csv, scaling_weak_v1.csv, models_v4.csv, split_v6.csv,
       lira_dp.csv, gemm_bench_v3.csv — wykresy robi tylko dla istniejących plików.
"""
import csv
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else "results"


def read_csv(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return list(csv.DictReader(f))


def median_by(rows, key, val):
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(float(r[val]))
    return {k: statistics.median(v) for k, v in groups.items()}


def spread_by(rows, key, val):
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(float(r[val]))
    return {k: (min(v), max(v)) for k, v in groups.items()}


def plot_scaling_strong():
    rows = read_csv("scaling_v1.csv")
    if not rows:
        return
    t = median_by(rows, "threads", "time_s")
    keys = sorted(t, key=int)
    xs = [int(k) for k in keys]
    ys = [t[k] for k in keys]
    t1 = ys[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(xs, ys, "o-")
    a1.set_xlabel("threads")
    a1.set_ylabel("time [s]")
    a1.set_title("v1 strong scaling: time")
    sp = [t1 / y for y in ys]
    eff = [s / x for s, x in zip(sp, xs)]
    a2.plot(xs, sp, "o-", label="speedup")
    a2.plot(xs, xs, "--", label="ideal")
    a2b = a2.twinx()
    a2b.plot(xs, eff, "s-", color="tab:red", label="efficiency")
    a2b.set_ylabel("efficiency")
    a2.set_xlabel("threads")
    a2.set_ylabel("speedup")
    a2.set_title("v1 strong scaling: speedup / efficiency")
    a2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "scaling_strong_v1.png"), dpi=130)


def plot_scaling_weak():
    rows = read_csv("scaling_weak_v1.csv")
    if not rows:
        return
    t = median_by(rows, "threads", "time_s")
    keys = sorted(t, key=int)
    xs = [int(k) for k in keys]
    ys = [t[k] for k in keys]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, "o-")
    ax.set_xlabel("threads")
    ax.set_ylabel("time [s] (work ∝ threads)")
    ax.set_title("v1 weak scaling: time should stay ~constant")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "scaling_weak_v1.png"), dpi=130)


def plot_models_gpu():
    rows = read_csv("models_v4.csv")
    if not rows:
        return
    m = median_by(rows, "models", "time_s")
    keys = sorted(m, key=int)
    xs = [int(k) for k in keys]
    ys = [m[k] for k in keys]
    per = [y / x for x, y in zip(xs, ys)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(xs, ys, "o-")
    a1.set_xlabel("models")
    a1.set_ylabel("time [s]")
    a1.set_title("v4 batched: total time vs #models")
    a2.plot(xs, per, "o-")
    a2.set_xlabel("models")
    a2.set_ylabel("time per model [s]")
    a2.set_title("v4: amortized cost per model (batched)")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "models_v4.png"), dpi=130)


def plot_split():
    rows = read_csv("split_v6.csv")
    if not rows:
        return
    s = median_by(rows, "gpu_models", "time_s")
    keys = sorted(s, key=int)
    xs = [int(k) for k in keys]
    ys = [s[k] for k in keys]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, "o-")
    ax.set_xlabel("models on GPU (rest on CPU)")
    ax.set_ylabel("time [s]")
    ax.set_title("v6 CPU+GPU split (8 models, 10 epochs)")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "split_v6.png"), dpi=130)


def plot_lira_dp():
    rows = read_csv("lira_dp.csv")
    if not rows:
        return
    # mediana AUC/TPR per σ, ε per σ (pierwsza wartość)
    by_sigma = {}
    for r in rows:
        by_sigma.setdefault(r["noise"], []).append(r)
    sigmas = sorted(by_sigma, key=float)
    eps = [float(by_sigma[s][0]["epsilon"]) for s in sigmas]
    auc = [statistics.median(float(r["auc"]) for r in by_sigma[s]) for s in sigmas]
    tpr = [statistics.median(float(r["tpr"]) for r in by_sigma[s]) for s in sigmas]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(eps, auc, "o-")
    a1.set_xlabel("ε (RDP, δ=1e-5)")
    a1.set_ylabel("LiRA AUC")
    a1.set_title("LiRA attack strength vs privacy budget")
    a2.plot(eps, tpr, "o-")
    a2.set_xlabel("ε")
    a2.set_ylabel("TPR @ 0.1% FPR")
    a2.set_title("LiRA TPR@0.1%FPR vs ε")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "lira_dp.png"), dpi=130)


def plot_gemm():
    rows = read_csv("gemm_bench_v3.csv")
    if not rows:
        return
    labels, naive, tiled, vec = [], [], [], []
    for r in rows:
        if r["impl"] != "naive":
            continue
        key = f'{r["variant"]}({r["M"]},{r["N"]},{r["K"]})'
        labels.append(key)
    for r in rows:
        key = f'{r["variant"]}({r["M"]},{r["N"]},{r["K"]})'
        if r["impl"] == "naive":
            naive.append(float(r["gflops"]))
        elif r["impl"] == "tiled" and len(tiled) < len(labels):
            tiled.append(float(r["gflops"]))
        elif r["impl"] == "tiledvec" and len(vec) < len(labels):
            vec.append(float(r["gflops"]))
    x = range(len(labels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar([i - w for i in x], naive, w, label="naive")
    ax.bar(list(x), tiled, w, label="tiled")
    ax.bar([i + w for i in x], vec, w, label="tiled+vec")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("GFLOP/s")
    ax.set_title("GEMM kernels (GTX 1070, peak FP32 ≈ 6500 GFLOP/s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "gemm_bench.png"), dpi=130)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    plot_scaling_strong()
    plot_scaling_weak()
    plot_models_gpu()
    plot_split()
    plot_lira_dp()
    plot_gemm()
    print("wykresy w", RES)
