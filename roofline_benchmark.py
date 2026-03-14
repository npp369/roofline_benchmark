"""
Roofline Model Benchmark for GPU (PyTorch)

The roofline model characterizes kernel performance by two ceilings:
  1. Peak compute throughput (FLOP/s)
  2. Peak memory bandwidth (bytes/s)

A kernel's achievable performance is:
  perf = min(peak_compute, peak_bandwidth * operational_intensity)

where operational_intensity = FLOPs / bytes_transferred.

This script:
  - Measures the actual peak memory bandwidth (vector copy)
  - Measures the actual peak FP32 compute (FMA-heavy GEMM)
  - Runs synthetic kernels at varying operational intensities
  - Plots the roofline with measured data points
"""

import time
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEVICE = torch.device("cuda")
WARMUP = 5
REPEATS = 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def benchmark(fn, warmup=WARMUP, repeats=REPEATS):
    """Run fn, return median wall-clock seconds per call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(repeats):
        t0 = sync_time()
        fn()
        t1 = sync_time()
        times.append(t1 - t0)
    return float(np.median(times))


# ---------------------------------------------------------------------------
# 1. Peak memory bandwidth (stream-copy style)
# ---------------------------------------------------------------------------
def measure_peak_bandwidth():
    print("=" * 60)
    print("1. Measuring peak memory bandwidth (vector copy)")
    print("=" * 60)

    N = 256 * 1024 * 1024  # 256M floats = 1 GB
    a = torch.randn(N, device=DEVICE, dtype=torch.float32)
    b = torch.empty_like(a)

    bytes_moved = 2 * a.nbytes  # read a + write b

    def copy_kernel():
        b.copy_(a)

    dt = benchmark(copy_kernel)
    bw = bytes_moved / dt  # bytes/s
    print(f"  Vector size : {a.nbytes / 1e9:.2f} GB")
    print(f"  Time        : {dt * 1e3:.3f} ms")
    print(f"  Bandwidth   : {bw / 1e9:.1f} GB/s")
    del a, b
    torch.cuda.empty_cache()
    return bw


# ---------------------------------------------------------------------------
# 2. Peak compute throughput (large GEMM → FMA-bound)
# ---------------------------------------------------------------------------
def measure_peak_compute():
    print()
    print("=" * 60)
    print("2. Measuring peak FP32 compute (SGEMM)")
    print("=" * 60)

    M = 4096
    a = torch.randn(M, M, device=DEVICE, dtype=torch.float32)
    b = torch.randn(M, M, device=DEVICE, dtype=torch.float32)

    flops_per_gemm = 2 * M ** 3  # standard GEMM FLOP count

    def gemm():
        torch.mm(a, b)

    dt = benchmark(gemm)
    gflops = flops_per_gemm / dt
    print(f"  Matrix size : {M}x{M}")
    print(f"  Time        : {dt * 1e3:.3f} ms")
    print(f"  Throughput  : {gflops / 1e12:.2f} TFLOP/s")
    del a, b
    torch.cuda.empty_cache()
    return gflops


# ---------------------------------------------------------------------------
# 3. Synthetic kernels at varying operational intensities
# ---------------------------------------------------------------------------
def run_kernel_at_intensity(target_oi, vec_bytes=512 * 1024 * 1024):
    """
    Create a workload with a target operational intensity (FLOP/byte).

    Strategy: load a vector of `vec_bytes` bytes, then perform `k` chained
    FMA operations on every element.  Each FMA = 2 FLOP.
      total_bytes = 2 * vec_bytes          (read + write)
      total_flop  = N * k * 2             (k FMAs of 2 FLOP each)
      OI          = total_flop / total_bytes = k * 2 / 2 = k  (approx)

    So k ≈ target_oi gives us the desired intensity.
    """
    N = vec_bytes // 4  # float32
    x = torch.randn(N, device=DEVICE, dtype=torch.float32)
    out = torch.empty_like(x)

    k = max(1, int(round(target_oi)))
    total_bytes = 2 * x.nbytes  # read x + write out
    total_flops = N * k * 2  # k FMAs, each 2 FLOP
    actual_oi = total_flops / total_bytes

    # Build a function that chains k multiply-adds
    alpha = torch.tensor(1.00001, device=DEVICE, dtype=torch.float32)
    beta = torch.tensor(0.99999, device=DEVICE, dtype=torch.float32)

    def kernel():
        y = x
        for _ in range(k):
            y = torch.addcmul(beta.expand_as(y), y, alpha.expand_as(y))
        out.copy_(y)

    dt = benchmark(kernel, warmup=3, repeats=10)
    achieved_flops = total_flops / dt
    return actual_oi, achieved_flops


def run_gemm_at_size(M):
    """GEMM workloads naturally sit at high operational intensity."""
    a = torch.randn(M, M, device=DEVICE, dtype=torch.float32)
    b = torch.randn(M, M, device=DEVICE, dtype=torch.float32)

    total_flops = 2 * M ** 3
    # bytes: read A + read B + write C
    total_bytes = 3 * M * M * 4
    oi = total_flops / total_bytes

    def gemm():
        torch.mm(a, b)

    dt = benchmark(gemm, warmup=3, repeats=10)
    achieved_flops = total_flops / dt
    del a, b
    torch.cuda.empty_cache()
    return oi, achieved_flops


def sweep_operational_intensities():
    print()
    print("=" * 60)
    print("3. Sweeping operational intensity (element-wise kernels)")
    print("=" * 60)

    oi_targets = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256]
    results = []
    for target in oi_targets:
        oi, flops = run_kernel_at_intensity(target)
        gflops = flops / 1e9
        print(f"  OI={oi:7.1f} FLOP/B  →  {gflops:10.1f} GFLOP/s")
        results.append((oi, flops))

    # Add GEMM data points (high OI)
    print()
    print("  GEMM data points:")
    for M in [512, 1024, 2048, 4096]:
        oi, flops = run_gemm_at_size(M)
        gflops = flops / 1e9
        print(f"  GEMM {M:4d}x{M:4d}  OI={oi:7.1f} FLOP/B  →  {gflops:10.1f} GFLOP/s")
        results.append((oi, flops))

    return results


# ---------------------------------------------------------------------------
# 4. Plot the roofline
# ---------------------------------------------------------------------------
def plot_roofline(peak_bw, peak_compute, data_points):
    print()
    print("=" * 60)
    print("4. Generating roofline plot → roofline.png")
    print("=" * 60)

    fig, ax = plt.subplots(figsize=(12, 7))

    # Roofline ceilings
    oi_range = np.logspace(-1, 4, 500)
    ridge_point = peak_compute / peak_bw  # FLOP/byte where ceilings meet
    roofline = np.minimum(peak_compute, peak_bw * oi_range)

    ax.loglog(oi_range, roofline / 1e12, "k-", linewidth=2.5, label="Roofline bound")

    # Ridge point
    ax.axvline(ridge_point, color="gray", linestyle="--", alpha=0.5)
    ax.annotate(
        f"Ridge point\n({ridge_point:.1f} FLOP/B)",
        xy=(ridge_point, peak_compute / 1e12),
        xytext=(ridge_point * 3, peak_compute / 1e12 * 0.4),
        arrowprops=dict(arrowstyle="->", color="gray"),
        fontsize=10,
        color="gray",
    )

    # Shade regions
    ax.fill_between(
        oi_range[oi_range <= ridge_point],
        0,
        (peak_bw * oi_range[oi_range <= ridge_point]) / 1e12,
        alpha=0.07,
        color="blue",
        label="Memory-bound region",
    )
    ax.fill_between(
        oi_range[oi_range >= ridge_point],
        0,
        np.full(np.sum(oi_range >= ridge_point), peak_compute / 1e12),
        alpha=0.07,
        color="red",
        label="Compute-bound region",
    )

    # Measured data points
    ois = [d[0] for d in data_points]
    perfs = [d[1] / 1e12 for d in data_points]
    ax.loglog(ois, perfs, "o", color="tab:blue", markersize=8, label="Measured kernels", zorder=5)

    # Labels
    ax.set_xlabel("Operational Intensity (FLOP / Byte)", fontsize=13)
    ax.set_ylabel("Performance (TFLOP/s)", fontsize=13)

    gpu_name = torch.cuda.get_device_name(0)
    ax.set_title(f"Empirical Roofline Model — {gpu_name}", fontsize=15)

    # Annotate ceilings
    ax.text(
        oi_range[-1] * 0.5,
        peak_compute / 1e12 * 1.10,
        f"Peak compute: {peak_compute / 1e12:.1f} TFLOP/s",
        fontsize=10,
        ha="right",
        color="darkred",
    )
    ax.text(
        0.15,
        peak_bw * 0.15 / 1e12 * 1.3,
        f"Peak BW: {peak_bw / 1e9:.0f} GB/s",
        fontsize=10,
        rotation=38,
        color="darkblue",
    )

    ax.set_xlim(0.1, 1e4)
    ax.set_ylim(1e-2, peak_compute / 1e12 * 3)
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("roofline.png", dpi=150)
    print(f"  Saved to roofline.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"\nGPU: {gpu_name}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}\n")

    peak_bw = measure_peak_bandwidth()
    peak_compute = measure_peak_compute()

    ridge = peak_compute / peak_bw
    print()
    print(f"  *** Ridge point: {ridge:.1f} FLOP/Byte ***")
    print(f"  (Below this OI → memory-bound; above → compute-bound)")

    data_points = sweep_operational_intensities()

    plot_roofline(peak_bw, peak_compute, data_points)

    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  GPU               : {gpu_name}")
    print(f"  Measured peak BW  : {peak_bw / 1e9:.1f} GB/s")
    print(f"  Measured peak FP32: {peak_compute / 1e12:.2f} TFLOP/s")
    print(f"  Ridge point       : {ridge:.1f} FLOP/Byte")
    print()


if __name__ == "__main__":
    main()
