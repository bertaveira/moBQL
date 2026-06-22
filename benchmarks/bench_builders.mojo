"""Benchmark: CPU vs GPU BVH builders.

Compares build times for:
  - CPU spatial median vs CPU LBVH vs GPU LBVH
  - End-to-end: build + closest-point query batch

Uses random point clouds of varying sizes.
"""

from std.time import perf_counter_ns
from std.memory import UnsafePointer, alloc
from std.random import rand
from std.gpu.host import DeviceContext

from mobql.vec3 import Vec3
from mobql.cpu.builders.spatial_median import build_spatial_median as cpu_build_spatial_median
from mobql.cpu.builders.lbvh import build_lbvh as cpu_build_lbvh
from mobql.builders.config import BuildConfig
from mobql.cpu.queries.closest_point import find_closest_point
from mobql.queries.kernels import closest_point
from mobql.builders.lbvh import build_lbvh
from mobql.builders.spatial_median import build_spatial_median as gpu_build_spatial_median


comptime F32 = DType.float32


def _make_random_points(n: Int) -> UnsafePointer[Vec3[F32], MutAnyOrigin]:
    """Generate n random 3D points in [0, 100)^3."""
    var raw = alloc[Float32](n * 4)
    rand(raw, n * 4)
    var points = alloc[Vec3[F32]](n)
    for i in range(n):
        points[i] = Vec3[F32](
            raw[i * 4] * 100.0,
            raw[i * 4 + 1] * 100.0,
            raw[i * 4 + 2] * 100.0,
        )
    raw.free()
    return points


def _fmt(ns: UInt) -> String:
    """Format nanoseconds as human-readable string."""
    if ns < 1000:
        return String(ns) + " ns"
    elif ns < 1_000_000:
        var us = ns * 10 // 1000
        return String(us // 10) + "." + String(us % 10) + " us"
    elif ns < 1_000_000_000:
        var ms10 = ns * 10 // 1_000_000
        return String(ms10 // 10) + "." + String(ms10 % 10) + " ms"
    else:
        var s100 = ns * 100 // 1_000_000_000
        return String(s100 // 100) + "." + String((s100 % 100) // 10) + String(s100 % 10) + " s"


def _speedup(cpu_ns: UInt, gpu_ns: UInt) -> String:
    if gpu_ns <= 0 or cpu_ns <= 0:
        return "N/A"
    if gpu_ns < cpu_ns:
        var x10 = cpu_ns * 10 // gpu_ns
        return String(x10 // 10) + "." + String(x10 % 10) + "x GPU faster"
    elif cpu_ns < gpu_ns:
        var x10 = gpu_ns * 10 // cpu_ns
        return String(x10 // 10) + "." + String(x10 % 10) + "x CPU faster"
    else:
        return "1.0x (tie)"


def _header(title: String):
    print("\n" + "-" * 64)
    print(title)
    print("-" * 64)


def _row(label: String, ns: UInt):
    # Pad label to 36 chars
    var padded = label
    while len(padded) < 36:
        padded += " "
    print("  " + padded + _fmt(ns))


# ── Build-only benchmarks ──


def bench_build_lbvh(
    ctx: DeviceContext,
    points: UnsafePointer[Vec3[F32], MutAnyOrigin],
    n: Int,
    config: BuildConfig,
) raises -> Tuple[UInt, UInt]:
    """Returns (cpu_ns, gpu_ns) for LBVH build."""
    var t0 = perf_counter_ns()
    var bvh_cpu = cpu_build_lbvh(points, n, config)
    var t1 = perf_counter_ns()
    var cpu_ns = t1 - t0

    t0 = perf_counter_ns()
    var dbvh = build_lbvh(ctx, points, n, config)
    t1 = perf_counter_ns()
    var gpu_ns = t1 - t0

    return (cpu_ns, gpu_ns)


# ── End-to-end: build + query ──


def bench_e2e_closest_point(
    ctx: DeviceContext,
    points: UnsafePointer[Vec3[F32], MutAnyOrigin],
    n: Int,
    queries: UnsafePointer[Vec3[F32], MutAnyOrigin],
    nq: Int,
    config: BuildConfig,
) raises -> Tuple[UInt, UInt, UInt]:
    """Returns (cpu_sm_ns, cpu_lbvh_ns, gpu_lbvh_ns) end-to-end."""

    # CPU spatial median: build + query
    var t0 = perf_counter_ns()
    var bvh_sm = cpu_build_spatial_median(points, n, config)
    for i in range(nq):
        var res = find_closest_point(bvh_sm, points, queries[i])
        _ = res
    var t1 = perf_counter_ns()
    var cpu_sm = t1 - t0

    # CPU LBVH: build + query
    t0 = perf_counter_ns()
    var bvh_lb = cpu_build_lbvh(points, n, config)
    for i in range(nq):
        var res = find_closest_point(bvh_lb, points, queries[i])
        _ = res
    t1 = perf_counter_ns()
    var cpu_lb = t1 - t0

    # GPU LBVH: build + query
    t0 = perf_counter_ns()
    var dbvh_lb = build_lbvh(ctx, points, n, config)
    var result_ids = alloc[UInt32](nq)
    var result_dists = alloc[Float32](nq)
    closest_point(ctx, dbvh_lb, queries, nq, result_ids, result_dists)
    t1 = perf_counter_ns()
    var gpu_lb = t1 - t0
    result_ids.free()
    result_dists.free()

    return (cpu_sm, cpu_lb, gpu_lb)


# ── Main ──


def main() raises:
    var ctx = DeviceContext()

    print("=" * 64)
    print("moBQL Benchmark: CPU vs GPU Builders")
    print("=" * 64)

    var sizes = [1_000, 10_000, 100_000, 500_000]
    var config = BuildConfig(max_leaf_size=4)

    # ── Part 1: Build-only times ──
    _header("PART 1: Build Times (build only, no queries)")

    for si in range(len(sizes)):
        var n = sizes[si]
        var points = _make_random_points(n)

        print("\n  [" + String(n) + " points]")

        var t0 = perf_counter_ns()
        var bvh_sm = cpu_build_spatial_median(points, n, config)
        var t1 = perf_counter_ns()
        _row("CPU spatial median", t1 - t0)

        var lb = bench_build_lbvh(ctx, points, n, config)
        _row("CPU LBVH", lb[0])
        _row("GPU LBVH", lb[1])
        print("    " + _speedup(lb[0], lb[1]))

        t0 = perf_counter_ns()
        var dbvh_sm = gpu_build_spatial_median(ctx, points, n, config)
        t1 = perf_counter_ns()
        _row("GPU spatial median", t1 - t0)
        print("    " + _speedup(t1 - t0, lb[1]) + " (vs GPU LBVH)")

        points.free()

    # ── Part 2: End-to-end (build + 1000 closest-point queries) ──
    _header("PART 2: End-to-End (build + 1000 closest-point queries)")

    for si in range(len(sizes)):
        var n = sizes[si]
        var points = _make_random_points(n)
        var nq = 1000
        var queries = _make_random_points(nq)

        print("\n  [" + String(n) + " points, " + String(nq) + " queries]")

        var e2e = bench_e2e_closest_point(ctx, points, n, queries, nq, config)

        _row("CPU spatial median (build+query)", e2e[0])
        _row("CPU LBVH (build+query)", e2e[1])
        _row("GPU LBVH (build+query)", e2e[2])
        print("    " + _speedup(e2e[1], e2e[2]))

        queries.free()
        points.free()

    # ── Part 3: Build scaling (larger sizes if feasible) ──
    _header("PART 3: Build Scaling (LBVH vs GPU spatial median, max_leaf_size=4)")

    var big_sizes = [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 10_000_000]

    print("\n  Points       CPU LBVH       GPU LBVH       GPU SM         LBVH Speedup")

    for si in range(len(big_sizes)):
        var n = big_sizes[si]
        var points = _make_random_points(n)

        var t0 = perf_counter_ns()
        var bvh_cpu = cpu_build_lbvh(points, n, config)
        var t1 = perf_counter_ns()
        var cpu_ns = t1 - t0

        t0 = perf_counter_ns()
        var dbvh = build_lbvh(ctx, points, n, config)
        t1 = perf_counter_ns()
        var gpu_ns = t1 - t0

        t0 = perf_counter_ns()
        var dbvh_sm = gpu_build_spatial_median(ctx, points, n, config)
        t1 = perf_counter_ns()
        var gpu_sm_ns = t1 - t0

        print(
            "  " + String(n)
            + "    " + _fmt(cpu_ns)
            + "    " + _fmt(gpu_ns)
            + "    " + _fmt(gpu_sm_ns)
            + "    " + _speedup(cpu_ns, gpu_ns)
        )

        points.free()

    print("\n" + "=" * 64)
    print("Done.")
