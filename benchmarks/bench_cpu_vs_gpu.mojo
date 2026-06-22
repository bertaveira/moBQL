"""Benchmark: CPU vs GPU query performance.

Compares closest-point, kNN, and range queries across varying point cloud
and query batch sizes. Reports throughput in queries/second.
"""

from std.time import perf_counter_ns
from std.memory import UnsafePointer, alloc
from std.random import rand
from std.math import sqrt
from std.gpu.host import DeviceContext

from mobql.vec3 import Vec3
from mobql.cpu.bvh import BinaryBVH
from mobql.cpu.builders.spatial_median import build_spatial_median
from mobql.cpu.builders.lbvh import build_lbvh
from mobql.builders.config import BuildConfig
from mobql.cpu.queries.closest_point import find_closest_point
from mobql.cpu.queries.knn import find_knn
from mobql.cpu.queries.range import find_in_range
from mobql.bvh import BinaryBVH as GpuBVH
from mobql.queries.kernels import closest_point, knn, range_query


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


def _make_random_queries(n: Int) -> UnsafePointer[Vec3[F32], MutAnyOrigin]:
    """Generate n random query points in [0, 100)^3."""
    return _make_random_points(n)


def _format_time(ns: UInt) -> String:
    """Format nanoseconds as human-readable string."""
    if ns < 1000:
        return String(ns) + " ns"
    elif ns < 1_000_000:
        return String(ns // 1000) + " us"
    elif ns < 1_000_000_000:
        return String(ns // 1_000_000) + " ms"
    else:
        return String(ns // 1_000_000_000) + "." + String(
            (ns % 1_000_000_000) // 100_000_000
        ) + " s"


def _print_row(label: String, time_ns: UInt, num_queries: Int):
    var qps: UInt = 0
    if time_ns > 0:
        qps = UInt(num_queries) * 1_000_000_000 // time_ns
    print(
        "  " + label + ": " + _format_time(time_ns) + "  (" + String(qps) + " queries/s)"
    )


# ── Build Benchmark ──

def bench_build(
    points: UnsafePointer[Vec3[F32], MutAnyOrigin], num_points: Int
) raises:
    """Benchmark BVH build times for both builders."""
    print("  Build (spatial_median)... ", end="")
    var t0 = perf_counter_ns()
    var bvh_sm = build_spatial_median(points, num_points, BuildConfig(max_leaf_size=4))
    var t1 = perf_counter_ns()
    print(_format_time(t1 - t0))

    print("  Build (lbvh)...          ", end="")
    t0 = perf_counter_ns()
    var bvh_lb = build_lbvh(points, num_points, BuildConfig(max_leaf_size=4))
    t1 = perf_counter_ns()
    print(_format_time(t1 - t0))


# ── Closest Point ──

def bench_closest_cpu(
    bvh: BinaryBVH[F32],
    points: UnsafePointer[Vec3[F32], MutAnyOrigin],
    queries: UnsafePointer[Vec3[F32], MutAnyOrigin],
    nq: Int,
) -> UInt:
    var t0 = perf_counter_ns()
    for i in range(nq):
        var res = find_closest_point(bvh, points, queries[i])
        _ = res
    var t1 = perf_counter_ns()
    return t1 - t0


def bench_closest_gpu(
    ctx: DeviceContext,
    dbvh: GpuBVH,
    queries: UnsafePointer[Vec3[F32], MutAnyOrigin],
    nq: Int,
) raises -> UInt:
    var result_ids = alloc[UInt32](nq)
    var result_dists = alloc[Float32](nq)

    var t0 = perf_counter_ns()
    closest_point(ctx, dbvh, queries, nq, result_ids, result_dists)
    var t1 = perf_counter_ns()

    result_ids.free()
    result_dists.free()
    return t1 - t0


# ── kNN ──

def bench_knn_cpu(
    bvh: BinaryBVH[F32],
    points: UnsafePointer[Vec3[F32], MutAnyOrigin],
    queries: UnsafePointer[Vec3[F32], MutAnyOrigin],
    nq: Int,
    k: Int,
) -> UInt:
    var t0 = perf_counter_ns()
    for i in range(nq):
        var res = find_knn(bvh, points, queries[i], k)
        _ = res^
    var t1 = perf_counter_ns()
    return t1 - t0


def bench_knn_gpu(
    ctx: DeviceContext,
    dbvh: GpuBVH,
    queries: UnsafePointer[Vec3[F32], MutAnyOrigin],
    nq: Int,
    k: Int,
) raises -> UInt:
    var total = nq * k
    var result_ids = alloc[UInt32](total)
    var result_dists = alloc[Float32](total)
    var result_counts = alloc[UInt32](nq)

    var t0 = perf_counter_ns()
    knn(ctx, dbvh, queries, nq, k, result_ids, result_dists, result_counts)
    var t1 = perf_counter_ns()

    result_ids.free()
    result_dists.free()
    result_counts.free()
    return t1 - t0


# ── Range Query ──

def bench_range_cpu(
    bvh: BinaryBVH[F32],
    points: UnsafePointer[Vec3[F32], MutAnyOrigin],
    queries: UnsafePointer[Vec3[F32], MutAnyOrigin],
    nq: Int,
    radius: Float32,
) -> UInt:
    var t0 = perf_counter_ns()
    for i in range(nq):
        var res = find_in_range(bvh, points, queries[i], radius)
        _ = res^
    var t1 = perf_counter_ns()
    return t1 - t0


def bench_range_gpu(
    ctx: DeviceContext,
    dbvh: GpuBVH,
    queries: UnsafePointer[Vec3[F32], MutAnyOrigin],
    nq: Int,
    radius: Float32,
) raises -> UInt:
    var max_per_q = 256
    var result_ids = alloc[UInt32](nq * max_per_q)
    var result_counts = alloc[UInt32](nq)

    var t0 = perf_counter_ns()
    range_query(ctx, dbvh, queries, nq, radius, max_per_q, result_ids, result_counts)
    var t1 = perf_counter_ns()

    result_ids.free()
    result_counts.free()
    return t1 - t0


# ── Main ──

def main() raises:
    var ctx = DeviceContext()

    print("=" * 60)
    print("moBQL Benchmark: CPU vs GPU")
    print("=" * 60)

    # Point cloud sizes to test
    var sizes = [1_000, 10_000, 100_000, 500_000]
    # Query batch sizes
    var query_counts = [1, 10, 100, 1_000, 10_000]

    for si in range(len(sizes)):
        var n = sizes[si]
        print("\n--- Point cloud: " + String(n) + " points ---")

        var points = _make_random_points(n)
        var bvh = build_spatial_median(points, n, BuildConfig(max_leaf_size=4))

        # Build benchmark
        bench_build(points, n)

        # GPU upload
        var dbvh = GpuBVH.from_host(ctx, bvh, points, n)

        for qi in range(len(query_counts)):
            var nq = query_counts[qi]
            if nq > n:
                continue

            var queries = _make_random_queries(nq)

            print("\n  Queries: " + String(nq))

            # Closest point
            var cpu_cp = bench_closest_cpu(bvh, points, queries, nq)
            var gpu_cp = bench_closest_gpu(ctx, dbvh, queries, nq)
            print("  [Closest Point]")
            _print_row("CPU", cpu_cp, nq)
            _print_row("GPU", gpu_cp, nq)
            if gpu_cp > 0 and cpu_cp > 0:
                if gpu_cp < cpu_cp:
                    print("    -> GPU " + String(cpu_cp // gpu_cp) + "x faster")
                else:
                    print("    -> CPU " + String(gpu_cp // cpu_cp) + "x faster")

            # kNN (k=10)
            var k = 10
            var cpu_knn = bench_knn_cpu(bvh, points, queries, nq, k)
            var knn_t = bench_knn_gpu(ctx, dbvh, queries, nq, k)
            print("  [kNN k=" + String(k) + "]")
            _print_row("CPU", cpu_knn, nq)
            _print_row("GPU", knn_t, nq)
            if knn_t > 0 and cpu_knn > 0:
                if knn_t < cpu_knn:
                    print("    -> GPU " + String(cpu_knn // knn_t) + "x faster")
                else:
                    print("    -> CPU " + String(knn_t // cpu_knn) + "x faster")

            # Range query (radius = 5.0)
            var radius = Float32(5.0)
            var cpu_rng = bench_range_cpu(bvh, points, queries, nq, radius)
            var gpu_rng = bench_range_gpu(ctx, dbvh, queries, nq, radius)
            print("  [Range r=5.0]")
            _print_row("CPU", cpu_rng, nq)
            _print_row("GPU", gpu_rng, nq)
            if gpu_rng > 0 and cpu_rng > 0:
                if gpu_rng < cpu_rng:
                    print("    -> GPU " + String(cpu_rng // gpu_rng) + "x faster")
                else:
                    print("    -> CPU " + String(gpu_rng // cpu_rng) + "x faster")

            queries.free()

        points.free()

    print("\n" + "=" * 60)
    print("Done.")
