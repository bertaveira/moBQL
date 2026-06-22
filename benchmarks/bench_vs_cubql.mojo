"""moBQL benchmark — apples-to-apples mirror of `benchmarks/bench_cubql.cu`.

Runs the same workload shapes as the cuBQL reference benchmark so the two
outputs can be placed side-by-side:

  - BUILD: 10K / 100K / 1M / 10M points, both `build_lbvh`
    (cuBQL `radixBuilder` analog) and `build_spatial_median`
    (cuBQL `gpuBuilder` analog), 1 warmup + 5 timed runs.
  - QUERIES: 1M points, 10K queries, closest-point + kNN k=10,
    1 warmup + 5 timed runs.

Timing wraps `enqueue_function(...)` + `ctx.synchronize()` in
`perf_counter_ns()`, comparable to cuBQL's `cudaEventRecord` pair (both
measure submit-to-completion wall time on the same GPU).

Inputs are uniform [0, 100)^3 — same distribution as cuBQL's Wang-hash
points but a different RNG. 5-run averaging gives stable numbers.
"""

from std.time import perf_counter_ns
from std.memory import UnsafePointer, alloc
from std.random import rand
from std.gpu.host import DeviceContext, DeviceBuffer

from mobql.vec3 import Vec3
from mobql.bvh import VEC3_F32_COUNT, BinaryBVH
from mobql.builders.config import BuildConfig
from mobql.builders.lbvh import build_lbvh
from mobql.builders.spatial_median import build_spatial_median
from mobql.queries.kernels import closest_point_device, knn_device


comptime F32 = DType.float32
comptime U32 = DType.uint32


def _make_random_points(n: Int) -> UnsafePointer[Vec3[F32], MutAnyOrigin]:
    """Generate n random 3D points in [0, 100)^3 (same distribution as
    cuBQL's Wang-hash kernel, different RNG)."""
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


def _fmt_ms(ns: UInt) -> String:
    """Format nanoseconds as "X.XX ms" — matches cuBQL's `%7.2f ms`."""
    var hundredths = (ns + UInt(5_000)) // UInt(10_000)  # round to 0.01 ms
    var whole = hundredths // UInt(100)
    var frac = hundredths % UInt(100)
    var frac_str = String(frac)
    if frac < UInt(10):
        frac_str = "0" + frac_str
    return String(whole) + "." + frac_str + " ms"


def _print_build_row(label: String, ns: UInt):
    """Format: `  10K      points:     X.XX ms` (cuBQL-style)."""
    var padded = label
    while len(padded) < 8:
        padded += " "
    print("  " + padded + " points:  " + _fmt_ms(ns))


# ── Build benchmarks ──────────────────────────────────────────────────────────

comptime N_BUILD_RUNS: Int = 5


def bench_build_lbvh(
    ctx: DeviceContext,
    points: UnsafePointer[Vec3[F32], MutAnyOrigin],
    n: Int,
    cfg: BuildConfig,
) raises -> UInt:
    """Returns average build wall time over N_BUILD_RUNS runs (after a warmup).
    """
    # warmup
    var warm = build_lbvh(ctx, points, n, cfg)
    _ = warm^
    ctx.synchronize()

    var total = UInt(0)
    for _ in range(N_BUILD_RUNS):
        var t0 = perf_counter_ns()
        var bvh = build_lbvh(ctx, points, n, cfg)
        ctx.synchronize()
        var t1 = perf_counter_ns()
        total += t1 - t0
        _ = bvh^
    return total // UInt(N_BUILD_RUNS)


def bench_build_sm(
    ctx: DeviceContext,
    points: UnsafePointer[Vec3[F32], MutAnyOrigin],
    n: Int,
    cfg: BuildConfig,
) raises -> UInt:
    """Returns average build wall time over N_BUILD_RUNS runs (after a warmup).
    """
    var warm = build_spatial_median(ctx, points, n, cfg)
    _ = warm^
    ctx.synchronize()

    var total = UInt(0)
    for _ in range(N_BUILD_RUNS):
        var t0 = perf_counter_ns()
        var bvh = build_spatial_median(ctx, points, n, cfg)
        ctx.synchronize()
        var t1 = perf_counter_ns()
        total += t1 - t0
        _ = bvh^
    return total // UInt(N_BUILD_RUNS)


def _fmt_ms3(ns: UInt) -> String:
    """Format ns as fixed 3-decimal ms, right-justified to width 9 (matches
    cuBQL's `%9.3f`)."""
    var thousandths = (ns + UInt(500)) // UInt(1_000)  # round to 0.001 ms
    var whole = thousandths // UInt(1_000)
    var frac = thousandths % UInt(1_000)
    var fs = String(frac)
    while len(fs) < 3:
        fs = "0" + fs
    var s = String(whole) + "." + fs
    while len(s) < 9:
        s = " " + s
    return s


def bench_knn(
    ctx: DeviceContext,
    bvh: BinaryBVH,
    d_queries: DeviceBuffer[F32],
    nq: Int,
    k: Int,
    d_ids: DeviceBuffer[U32],
    d_dists: DeviceBuffer[F32],
    d_counts: DeviceBuffer[U32],
) raises -> UInt:
    """Avg kNN wall time over N_BUILD_RUNS runs (kernel + sync only, 1 warmup).
    """
    knn_device(ctx, bvh, d_queries, nq, k, d_ids, d_dists, d_counts)
    ctx.synchronize()
    var total = UInt(0)
    for _ in range(N_BUILD_RUNS):
        var t0 = perf_counter_ns()
        knn_device(ctx, bvh, d_queries, nq, k, d_ids, d_dists, d_counts)
        ctx.synchronize()
        var t1 = perf_counter_ns()
        total += t1 - t0
    return total // UInt(N_BUILD_RUNS)


# ── Main ──────────────────────────────────────────────────────────────────────


def main() raises:
    var ctx = DeviceContext()

    print("=" * 64)
    print("moBQL Benchmark (comparable to cuBQL bench_cubql)")
    print("=" * 64)

    var cfg = BuildConfig(max_leaf_size=4)

    # Sizes match bench_cubql.cu.
    var build_sizes = [10_000, 100_000, 1_000_000, 10_000_000]
    var build_labels = ["10K", "100K", "1M", "10M"]

    # Generate the largest cloud once; smaller sizes are prefixes for any size
    # ≤ 1M (we don't slice the 10M cloud since alloc'ing 10M points is the
    # dominant cost and we'd reuse the buffer just to subset it).
    var n_max = build_sizes[3]
    var points_max = _make_random_points(n_max)

    # ── BUILD: build_lbvh (cuBQL radixBuilder analog) ─────────────────────────
    print("\n--- BUILD: build_lbvh (Morton/LBVH, cuBQL radixBuilder analog) ---")
    for i in range(len(build_sizes)):
        var n = build_sizes[i]
        var ns = bench_build_lbvh(ctx, points_max, n, cfg)
        _print_build_row(build_labels[i], ns)

    # ── BUILD: build_spatial_median (cuBQL gpuBuilder analog) ─────────────────
    print("\n--- BUILD: build_spatial_median (cuBQL gpuBuilder analog) ---")
    for i in range(len(build_sizes)):
        var n = build_sizes[i]
        var ns = bench_build_sm(ctx, points_max, n, cfg)
        _print_build_row(build_labels[i], ns)

    # ── QUERIES: 1M points × 10K queries ──────────────────────────────────────
    # Apples-to-apples with cuBQL: queries and result buffers are pre-uploaded
    # to GPU once; the timed region wraps only kernel launch + synchronize.
    # Mirrors `bench_cubql.cu` which uses cudaEventRecord around the kernel.
    var np = 1_000_000
    var nq = 10_000
    var k_max = 50

    # Build the BVH once over the first NP points using LBVH (matches cuBQL).
    var bvh_q = build_lbvh(ctx, points_max, np, cfg)

    # Generate queries on host, upload to GPU once (matches cuBQL's
    # gen_points_kernel<<<...>>>(d_queries, NQ, 99u) device-resident pattern).
    var queries_host = _make_random_points(nq)
    var query_floats = nq * VEC3_F32_COUNT
    var h_queries = ctx.enqueue_create_host_buffer[F32](query_floats)
    from std.memory import memcpy
    memcpy(
        dest=h_queries.unsafe_ptr(),
        src=queries_host.bitcast[Float32](),
        count=query_floats,
    )
    var d_queries = ctx.enqueue_create_buffer[F32](query_floats)
    ctx.enqueue_copy(d_queries, h_queries)

    var d_ids_cp = ctx.enqueue_create_buffer[DType.uint32](nq)
    var d_dists_cp = ctx.enqueue_create_buffer[F32](nq)
    var d_ids_knn = ctx.enqueue_create_buffer[DType.uint32](nq * k_max)
    var d_dists_knn = ctx.enqueue_create_buffer[F32](nq * k_max)
    var d_counts_knn = ctx.enqueue_create_buffer[DType.uint32](nq)
    ctx.synchronize()

    # Closest point — warmup + 5 timed runs (kernel + sync only).
    closest_point_device(ctx, bvh_q, d_queries, nq, d_ids_cp, d_dists_cp)
    ctx.synchronize()

    var cp_total = UInt(0)
    for _ in range(N_BUILD_RUNS):
        var t0 = perf_counter_ns()
        closest_point_device(ctx, bvh_q, d_queries, nq, d_ids_cp, d_dists_cp)
        ctx.synchronize()
        var t1 = perf_counter_ns()
        cp_total += t1 - t0
    var cp_ms = cp_total // UInt(N_BUILD_RUNS)

    # Throughput (matches cuBQL's "k q/s" suffix): nq * 1e6 / ns_per_run.
    var cp_kqs = UInt(0)
    if cp_ms > UInt(0):
        cp_kqs = UInt(nq) * UInt(1_000_000) // cp_ms

    print(
        "\n--- QUERIES: " + String(np // 1000) + "K points, "
        + String(nq // 1000) + "K queries ---"
    )
    print(
        "  Closest Point:  " + _fmt_ms(cp_ms)
        + "  (" + String(cp_kqs) + " k q/s)"
    )

    # ── kNN sweep: k in {1,4,10,50} × N in {100K,1M,10M} ──────────────────────
    var sweep_sizes = [100_000, 1_000_000, 10_000_000]
    var sweep_labels = ["100K", "1M", "10M"]
    var ks = [1, 4, 10, 50]

    print(
        "\n--- kNN SWEEP: " + String(nq // 1000)
        + "K queries, avg ms (k along columns) ---"
    )
    # Header: "  " + N(8) + " " + four right-justified width-9 columns.
    var hdr = "  "
    var hn = String("N")
    while len(hn) < 8:
        hn += " "
    hdr += hn
    var kcols = ["k=1", "k=4", "k=10", "k=50"]
    for c in range(len(kcols)):
        var cc = String(kcols[c])
        while len(cc) < 9:
            cc = " " + cc
        hdr += " " + cc
    print(hdr)

    for si in range(len(sweep_sizes)):
        var n = sweep_sizes[si]
        var bvh_s = build_lbvh(ctx, points_max, n, cfg)
        var row = String("  ")
        var padded = String(sweep_labels[si])
        while len(padded) < 8:
            padded += " "
        row += padded
        for ki in range(len(ks)):
            var ns = bench_knn(
                ctx, bvh_s, d_queries, nq, ks[ki],
                d_ids_knn, d_dists_knn, d_counts_knn,
            )
            row += " " + _fmt_ms3(ns)
        print(row)
        _ = bvh_s^

    # ── Cleanup ───────────────────────────────────────────────────────────────
    queries_host.free()
    points_max.free()
    _ = bvh_q^

    print("\n" + "=" * 64)
    print("Done.")
