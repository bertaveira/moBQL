"""moradix performance benchmark — apples-to-apples with cub.

Measures `radix_sort_keys[U64]` and `radix_sort_pairs[U64, U32]` at
10K/100K/1M/10M elements. Inputs are random u64 keys (and sequential u32
values for pairs, matching the cub bench).

Timing covers ONLY the sort kernels + sync — no upload/download.
"""

from std.time import perf_counter_ns
from std.random import seed, rand
from std.memory import alloc, memcpy
from std.gpu.host import DeviceContext, DeviceBuffer

from moradix import radix_sort_keys, radix_sort_pairs


comptime U32 = DType.uint32
comptime U64 = DType.uint64
comptime _N_WARMUP: Int = 1
comptime _N_RUNS: Int = 5


def _gen_random_u64(n: Int, seed_v: Int) -> UnsafePointer[UInt64, MutAnyOrigin]:
    seed(seed_v)
    var raw = alloc[UInt32](n * 2)
    rand(raw, n * 2)
    var keys = alloc[UInt64](n)
    for i in range(n):
        keys[i] = (UInt64(raw[2 * i]) << UInt64(32)) | UInt64(raw[2 * i + 1])
    raw.free()
    return keys


@always_inline
def _ms_since(t0: UInt) -> Float64:
    return Float64(perf_counter_ns() - t0) / 1.0e6


def bench_keys(ctx: DeviceContext, n: Int) raises -> Float64:
    """Returns avg ms over `_N_RUNS` runs (after `_N_WARMUP` warmups)."""
    var host = _gen_random_u64(n, 42 + n)
    var hbuf = ctx.enqueue_create_host_buffer[U64](n)
    memcpy(dest=hbuf.unsafe_ptr(), src=host, count=n)

    # warmup
    for _ in range(_N_WARMUP):
        var d_a = ctx.enqueue_create_buffer[U64](n)
        var d_b = ctx.enqueue_create_buffer[U64](n)
        ctx.enqueue_copy(d_a, hbuf)
        var sorted = radix_sort_keys[U64](ctx, d_a^, d_b^, n)
        ctx.synchronize()
        _ = sorted^

    var total: Float64 = 0.0
    for _ in range(_N_RUNS):
        var d_a = ctx.enqueue_create_buffer[U64](n)
        var d_b = ctx.enqueue_create_buffer[U64](n)
        ctx.enqueue_copy(d_a, hbuf)
        ctx.synchronize()
        var t0 = perf_counter_ns()
        var sorted = radix_sort_keys[U64](ctx, d_a^, d_b^, n)
        ctx.synchronize()
        total += _ms_since(t0)
        _ = sorted^

    host.free()
    return total / Float64(_N_RUNS)


def bench_pairs(ctx: DeviceContext, n: Int) raises -> Float64:
    """Returns avg ms over `_N_RUNS` runs (after `_N_WARMUP` warmups)."""
    var host_k = _gen_random_u64(n, 1234 + n)
    var hk = ctx.enqueue_create_host_buffer[U64](n)
    var hv = ctx.enqueue_create_host_buffer[U32](n)
    memcpy(dest=hk.unsafe_ptr(), src=host_k, count=n)
    var hvp = hv.unsafe_ptr()
    for i in range(n):
        hvp[i] = UInt32(i)

    # warmup
    for _ in range(_N_WARMUP):
        var d_ka = ctx.enqueue_create_buffer[U64](n)
        var d_kb = ctx.enqueue_create_buffer[U64](n)
        var d_va = ctx.enqueue_create_buffer[U32](n)
        var d_vb = ctx.enqueue_create_buffer[U32](n)
        ctx.enqueue_copy(d_ka, hk)
        ctx.enqueue_copy(d_va, hv)
        var (sk, sv) = radix_sort_pairs[U64, U32](
            ctx, d_ka^, d_kb^, d_va^, d_vb^, n
        )
        ctx.synchronize()
        _ = sk^
        _ = sv^

    var total: Float64 = 0.0
    for _ in range(_N_RUNS):
        var d_ka = ctx.enqueue_create_buffer[U64](n)
        var d_kb = ctx.enqueue_create_buffer[U64](n)
        var d_va = ctx.enqueue_create_buffer[U32](n)
        var d_vb = ctx.enqueue_create_buffer[U32](n)
        ctx.enqueue_copy(d_ka, hk)
        ctx.enqueue_copy(d_va, hv)
        ctx.synchronize()
        var t0 = perf_counter_ns()
        var (sk, sv) = radix_sort_pairs[U64, U32](
            ctx, d_ka^, d_kb^, d_va^, d_vb^, n
        )
        ctx.synchronize()
        total += _ms_since(t0)
        _ = sk^
        _ = sv^

    host_k.free()
    return total / Float64(_N_RUNS)


def main() raises:
    print("================================================================")
    print("moradix Benchmark (apples-to-apples with cub)")
    print("================================================================")

    var ctx = DeviceContext()
    var sizes = [10_000, 100_000, 1_000_000, 10_000_000]
    var labels = ["10K", "100K", "1M", "10M"]

    print("\n--- SORT KEYS: u64 keys (full 64 bits) ---")
    for i in range(len(sizes)):
        var ms = bench_keys(ctx, sizes[i])
        print("  ", labels[i], "elements:", ms, "ms")

    print("\n--- SORT PAIRS: u64 keys + u32 values (full 64 bits) ---")
    for i in range(len(sizes)):
        var ms = bench_pairs(ctx, sizes[i])
        print("  ", labels[i], "elements:", ms, "ms")

    print("\n================================================================")
    print("Done.")
