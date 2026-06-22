"""Stress tests for onesweep — 5 random trials at growing sizes.

Onesweep's decoupled lookback chain depends on cross-block memory ordering.
Bugs there manifest as flakes (most trials pass, occasional ones produce
unsorted output). These stress tests catch them by running multiple
independent trials at sizes where the lookback chain is long.
"""

from std.testing import assert_equal, assert_true
from std.memory import alloc, memcpy
from std.random import rand, seed
from std.gpu.host import DeviceContext, DeviceBuffer

from moradix import radix_sort_keys, radix_sort_pairs


comptime U32 = DType.uint32
comptime U64 = DType.uint64

comptime _NUM_TRIALS: Int = 5


def _is_sorted_ascending(p: UnsafePointer[UInt64, MutAnyOrigin], n: Int) -> Bool:
    for i in range(1, n):
        if p[i - 1] > p[i]:
            return False
    return True


def _stress_keys(ctx: DeviceContext, n: Int, base_seed: Int) raises:
    """Run `_NUM_TRIALS` random key-only sorts at size `n`."""
    for trial in range(_NUM_TRIALS):
        seed(base_seed + trial * 100)

        var host = alloc[UInt64](n)
        var raw = alloc[UInt32](n * 2)
        rand(raw, n * 2)
        for i in range(n):
            host[i] = (
                (UInt64(raw[2 * i]) << UInt64(32)) | UInt64(raw[2 * i + 1])
            )
        raw.free()

        var ka = ctx.enqueue_create_buffer[U64](n)
        var kb = ctx.enqueue_create_buffer[U64](n)
        var hbuf = ctx.enqueue_create_host_buffer[U64](n)
        memcpy(dest=hbuf.unsafe_ptr(), src=host, count=n)
        ctx.enqueue_copy(ka, hbuf)

        var sorted = radix_sort_keys[U64](ctx, ka^, kb^, n)

        var out = alloc[UInt64](n)
        var hout = ctx.enqueue_create_host_buffer[U64](n)
        ctx.enqueue_copy(hout, sorted)
        ctx.synchronize()
        memcpy(dest=out, src=hout.unsafe_ptr(), count=n)

        if not _is_sorted_ascending(out, n):
            print(
                "stress KEYS: n=", n, " trial=", trial, " seed=",
                base_seed + trial * 100, " FAILED",
            )
            assert_true(False, "stress keys not sorted")

        out.free()
        host.free()


def _stress_pairs(ctx: DeviceContext, n: Int, base_seed: Int) raises:
    """Run `_NUM_TRIALS` random key+value sorts at size `n`. Verify
    `host_keys[out_v[i]] == out_k[i]` for all i (k:v consistency)."""
    for trial in range(_NUM_TRIALS):
        seed(base_seed + trial * 100)

        var host_k = alloc[UInt64](n)
        var host_v = alloc[UInt32](n)
        var raw = alloc[UInt32](n * 2)
        rand(raw, n * 2)
        for i in range(n):
            host_k[i] = (
                (UInt64(raw[2 * i]) << UInt64(32)) | UInt64(raw[2 * i + 1])
            )
            host_v[i] = UInt32(i)
        raw.free()

        var d_ka = ctx.enqueue_create_buffer[U64](n)
        var d_kb = ctx.enqueue_create_buffer[U64](n)
        var d_va = ctx.enqueue_create_buffer[U32](n)
        var d_vb = ctx.enqueue_create_buffer[U32](n)
        var hk = ctx.enqueue_create_host_buffer[U64](n)
        var hv = ctx.enqueue_create_host_buffer[U32](n)
        memcpy(dest=hk.unsafe_ptr(), src=host_k, count=n)
        memcpy(dest=hv.unsafe_ptr(), src=host_v, count=n)
        ctx.enqueue_copy(d_ka, hk)
        ctx.enqueue_copy(d_va, hv)

        var (sk, sv) = radix_sort_pairs[U64, U32](
            ctx, d_ka^, d_kb^, d_va^, d_vb^, n
        )

        var out_k = alloc[UInt64](n)
        var out_v = alloc[UInt32](n)
        var hk2 = ctx.enqueue_create_host_buffer[U64](n)
        var hv2 = ctx.enqueue_create_host_buffer[U32](n)
        ctx.enqueue_copy(hk2, sk)
        ctx.enqueue_copy(hv2, sv)
        ctx.synchronize()
        memcpy(dest=out_k, src=hk2.unsafe_ptr(), count=n)
        memcpy(dest=out_v, src=hv2.unsafe_ptr(), count=n)

        if not _is_sorted_ascending(out_k, n):
            print(
                "stress PAIRS: n=", n, " trial=", trial, " seed=",
                base_seed + trial * 100, " keys NOT sorted",
            )
            assert_true(False, "stress pairs keys not sorted")

        for i in range(n):
            var v = Int(out_v[i])
            if v < 0 or v >= n:
                assert_true(False, "stress pairs value out of range")
            if Int(host_k[v]) != Int(out_k[i]):
                print(
                    "stress PAIRS: n=", n, " trial=", trial,
                    " k:v inconsistency at i=", i,
                )
                assert_true(False, "stress pairs k:v mismatch")

        out_k.free()
        out_v.free()
        host_k.free()
        host_v.free()


def test_stress_keys_100() raises:
    var ctx = DeviceContext()
    _stress_keys(ctx, 100, 1000)


def test_stress_keys_10k() raises:
    var ctx = DeviceContext()
    _stress_keys(ctx, 10_000, 2000)


def test_stress_keys_1m() raises:
    var ctx = DeviceContext()
    _stress_keys(ctx, 1_000_000, 3000)


def test_stress_keys_10m() raises:
    var ctx = DeviceContext()
    _stress_keys(ctx, 10_000_000, 4000)


def test_stress_pairs_100() raises:
    var ctx = DeviceContext()
    _stress_pairs(ctx, 100, 5000)


def test_stress_pairs_10k() raises:
    var ctx = DeviceContext()
    _stress_pairs(ctx, 10_000, 6000)


def test_stress_pairs_1m() raises:
    var ctx = DeviceContext()
    _stress_pairs(ctx, 1_000_000, 7000)


def test_stress_pairs_10m() raises:
    var ctx = DeviceContext()
    _stress_pairs(ctx, 10_000_000, 8000)


def main() raises:
    test_stress_keys_100()
    print("test_stress_keys_100: 5 trials passed")
    test_stress_keys_10k()
    print("test_stress_keys_10k: 5 trials passed")
    test_stress_keys_1m()
    print("test_stress_keys_1m: 5 trials passed")
    test_stress_keys_10m()
    print("test_stress_keys_10m: 5 trials passed")

    test_stress_pairs_100()
    print("test_stress_pairs_100: 5 trials passed")
    test_stress_pairs_10k()
    print("test_stress_pairs_10k: 5 trials passed")
    test_stress_pairs_1m()
    print("test_stress_pairs_1m: 5 trials passed")
    test_stress_pairs_10m()
    print("test_stress_pairs_10m: 5 trials passed")

    print("test_stress: all 8 tests x 5 trials = 40 sorts passed")
