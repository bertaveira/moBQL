"""Correctness tests for `radix_sort_pairs[DType.uint64, DType.uint32]`."""

from std.testing import assert_equal, assert_true
from std.memory import alloc, memcpy
from std.random import rand, seed
from std.gpu.host import DeviceContext

from moradix import radix_sort_pairs


comptime U32 = DType.uint32
comptime U64 = DType.uint64


def _is_sorted_ascending(p: UnsafePointer[UInt64, MutAnyOrigin], n: Int) -> Bool:
    for i in range(1, n):
        if p[i - 1] > p[i]:
            return False
    return True


def test_pairs_basic() raises:
    """Pairs sort: keys ascend, values follow."""
    var ctx = DeviceContext()
    var n = 1000

    var host_keys = alloc[UInt64](n)
    var host_vals = alloc[UInt32](n)
    for i in range(n):
        host_keys[i] = UInt64(n - 1 - i)
        host_vals[i] = UInt32(i)  # value = original position

    var d_ka = ctx.enqueue_create_buffer[U64](n)
    var d_kb = ctx.enqueue_create_buffer[U64](n)
    var d_va = ctx.enqueue_create_buffer[U32](n)
    var d_vb = ctx.enqueue_create_buffer[U32](n)

    var h_k = ctx.enqueue_create_host_buffer[U64](n)
    var h_v = ctx.enqueue_create_host_buffer[U32](n)
    memcpy(dest=h_k.unsafe_ptr(), src=host_keys, count=n)
    memcpy(dest=h_v.unsafe_ptr(), src=host_vals, count=n)
    ctx.enqueue_copy(d_ka, h_k)
    ctx.enqueue_copy(d_va, h_v)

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

    assert_true(_is_sorted_ascending(out_k, n))
    # key i should pair with original position (n - 1 - i).
    for i in range(n):
        assert_equal(Int(out_k[i]), i)
        assert_equal(Int(out_v[i]), n - 1 - i)

    out_k.free()
    out_v.free()
    host_keys.free()
    host_vals.free()


def test_pairs_random_10k() raises:
    """10K random key+value pairs — verify k:v consistency post-sort."""
    var ctx = DeviceContext()
    var n = 10_000
    seed(7)

    var host_keys = alloc[UInt64](n)
    var host_vals = alloc[UInt32](n)
    var raw = alloc[UInt32](n * 2)
    rand(raw, n * 2)
    for i in range(n):
        host_keys[i] = (
            (UInt64(raw[2 * i]) << UInt64(32)) | UInt64(raw[2 * i + 1])
        )
        host_vals[i] = UInt32(i)
    raw.free()

    # Save key→value mapping for post-sort verification.
    var k_to_v = alloc[UInt32](n)
    for i in range(n):
        k_to_v[i] = host_vals[i]  # by position; we'll find by-key after sort

    var d_ka = ctx.enqueue_create_buffer[U64](n)
    var d_kb = ctx.enqueue_create_buffer[U64](n)
    var d_va = ctx.enqueue_create_buffer[U32](n)
    var d_vb = ctx.enqueue_create_buffer[U32](n)
    var h_k = ctx.enqueue_create_host_buffer[U64](n)
    var h_v = ctx.enqueue_create_host_buffer[U32](n)
    memcpy(dest=h_k.unsafe_ptr(), src=host_keys, count=n)
    memcpy(dest=h_v.unsafe_ptr(), src=host_vals, count=n)
    ctx.enqueue_copy(d_ka, h_k)
    ctx.enqueue_copy(d_va, h_v)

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

    assert_true(_is_sorted_ascending(out_k, n))

    # For each output (key, value), verify that host_keys[value] == key.
    for i in range(n):
        var v = Int(out_v[i])
        assert_true(v >= 0)
        assert_true(v < n)
        assert_equal(Int(host_keys[v]), Int(out_k[i]))

    out_k.free()
    out_v.free()
    k_to_v.free()
    host_keys.free()
    host_vals.free()


def main() raises:
    test_pairs_basic()
    test_pairs_random_10k()
    print("test_pairs: all 2 tests passed")
