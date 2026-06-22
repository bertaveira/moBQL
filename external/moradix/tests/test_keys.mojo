"""Correctness tests for `radix_sort_keys[DType.uint64]`."""

from std.testing import assert_equal, assert_true
from std.memory import alloc, memcpy
from std.random import rand, seed
from std.gpu.host import DeviceContext, DeviceBuffer

from moradix import radix_sort_keys


comptime U64 = DType.uint64


def _is_sorted_ascending(p: UnsafePointer[UInt64, MutAnyOrigin], n: Int) -> Bool:
    for i in range(1, n):
        if p[i - 1] > p[i]:
            return False
    return True


def _upload(ctx: DeviceContext, host: UnsafePointer[UInt64, MutAnyOrigin], n: Int) raises -> DeviceBuffer[U64]:
    """Allocate a device buffer of n u64s and copy from host."""
    var d = ctx.enqueue_create_buffer[U64](n)
    var h = ctx.enqueue_create_host_buffer[U64](n)
    memcpy(dest=h.unsafe_ptr(), src=host, count=n)
    ctx.enqueue_copy(d, h)
    return d^


def _download(ctx: DeviceContext, d: DeviceBuffer[U64], n: Int, host: UnsafePointer[UInt64, MutAnyOrigin]) raises:
    var h = ctx.enqueue_create_host_buffer[U64](n)
    ctx.enqueue_copy(h, d)
    ctx.synchronize()
    memcpy(dest=host, src=h.unsafe_ptr(), count=n)


def test_sort_already_sorted() raises:
    """Identity test: already-ascending input stays ascending."""
    var ctx = DeviceContext()
    var n = 1000
    var host = alloc[UInt64](n)
    for i in range(n):
        host[i] = UInt64(i)

    var ka = _upload(ctx, host, n)
    var kb = ctx.enqueue_create_buffer[U64](n)

    var sorted = radix_sort_keys[U64](ctx, ka^, kb^, n)

    var out = alloc[UInt64](n)
    _download(ctx, sorted, n, out)

    assert_true(_is_sorted_ascending(out, n))
    for i in range(n):
        assert_equal(Int(out[i]), i)

    out.free()
    host.free()


def test_sort_reversed() raises:
    """Worst-case reversed input."""
    var ctx = DeviceContext()
    var n = 1000
    var host = alloc[UInt64](n)
    for i in range(n):
        host[i] = UInt64(n - 1 - i)

    var ka = _upload(ctx, host, n)
    var kb = ctx.enqueue_create_buffer[U64](n)

    var sorted = radix_sort_keys[U64](ctx, ka^, kb^, n)

    var out = alloc[UInt64](n)
    _download(ctx, sorted, n, out)

    assert_true(_is_sorted_ascending(out, n))
    for i in range(n):
        assert_equal(Int(out[i]), i)

    out.free()
    host.free()


def test_sort_random_small() raises:
    """100 random u64 keys."""
    var ctx = DeviceContext()
    var n = 100
    seed(42)

    var host = alloc[UInt64](n)
    var raw = alloc[UInt32](n * 2)
    rand(raw, n * 2)
    for i in range(n):
        host[i] = (UInt64(raw[2 * i]) << UInt64(32)) | UInt64(raw[2 * i + 1])
    raw.free()

    # Independent host-side reference sort (insertion sort — small enough).
    var expected = alloc[UInt64](n)
    memcpy(dest=expected, src=host, count=n)
    for i in range(1, n):
        var x = expected[i]
        var j = i - 1
        while j >= 0 and expected[j] > x:
            expected[j + 1] = expected[j]
            j -= 1
        expected[j + 1] = x

    var ka = _upload(ctx, host, n)
    var kb = ctx.enqueue_create_buffer[U64](n)

    var sorted = radix_sort_keys[U64](ctx, ka^, kb^, n)

    var out = alloc[UInt64](n)
    _download(ctx, sorted, n, out)

    assert_true(_is_sorted_ascending(out, n))
    for i in range(n):
        assert_equal(Int(out[i]), Int(expected[i]))

    out.free()
    expected.free()
    host.free()


def test_sort_random_10k() raises:
    """10K random u64 keys — verifies multi-block scatter + scan."""
    var ctx = DeviceContext()
    var n = 10_000
    seed(123)

    var host = alloc[UInt64](n)
    var raw = alloc[UInt32](n * 2)
    rand(raw, n * 2)
    for i in range(n):
        host[i] = (UInt64(raw[2 * i]) << UInt64(32)) | UInt64(raw[2 * i + 1])
    raw.free()

    var ka = _upload(ctx, host, n)
    var kb = ctx.enqueue_create_buffer[U64](n)

    var sorted = radix_sort_keys[U64](ctx, ka^, kb^, n)

    var out = alloc[UInt64](n)
    _download(ctx, sorted, n, out)

    assert_true(_is_sorted_ascending(out, n))

    out.free()
    host.free()


def test_sort_with_duplicates() raises:
    """Many duplicate keys — exercises stability of radix passes."""
    var ctx = DeviceContext()
    var n = 1024
    var host = alloc[UInt64](n)
    for i in range(n):
        host[i] = UInt64(i % 8)  # 8 distinct keys, 128 of each

    var ka = _upload(ctx, host, n)
    var kb = ctx.enqueue_create_buffer[U64](n)

    var sorted = radix_sort_keys[U64](ctx, ka^, kb^, n)

    var out = alloc[UInt64](n)
    _download(ctx, sorted, n, out)

    assert_true(_is_sorted_ascending(out, n))
    # First 128 should all be 0, next 128 all 1, etc.
    for i in range(n):
        assert_equal(Int(out[i]), i // 128)

    out.free()
    host.free()


def main() raises:
    test_sort_already_sorted()
    test_sort_reversed()
    test_sort_random_small()
    test_sort_random_10k()
    test_sort_with_duplicates()
    print("test_keys: all 5 tests passed")
