"""Tests for GPU queries - validates GPU results against CPU brute force."""

from std.testing import assert_true, assert_equal
from std.memory import UnsafePointer, alloc
from std.math import sqrt
from std.gpu.host import DeviceContext

from mobql.vec3 import Vec3
from mobql.cpu.bvh import BinaryBVH
from mobql.cpu.builders.spatial_median import build_spatial_median
from mobql.builders.config import BuildConfig
from mobql.bvh import BinaryBVH as GpuBVH
from mobql.queries.kernels import closest_point, knn, range_query


comptime F32 = DType.float32


def _make_grid_points(n: Int) -> UnsafePointer[Vec3[F32], MutAnyOrigin]:
    var points = alloc[Vec3[F32]](n)
    for i in range(n):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)
    return points


def _brute_force_closest(
    points: UnsafePointer[Vec3[F32], MutAnyOrigin], n: Int, query: Vec3[F32],
) -> Int:
    var best = 0
    var best_dist = (points[0] - query).length_squared()
    for i in range(1, n):
        var d = (points[i] - query).length_squared()
        if d < best_dist:
            best_dist = d
            best = i
    return best


def test_gpu_closest_point() raises:
    """GPU closest point matches CPU brute force."""
    var ctx = DeviceContext()
    var num = 50
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        var fi = Float32(i)
        points[i] = Vec3[F32](fi * 0.7, fi * 0.3, fi * 0.1)

    var bvh = build_spatial_median(points, num, BuildConfig(max_leaf_size=4))
    var dbvh = GpuBVH.from_host(ctx, bvh, points, num)

    # Batch of queries
    var nq = 5
    var queries = alloc[Vec3[F32]](nq)
    queries[0] = Vec3[F32](0.5, 0.5, 0.5)
    queries[1] = Vec3[F32](10.0, 5.0, 1.0)
    queries[2] = Vec3[F32](25.0, 10.0, 3.0)
    queries[3] = Vec3[F32](-1.0, -1.0, -1.0)
    queries[4] = Vec3[F32](35.0, 15.0, 5.0)

    var result_ids = alloc[UInt32](nq)
    var result_dists = alloc[Float32](nq)

    closest_point(ctx, dbvh, queries, nq, result_ids, result_dists)

    for q in range(nq):
        var expected = _brute_force_closest(points, num, queries[q])
        assert_equal(Int(result_ids[q]), expected)

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def test_gpu_closest_point_exact() raises:
    """Query point exactly on a cloud point returns distance 0."""
    var ctx = DeviceContext()
    var num = 10
    var points = _make_grid_points(num)
    var bvh = build_spatial_median(points, num)
    var dbvh = GpuBVH.from_host(ctx, bvh, points, num)

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](5.0, 0.0, 0.0)

    var result_ids = alloc[UInt32](1)
    var result_dists = alloc[Float32](1)

    closest_point(ctx, dbvh, queries, 1, result_ids, result_dists)

    assert_equal(Int(result_ids[0]), 5)
    assert_equal(result_dists[0], Float32(0.0))

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def test_gpu_knn() raises:
    """GPU kNN finds correct nearest neighbors."""
    var ctx = DeviceContext()
    var num = 20
    var points = _make_grid_points(num)
    var bvh = build_spatial_median(points, num)
    var dbvh = GpuBVH.from_host(ctx, bvh, points, num)

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](5.0, 0.0, 0.0)

    var k = 3
    var result_ids = alloc[UInt32](k)
    var result_dists = alloc[Float32](k)
    var result_counts = alloc[UInt32](1)

    knn(ctx, dbvh, queries, 1, k, result_ids, result_dists, result_counts)

    # num_found == k because BVH has more than k primitives.
    assert_equal(Int(result_counts[0]), k)
    # Point 5 should be among the 3 nearest (distance 0).
    var found_5 = False
    for i in range(k):
        if Int(result_ids[i]) == 5:
            found_5 = True
    assert_true(found_5)
    # Results must be sorted ascending by distance (cuBQL insert_linear).
    for i in range(k - 1):
        assert_true(result_dists[i] <= result_dists[i + 1])

    result_counts.free()
    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def test_gpu_range_query() raises:
    """GPU range query finds correct points within radius."""
    var ctx = DeviceContext()
    var num = 10
    var points = _make_grid_points(num)
    var bvh = build_spatial_median(points, num)
    var dbvh = GpuBVH.from_host(ctx, bvh, points, num)

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](5.0, 0.0, 0.0)

    var max_per_q = 64
    var result_ids = alloc[UInt32](max_per_q)
    var result_counts = alloc[UInt32](1)

    range_query(ctx, dbvh, queries, 1, Float32(1.5), max_per_q, result_ids, result_counts)

    # Points 4, 5, 6 are within 1.5 of x=5
    assert_equal(Int(result_counts[0]), 3)

    var found = alloc[Bool](num)
    for i in range(num):
        found[i] = False
    for i in range(Int(result_counts[0])):
        found[Int(result_ids[i])] = True
    assert_true(found[4])
    assert_true(found[5])
    assert_true(found[6])

    found.free()
    result_ids.free()
    result_counts.free()
    queries.free()
    points.free()


def test_gpu_range_query_empty() raises:
    """GPU range query returns 0 when no points in range."""
    var ctx = DeviceContext()
    var num = 5
    var points = _make_grid_points(num)
    var bvh = build_spatial_median(points, num)
    var dbvh = GpuBVH.from_host(ctx, bvh, points, num)

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](100.0, 0.0, 0.0)

    var max_per_q = 64
    var result_ids = alloc[UInt32](max_per_q)
    var result_counts = alloc[UInt32](1)

    range_query(ctx, dbvh, queries, 1, Float32(0.5), max_per_q, result_ids, result_counts)

    assert_equal(Int(result_counts[0]), 0)

    result_ids.free()
    result_counts.free()
    queries.free()
    points.free()


def test_gpu_batch_queries() raises:
    """GPU handles multiple queries in parallel correctly."""
    var ctx = DeviceContext()
    var num = 100
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        var fi = Float32(i)
        points[i] = Vec3[F32](fi, 0.0, 0.0)

    var bvh = build_spatial_median(points, num, BuildConfig(max_leaf_size=4))
    var dbvh = GpuBVH.from_host(ctx, bvh, points, num)

    # 10 queries at known positions
    var nq = 10
    var queries = alloc[Vec3[F32]](nq)
    for i in range(nq):
        queries[i] = Vec3[F32](Float32(i * 10), 0.0, 0.0)

    var result_ids = alloc[UInt32](nq)
    var result_dists = alloc[Float32](nq)

    closest_point(ctx, dbvh, queries, nq, result_ids, result_dists)

    # Each query at x=i*10 should find point i*10 with dist=0
    for i in range(nq):
        assert_equal(Int(result_ids[i]), i * 10)
        assert_equal(result_dists[i], Float32(0.0))

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def main() raises:
    test_gpu_closest_point()
    test_gpu_closest_point_exact()
    test_gpu_knn()
    test_gpu_range_query()
    test_gpu_range_query_empty()
    test_gpu_batch_queries()
    print("test_gpu: all 6 tests passed")
