"""Tests for GPU builders - validates GPU-built BVH produces correct query results."""

from std.testing import assert_true, assert_equal
from std.memory import UnsafePointer, alloc
from std.gpu.host import DeviceContext

from mobql.vec3 import Vec3
from mobql.builders.config import BuildConfig
from mobql.builders.lbvh import build_lbvh
from mobql.builders.spatial_median import build_spatial_median
from mobql.queries.kernels import closest_point, knn, range_query


comptime F32 = DType.float32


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


def test_gpu_build_lbvh_closest_point() raises:
    """GPU-built BVH produces correct closest-point results."""
    var ctx = DeviceContext()
    var num = 50
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        var fi = Float32(i)
        points[i] = Vec3[F32](fi * 0.7, fi * 0.3, fi * 0.1)

    var dbvh = build_lbvh(ctx, points, num, BuildConfig(max_leaf_size=4))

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


def test_gpu_build_lbvh_exact() raises:
    """Query exactly on a cloud point returns distance 0."""
    var ctx = DeviceContext()
    var num = 10
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)

    var dbvh = build_lbvh(ctx, points, num)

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


def test_gpu_build_lbvh_knn() raises:
    """GPU-built BVH kNN finds correct neighbors."""
    var ctx = DeviceContext()
    var num = 20
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)

    var dbvh = build_lbvh(ctx, points, num)

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](5.0, 0.0, 0.0)

    var k = 3
    var result_ids = alloc[UInt32](k)
    var result_dists = alloc[Float32](k)
    var result_counts = alloc[UInt32](1)

    knn(ctx, dbvh, queries, 1, k, result_ids, result_dists, result_counts)

    assert_equal(Int(result_counts[0]), k)
    var found_5 = False
    for i in range(k):
        if Int(result_ids[i]) == 5:
            found_5 = True
    assert_true(found_5)

    result_counts.free()
    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def test_gpu_build_lbvh_range() raises:
    """GPU-built BVH range query finds correct points."""
    var ctx = DeviceContext()
    var num = 10
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)

    var dbvh = build_lbvh(ctx, points, num)

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](5.0, 0.0, 0.0)

    var max_per_q = 64
    var result_ids = alloc[UInt32](max_per_q)
    var result_counts = alloc[UInt32](1)

    range_query(
        ctx, dbvh, queries, 1, Float32(1.5), max_per_q, result_ids, result_counts
    )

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


def test_gpu_build_lbvh_single_point() raises:
    """GPU builder handles single-point cloud."""
    var ctx = DeviceContext()
    var points = alloc[Vec3[F32]](1)
    points[0] = Vec3[F32](1.0, 2.0, 3.0)

    var dbvh = build_lbvh(ctx, points, 1)

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](0.0, 0.0, 0.0)

    var result_ids = alloc[UInt32](1)
    var result_dists = alloc[Float32](1)

    closest_point(ctx, dbvh, queries, 1, result_ids, result_dists)

    assert_equal(Int(result_ids[0]), 0)

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def test_gpu_build_lbvh_batch() raises:
    """GPU builder handles batch queries correctly."""
    var ctx = DeviceContext()
    var num = 100
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)

    var dbvh = build_lbvh(ctx, points, num, BuildConfig(max_leaf_size=4))

    var nq = 10
    var queries = alloc[Vec3[F32]](nq)
    for i in range(nq):
        queries[i] = Vec3[F32](Float32(i * 10), 0.0, 0.0)

    var result_ids = alloc[UInt32](nq)
    var result_dists = alloc[Float32](nq)

    closest_point(ctx, dbvh, queries, nq, result_ids, result_dists)

    for i in range(nq):
        assert_equal(Int(result_ids[i]), i * 10)
        assert_equal(result_dists[i], Float32(0.0))

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def test_gpu_build_lbvh_leaf_size() raises:
    """GPU builder respects max_leaf_size config."""
    var ctx = DeviceContext()
    var num = 20
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)

    # Large leaf size -> fewer nodes
    var dbvh = build_lbvh(ctx, points, num, BuildConfig(max_leaf_size=8))

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](10.0, 0.0, 0.0)

    var result_ids = alloc[UInt32](1)
    var result_dists = alloc[Float32](1)

    closest_point(ctx, dbvh, queries, 1, result_ids, result_dists)

    assert_equal(Int(result_ids[0]), 10)
    assert_equal(result_dists[0], Float32(0.0))

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def _lcg_next(mut state: UInt32) -> Float32:
    """Simple LCG pseudo-random number generator returning [0, 1)."""
    state = state * 1664525 + 1013904223
    return Float32(state >> 8) / Float32(1 << 24)


def test_gpu_build_lbvh_large_scale() raises:
    """Large-scale correctness test: 10K points with pseudo-random 3D distribution."""
    var ctx = DeviceContext()
    var num = 10000
    var points = alloc[Vec3[F32]](num)

    # Generate pseudo-random 3D point cloud
    var rng_state = UInt32(42)
    for i in range(num):
        var x = _lcg_next(rng_state) * Float32(100) - Float32(50)
        var y = _lcg_next(rng_state) * Float32(100) - Float32(50)
        var z = _lcg_next(rng_state) * Float32(100) - Float32(50)
        points[i] = Vec3[F32](x, y, z)

    var dbvh = build_lbvh(ctx, points, num, BuildConfig(max_leaf_size=4))

    # Test 20 random queries against brute force
    var nq = 20
    var queries = alloc[Vec3[F32]](nq)
    rng_state = UInt32(123)
    for i in range(nq):
        var x = _lcg_next(rng_state) * Float32(120) - Float32(60)
        var y = _lcg_next(rng_state) * Float32(120) - Float32(60)
        var z = _lcg_next(rng_state) * Float32(120) - Float32(60)
        queries[i] = Vec3[F32](x, y, z)

    var result_ids = alloc[UInt32](nq)
    var result_dists = alloc[Float32](nq)

    closest_point(ctx, dbvh, queries, nq, result_ids, result_dists)

    for q in range(nq):
        var expected = _brute_force_closest(points, num, queries[q])
        var expected_dist = (points[expected] - queries[q]).length_squared()
        # Allow for floating point imprecision: check distance matches
        assert_true(
            result_dists[q] <= expected_dist * Float32(1.001) + Float32(1e-6),
        )

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


# ── GPU spatial-median builder tests (port of cuBQL/builder/cuda/sm_builder.h) ──


def test_gpu_build_sm_closest_point() raises:
    """GPU spatial-median-built BVH produces correct closest-point results."""
    var ctx = DeviceContext()
    var num = 50
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        var fi = Float32(i)
        points[i] = Vec3[F32](fi * 0.7, fi * 0.3, fi * 0.1)

    var dbvh = build_spatial_median(ctx, points, num, BuildConfig(max_leaf_size=4))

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


def test_gpu_build_sm_exact() raises:
    """Query exactly on a cloud point returns distance 0."""
    var ctx = DeviceContext()
    var num = 10
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)

    var dbvh = build_spatial_median(ctx, points, num)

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


def test_gpu_build_sm_knn() raises:
    """GPU spatial-median-built BVH kNN finds correct neighbors."""
    var ctx = DeviceContext()
    var num = 20
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)

    var dbvh = build_spatial_median(ctx, points, num)

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](5.0, 0.0, 0.0)

    var k = 3
    var result_ids = alloc[UInt32](k)
    var result_dists = alloc[Float32](k)
    var result_counts = alloc[UInt32](1)

    knn(ctx, dbvh, queries, 1, k, result_ids, result_dists, result_counts)

    assert_equal(Int(result_counts[0]), k)
    var found_5 = False
    for i in range(k):
        if Int(result_ids[i]) == 5:
            found_5 = True
    assert_true(found_5)

    result_counts.free()
    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def test_gpu_build_sm_range() raises:
    """GPU spatial-median-built BVH range query finds correct points."""
    var ctx = DeviceContext()
    var num = 10
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)

    var dbvh = build_spatial_median(ctx, points, num)

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](5.0, 0.0, 0.0)

    var max_per_q = 64
    var result_ids = alloc[UInt32](max_per_q)
    var result_counts = alloc[UInt32](1)

    range_query(
        ctx, dbvh, queries, 1, Float32(1.5), max_per_q, result_ids, result_counts
    )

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


def test_gpu_build_sm_single_point() raises:
    """GPU spatial-median builder handles single-point cloud."""
    var ctx = DeviceContext()
    var points = alloc[Vec3[F32]](1)
    points[0] = Vec3[F32](1.0, 2.0, 3.0)

    var dbvh = build_spatial_median(ctx, points, 1)

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](0.0, 0.0, 0.0)

    var result_ids = alloc[UInt32](1)
    var result_dists = alloc[Float32](1)

    closest_point(ctx, dbvh, queries, 1, result_ids, result_dists)

    assert_equal(Int(result_ids[0]), 0)

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def test_gpu_build_sm_batch() raises:
    """GPU spatial-median builder handles batch queries correctly."""
    var ctx = DeviceContext()
    var num = 100
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)

    var dbvh = build_spatial_median(
        ctx, points, num, BuildConfig(max_leaf_size=4)
    )

    var nq = 10
    var queries = alloc[Vec3[F32]](nq)
    for i in range(nq):
        queries[i] = Vec3[F32](Float32(i * 10), 0.0, 0.0)

    var result_ids = alloc[UInt32](nq)
    var result_dists = alloc[Float32](nq)

    closest_point(ctx, dbvh, queries, nq, result_ids, result_dists)

    for i in range(nq):
        assert_equal(Int(result_ids[i]), i * 10)
        assert_equal(result_dists[i], Float32(0.0))

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def test_gpu_build_sm_leaf_size() raises:
    """GPU spatial-median builder respects max_leaf_size config."""
    var ctx = DeviceContext()
    var num = 20
    var points = alloc[Vec3[F32]](num)
    for i in range(num):
        points[i] = Vec3[F32](Float32(i), 0.0, 0.0)

    var dbvh = build_spatial_median(
        ctx, points, num, BuildConfig(max_leaf_size=8)
    )

    var queries = alloc[Vec3[F32]](1)
    queries[0] = Vec3[F32](10.0, 0.0, 0.0)

    var result_ids = alloc[UInt32](1)
    var result_dists = alloc[Float32](1)

    closest_point(ctx, dbvh, queries, 1, result_ids, result_dists)

    assert_equal(Int(result_ids[0]), 10)
    assert_equal(result_dists[0], Float32(0.0))

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def test_gpu_build_sm_large_scale() raises:
    """Large-scale correctness: 10K pseudo-random 3D points via spatial median."""
    var ctx = DeviceContext()
    var num = 10000
    var points = alloc[Vec3[F32]](num)

    var rng_state = UInt32(42)
    for i in range(num):
        var x = _lcg_next(rng_state) * Float32(100) - Float32(50)
        var y = _lcg_next(rng_state) * Float32(100) - Float32(50)
        var z = _lcg_next(rng_state) * Float32(100) - Float32(50)
        points[i] = Vec3[F32](x, y, z)

    var dbvh = build_spatial_median(
        ctx, points, num, BuildConfig(max_leaf_size=4)
    )

    var nq = 20
    var queries = alloc[Vec3[F32]](nq)
    rng_state = UInt32(123)
    for i in range(nq):
        var x = _lcg_next(rng_state) * Float32(120) - Float32(60)
        var y = _lcg_next(rng_state) * Float32(120) - Float32(60)
        var z = _lcg_next(rng_state) * Float32(120) - Float32(60)
        queries[i] = Vec3[F32](x, y, z)

    var result_ids = alloc[UInt32](nq)
    var result_dists = alloc[Float32](nq)

    closest_point(ctx, dbvh, queries, nq, result_ids, result_dists)

    for q in range(nq):
        var expected = _brute_force_closest(points, num, queries[q])
        var expected_dist = (points[expected] - queries[q]).length_squared()
        assert_true(
            result_dists[q] <= expected_dist * Float32(1.001) + Float32(1e-6),
        )

    result_ids.free()
    result_dists.free()
    queries.free()
    points.free()


def main() raises:
    test_gpu_build_lbvh_closest_point()
    test_gpu_build_lbvh_exact()
    test_gpu_build_lbvh_knn()
    test_gpu_build_lbvh_range()
    test_gpu_build_lbvh_single_point()
    test_gpu_build_lbvh_batch()
    test_gpu_build_lbvh_leaf_size()
    test_gpu_build_lbvh_large_scale()
    test_gpu_build_sm_single_point()
    test_gpu_build_sm_exact()
    test_gpu_build_sm_range()
    test_gpu_build_sm_batch()
    test_gpu_build_sm_knn()
    test_gpu_build_sm_closest_point()
    test_gpu_build_sm_leaf_size()
    test_gpu_build_sm_large_scale()
    print("test_gpu_builders: all 16 tests passed")
