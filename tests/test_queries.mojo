"""Tests for point cloud queries (closest point, kNN, range)."""

from std.testing import assert_true, assert_equal
from std.memory import UnsafePointer, alloc
from std.math import sqrt

from mobql.vec3 import Vec3
from mobql.cpu.bvh import BinaryBVH
from mobql.cpu.builders.lbvh import build_lbvh
from mobql.cpu.builders.spatial_median import build_spatial_median
from mobql.builders.config import BuildConfig
from mobql.cpu.queries.closest_point import find_closest_point, ClosestPointResult
from mobql.cpu.queries.knn import find_knn, KNNResult
from mobql.cpu.queries.range import find_in_range, RangeResult


def _make_grid_points(n: Int) -> UnsafePointer[Vec3[DType.float32], MutAnyOrigin]:
    """Create a 1D grid of points at integer positions."""
    var points = alloc[Vec3[DType.float32]](n)
    for i in range(n):
        points[i] = Vec3[DType.float32](Float32(i), 0.0, 0.0)
    return points


def _brute_force_closest(
    points: UnsafePointer[Vec3[DType.float32], MutAnyOrigin],
    num: Int,
    query: Vec3[DType.float32],
) -> Int:
    """Find closest point by brute force for verification."""
    var best_id = 0
    var best_dist = (points[0] - query).length_squared()
    for i in range(1, num):
        var d = (points[i] - query).length_squared()
        if d < best_dist:
            best_dist = d
            best_id = i
    return best_id


def test_closest_point_exact_match() raises:
    """Query point is exactly on a cloud point."""
    var num = 10
    var points = _make_grid_points(num)
    var bvh = build_spatial_median(points, num)

    var query = Vec3[DType.float32](5.0, 0.0, 0.0)
    var result = find_closest_point(bvh, points, query)

    assert_true(result.found)
    assert_equal(result.prim_id, 5)
    assert_equal(result.sq_distance, Float32(0.0))

    points.free()


def test_closest_point_between() raises:
    """Query point between two cloud points."""
    var num = 10
    var points = _make_grid_points(num)
    var bvh = build_spatial_median(points, num)

    # Slightly closer to point 3 than point 4
    var query = Vec3[DType.float32](3.3, 0.0, 0.0)
    var result = find_closest_point(bvh, points, query)

    assert_true(result.found)
    assert_equal(result.prim_id, 3)

    points.free()


def test_closest_point_vs_brute_force() raises:
    """Compare BVH closest-point against brute force on a larger set."""
    var num = 50
    var points = alloc[Vec3[DType.float32]](num)
    for i in range(num):
        var fi = Float32(i)
        points[i] = Vec3[DType.float32](fi * 0.7, fi * 0.3, fi * 0.1)

    var bvh = build_lbvh(points, num)

    # Test several query points
    var queries = alloc[Vec3[DType.float32]](5)
    queries[0] = Vec3[DType.float32](0.5, 0.5, 0.5)
    queries[1] = Vec3[DType.float32](10.0, 5.0, 1.0)
    queries[2] = Vec3[DType.float32](25.0, 10.0, 3.0)
    queries[3] = Vec3[DType.float32](-1.0, -1.0, -1.0)
    queries[4] = Vec3[DType.float32](35.0, 15.0, 5.0)

    for q in range(5):
        var bvh_result = find_closest_point(bvh, points, queries[q])
        var brute_result = _brute_force_closest(points, num, queries[q])
        assert_true(bvh_result.found)
        assert_equal(bvh_result.prim_id, brute_result)

    queries.free()
    points.free()


def test_knn_basic() raises:
    """Find 3 nearest neighbors on a simple grid."""
    var num = 10
    var points = _make_grid_points(num)
    var bvh = build_spatial_median(points, num)

    var query = Vec3[DType.float32](5.0, 0.0, 0.0)
    var result = find_knn(bvh, points, query, k=3)

    assert_equal(result.count, 3)

    # The 3 nearest to x=5 are points 5, 4, 6 (distances 0, 1, 1)
    # Verify point 5 is among the results
    var found_5 = False
    for i in range(result.count):
        if Int(result.indices[i]) == 5:
            found_5 = True
    assert_true(found_5)

    points.free()


def test_knn_all_points() raises:
    """Request more neighbors than available points."""
    var num = 5
    var points = _make_grid_points(num)
    var bvh = build_spatial_median(points, num)

    var query = Vec3[DType.float32](2.0, 0.0, 0.0)
    var result = find_knn(bvh, points, query, k=10)

    # Should find all 5 points
    assert_equal(result.count, num)

    points.free()


def test_knn_sorted_output() raises:
    """Phase 3c: kNN results are returned sorted ascending by distance.

    cuBQL's insert_linear keeps candidates sorted; tests confirm moBQL
    matches that contract instead of returning an unsorted heap.
    """
    var num = 50
    var points = alloc[Vec3[DType.float32]](num)
    for i in range(num):
        var fi = Float32(i)
        points[i] = Vec3[DType.float32](fi * 0.7, fi * 0.3, fi * 0.1)

    var bvh = build_spatial_median(points, num)
    var query = Vec3[DType.float32](12.3, 5.7, 1.9)
    var result = find_knn(bvh, points, query, k=8)

    assert_equal(result.count, 8)
    for i in range(result.count - 1):
        assert_true(result.sq_distances[i] <= result.sq_distances[i + 1])

    points.free()


def test_range_query_basic() raises:
    """Find all points within radius."""
    var num = 10
    var points = _make_grid_points(num)
    var bvh = build_spatial_median(points, num)

    # Query at x=5, radius=1.5 should find points 4, 5, 6
    var query = Vec3[DType.float32](5.0, 0.0, 0.0)
    var result = find_in_range(bvh, points, query, radius=Float32(1.5))

    assert_equal(result.count, 3)

    # Verify the right points were found
    var found = alloc[Bool](num)
    for i in range(num):
        found[i] = False
    for i in range(result.count):
        found[Int(result.indices[i])] = True

    assert_true(found[4])
    assert_true(found[5])
    assert_true(found[6])

    found.free()
    points.free()


def test_range_query_empty() raises:
    """No points within radius."""
    var num = 5
    var points = _make_grid_points(num)
    var bvh = build_spatial_median(points, num)

    # Query far away with small radius
    var query = Vec3[DType.float32](100.0, 0.0, 0.0)
    var result = find_in_range(bvh, points, query, radius=Float32(0.5))

    assert_equal(result.count, 0)

    points.free()


def test_range_query_all() raises:
    """All points within radius."""
    var num = 5
    var points = _make_grid_points(num)  # 0..4
    var bvh = build_spatial_median(points, num)

    # Large radius centered at 2 should capture all
    var query = Vec3[DType.float32](2.0, 0.0, 0.0)
    var result = find_in_range(bvh, points, query, radius=Float32(10.0))

    assert_equal(result.count, num)

    points.free()


def main() raises:
    test_closest_point_exact_match()
    test_closest_point_between()
    test_closest_point_vs_brute_force()
    test_knn_basic()
    test_knn_all_points()
    test_knn_sorted_output()
    test_range_query_basic()
    test_range_query_empty()
    test_range_query_all()
    print("test_queries: all 9 tests passed")
