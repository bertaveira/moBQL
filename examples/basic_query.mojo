"""Basic end-to-end example: build a BVH over a point cloud and query it."""

from std.memory import UnsafePointer, alloc
from std.math import sqrt

from mobql.vec3 import Vec3
from mobql.cpu.builders.spatial_median import build_spatial_median
from mobql.builders.config import BuildConfig
from mobql.cpu.queries.closest_point import find_closest_point
from mobql.cpu.queries.knn import find_knn
from mobql.cpu.queries.range import find_in_range


def main() raises:
    # Create a simple point cloud (100 points on a grid)
    var num_points = 100
    var points = alloc[Vec3[DType.float32]](num_points)
    for i in range(num_points):
        var fi = Float32(i)
        points[i] = Vec3[DType.float32](fi * 0.5, fi * 0.3, fi * 0.1)

    print("Building BVH over", num_points, "points...")
    var bvh = build_spatial_median(points, num_points, BuildConfig(max_leaf_size=4))
    print("BVH built:", bvh.num_nodes, "nodes")

    # Closest point query
    var query = Vec3[DType.float32](10.0, 6.0, 2.0)
    print("\nClosest point to", query, ":")
    var closest = find_closest_point(bvh, points, query)
    if closest.found:
        print(
            "  Point",
            closest.prim_id,
            "at",
            points[closest.prim_id],
            "distance =",
            sqrt(closest.sq_distance),
        )

    # k-NN query
    print("\n5 nearest neighbors to", query, ":")
    var knn = find_knn(bvh, points, query, k=5)
    for i in range(knn.count):
        var pid = Int(knn.indices[i])
        print(
            "  Point",
            pid,
            "at",
            points[pid],
            "distance =",
            sqrt(knn.sq_distances[i]),
        )

    # Range query
    var radius = Float32(3.0)
    print("\nAll points within radius", radius, "of", query, ":")
    var range_result = find_in_range(bvh, points, query, radius)
    print("  Found", range_result.count, "points")
    for i in range(range_result.count):
        var pid = Int(range_result.indices[i])
        var dist = (points[pid] - query).length()
        print("  Point", pid, "at", points[pid], "distance =", dist)

    points.free()
    print("\nDone.")
