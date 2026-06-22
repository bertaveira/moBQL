"""Range query - find all points within a given radius."""

from std.memory import UnsafePointer, alloc
from ...vec3 import Vec3
from ...aabb import AABB3
from ...bvh import BVHNode
from ..bvh import BinaryBVH
from ..traversal.traverse import ShrinkingRadiusCallback, shrinking_radius_query


struct RangeResult(Movable):
    """Result of a range query. Owns the result buffer."""

    var indices: UnsafePointer[UInt32, MutAnyOrigin]
    var count: Int
    var capacity: Int

    def __init__(out self, capacity: Int):
        self.capacity = capacity
        self.count = 0
        self.indices = alloc[UInt32](capacity)

    def __init__(out self, *, deinit take: Self):
        self.indices = take.indices
        self.count = take.count
        self.capacity = take.capacity

    def __del__(deinit self):
        if self.capacity > 0:
            self.indices.free()


struct RangeCallback(ShrinkingRadiusCallback):
    """Callback that collects all primitives within the search radius.

    Unlike closest-point, the radius does NOT shrink — we want all points
    within the original radius. The process method always returns the same
    max_sq_dist to keep the radius fixed.
    """

    var points: UnsafePointer[Vec3[DType.float32], MutAnyOrigin]
    var query: Vec3[DType.float32]
    var sq_radius: Scalar[DType.float32]
    var result_indices: UnsafePointer[UInt32, MutAnyOrigin]
    var result_count: Int
    var result_capacity: Int

    def __init__(
        out self,
        points: UnsafePointer[Vec3[DType.float32], MutAnyOrigin],
        query: Vec3[DType.float32],
        sq_radius: Scalar[DType.float32],
        result_indices: UnsafePointer[UInt32, MutAnyOrigin],
        capacity: Int,
    ):
        self.points = points
        self.query = query
        self.sq_radius = sq_radius
        self.result_indices = result_indices
        self.result_count = 0
        self.result_capacity = capacity

    def process(
        mut self,
        prim_id: UInt32,
        max_sq_dist: Scalar[DType.float32],
    ) -> Scalar[DType.float32]:
        var diff = self.points[Int(prim_id)] - self.query
        var sq_dist = diff.length_squared()

        if sq_dist <= self.sq_radius and self.result_count < self.result_capacity:
            self.result_indices[self.result_count] = prim_id
            self.result_count += 1

        # Don't shrink the radius - we want ALL points within range
        return max_sq_dist


def find_in_range(
    bvh: BinaryBVH[DType.float32],
    points: UnsafePointer[Vec3[DType.float32], MutAnyOrigin],
    query: Vec3[DType.float32],
    radius: Scalar[DType.float32],
    max_results: Int = 1024,
) -> RangeResult:
    """Find all points within radius of the query point.

    Args:
        bvh: Pre-built BVH over the point cloud.
        points: The point cloud data.
        query: The query point.
        radius: Search radius.
        max_results: Maximum number of results to return.

    Returns:
        RangeResult containing indices of points within radius.
    """
    var result = RangeResult(max_results)
    var sq_radius = radius * radius

    var callback = RangeCallback(
        points, query, sq_radius, result.indices, max_results
    )

    # Use shrinking_radius_query but with fixed radius (callback doesn't shrink)
    _ = shrinking_radius_query[RangeCallback](
        bvh.nodes,
        bvh.prim_ids,
        query,
        sq_radius,
        callback,
    )

    result.count = callback.result_count
    return result^
