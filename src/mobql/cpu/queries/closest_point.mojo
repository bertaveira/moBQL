"""Closest point query - find nearest point in cloud to query point."""

from std.memory import UnsafePointer, alloc
from std.math import inf

from ...vec3 import Vec3
from ...aabb import AABB3
from ...bvh import BVHNode
from ..bvh import BinaryBVH
from ..traversal.traverse import shrinking_radius_query, ShrinkingRadiusCallback


struct ClosestPointResult(Copyable, Movable, ImplicitlyCopyable):
    """Result of a closest-point query."""

    var prim_id: Int
    var sq_distance: Float32
    var found: Bool

    def __init__(out self):
        self.prim_id = -1
        self.sq_distance = inf[DType.float32]()
        self.found = False

    def __init__(out self, *, copy: Self):
        self.prim_id = copy.prim_id
        self.sq_distance = copy.sq_distance
        self.found = copy.found

    def __init__(out self, *, deinit take: Self):
        self.prim_id = take.prim_id
        self.sq_distance = take.sq_distance
        self.found = take.found


struct ClosestPointCallback(ShrinkingRadiusCallback):
    """Callback that tracks the closest point found so far."""

    var points: UnsafePointer[Vec3[DType.float32], MutAnyOrigin]
    var query: Vec3[DType.float32]
    var best_prim_id: Int
    var best_sq_dist: Scalar[DType.float32]

    def __init__(
        out self,
        points: UnsafePointer[Vec3[DType.float32], MutAnyOrigin],
        query: Vec3[DType.float32],
    ):
        self.points = points
        self.query = query
        self.best_prim_id = -1
        self.best_sq_dist = inf[DType.float32]()

    def process(
        mut self,
        prim_id: UInt32,
        max_sq_dist: Scalar[DType.float32],
    ) -> Scalar[DType.float32]:
        var diff = self.points[Int(prim_id)] - self.query
        var sq_dist = diff.length_squared()
        if sq_dist < self.best_sq_dist:
            self.best_sq_dist = sq_dist
            self.best_prim_id = Int(prim_id)
        return min(max_sq_dist, self.best_sq_dist)


def find_closest_point(
    bvh: BinaryBVH[DType.float32],
    points: UnsafePointer[Vec3[DType.float32], MutAnyOrigin],
    query: Vec3[DType.float32],
) -> ClosestPointResult:
    """Find the closest point in the cloud to a query point.

    Args:
        bvh: Pre-built BVH over the point cloud.
        points: The point cloud data.
        query: The query point.

    Returns:
        ClosestPointResult with the nearest primitive id and squared distance.
    """
    var callback = ClosestPointCallback(points, query)

    _ = shrinking_radius_query[ClosestPointCallback](
        bvh.nodes,
        bvh.prim_ids,
        query,
        inf[DType.float32](),
        callback,
    )

    var result = ClosestPointResult()
    if callback.best_prim_id >= 0:
        result.prim_id = callback.best_prim_id
        result.sq_distance = callback.best_sq_dist
        result.found = True
    return result
