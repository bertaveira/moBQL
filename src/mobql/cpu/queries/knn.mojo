"""K-nearest neighbors query."""

from std.memory import UnsafePointer, alloc
from std.math import inf

from ...vec3 import Vec3
from ...aabb import AABB3
from ...bvh import BVHNode
from ..bvh import BinaryBVH
from ..traversal.traverse import shrinking_radius_query, ShrinkingRadiusCallback


struct KNNResult(Movable):
    """Result of a k-nearest neighbors query."""

    var indices: UnsafePointer[UInt32, MutAnyOrigin]
    var sq_distances: UnsafePointer[Scalar[DType.float32], MutAnyOrigin]
    var k: Int
    var count: Int

    def __init__(out self, k: Int):
        self.k = k
        self.count = 0
        self.indices = alloc[UInt32](k)
        self.sq_distances = alloc[Scalar[DType.float32]](k)
        for i in range(k):
            self.indices[i] = UInt32(0)
            self.sq_distances[i] = inf[DType.float32]()

    def __init__(out self, *, deinit take: Self):
        self.indices = take.indices
        self.sq_distances = take.sq_distances
        self.k = take.k
        self.count = take.count

    def __del__(deinit self):
        self.indices.free()
        self.sq_distances.free()


struct KNNCallback(ShrinkingRadiusCallback):
    """Callback that maintains a sorted array of k nearest neighbors.

    Matches cuBQL `knn::insert_linear` (queries/common/knn.h): keeps up to
    `k` candidates sorted ascending by sqr_dist, with linear-scan insertion.
    The farthest kept distance (cands[count-1]) serves as the cull radius
    once the buffer is full, so the BVH traversal can prune accordingly.
    Callers receive results already sorted — no post-traversal sort needed.
    """

    var points: UnsafePointer[Vec3[DType.float32], MutAnyOrigin]
    var query: Vec3[DType.float32]
    var k: Int
    var count: Int
    var out_ids: UnsafePointer[UInt32, MutAnyOrigin]
    var out_dists: UnsafePointer[Scalar[DType.float32], MutAnyOrigin]

    def __init__(
        out self,
        points: UnsafePointer[Vec3[DType.float32], MutAnyOrigin],
        query: Vec3[DType.float32],
        k: Int,
        out_ids: UnsafePointer[UInt32, MutAnyOrigin],
        out_dists: UnsafePointer[Scalar[DType.float32], MutAnyOrigin],
    ):
        self.points = points
        self.query = query
        self.k = k
        self.count = 0
        self.out_ids = out_ids
        self.out_dists = out_dists

    def process(
        mut self,
        prim_id: UInt32,
        max_sq_dist: Scalar[DType.float32],
    ) -> Scalar[DType.float32]:
        var diff = self.points[Int(prim_id)] - self.query
        var sq_dist = diff.length_squared()

        # Fast reject: full buffer and candidate is no closer than the worst
        # kept — skip the insertion scan entirely.
        if self.count == self.k and sq_dist >= self.out_dists[self.k - 1]:
            return self.out_dists[self.k - 1]

        # Find insertion index via linear scan from the end. We keep entries
        # sorted ascending by sq_dist, so we shift right any entry that's
        # farther than the incoming candidate.
        var end: Int
        if self.count < self.k:
            end = self.count
            self.count += 1
        else:
            end = self.k - 1  # drop the last entry
        var i = end
        while i > 0 and self.out_dists[i - 1] > sq_dist:
            self.out_ids[i] = self.out_ids[i - 1]
            self.out_dists[i] = self.out_dists[i - 1]
            i -= 1
        self.out_ids[i] = prim_id
        self.out_dists[i] = sq_dist

        # Updated cull radius = worst kept distance when buffer is full;
        # otherwise stay at the caller's bound.
        if self.count >= self.k:
            return min(max_sq_dist, self.out_dists[self.k - 1])
        return max_sq_dist


def find_knn(
    bvh: BinaryBVH[DType.float32],
    points: UnsafePointer[Vec3[DType.float32], MutAnyOrigin],
    query: Vec3[DType.float32],
    k: Int,
) -> KNNResult:
    """Find k nearest neighbors in the point cloud.

    Args:
        bvh: Pre-built BVH over the point cloud.
        points: The point cloud data.
        query: The query point.
        k: Number of nearest neighbors to find.

    Returns:
        KNNResult containing up to k neighbor indices and distances.
    """
    var result = KNNResult(k)

    var callback = KNNCallback(
        points, query, k, result.indices, result.sq_distances
    )

    _ = shrinking_radius_query[KNNCallback](
        bvh.nodes,
        bvh.prim_ids,
        query,
        inf[DType.float32](),
        callback,
    )

    result.count = callback.count
    return result^
