"""Spatial median BVH builder.

Partitions primitives at the spatial median along the widest axis.
Simple, produces reasonable quality trees. CPU implementation.
"""

from std.memory import UnsafePointer, alloc
from ...vec3 import Vec3
from ...aabb import AABB3
from ...bvh import BVHNode
from ..bvh import BinaryBVH
from ...builders.config import BuildConfig


def _compute_bounds[T: DType](
    points: UnsafePointer[Vec3[T], MutAnyOrigin],
    prim_ids: UnsafePointer[UInt32, MutAnyOrigin],
    start: Int,
    end: Int,
) -> AABB3[T]:
    """Compute AABB for a range of primitives."""
    var box = AABB3[T]()
    for i in range(start, end):
        box.grow_point(points[Int(prim_ids[i])])
    return box


def _partition_spatial_median[T: DType](
    points: UnsafePointer[Vec3[T], MutAnyOrigin],
    prim_ids: UnsafePointer[UInt32, MutAnyOrigin],
    start: Int,
    end: Int,
    axis: Int,
    split_val: Scalar[T],
) -> Int:
    """Partition prim_ids[start..end] around the spatial median on given axis.

    Returns the index of the split point.
    Primitives with centroid <= split_val go to the left.
    """
    var left = start
    var right = end - 1

    while left <= right:
        var p = points[Int(prim_ids[left])]
        if p[axis] <= split_val:
            left += 1
        else:
            # Swap left and right
            var tmp = prim_ids[left]
            prim_ids[left] = prim_ids[right]
            prim_ids[right] = tmp
            right -= 1

    # Degenerate partition (all centroids on one side of split_val): bisect the
    # range at the midpoint so we split 50/50 instead of creating a (1, n-1)
    # chain, which would cause O(n) tree depth on coincident clusters.
    if left == start or left == end:
        left = (start + end) >> 1
    return left


def build_spatial_median[T: DType](
    points: UnsafePointer[Vec3[T], MutAnyOrigin],
    num_prims: Int,
    config: BuildConfig = BuildConfig(),
) -> BinaryBVH[T]:
    """Build a BVH using spatial median splits.

    Args:
        points: Array of 3D points.
        num_prims: Number of points.
        config: Build configuration.

    Returns:
        A BinaryBVH.
    """
    if num_prims == 0:
        return BinaryBVH[T]()

    # Upper bound on nodes: 2*N (one root + (2N-1) tree nodes + 1 sentinel).
    # Node 1 is reserved as an unused sentinel per cuBQL convention; child
    # pairs always start on even indices.
    var max_nodes = 2 * num_prims
    if max_nodes < 2:
        max_nodes = 2
    var bvh = BinaryBVH[T](num_nodes=max_nodes, num_prims=num_prims)

    # Initialize prim_ids as identity
    for i in range(num_prims):
        bvh.prim_ids[i] = UInt32(i)

    # Pre-zero node 1 as the unused sentinel.
    bvh.nodes[1] = BVHNode[T]()

    # Build recursively using an explicit stack
    # Stack entries: (start, end, node_idx, parent_idx, is_right)
    var stack = alloc[Int](max_nodes * 5)
    var stack_ptr = 0
    # Node 0 = root, node 1 = sentinel; next_node starts at 2.
    var next_node = 2
    var root_idx = 0

    # Push root task
    stack[stack_ptr * 5] = 0           # start
    stack[stack_ptr * 5 + 1] = num_prims  # end
    stack[stack_ptr * 5 + 2] = root_idx   # node_idx
    stack[stack_ptr * 5 + 3] = -1         # parent_idx
    stack[stack_ptr * 5 + 4] = 0          # is_right
    stack_ptr += 1

    while stack_ptr > 0:
        stack_ptr -= 1
        var start = stack[stack_ptr * 5]
        var end = stack[stack_ptr * 5 + 1]
        var node_idx = stack[stack_ptr * 5 + 2]
        var count = end - start

        var bounds = _compute_bounds(points, bvh.prim_ids, start, end)

        # Degenerate-bounds check: if the subtree's centroids are all at the
        # same point, no split will separate them. Force a leaf to avoid the
        # infinite-recursion-by-bisection case. Matches cuBQL sm_builder.h's
        # `widestDim == -1` path.
        var extents = bounds.extents()
        var degenerate = (
            extents.x() <= Scalar[T](0)
            and extents.y() <= Scalar[T](0)
            and extents.z() <= Scalar[T](0)
        )

        if count <= config.make_leaf_threshold or degenerate:
            # Create leaf
            bvh.nodes[node_idx] = BVHNode[T].make_leaf(bounds, start, count)
        else:
            # Split along longest axis at spatial median
            var axis = bounds.longest_axis()
            var split_val = (bounds.lo[axis] + bounds.hi[axis]) * Scalar[T](0.5)

            var mid = _partition_spatial_median(
                points, bvh.prim_ids, start, end, axis, split_val
            )

            # Allocate children (consecutive)
            var left_idx = next_node
            next_node += 2

            bvh.nodes[node_idx] = BVHNode[T].make_inner(bounds, left_idx)

            # Push right child first (so left is processed first)
            stack[stack_ptr * 5] = mid
            stack[stack_ptr * 5 + 1] = end
            stack[stack_ptr * 5 + 2] = left_idx + 1
            stack[stack_ptr * 5 + 3] = node_idx
            stack[stack_ptr * 5 + 4] = 1
            stack_ptr += 1

            stack[stack_ptr * 5] = start
            stack[stack_ptr * 5 + 1] = mid
            stack[stack_ptr * 5 + 2] = left_idx
            stack[stack_ptr * 5 + 3] = node_idx
            stack[stack_ptr * 5 + 4] = 0
            stack_ptr += 1

    bvh.num_nodes = next_node

    stack.free()
    return bvh^
