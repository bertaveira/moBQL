"""LBVH (Linear BVH) builder using Morton codes.

This implements the Karras (2012) parallel radix tree construction:
1. Compute scene AABB (reduction over primitives)
2. Assign Morton codes to each primitive based on centroid position
3. Sort primitives by Morton code (radix sort)
4. Build binary radix tree from sorted Morton codes
5. Refit bounding boxes bottom-up

CPU implementation.
"""

from std.memory import UnsafePointer, alloc

from ...vec3 import Vec3
from ...aabb import AABB3
from ...bvh import BVHNode
from ..bvh import BinaryBVH
from ...builders.config import BuildConfig


def _expand_bits_10(v: UInt32) -> UInt32:
    """Expand 10-bit integer into 30 bits by inserting 2 zeros between each bit.

    Used for 3D Morton code interleaving.
    """
    var x = v & 0x000003FF  # keep only lower 10 bits
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    x = (x | (x << 2)) & 0x09249249
    return x


def morton_code_30bit[T: DType](
    p: Vec3[T], scene_lo: Vec3[T], scene_hi: Vec3[T]
) -> UInt32:
    """Compute 30-bit Morton code for a point within a bounding box.

    Maps the point to [0, 1023] in each dimension, then interleaves bits.
    """
    var extent = scene_hi - scene_lo
    # Normalize to [0, 1]
    var ex = extent.x()
    var ey = extent.y()
    var ez = extent.z()
    # Avoid division by zero for degenerate boxes
    if ex <= Scalar[T](0):
        ex = Scalar[T](1)
    if ey <= Scalar[T](0):
        ey = Scalar[T](1)
    if ez <= Scalar[T](0):
        ez = Scalar[T](1)

    var nx = (p.x() - scene_lo.x()) / ex
    var ny = (p.y() - scene_lo.y()) / ey
    var nz = (p.z() - scene_lo.z()) / ez

    # Clamp to [0, 1]
    nx = min(max(nx, Scalar[T](0)), Scalar[T](1))
    ny = min(max(ny, Scalar[T](0)), Scalar[T](1))
    nz = min(max(nz, Scalar[T](0)), Scalar[T](1))

    # Scale to [0, 1023]
    var ix = UInt32(Int(nx * Scalar[T](1023)))
    var iy = UInt32(Int(ny * Scalar[T](1023)))
    var iz = UInt32(Int(nz * Scalar[T](1023)))

    return _expand_bits_10(ix) * 4 + _expand_bits_10(iy) * 2 + _expand_bits_10(iz)


def _clz(v: UInt32) -> Int:
    """Count leading zeros of a 32-bit unsigned integer."""
    if v == 0:
        return 32
    var x = v
    var n = 0
    if (x & 0xFFFF0000) == 0:
        n += 16
        x <<= 16
    if (x & 0xFF000000) == 0:
        n += 8
        x <<= 8
    if (x & 0xF0000000) == 0:
        n += 4
        x <<= 4
    if (x & 0xC0000000) == 0:
        n += 2
        x <<= 2
    if (x & 0x80000000) == 0:
        n += 1
    return n


def _find_split(
    sorted_codes: UnsafePointer[UInt32, MutAnyOrigin],
    begin: Int,
    end: Int,
    max_allowed_leaf_size: Int,
) -> Tuple[Bool, Int]:
    """Find the split position in a sorted Morton-code range [begin, end).

    Returns (can_split, split_pos). If the range has a common prefix (all keys
    equal) and size <= max_allowed_leaf_size, returns (False, _). Otherwise
    returns (True, split_pos) where split_pos is the first index in the right
    partition. Matches cuBQL radixBuilder_impl::findSplit (builder/cuda/radix.h).
    """
    var first_key = sorted_codes[begin]
    var last_key = sorted_codes[end - 1]

    if first_key == last_key:
        # Same keys across entire range — can only split if we MUST make a leaf
        # smaller than the range size.
        if (end - begin) > max_allowed_leaf_size:
            return (True, (begin + end) >> 1)
        return (False, 0)

    var num_matching_bits = _clz(first_key ^ last_key)
    # The first key in the "right plane" has (num_matching_bits+1) top bits of
    # lastKey and 0 below. cuBQL uses 64-bit keys; our CPU path uses 32-bit so
    # the shift is (31 - num_matching_bits).
    var mask: UInt32
    if num_matching_bits >= 31:
        mask = UInt32(0)
    else:
        mask = UInt32(0xFFFFFFFF) << UInt32(31 - num_matching_bits)
    var search_key = last_key & mask

    # Binary search for first index with key >= search_key in [begin, end).
    var lo = begin
    var hi = end
    while hi > lo:
        var mid = (lo + hi) >> 1
        if sorted_codes[mid] < search_key:
            lo = mid + 1
        else:
            hi = mid
    return (True, lo)


def _radix_sort_morton(
    codes: UnsafePointer[UInt32, MutAnyOrigin],
    indices: UnsafePointer[UInt32, MutAnyOrigin],
    n: Int,
):
    """In-place radix sort of Morton codes and corresponding indices.

    Simple 1-bit-at-a-time LSB radix sort. CPU-only.
    """
    var temp_codes = alloc[UInt32](n)
    var temp_indices = alloc[UInt32](n)

    for bit in range(30):
        # Count zeros
        var num_zeros = 0
        for i in range(n):
            if ((codes[i] >> bit) & UInt32(1)) == 0:
                num_zeros += 1

        # Scatter
        var zero_idx = 0
        var one_idx = num_zeros
        for i in range(n):
            if ((codes[i] >> bit) & UInt32(1)) == 0:
                temp_codes[zero_idx] = codes[i]
                temp_indices[zero_idx] = indices[i]
                zero_idx += 1
            else:
                temp_codes[one_idx] = codes[i]
                temp_indices[one_idx] = indices[i]
                one_idx += 1

        # Copy back
        for i in range(n):
            codes[i] = temp_codes[i]
            indices[i] = temp_indices[i]

    temp_codes.free()
    temp_indices.free()


def build_lbvh[T: DType](
    points: UnsafePointer[Vec3[T], MutAnyOrigin],
    num_prims: Int,
    config: BuildConfig = BuildConfig(),
) -> BinaryBVH[T]:
    """Build a BVH using the LBVH (Morton code) algorithm.

    CPU implementation. Each point is treated as a primitive. Leaves hold up to
    `config.make_leaf_threshold` primitives (matches cuBQL's `makeLeafThreshold`).

    Args:
        points: Array of 3D points (the point cloud).
        num_prims: Number of points.
        config: Build configuration (max_leaf_size is used).

    Returns:
        A BinaryBVH containing the tree structure.
    """
    if num_prims == 0:
        return BinaryBVH[T]()

    var leaf_thresh = config.make_leaf_threshold
    if leaf_thresh < 1:
        leaf_thresh = 1

    if num_prims <= leaf_thresh:
        # Trivial tree: root leaf at node 0, sentinel at node 1 (cuBQL convention).
        var bvh = BinaryBVH[T](num_nodes=2, num_prims=num_prims)
        var box = AABB3[T]()
        for i in range(num_prims):
            bvh.prim_ids[i] = UInt32(i)
            box.grow_point(points[i])
        bvh.nodes[0] = BVHNode[T].make_leaf(box, offset=0, count=num_prims)
        bvh.nodes[1] = BVHNode[T]()  # unused sentinel
        return bvh^

    # Step 1: compute scene AABB (of points, which are also their own centroids)
    var scene_box = AABB3[T]()
    for i in range(num_prims):
        scene_box.grow_point(points[i])

    # Step 2: Morton codes + identity prim_id array
    var morton_codes = alloc[UInt32](num_prims)
    var prim_indices = alloc[UInt32](num_prims)
    for i in range(num_prims):
        morton_codes[i] = morton_code_30bit(points[i], scene_box.lo, scene_box.hi)
        prim_indices[i] = UInt32(i)

    # Step 3: radix sort prims by Morton code
    _radix_sort_morton(morton_codes, prim_indices, num_prims)

    # Step 4: top-down tree construction.
    # Each pending subtree is described by (begin, end, node_idx) on a stack.
    # Emitted leaves hold a consecutive slice of prim_indices[begin..end).
    # Upper bound on nodes: 2*N - 1, + 1 for the node-1 sentinel. Child pairs
    # always start on even indices per cuBQL convention (bvh.h:55-58).
    var max_nodes = 2 * num_prims  # 2N: one root + (2N-1) nodes + 1 sentinel
    var new_nodes = alloc[BVHNode[T]](max_nodes)

    # Node 1 is an unused sentinel per cuBQL. Pre-zero it.
    new_nodes[1] = BVHNode[T]()

    # Stack entries: begin, end, node_idx. 3 Ints per entry.
    var stack = alloc[Int](max_nodes * 3)
    var sp = 0

    # Push root: full range → node 0. Node 1 is reserved; child allocations
    # start at index 2 and always grow by 2 (even-indexed pairs).
    stack[0] = 0
    stack[1] = num_prims
    stack[2] = 0
    sp = 1
    var next_free = 2  # node 0 = root, node 1 = sentinel

    while sp > 0:
        sp -= 1
        var begin = stack[sp * 3]
        var end = stack[sp * 3 + 1]
        var node_idx = stack[sp * 3 + 2]
        var size = end - begin

        # Try to split. Make a leaf if size <= threshold OR findSplit declines.
        var should_leaf = size <= leaf_thresh
        var split_pos = 0
        if not should_leaf:
            var split_res = _find_split(morton_codes, begin, end, leaf_thresh)
            if not split_res[0]:
                should_leaf = True
            else:
                split_pos = split_res[1]
                # Safety clamp: guarantee at least 1 prim on each side.
                if split_pos <= begin:
                    split_pos = begin + 1
                if split_pos >= end:
                    split_pos = end - 1

        if should_leaf:
            new_nodes[node_idx] = BVHNode[T].make_leaf(
                AABB3[T](),  # bounds filled in refit pass
                offset=begin,
                count=size,
            )
        else:
            # Allocate two consecutive child slots
            var children_start = next_free
            next_free += 2
            new_nodes[node_idx] = BVHNode[T].make_inner(
                AABB3[T](),  # bounds filled in refit pass
                left_child_idx=children_start,
            )
            # Push right child (processed after left)
            stack[sp * 3] = split_pos
            stack[sp * 3 + 1] = end
            stack[sp * 3 + 2] = children_start + 1
            sp += 1
            # Push left child (processed first)
            stack[sp * 3] = begin
            stack[sp * 3 + 1] = split_pos
            stack[sp * 3 + 2] = children_start
            sp += 1

    # Step 5: leaves now have correct offsets but empty bounds — compute from points.
    # Bottom-up refit: iterate nodes in reverse so inner nodes see filled children.
    # Skip node 1 (sentinel).
    for i in range(next_free - 1, -1, -1):
        if i == 1:
            continue
        if new_nodes[i].is_leaf():
            var box = AABB3[T]()
            var off = Int(new_nodes[i].offset())
            var cnt = Int(new_nodes[i].count())
            for k in range(cnt):
                box.grow_point(points[Int(prim_indices[off + k])])
            new_nodes[i].bounds = box
        else:
            var left = new_nodes[i].child_left_idx()
            var right = new_nodes[i].child_right_idx()
            var bounds = new_nodes[left].bounds
            bounds.grow(new_nodes[right].bounds)
            new_nodes[i].bounds = bounds

    # Assemble result BVH. prim_indices (sorted by morton) is the prim_ids array.
    var bvh = BinaryBVH[T]()
    bvh.nodes = new_nodes
    bvh.prim_ids = prim_indices
    bvh.num_nodes = next_free
    bvh.num_prims = num_prims

    # Cleanup: morton_codes and work stack are temporaries
    morton_codes.free()
    stack.free()

    return bvh^
