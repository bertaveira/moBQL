"""GPU LBVH builder - Full GPU pipeline matching cuBQL's radix builder.

Pipeline (all work on GPU, only a single UInt32 downloaded per tree iteration):
1. Upload points (once)
2. Compute centroid bounds (parallel reduction with atomic int min/max)
3. Compute quantizer from bounds
4. Compute 64-bit Morton codes (10 bits per axis, interleaved)
5. Radix sort via the `moradix` library (cuBQL `cub::SortPairs(0, 64)` analog)
6. Build tree iteratively (host loop, one d2h UInt32 per iteration)
7. Write final BVH nodes
8. Refit bounding boxes bottom-up (atomic propagation)
9. Wrap device buffers as BinaryBVH (zero-copy)
"""

from gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from gpu import thread_idx, block_idx, block_dim
from gpu.sync import barrier
from gpu.intrinsics import threadfence
from memory import UnsafePointer, bitcast, memcpy
from math import inf
from os.atomic import Atomic
from collections import InlineArray

from moradix import radix_sort_pairs

from ..vec3 import Vec3
from ..aabb import AABB3
from ..bvh import BVHNode, HostBVH, BinaryBVH, VEC3_F32_COUNT, BVHNODE_F32_COUNT
from .config import BuildConfig


alias F32 = DType.float32
alias U32 = DType.uint32
alias U64 = DType.uint64
alias I32 = DType.int32
alias BLOCK_SIZE = 256

# BVHNode admin bitfield layout (matches cuBQL/bvh.h): offset:48 | count:16
# packed into one UInt64. Kept local here so device kernels don't cross-import
# from bvh.mojo.
alias _OFFSET_BITS_GPU: UInt64 = 48
alias _OFFSET_MASK_GPU: UInt64 = (UInt64(1) << _OFFSET_BITS_GPU) - UInt64(1)


# ── Float ↔ sortable-int encoding for atomic min/max on floats ──


@always_inline
fn _float_to_sortable_int(f: Float32) -> Int32:
    """Encode a float32 as int32 that preserves ordering for atomic min/max."""
    var bits = bitcast[I32](f)
    var mask = (bits >> 31) | Int32(-2147483648)  # 0x80000000 as signed
    return bits ^ mask


@always_inline
fn _sortable_int_to_float(i: Int32) -> Float32:
    """Decode sortable int32 back to float32."""
    var mask = ~(i >> 31) | Int32(-2147483648)  # 0x80000000 as signed
    return bitcast[F32](i ^ mask)


# ── Bit manipulation for Morton codes (matches cuBQL radix.h) ──


@always_inline
fn _shift_bits(x: UInt64, mask: UInt64, shift: UInt64) -> UInt64:
    """Move the bits matching `mask` left by `shift` positions."""
    return ((x & mask) << shift) | (x & ~mask)


@always_inline
fn _bit_interleave_21(x: UInt64) -> UInt64:
    """Insert 2 zero bits between every bit of a 21-bit integer, yielding 63 bits.

    Port of cuBQL radixBuilder_impl::bitInterleave21 (radix.h).
    """
    # hex    00:       00:       00:       00:       00:       1f:       00:       00
    var v = _shift_bits(x, 0x00000000001F0000, UInt64(32))
    #hex     00:      00:       00:       00:       00:       00:       ff:       00
    v = _shift_bits(v, 0x000000000000FF00, UInt64(16))
    #hex    00:       f0:       00:       00:       f0:       00:       00:       f0
    v = _shift_bits(v, 0x00F00000F00000F0, UInt64(8))
    #hex    00:       0c:       00:       c0:       0c:       00:       c0:       0c
    v = _shift_bits(v, 0x000C00C00C00C00C, UInt64(4))
    #hex    00:       82:       08:       20:       82:       08:       20:       82
    v = _shift_bits(v, 0x0082082082082082, UInt64(2))
    return v


@always_inline
fn _clz64(v: UInt64) -> Int:
    """Count leading zeros of a 64-bit unsigned integer."""
    if v == UInt64(0):
        return 64
    var x = v
    var n = 0
    if (x & 0xFFFFFFFF00000000) == 0:
        n += 32
        x <<= 32
    if (x & 0xFFFF000000000000) == 0:
        n += 16
        x <<= 16
    if (x & 0xFF00000000000000) == 0:
        n += 8
        x <<= 8
    if (x & 0xF000000000000000) == 0:
        n += 4
        x <<= 4
    if (x & 0xC000000000000000) == 0:
        n += 2
        x <<= 2
    if (x & 0x8000000000000000) == 0:
        n += 1
    return n


# ── Build state layout (16 Int32 values in device buffer) ──
# Matches cuBQL radixBuilder_impl::BuildState + Quantizer<float,D>:
# `quantizeScale` is a single scalar `(1 << NUM_MORTON_BITS) / reduce_max(size)`
# shared across all axes (not per-axis inverse extents).
# [0-2]  centroid bounds lo (sortable ints, atomic min)
# [3-5]  centroid bounds hi (sortable ints, atomic max)
# [6-8]  quantize_bias = centBounds.lower (float bits as int32)
# [9]    quantize_scale (scalar, float bits as int32)
# [10-15] padding


alias BS_LO_X = 0
alias BS_LO_Y = 1
alias BS_LO_Z = 2
alias BS_HI_X = 3
alias BS_HI_Y = 4
alias BS_HI_Z = 5
alias BS_BIAS_X = 6
alias BS_BIAS_Y = 7
alias BS_BIAS_Z = 8
alias BS_SCALE = 9
alias BUILD_STATE_SIZE = 16

# Morton code config. cuBQL's shipping 3D config uses 10 bits per axis packed
# into a 64-bit key (numMortonBits<3>::value = 10; see cuBQL/builder/cuda/radix.h).
alias NUM_MORTON_BITS: Int = 10
alias MORTON_AXIS_MAX: UInt32 = (UInt32(1) << UInt32(NUM_MORTON_BITS)) - UInt32(1)


# ── K1: Clear build state ──


fn _clear_build_state_kernel(
    build_state: UnsafePointer[Int32, MutAnyOrigin],
):
    """Initialize build state: bounds to INT_MAX/INT_MIN, counters to 0."""
    var tid = thread_idx.x
    if tid < BUILD_STATE_SIZE:
        if tid >= BS_LO_X and tid <= BS_LO_Z:
            # lo bounds: INT32_MAX (will use atomic min)
            build_state[tid] = Int32(0x7FFFFFFF)
        elif tid >= BS_HI_X and tid <= BS_HI_Z:
            # hi bounds: INT32_MIN (will use atomic max)
            build_state[tid] = Int32(-2147483648)
        else:
            build_state[tid] = Int32(0)


# ── K2: Compute centroid bounds via atomic int min/max ──


fn _compute_centroid_bounds_kernel(
    points_raw: UnsafePointer[Float32, MutAnyOrigin],
    build_state: UnsafePointer[Int32, MutAnyOrigin],
    num_prims: Int,
):
    """Each thread atomically updates global bounds with its point's coordinates."""
    var idx = block_idx.x * block_dim.x + thread_idx.x
    if idx >= num_prims:
        return

    var cloud = points_raw.bitcast[Vec3[F32]]()
    var p = cloud[idx]

    # Convert float coords to sortable ints
    var sx = _float_to_sortable_int(p.x())
    var sy = _float_to_sortable_int(p.y())
    var sz = _float_to_sortable_int(p.z())

    # Atomic min for lo bounds
    var atomic_bs = build_state.bitcast[Atomic[I32]]()
    atomic_bs[BS_LO_X].min(sx)
    atomic_bs[BS_LO_Y].min(sy)
    atomic_bs[BS_LO_Z].min(sz)

    # Atomic max for hi bounds
    atomic_bs[BS_HI_X].max(sx)
    atomic_bs[BS_HI_Y].max(sy)
    atomic_bs[BS_HI_Z].max(sz)


# ── K3: Finish build state (decode bounds, compute quantizer) ──


fn _finish_build_state_kernel(
    build_state: UnsafePointer[Int32, MutAnyOrigin],
):
    """Single-thread kernel: decode sortable-int bounds and compute quantizer."""
    if thread_idx.x != 0:
        return

    # Decode bounds back to float
    var lo_x = _sortable_int_to_float(build_state[BS_LO_X])
    var lo_y = _sortable_int_to_float(build_state[BS_LO_Y])
    var lo_z = _sortable_int_to_float(build_state[BS_LO_Z])
    var hi_x = _sortable_int_to_float(build_state[BS_HI_X])
    var hi_y = _sortable_int_to_float(build_state[BS_HI_Y])
    var hi_z = _sortable_int_to_float(build_state[BS_HI_Z])

    # Per-axis extents, then take max. cuBQL uses a single scalar
    # `quantizeScale = (1 << numMortonBits) / max(reduce_max(size), 1e-20)`
    # applied to every axis, so we compute that here.
    var ex = hi_x - lo_x
    var ey = hi_y - lo_y
    var ez = hi_z - lo_z
    var max_ext = max(max(ex, ey), ez)
    if max_ext < Float32(1e-20):
        max_ext = Float32(1e-20)
    var scale = Float32(1 << NUM_MORTON_BITS) / max_ext

    # Store quantizer (bias = lo, scalar scale)
    build_state[BS_BIAS_X] = bitcast[I32](lo_x)
    build_state[BS_BIAS_Y] = bitcast[I32](lo_y)
    build_state[BS_BIAS_Z] = bitcast[I32](lo_z)
    build_state[BS_SCALE] = bitcast[I32](scale)


# ── K4: Compute Morton codes (reads quantizer from build_state) ──


fn _compute_morton_codes_kernel(
    points_raw: UnsafePointer[Float32, MutAnyOrigin],
    build_state: UnsafePointer[Int32, MutAnyOrigin],
    morton_out: UnsafePointer[UInt64, MutAnyOrigin],
    prim_ids_out: UnsafePointer[UInt32, MutAnyOrigin],
    num_prims: Int,
):
    """One thread per primitive: compute a 64-bit Morton code by interleaving
    10-bit-per-axis quantized coordinates. Matches cuBQL Quantizer<float,3>
    and computeUnsortedKeysAndPrimIDs (radix.h)."""
    var idx = block_idx.x * block_dim.x + thread_idx.x
    if idx >= num_prims:
        return

    # Read quantizer from build state (scalar scale shared across axes).
    var lo_x = bitcast[F32](build_state[BS_BIAS_X])
    var lo_y = bitcast[F32](build_state[BS_BIAS_Y])
    var lo_z = bitcast[F32](build_state[BS_BIAS_Z])
    var scale = bitcast[F32](build_state[BS_SCALE])

    var cloud = points_raw.bitcast[Vec3[F32]]()
    var p = cloud[idx]

    # Quantize: cell = (P - bias) * scale, clamped to [0, 2^NUM_MORTON_BITS - 1].
    # Match cuBQL: vec_ui(P - bias) * scale then min(cell, (1<<bits)-1).
    var cx = UInt32(Int((p.x() - lo_x) * scale))
    var cy = UInt32(Int((p.y() - lo_y) * scale))
    var cz = UInt32(Int((p.z() - lo_z) * scale))
    cx = min(cx, MORTON_AXIS_MAX)
    cy = min(cy, MORTON_AXIS_MAX)
    cz = min(cz, MORTON_AXIS_MAX)

    # Interleave: key = (z<<2) | (y<<1) | (x<<0), matching cuBQL interleaveBits64(vec3ui).
    morton_out[idx] = (
        (_bit_interleave_21(UInt64(cx)) << 0)
        | (_bit_interleave_21(UInt64(cy)) << 1)
        | (_bit_interleave_21(UInt64(cz)) << 2)
    )
    prim_ids_out[idx] = UInt32(idx)


# ── Tree construction kernels ──

# TempNode layout: 2 UInt32 per node
# During construction:
#   Unprocessed: [prim_begin, prim_end]
#   Leaf: [prim_begin, prim_count]  (count > 0, count <= max_leaf_size)
#   Inner: [left_child_idx, 0]  (count == 0)
alias TEMP_NODE_STRIDE = 2


fn _init_tree_kernel(
    temp_nodes: UnsafePointer[UInt32, MutAnyOrigin],
    node_count: UnsafePointer[UInt32, MutAnyOrigin],
    parent_ids: UnsafePointer[UInt32, MutAnyOrigin],
    num_prims: Int,
):
    """Initialize root (node 0) + sentinel (node 1). node_count starts at 2
    so subsequent atomic allocations produce even-indexed child pairs
    (cuBQL convention, bvh.h:55-58)."""
    if thread_idx.x != 0:
        return
    # Node 0: root with full range
    temp_nodes[0] = UInt32(0)
    temp_nodes[1] = UInt32(num_prims)
    parent_ids[0] = UInt32(0)  # root's parent is itself (sentinel)
    # Node 1: unused sentinel (zeroed, count=0 marks it as "not a leaf")
    temp_nodes[2] = UInt32(0)
    temp_nodes[3] = UInt32(0)
    parent_ids[1] = UInt32(0)
    node_count[0] = UInt32(2)


fn _create_nodes_kernel(
    temp_nodes: UnsafePointer[UInt32, MutAnyOrigin],
    node_count: UnsafePointer[UInt32, MutAnyOrigin],
    sorted_morton: UnsafePointer[UInt64, MutAnyOrigin],
    parent_ids: UnsafePointer[UInt32, MutAnyOrigin],
    nodes_done: Int,
    nodes_alloced: Int,
    max_leaf_size: Int,
):
    """Process one open node per thread: split into children or mark as leaf.

    For inner nodes, atomically allocates 2 child slots via node_count.
    """
    var gid = block_idx.x * block_dim.x + thread_idx.x
    var node_idx = nodes_done + gid
    if node_idx >= nodes_alloced:
        return
    # Node 1 is the unused sentinel — never treat as an open node.
    if node_idx == 1:
        return

    var begin = Int(temp_nodes[node_idx * TEMP_NODE_STRIDE])
    var end = Int(temp_nodes[node_idx * TEMP_NODE_STRIDE + 1])
    var count = end - begin

    # Match cuBQL findSplit: try to split, fall through to a leaf when all keys
    # in the range match and the range fits under max_allowed_leaf_size.
    var can_split = False
    var mid = 0
    if count > max_leaf_size:
        var res = _find_morton_split_gpu(sorted_morton, begin, end, max_leaf_size)
        can_split = res[0]
        if can_split:
            mid = res[1]
            # Safety clamp: guarantee at least 1 prim on each side.
            if mid <= begin:
                mid = begin + 1
            if mid >= end:
                mid = end - 1

    if not can_split:
        # Leaf: store [begin, count]
        temp_nodes[node_idx * TEMP_NODE_STRIDE] = UInt32(begin)
        temp_nodes[node_idx * TEMP_NODE_STRIDE + 1] = UInt32(count)
    else:

        # Atomic alloc 2 child nodes
        var nc_ptr = node_count.bitcast[Atomic[U32]]()
        var left_idx = Int(nc_ptr[].fetch_add(UInt32(2)))

        # Write inner node: [left_child_idx, 0]
        temp_nodes[node_idx * TEMP_NODE_STRIDE] = UInt32(left_idx)
        temp_nodes[node_idx * TEMP_NODE_STRIDE + 1] = UInt32(0)

        # Write left child range
        temp_nodes[left_idx * TEMP_NODE_STRIDE] = UInt32(begin)
        temp_nodes[left_idx * TEMP_NODE_STRIDE + 1] = UInt32(mid)

        # Write right child range
        temp_nodes[(left_idx + 1) * TEMP_NODE_STRIDE] = UInt32(mid)
        temp_nodes[(left_idx + 1) * TEMP_NODE_STRIDE + 1] = UInt32(end)

        # Set parent IDs for children (read-only during refit)
        parent_ids[left_idx] = UInt32(node_idx)
        parent_ids[left_idx + 1] = UInt32(node_idx)


@always_inline
fn _find_morton_split_gpu(
    codes: UnsafePointer[UInt64, MutAnyOrigin],
    begin: Int,
    end: Int,
    max_allowed_leaf_size: Int,
) -> Tuple[Bool, Int]:
    """cuBQL-style `findSplit` on 64-bit sorted Morton codes.

    Returns (can_split, split_pos). If all keys in [begin, end) are equal and
    the range fits in a leaf under max_allowed_leaf_size, returns (False, _)
    so the caller emits a leaf. Otherwise returns (True, split_pos) where
    split_pos is the first index in the right partition. Match with
    cuBQL/builder/cuda/radix.h:findSplit.
    """
    var first_key = codes[begin]
    var last_key = codes[end - 1]

    if first_key == last_key:
        if (end - begin) > max_allowed_leaf_size:
            return (True, (begin + end) >> 1)
        return (False, 0)

    var num_matching_bits = _clz64(first_key ^ last_key)
    # The first key in the right plane has (num_matching_bits+1) top bits of
    # lastKey and 0 below. Shift distance = 63 - num_matching_bits.
    var mask: UInt64
    if num_matching_bits >= 63:
        mask = UInt64(0)
    else:
        mask = UInt64(0xFFFFFFFFFFFFFFFF) << UInt64(63 - num_matching_bits)
    var search_key = last_key & mask

    # Binary search for first index with key >= search_key in [begin, end).
    var lo = begin
    var hi = end
    while hi > lo:
        var m = (lo + hi) >> 1
        if codes[m] < search_key:
            lo = m + 1
        else:
            hi = m
    return (True, lo)


fn _zero_buffer_kernel(
    buf: UnsafePointer[UInt32, MutAnyOrigin],
    count: Int,
):
    """Zero-initialize a UInt32 buffer."""
    var gid = block_idx.x * block_dim.x + thread_idx.x
    if gid < count:
        buf[gid] = UInt32(0)


# ── Final node writing + refit kernels ──


fn _write_final_nodes_kernel(
    temp_nodes: UnsafePointer[UInt32, MutAnyOrigin],
    final_nodes: UnsafePointer[Float32, MutAnyOrigin],
    prim_ids: UnsafePointer[UInt32, MutAnyOrigin],
    points_raw: UnsafePointer[Float32, MutAnyOrigin],
    num_nodes: Int,
):
    """Convert temp nodes to final BVH nodes. Compute leaf bounds, init inner bounds to empty."""
    var gid = block_idx.x * block_dim.x + thread_idx.x
    if gid >= num_nodes:
        return

    var field0 = temp_nodes[gid * TEMP_NODE_STRIDE]
    var field1 = temp_nodes[gid * TEMP_NODE_STRIDE + 1]

    var base = gid * BVHNODE_F32_COUNT
    var cloud = points_raw.bitcast[Vec3[F32]]()

    # Pack offset (48 bits) and count (16 bits) into a single UInt64 admin
    # field, matching cuBQL/bvh.h BinaryBVH::Node::Admin layout. Stored at F32
    # slots [base+8, base+9] (low-32, high-32) within the flat node buffer.
    var admin_bits = (
        (UInt64(field0) & _OFFSET_MASK_GPU) | (UInt64(field1) << _OFFSET_BITS_GPU)
    )
    var admin_lo = bitcast[F32](UInt32(admin_bits & UInt64(0xFFFFFFFF)))
    var admin_hi = bitcast[F32](UInt32(admin_bits >> UInt64(32)))

    if field1 > UInt32(0):
        # Leaf node: field0=offset, field1=count. Compute leaf bounds.
        var offset = Int(field0)
        var count = Int(field1)

        var lo_x = inf[F32]()
        var lo_y = inf[F32]()
        var lo_z = inf[F32]()
        var hi_x = -inf[F32]()
        var hi_y = -inf[F32]()
        var hi_z = -inf[F32]()

        for i in range(count):
            var pid = Int(prim_ids[offset + i])
            var p = cloud[pid]
            lo_x = min(lo_x, p.x())
            lo_y = min(lo_y, p.y())
            lo_z = min(lo_z, p.z())
            hi_x = max(hi_x, p.x())
            hi_y = max(hi_y, p.y())
            hi_z = max(hi_z, p.z())

        # Write BVHNode: [lo.xyzw, hi.xyzw, admin.lo32, admin.hi32]
        final_nodes[base + 0] = lo_x
        final_nodes[base + 1] = lo_y
        final_nodes[base + 2] = lo_z
        final_nodes[base + 3] = Float32(0)  # padding
        final_nodes[base + 4] = hi_x
        final_nodes[base + 5] = hi_y
        final_nodes[base + 6] = hi_z
        final_nodes[base + 7] = Float32(0)  # padding
        final_nodes[base + 8] = admin_lo
        final_nodes[base + 9] = admin_hi
    else:
        # Inner node: field0=left_child_idx, field1=0
        # Initialize bounds to empty (will be filled during refit)
        final_nodes[base + 0] = inf[F32]()
        final_nodes[base + 1] = inf[F32]()
        final_nodes[base + 2] = inf[F32]()
        final_nodes[base + 3] = Float32(0)
        final_nodes[base + 4] = -inf[F32]()
        final_nodes[base + 5] = -inf[F32]()
        final_nodes[base + 6] = -inf[F32]()
        final_nodes[base + 7] = Float32(0)
        final_nodes[base + 8] = admin_lo
        final_nodes[base + 9] = admin_hi


fn _refit_run_kernel(
    final_nodes: UnsafePointer[Float32, MutAnyOrigin],
    temp_nodes: UnsafePointer[UInt32, MutAnyOrigin],
    parent_ids: UnsafePointer[UInt32, MutAnyOrigin],
    refit_counters: UnsafePointer[UInt32, MutAnyOrigin],
    num_nodes: Int,
):
    """Bottom-up refit: each leaf starts propagation up to root.

    parent_ids[node] = parent node index (read-only).
    refit_counters[node] = atomic visit counter (initialized to 0).
    When the second child arrives at a parent, it computes the parent's bounds.
    """
    var gid = block_idx.x * block_dim.x + thread_idx.x
    if gid >= num_nodes:
        return
    # Node 1 is the unused sentinel — don't propagate from it.
    if gid == 1:
        return

    # Only start from leaf nodes
    var field1 = temp_nodes[gid * TEMP_NODE_STRIDE + 1]
    if field1 == UInt32(0):
        # Inner node, skip
        return

    # This is a leaf — propagate up
    var node_idx = gid

    while node_idx != 0:  # root has no parent (parent_ids[0] == 0)
        var parent_idx = Int(parent_ids[node_idx])

        # Memory fence to ensure our bounds writes are visible
        threadfence()

        # Atomic increment the visit counter for the parent
        var ctr_ptr = (refit_counters + parent_idx).bitcast[Atomic[U32]]()
        var old_count = ctr_ptr[].fetch_add(UInt32(1))

        if old_count == UInt32(0):
            # First child to arrive — stop, let the second child handle it
            return

        # Second child — compute parent bounds from both children
        var left_idx = Int(temp_nodes[parent_idx * TEMP_NODE_STRIDE])
        var right_idx = left_idx + 1
        var parent_base = parent_idx * BVHNODE_F32_COUNT
        var left_base = left_idx * BVHNODE_F32_COUNT
        var right_base = right_idx * BVHNODE_F32_COUNT

        # Union of left and right bounds
        final_nodes[parent_base + 0] = min(
            final_nodes[left_base + 0], final_nodes[right_base + 0]
        )
        final_nodes[parent_base + 1] = min(
            final_nodes[left_base + 1], final_nodes[right_base + 1]
        )
        final_nodes[parent_base + 2] = min(
            final_nodes[left_base + 2], final_nodes[right_base + 2]
        )
        final_nodes[parent_base + 4] = max(
            final_nodes[left_base + 4], final_nodes[right_base + 4]
        )
        final_nodes[parent_base + 5] = max(
            final_nodes[left_base + 5], final_nodes[right_base + 5]
        )
        final_nodes[parent_base + 6] = max(
            final_nodes[left_base + 6], final_nodes[right_base + 6]
        )

        # Continue up to grandparent
        node_idx = parent_idx


# ── Host API ──


fn build_lbvh(
    ctx: DeviceContext,
    points: UnsafePointer[Vec3[F32], MutAnyOrigin],
    num_points: Int,
    config: BuildConfig = BuildConfig(),
) raises -> BinaryBVH:
    """Build BVH using full-GPU LBVH algorithm (cuBQL-style).

    Uploads host-side points to GPU, then builds. For pre-uploaded points,
    use build_lbvh_device() to skip the upload overhead.

    Args:
        ctx: GPU device context.
        points: Host-side point cloud.
        num_points: Number of points.
        config: Build configuration (max_leaf_size used).

    Returns:
        A BinaryBVH with BVH data on the GPU, ready for queries.
    """
    if num_points == 0:
        return BinaryBVH(ctx)

    # Handle trivial case: fits in one leaf
    if num_points <= config.make_leaf_threshold:
        var bvh = HostBVH[F32](num_nodes=1, num_prims=num_points)
        var box = AABB3[F32]()
        for i in range(num_points):
            bvh.prim_ids[i] = UInt32(i)
            box.grow_point(points[i])
        bvh.nodes[0] = BVHNode[F32].make_leaf(box, offset=0, count=num_points)
        return BinaryBVH.from_host(ctx, bvh, points, num_points)

    # Upload points to GPU
    var point_floats = num_points * VEC3_F32_COUNT
    var h_points = ctx.enqueue_create_host_buffer[F32](point_floats)
    memcpy(dest=h_points.unsafe_ptr(), src=points.bitcast[Float32](), count=point_floats)
    var d_points = ctx.enqueue_create_buffer[F32](point_floats)
    ctx.enqueue_copy(d_points, h_points)

    return build_lbvh_device(ctx, d_points^, num_points, config)


fn build_lbvh_device(
    ctx: DeviceContext,
    var d_points: DeviceBuffer[F32],
    num_points: Int,
    config: BuildConfig = BuildConfig(),
) raises -> BinaryBVH:
    """Build BVH from points already on GPU (skips upload overhead).

    Args:
        ctx: GPU device context.
        d_points: Device buffer with point cloud as flat float32 (N * 4 floats).
        num_points: Number of points.
        config: Build configuration (max_leaf_size used).

    Returns:
        A BinaryBVH with BVH data on the GPU, ready for queries.
    """
    if num_points == 0:
        return BinaryBVH(ctx)

    var max_nodes = 2 * num_points - 1
    var num_sort_blocks = (num_points + BLOCK_SIZE - 1) // BLOCK_SIZE

    # ── Allocate GPU work buffers ──

    # Build state (bounds, quantizer)
    var d_build_state = ctx.enqueue_create_buffer[I32](BUILD_STATE_SIZE)

    # Morton codes and prim IDs (double-buffered for sort)
    var d_morton_a = ctx.enqueue_create_buffer[U64](num_points)
    var d_morton_b = ctx.enqueue_create_buffer[U64](num_points)
    var d_prim_ids_a = ctx.enqueue_create_buffer[U32](num_points)
    var d_prim_ids_b = ctx.enqueue_create_buffer[U32](num_points)

    # Tree construction — separate node_count buffer for easy download
    # d_temp_nodes and d_parent_ids sized at max_nodes (needed during construction)
    # d_final_nodes and d_refit_counters deferred until we know actual num_nodes
    var d_temp_nodes = ctx.enqueue_create_buffer[U32](max_nodes * TEMP_NODE_STRIDE)
    var d_node_count = ctx.enqueue_create_buffer[U32](1)
    var d_parent_ids = ctx.enqueue_create_buffer[U32](max_nodes)

    # ── K1: Clear build state ──
    ctx.enqueue_function[_clear_build_state_kernel, _clear_build_state_kernel](
        d_build_state,
        grid_dim=1,
        block_dim=32,
    )

    # ── K2: Compute centroid bounds ──
    ctx.enqueue_function[_compute_centroid_bounds_kernel, _compute_centroid_bounds_kernel](
        d_points,
        d_build_state,
        num_points,
        grid_dim=num_sort_blocks,
        block_dim=BLOCK_SIZE,
    )

    # ── K3: Finish build state (compute quantizer) ──
    ctx.enqueue_function[_finish_build_state_kernel, _finish_build_state_kernel](
        d_build_state,
        grid_dim=1,
        block_dim=32,
    )

    # ── K4: Compute Morton codes ──
    ctx.enqueue_function[_compute_morton_codes_kernel, _compute_morton_codes_kernel](
        d_points,
        d_build_state,
        d_morton_a,
        d_prim_ids_a,
        num_points,
        grid_dim=num_sort_blocks,
        block_dim=BLOCK_SIZE,
    )

    # ── K5: Radix sort (delegated to moradix) ──
    # Sorts (morton_code, prim_id) pairs ascending by morton. Mortons use
    # NUM_MORTON_BITS=10 per axis × 3 axes = 30 bits; bits 30..63 are zero.
    # `end_bit=30` skips ~half of moradix's LSB passes for free. 8 passes
    # (even count) → sorted result lands in the *_a buffers; *_b are scratch.
    alias _MORTON_BITS_USED: Int = 3 * NUM_MORTON_BITS  # 30
    var sort_result = radix_sort_pairs[U64, U32](
        ctx, d_morton_a^, d_morton_b^, d_prim_ids_a^, d_prim_ids_b^,
        num_points,
        end_bit=_MORTON_BITS_USED,
    )
    var d_morton_sorted = sort_result[0]
    var d_prim_ids_sorted = sort_result[1]

    # ── K9: Init tree (root node) ──
    ctx.enqueue_function[_init_tree_kernel, _init_tree_kernel](
        d_temp_nodes,
        d_node_count,
        d_parent_ids,
        num_points,
        grid_dim=1,
        block_dim=1,
    )
    # No sync needed — next kernel enqueues after init completes on GPU

    # ── K10: Create nodes (iterative host loop) ──
    var h_node_count = ctx.enqueue_create_host_buffer[U32](1)
    var nodes_done = 0
    var nodes_alloced = 1

    while nodes_done < nodes_alloced:
        var num_to_process = nodes_alloced - nodes_done
        var create_blocks = (num_to_process + BLOCK_SIZE - 1) // BLOCK_SIZE

        ctx.enqueue_function[_create_nodes_kernel, _create_nodes_kernel](
            d_temp_nodes,
            d_node_count,
            d_morton_sorted,
            d_parent_ids,
            nodes_done,
            nodes_alloced,
            config.make_leaf_threshold,
            grid_dim=create_blocks,
            block_dim=BLOCK_SIZE,
        )

        # Download node count (ONLY transfer per iteration)
        ctx.enqueue_copy(h_node_count, d_node_count)
        ctx.synchronize()

        nodes_done = nodes_alloced
        nodes_alloced = Int(h_node_count[0])

    var num_nodes = nodes_alloced

    # ── Allocate final node + refit buffers (sized to actual num_nodes) ──
    var d_final_nodes = ctx.enqueue_create_buffer[F32](num_nodes * BVHNODE_F32_COUNT)

    # ── K11: Write final BVH nodes (+ compute leaf bounds) ──
    var final_blocks = (num_nodes + BLOCK_SIZE - 1) // BLOCK_SIZE
    ctx.enqueue_function[_write_final_nodes_kernel, _write_final_nodes_kernel](
        d_temp_nodes,
        d_final_nodes,
        d_prim_ids_sorted,
        d_points,
        num_nodes,
        grid_dim=final_blocks,
        block_dim=BLOCK_SIZE,
    )

    # ── K12: Refit (atomic bottom-up propagation) ──
    if num_nodes > 1:
        var d_refit_counters = ctx.enqueue_create_buffer[U32](num_nodes)
        # Zero-initialize refit counters
        ctx.enqueue_function[_zero_buffer_kernel, _zero_buffer_kernel](
            d_refit_counters,
            num_nodes,
            grid_dim=final_blocks,
            block_dim=BLOCK_SIZE,
        )

        ctx.enqueue_function[_refit_run_kernel, _refit_run_kernel](
            d_final_nodes,
            d_temp_nodes,
            d_parent_ids,
            d_refit_counters,
            num_nodes,
            grid_dim=final_blocks,
            block_dim=BLOCK_SIZE,
        )

    # Final sync to ensure all GPU work completes before returning
    ctx.synchronize()

    # ── Wrap as BinaryBVH (zero-copy) ──
    return BinaryBVH.from_device(
        d_final_nodes^,
        d_prim_ids_sorted^,
        d_points^,
        num_nodes,
        num_points,
        num_points,
        ctx,
    )
