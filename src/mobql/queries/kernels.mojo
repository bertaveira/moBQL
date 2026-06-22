"""GPU kernels for BVH queries.

Each kernel runs one query per GPU thread. The BVH traversal uses a fixed-size
stack (InlineArray) that lives in per-thread registers/local memory.

Data is passed as raw UnsafePointer[Float32/UInt32, MutAnyOrigin] and bitcast inside the
kernel to Vec3/AABB3/BVHNode types.
"""

from gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from gpu import thread_idx, block_idx, block_dim
from memory import UnsafePointer, alloc, memcpy
from math import inf
from collections import InlineArray

from ..vec3 import Vec3
from ..aabb import AABB3
from ..bvh import BVHNode, BinaryBVH, VEC3_F32_COUNT


alias F32 = DType.float32
alias U32 = DType.uint32
alias THREADS_PER_BLOCK = 256

# Per-thread GPU traversal stack depth. Each entry is (UInt32 idx, Float32
# dist) = 8 bytes in two parallel InlineArrays (per-thread state). Sizes
# 64 and 128 spill to local memory on H100/B200 and tank query throughput
# 5-15x (we measured 11ms vs ~1.7ms at 1M points × 10K closest-point).
# 32 covers any non-pathological tree (depth-32 → 4G prims if balanced)
# and fits comfortably in registers. On overflow we early-return with the
# best result held so far — same fail-soft as cuBQL's
# `shrinkingRadiusQuery.h` overflow path.
# (CPU traversal stack is unrelated; see cpu/traversal/traverse.mojo.)
alias GPU_TRAVERSAL_STACK = 32


# ── GPU Kernel: Closest Point ──

fn _closest_point_kernel(
    nodes_raw: UnsafePointer[Float32, MutAnyOrigin],
    prim_ids_raw: UnsafePointer[UInt32, MutAnyOrigin],
    points_raw: UnsafePointer[Float32, MutAnyOrigin],
    queries_raw: UnsafePointer[Float32, MutAnyOrigin],
    result_ids: UnsafePointer[UInt32, MutAnyOrigin],
    result_dists: UnsafePointer[Float32, MutAnyOrigin],
    num_queries: Int,
):
    """One thread per query: find closest point.

    Uses the two-loop traversal pattern from cuBQL shrinkingRadiusQuery.h:
    outer loop processes one leaf then pops next; inner loop descends into
    the nearer child and stacks the farther one with its distance for cheap
    post-pop culling.
    """
    var idx = block_idx.x * block_dim.x + thread_idx.x
    if idx >= num_queries:
        return

    var bvh_nodes = nodes_raw.bitcast[BVHNode[F32]]()
    var bvh_prim_ids = prim_ids_raw
    var cloud = points_raw.bitcast[Vec3[F32]]()
    var query = queries_raw.bitcast[Vec3[F32]]()[idx]

    var stack_idx = InlineArray[UInt32, GPU_TRAVERSAL_STACK](fill=UInt32(0))
    var stack_dist = InlineArray[Float32, GPU_TRAVERSAL_STACK](fill=Float32(0))
    var stack_ptr: Int = 0

    var sqr_cull = inf[F32]()
    var best_id = UInt32(0)
    var node = bvh_nodes[0]

    while True:
        # Inner descent loop
        while True:
            if node.count() != UInt32(0):
                break  # leaf
            var n0_idx = node.child_left_idx()
            var n1_idx = node.child_right_idx()
            var n0 = bvh_nodes[n0_idx]
            var n1 = bvh_nodes[n1_idx]
            var d0 = n0.bounds.sq_distance_to(query)
            var d1 = n1.bounds.sq_distance_to(query)
            var nearer = d0 if d0 < d1 else d1
            if nearer >= sqr_cull:
                node.set_offset_count(UInt64(0), UInt32(0))
                break
            var far_id: Int
            if d0 < d1:
                node = n0
                far_id = n1_idx
            else:
                node = n1
                far_id = n0_idx
            var far_dist = d0 if d0 > d1 else d1
            if far_dist < sqr_cull:
                if stack_ptr >= GPU_TRAVERSAL_STACK:
                    result_ids[idx] = best_id
                    result_dists[idx] = sqr_cull
                    return
                stack_idx[stack_ptr] = UInt32(far_id)
                stack_dist[stack_ptr] = far_dist
                stack_ptr += 1

        # Process leaf
        if node.count() != UInt32(0):
            var cnt = Int(node.count())
            var off = Int(node.offset())
            for i in range(cnt):
                var pid = bvh_prim_ids[off + i]
                var diff = cloud[Int(pid)] - query
                var sq_dist = diff.length_squared()
                if sq_dist < sqr_cull:
                    sqr_cull = sq_dist
                    best_id = pid

        # Pop next, skipping stale entries
        var found_next = False
        while stack_ptr > 0:
            stack_ptr -= 1
            if stack_dist[stack_ptr] <= sqr_cull:
                node = bvh_nodes[Int(stack_idx[stack_ptr])]
                found_next = True
                break
        if not found_next:
            result_ids[idx] = best_id
            result_dists[idx] = sqr_cull
            return


# ── GPU Kernel: k-NN ──

# Compile-time ceiling on k for the GPU kNN kernel. The kNN candidate buffer
# lives in per-thread state (InlineArray of 4-byte ids + 4-byte dists), so
# K_MAX_GPU directly drives per-thread memory pressure: 16 → 128 bytes,
# 32 → 256, 64 → 512. Larger K_MAX_GPU spills to local memory which is
# painfully slow on GPU. cuBQL's bench uses `Candidate cands[10]` exactly,
# but allowing k up to 32 covers the common range; callers needing more
# can bump this and recompile.
alias K_MAX_GPU: Int = 64


fn _knn_kernel(
    nodes_raw: UnsafePointer[Float32, MutAnyOrigin],
    prim_ids_raw: UnsafePointer[UInt32, MutAnyOrigin],
    points_raw: UnsafePointer[Float32, MutAnyOrigin],
    queries_raw: UnsafePointer[Float32, MutAnyOrigin],
    result_ids: UnsafePointer[UInt32, MutAnyOrigin],
    result_dists: UnsafePointer[Float32, MutAnyOrigin],
    result_counts: UnsafePointer[UInt32, MutAnyOrigin],
    num_queries: Int,
    k: Int,
):
    """One thread per query: find k nearest neighbors.

    Candidate buffer is a per-thread `InlineArray[…, K_MAX_GPU]` in registers
    (matching cuBQL bench_cubql's stack-allocated `Candidate cands[K]`), NOT
    global memory. Results are written sorted ascending by distance.
    `result_counts[idx]` reports how many neighbors were actually found
    (<= k; < k when fewer than k primitives are in the BVH).
    """
    var idx = block_idx.x * block_dim.x + thread_idx.x
    if idx >= num_queries:
        return

    var bvh_nodes = nodes_raw.bitcast[BVHNode[F32]]()
    var cloud = points_raw.bitcast[Vec3[F32]]()
    var query = queries_raw.bitcast[Vec3[F32]]()[idx]

    # Register-resident sorted candidate buffer (ascending by sqr_dist).
    var cand_ids = InlineArray[UInt32, K_MAX_GPU](fill=UInt32(0))
    var cand_dists = InlineArray[Float32, K_MAX_GPU](fill=inf[F32]())
    var count = 0

    var sqr_cull = inf[F32]()

    var stack_idx = InlineArray[UInt32, GPU_TRAVERSAL_STACK](fill=UInt32(0))
    var stack_dist = InlineArray[Float32, GPU_TRAVERSAL_STACK](fill=Float32(0))
    var stack_ptr: Int = 0
    var node = bvh_nodes[0]

    while True:
        # Inner descent
        while True:
            if node.count() != UInt32(0):
                break
            var n0_idx = node.child_left_idx()
            var n1_idx = node.child_right_idx()
            var n0 = bvh_nodes[n0_idx]
            var n1 = bvh_nodes[n1_idx]
            var d0 = n0.bounds.sq_distance_to(query)
            var d1 = n1.bounds.sq_distance_to(query)
            var nearer = d0 if d0 < d1 else d1
            if nearer >= sqr_cull:
                node.set_offset_count(UInt64(0), UInt32(0))
                break
            var far_id: Int
            if d0 < d1:
                node = n0
                far_id = n1_idx
            else:
                node = n1
                far_id = n0_idx
            var far_dist = d0 if d0 > d1 else d1
            if far_dist < sqr_cull:
                if stack_ptr >= GPU_TRAVERSAL_STACK:
                    _emit_knn_results(
                        result_ids, result_dists, result_counts,
                        Int(idx), k, count, cand_ids, cand_dists,
                    )
                    return
                stack_idx[stack_ptr] = UInt32(far_id)
                stack_dist[stack_ptr] = far_dist
                stack_ptr += 1

        # Leaf: insert candidates via linear insert into the sorted buffer.
        if node.count() != UInt32(0):
            var cnt = Int(node.count())
            var off = Int(node.offset())
            for i in range(cnt):
                var pid = prim_ids_raw[off + i]
                var diff = cloud[Int(pid)] - query
                var sq_dist = diff.length_squared()

                # Fast reject: buffer full and candidate ≥ worst kept.
                if count == k and sq_dist >= cand_dists[k - 1]:
                    continue

                var end: Int
                if count < k:
                    end = count
                    count += 1
                else:
                    end = k - 1
                var j = end
                while j > 0 and cand_dists[j - 1] > sq_dist:
                    cand_ids[j] = cand_ids[j - 1]
                    cand_dists[j] = cand_dists[j - 1]
                    j -= 1
                cand_ids[j] = pid
                cand_dists[j] = sq_dist
                if count >= k:
                    sqr_cull = cand_dists[k - 1]

        # Pop next, skipping stale entries
        var found_next = False
        while stack_ptr > 0:
            stack_ptr -= 1
            if stack_dist[stack_ptr] <= sqr_cull:
                node = bvh_nodes[Int(stack_idx[stack_ptr])]
                found_next = True
                break
        if not found_next:
            _emit_knn_results(
                result_ids, result_dists, result_counts,
                Int(idx), k, count, cand_ids, cand_dists,
            )
            return


@always_inline
fn _emit_knn_results(
    result_ids: UnsafePointer[UInt32, MutAnyOrigin],
    result_dists: UnsafePointer[Float32, MutAnyOrigin],
    result_counts: UnsafePointer[UInt32, MutAnyOrigin],
    idx: Int,
    k: Int,
    count: Int,
    cand_ids: InlineArray[UInt32, K_MAX_GPU],
    cand_dists: InlineArray[Float32, K_MAX_GPU],
):
    """Write the per-thread sorted kNN buffer out to the caller's result
    arrays. Slots beyond `count` are left at inf / 0."""
    var base = idx * k
    for i in range(count):
        result_ids[base + i] = cand_ids[i]
        result_dists[base + i] = cand_dists[i]
    for i in range(count, k):
        result_ids[base + i] = UInt32(0)
        result_dists[base + i] = inf[F32]()
    result_counts[idx] = UInt32(count)


# ── GPU Kernel: Range Query ──

fn _range_kernel(
    nodes_raw: UnsafePointer[Float32, MutAnyOrigin],
    prim_ids_raw: UnsafePointer[UInt32, MutAnyOrigin],
    points_raw: UnsafePointer[Float32, MutAnyOrigin],
    queries_raw: UnsafePointer[Float32, MutAnyOrigin],
    sq_radius: Float32,
    result_ids: UnsafePointer[UInt32, MutAnyOrigin],
    result_counts: UnsafePointer[UInt32, MutAnyOrigin],
    num_queries: Int,
    max_results_per_query: Int,
):
    """One thread per query: find all points within radius.

    Fixed-radius variant — the cull distance NEVER shrinks (we want all points,
    not just the closest). Structurally mirrors shrinkingRadiusQuery but without
    the radius-updating step; see cuBQL traversal/fixedRadiusQuery.h.
    """
    var idx = block_idx.x * block_dim.x + thread_idx.x
    if idx >= num_queries:
        return

    var bvh_nodes = nodes_raw.bitcast[BVHNode[F32]]()
    var cloud = points_raw.bitcast[Vec3[F32]]()
    var query = queries_raw.bitcast[Vec3[F32]]()[idx]

    var base = idx * max_results_per_query
    var count: Int = 0

    var stack_idx = InlineArray[UInt32, GPU_TRAVERSAL_STACK](fill=UInt32(0))
    var stack_ptr: Int = 0
    var node = bvh_nodes[0]

    while True:
        # Inner descent
        while True:
            if node.count() != UInt32(0):
                break
            var n0_idx = node.child_left_idx()
            var n1_idx = node.child_right_idx()
            var n0 = bvh_nodes[n0_idx]
            var n1 = bvh_nodes[n1_idx]
            var d0 = n0.bounds.sq_distance_to(query)
            var d1 = n1.bounds.sq_distance_to(query)
            var nearer = d0 if d0 < d1 else d1
            if nearer > sq_radius:
                node.set_offset_count(UInt64(0), UInt32(0))
                break
            var far_id: Int
            if d0 < d1:
                node = n0
                far_id = n1_idx
            else:
                node = n1
                far_id = n0_idx
            var far_dist = d0 if d0 > d1 else d1
            if far_dist <= sq_radius:
                if stack_ptr >= GPU_TRAVERSAL_STACK:
                    result_counts[idx] = UInt32(count)
                    return
                stack_idx[stack_ptr] = UInt32(far_id)
                stack_ptr += 1

        # Process leaf
        if node.count() != UInt32(0):
            var cnt = Int(node.count())
            var off = Int(node.offset())
            for i in range(cnt):
                var pid = prim_ids_raw[off + i]
                var diff = cloud[Int(pid)] - query
                var sq_dist = diff.length_squared()
                if sq_dist <= sq_radius and count < max_results_per_query:
                    result_ids[base + count] = pid
                    count += 1

        # Pop next (cull radius is fixed — no stale-entry check needed)
        if stack_ptr == 0:
            result_counts[idx] = UInt32(count)
            return
        stack_ptr -= 1
        node = bvh_nodes[Int(stack_idx[stack_ptr])]


# ── Host-side query launchers ──

fn closest_point_device(
    ctx: DeviceContext,
    dbvh: BinaryBVH,
    d_queries: DeviceBuffer[F32],
    num_queries: Int,
    d_result_ids: DeviceBuffer[U32],
    d_result_dists: DeviceBuffer[F32],
) raises:
    """Device-buffer variant of `closest_point` for apples-to-apples timing
    against cuBQL: no host allocations, no transfers, no synchronize. The
    caller owns lifecycle of all buffers and decides when to sync.

    `d_queries` is a flat `DeviceBuffer[F32]` of `num_queries * VEC3_F32_COUNT`
    floats (the same layout as `BinaryBVH.d_points`)."""
    var blocks = (num_queries + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    ctx.enqueue_function[_closest_point_kernel, _closest_point_kernel](
        dbvh.d_nodes, dbvh.d_prim_ids, dbvh.d_points, d_queries,
        d_result_ids, d_result_dists,
        num_queries,
        grid_dim=blocks, block_dim=THREADS_PER_BLOCK,
    )


fn closest_point(
    ctx: DeviceContext,
    dbvh: BinaryBVH,
    queries: UnsafePointer[Vec3[F32], MutAnyOrigin],
    num_queries: Int,
    result_ids: UnsafePointer[UInt32, MutAnyOrigin],
    result_dists: UnsafePointer[Float32, MutAnyOrigin],
) raises:
    """Launch GPU closest-point query for a batch of query points.

    Args:
        ctx: GPU device context.
        dbvh: BVH data on device.
        queries: Host-side array of query points.
        num_queries: Number of queries.
        result_ids: Output: closest primitive ID per query (host memory).
        result_dists: Output: squared distance per query (host memory).
    """
    # Upload queries
    var query_floats = num_queries * VEC3_F32_COUNT
    var h_queries = ctx.enqueue_create_host_buffer[F32](query_floats)
    memcpy(
        dest=h_queries.unsafe_ptr(),
        src=queries.bitcast[Float32](),
        count=query_floats,
    )
    var d_queries = ctx.enqueue_create_buffer[F32](query_floats)
    ctx.enqueue_copy(d_queries, h_queries)

    # Allocate result buffers on device
    var d_result_ids = ctx.enqueue_create_buffer[U32](num_queries)
    var d_result_dists = ctx.enqueue_create_buffer[F32](num_queries)

    # Launch kernel
    var blocks = (num_queries + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    ctx.enqueue_function[_closest_point_kernel, _closest_point_kernel](
        dbvh.d_nodes, dbvh.d_prim_ids, dbvh.d_points, d_queries,
        d_result_ids, d_result_dists,
        num_queries,
        grid_dim=blocks, block_dim=THREADS_PER_BLOCK,
    )

    # Download results
    var h_result_ids = ctx.enqueue_create_host_buffer[U32](num_queries)
    var h_result_dists = ctx.enqueue_create_host_buffer[F32](num_queries)
    ctx.enqueue_copy(h_result_ids, d_result_ids)
    ctx.enqueue_copy(h_result_dists, d_result_dists)
    ctx.synchronize()

    memcpy(dest=result_ids, src=h_result_ids.unsafe_ptr(), count=num_queries)
    memcpy(dest=result_dists, src=h_result_dists.unsafe_ptr(), count=num_queries)


fn knn_device(
    ctx: DeviceContext,
    dbvh: BinaryBVH,
    d_queries: DeviceBuffer[F32],
    num_queries: Int,
    k: Int,
    d_result_ids: DeviceBuffer[U32],
    d_result_dists: DeviceBuffer[F32],
    d_result_counts: DeviceBuffer[U32],
) raises:
    """Device-buffer variant of `knn`. No host allocations / transfers / sync.
    Result buffer sizes: `num_queries * k` for ids/dists, `num_queries` for
    counts. `k <= K_MAX_GPU` (compile-time constant in this module)."""
    debug_assert(k <= K_MAX_GPU, "k exceeds compile-time K_MAX_GPU")
    var blocks = (num_queries + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    ctx.enqueue_function[_knn_kernel, _knn_kernel](
        dbvh.d_nodes, dbvh.d_prim_ids, dbvh.d_points, d_queries,
        d_result_ids, d_result_dists, d_result_counts,
        num_queries, k,
        grid_dim=blocks, block_dim=THREADS_PER_BLOCK,
    )


fn knn(
    ctx: DeviceContext,
    dbvh: BinaryBVH,
    queries: UnsafePointer[Vec3[F32], MutAnyOrigin],
    num_queries: Int,
    k: Int,
    result_ids: UnsafePointer[UInt32, MutAnyOrigin],
    result_dists: UnsafePointer[Float32, MutAnyOrigin],
    result_counts: UnsafePointer[UInt32, MutAnyOrigin],
) raises:
    """Launch GPU k-NN query for a batch of query points.

    Args:
        ctx: GPU device context.
        dbvh: BVH data on device.
        queries: Host-side array of query points.
        num_queries: Number of queries.
        k: Number of nearest neighbors per query (must be <= K_MAX_GPU).
        result_ids: Output: k neighbor IDs per query, shape [num_queries * k].
                    Sorted ascending by distance.
        result_dists: Output: k squared distances per query, shape [num_queries * k].
                      Sorted ascending. Slots beyond result_counts[i] are inf.
        result_counts: Output: [num_queries] actual neighbors found per query
                       (< k when the BVH has fewer than k primitives).
    """
    debug_assert(k <= K_MAX_GPU, "k exceeds compile-time K_MAX_GPU")

    var query_floats = num_queries * VEC3_F32_COUNT
    var h_queries = ctx.enqueue_create_host_buffer[F32](query_floats)
    memcpy(
        dest=h_queries.unsafe_ptr(),
        src=queries.bitcast[Float32](),
        count=query_floats,
    )
    var d_queries = ctx.enqueue_create_buffer[F32](query_floats)
    ctx.enqueue_copy(d_queries, h_queries)

    var total_results = num_queries * k
    var d_result_ids = ctx.enqueue_create_buffer[U32](total_results)
    var d_result_dists = ctx.enqueue_create_buffer[F32](total_results)
    var d_result_counts = ctx.enqueue_create_buffer[U32](num_queries)

    var blocks = (num_queries + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    ctx.enqueue_function[_knn_kernel, _knn_kernel](
        dbvh.d_nodes, dbvh.d_prim_ids, dbvh.d_points, d_queries,
        d_result_ids, d_result_dists, d_result_counts,
        num_queries, k,
        grid_dim=blocks, block_dim=THREADS_PER_BLOCK,
    )

    var h_result_ids = ctx.enqueue_create_host_buffer[U32](total_results)
    var h_result_dists = ctx.enqueue_create_host_buffer[F32](total_results)
    var h_result_counts = ctx.enqueue_create_host_buffer[U32](num_queries)
    ctx.enqueue_copy(h_result_ids, d_result_ids)
    ctx.enqueue_copy(h_result_dists, d_result_dists)
    ctx.enqueue_copy(h_result_counts, d_result_counts)
    ctx.synchronize()

    memcpy(dest=result_ids, src=h_result_ids.unsafe_ptr(), count=total_results)
    memcpy(dest=result_dists, src=h_result_dists.unsafe_ptr(), count=total_results)
    memcpy(dest=result_counts, src=h_result_counts.unsafe_ptr(), count=num_queries)


fn range_query_device(
    ctx: DeviceContext,
    dbvh: BinaryBVH,
    d_queries: DeviceBuffer[F32],
    num_queries: Int,
    radius: Float32,
    max_results_per_query: Int,
    d_result_ids: DeviceBuffer[U32],
    d_result_counts: DeviceBuffer[U32],
) raises:
    """Device-buffer variant of `range_query`. No host allocations / transfers
    / sync. Result buffer sizes: `num_queries * max_results_per_query` for
    ids, `num_queries` for counts."""
    var sq_radius = radius * radius
    var blocks = (num_queries + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    ctx.enqueue_function[_range_kernel, _range_kernel](
        dbvh.d_nodes, dbvh.d_prim_ids, dbvh.d_points, d_queries,
        sq_radius,
        d_result_ids, d_result_counts,
        num_queries, max_results_per_query,
        grid_dim=blocks, block_dim=THREADS_PER_BLOCK,
    )


fn range_query(
    ctx: DeviceContext,
    dbvh: BinaryBVH,
    queries: UnsafePointer[Vec3[F32], MutAnyOrigin],
    num_queries: Int,
    radius: Float32,
    max_results_per_query: Int,
    result_ids: UnsafePointer[UInt32, MutAnyOrigin],
    result_counts: UnsafePointer[UInt32, MutAnyOrigin],
) raises:
    """Launch GPU range query for a batch of query points.

    Args:
        ctx: GPU device context.
        dbvh: BVH data on device.
        queries: Host-side array of query points.
        num_queries: Number of queries.
        radius: Search radius.
        max_results_per_query: Max results per query.
        result_ids: Output: [num_queries * max_results_per_query] indices.
        result_counts: Output: [num_queries] actual counts found.
    """
    var sq_radius = radius * radius

    var query_floats = num_queries * VEC3_F32_COUNT
    var h_queries = ctx.enqueue_create_host_buffer[F32](query_floats)
    memcpy(
        dest=h_queries.unsafe_ptr(),
        src=queries.bitcast[Float32](),
        count=query_floats,
    )
    var d_queries = ctx.enqueue_create_buffer[F32](query_floats)
    ctx.enqueue_copy(d_queries, h_queries)

    var total_result_slots = num_queries * max_results_per_query
    var d_result_ids = ctx.enqueue_create_buffer[U32](total_result_slots)
    var d_result_counts = ctx.enqueue_create_buffer[U32](num_queries)

    var blocks = (num_queries + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    ctx.enqueue_function[_range_kernel, _range_kernel](
        dbvh.d_nodes, dbvh.d_prim_ids, dbvh.d_points, d_queries,
        sq_radius,
        d_result_ids, d_result_counts,
        num_queries, max_results_per_query,
        grid_dim=blocks, block_dim=THREADS_PER_BLOCK,
    )

    var h_result_ids = ctx.enqueue_create_host_buffer[U32](total_result_slots)
    var h_result_counts = ctx.enqueue_create_host_buffer[U32](num_queries)
    ctx.enqueue_copy(h_result_ids, d_result_ids)
    ctx.enqueue_copy(h_result_counts, d_result_counts)
    ctx.synchronize()

    memcpy(dest=result_ids, src=h_result_ids.unsafe_ptr(), count=total_result_slots)
    memcpy(dest=result_counts, src=h_result_counts.unsafe_ptr(), count=num_queries)
