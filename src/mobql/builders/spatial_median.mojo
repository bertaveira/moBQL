"""GPU spatial-median builder — port of cuBQL/builder/cuda/sm_builder.h.

Pipeline (all work on GPU, only a single UInt32 downloaded per iteration):
1. Upload points (once).
2. initState: build_state.num_nodes=2, root node (0) OPEN_BRANCH, sentinel (1) DONE_NODE.
3. initPrims: assign every prim to node 0, atomically grow its centroid bounds.
4. Loop until all nodes closed:
     - Download numNodes, compare with numDone. Break if equal.
     - selectSplits: each open branch either becomes leaf (<= makeLeafThreshold)
       or allocates two child OPEN_BRANCH nodes and turns into OPEN_NODE.
     - updatePrims: each unfinished prim partitions itself into the new child
       matching split.pos on split.dim, growing that child's centroid box.
5. Radix-sort primStates by 64-bit key (sorts primarily by nodeID in high 32).
6. writePrimsAndLeafOffsets: gather primIDs, atomicMin the leaf offsets.
7. writeNodes: copy doneNode.offset/count into the BVHNode admin bitfield.
8. refit: bottom-up refit with bit-packed refitData[] (parent_id<<1 | counter_bit).
9. Wrap device buffers as BinaryBVH.
"""

from gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from gpu import thread_idx, block_idx, block_dim
from gpu.sync import barrier
from gpu.intrinsics import threadfence
from gpu.memory import AddressSpace
from memory import UnsafePointer, bitcast, memcpy, stack_allocation
from math import inf
from os.atomic import Atomic

from moradix import radix_sort_keys

from ..vec3 import Vec3
from ..aabb import AABB3
from ..bvh import BVHNode, HostBVH, BinaryBVH, VEC3_F32_COUNT, BVHNODE_F32_COUNT
from .config import BuildConfig


alias F32 = DType.float32
alias U32 = DType.uint32
alias U64 = DType.uint64
alias I32 = DType.int32
alias BLOCK_SIZE: Int = 256

# NodeState values (matches cuBQL builder_common.h enum NodeState).
alias OPEN_BRANCH: UInt32 = 0
alias OPEN_NODE: UInt32 = 1
alias DONE_NODE_STATE: UInt32 = 2

# TempNode layout: 8 UInt32 slots per node (32 bytes, matches 3D AtomicBox footprint).
# cuBQL uses a union of openBranch/openNode/doneNode; we reuse the same slots.
alias TEMP_NODE_STRIDE: Int = 8
# openBranch: AtomicBox<3D float> + count + unused
alias TNB_LO_X: Int = 0
alias TNB_LO_Y: Int = 1
alias TNB_LO_Z: Int = 2
alias TNB_HI_X: Int = 3
alias TNB_HI_Y: Int = 4
alias TNB_HI_Z: Int = 5
alias TNB_COUNT: Int = 6
alias TNB_UNUSED: Int = 7
# openNode: offset + dim + tieBreaker + pos (aliases first 4 slots of openBranch)
alias TNN_OFFSET: Int = 0
alias TNN_DIM: Int = 1
alias TNN_TIEBREAK: Int = 2
alias TNN_POS: Int = 3
# doneNode: offset + count + unused[2] (aliases first 4 slots)
alias TND_OFFSET: Int = 0
alias TND_COUNT: Int = 1

# BVH admin bitfield layout (kept local; matches cuBQL/bvh.h offset:48|count:16).
alias _OFFSET_BITS_GPU: UInt64 = 48
alias _OFFSET_MASK_GPU: UInt64 = (UInt64(1) << _OFFSET_BITS_GPU) - UInt64(1)


# ── Float ↔ sortable-int encoding (cuBQL AtomicBox style) ──


@always_inline
fn _encode_sortable(f: Float32) -> UInt32:
    """Encode a float32 into a UInt32 such that signed atomicMin/Max on the
    bit-pattern preserves float ordering. Matches cuBQL AtomicBox::encode
    (builder_common.h)."""
    var bits = bitcast[I32](f)
    if (bits & Int32(-2147483648)) != 0:
        bits = bits ^ Int32(0x7FFFFFFF)
    return bitcast[U32](bits)


@always_inline
fn _decode_sortable(u: UInt32) -> Float32:
    """Inverse of `_encode_sortable`."""
    var bits = bitcast[I32](u)
    if (bits & Int32(-2147483648)) != 0:
        bits = bits ^ Int32(0x7FFFFFFF)
    return bitcast[F32](bits)


# ── initState: single-thread init of root + sentinel ──


fn _init_state_kernel(
    build_state: UnsafePointer[UInt32, MutAnyOrigin],
    node_states: UnsafePointer[UInt32, MutAnyOrigin],
    temp_nodes: UnsafePointer[UInt32, MutAnyOrigin],
):
    """Set numNodes=2, node 0 OPEN_BRANCH (empty box, count=0),
    node 1 DONE_NODE sentinel (offset=0, count=0)."""
    if thread_idx.x != 0 or block_idx.x != 0:
        return

    build_state[0] = UInt32(2)

    # Node 0: OPEN_BRANCH with empty centroid box and count=0.
    node_states[0] = OPEN_BRANCH
    var lo_enc = _encode_sortable(inf[F32]())
    var hi_enc = _encode_sortable(-inf[F32]())
    temp_nodes[0 * TEMP_NODE_STRIDE + TNB_LO_X] = lo_enc
    temp_nodes[0 * TEMP_NODE_STRIDE + TNB_LO_Y] = lo_enc
    temp_nodes[0 * TEMP_NODE_STRIDE + TNB_LO_Z] = lo_enc
    temp_nodes[0 * TEMP_NODE_STRIDE + TNB_HI_X] = hi_enc
    temp_nodes[0 * TEMP_NODE_STRIDE + TNB_HI_Y] = hi_enc
    temp_nodes[0 * TEMP_NODE_STRIDE + TNB_HI_Z] = hi_enc
    temp_nodes[0 * TEMP_NODE_STRIDE + TNB_COUNT] = UInt32(0)
    temp_nodes[0 * TEMP_NODE_STRIDE + TNB_UNUSED] = UInt32(0)

    # Node 1: DONE_NODE sentinel (everything zero).
    node_states[1] = DONE_NODE_STATE
    for i in range(TEMP_NODE_STRIDE):
        temp_nodes[1 * TEMP_NODE_STRIDE + i] = UInt32(0)


# ── initPrims: assign every prim to node 0 ──


fn _init_prims_kernel(
    points_raw: UnsafePointer[Float32, MutAnyOrigin],
    temp_nodes: UnsafePointer[UInt32, MutAnyOrigin],
    prim_states: UnsafePointer[UInt64, MutAnyOrigin],
    num_prims: Int,
):
    """One thread per prim: store primID, set nodeID=0, atomically grow node
    0's centroid bounds and count."""
    var idx = block_idx.x * block_dim.x + thread_idx.x
    if idx >= num_prims:
        return

    var cloud = points_raw.bitcast[Vec3[F32]]()
    var p = cloud[idx]

    # PrimState: primID:31 | done:1 | nodeID:32.
    # For point primitives the centroid is the point itself.
    var ps = UInt64(idx & 0x7FFFFFFF)  # primID, done=0, nodeID=0.
    prim_states[idx] = ps

    # Atomic grow node 0's centroid bounds on sortable-int encoding.
    var base = UInt(0 * TEMP_NODE_STRIDE)
    var tn_atom = temp_nodes.bitcast[Atomic[I32]]()
    var sx = bitcast[I32](_encode_sortable(p.x()))
    var sy = bitcast[I32](_encode_sortable(p.y()))
    var sz = bitcast[I32](_encode_sortable(p.z()))
    tn_atom[Int(base) + TNB_LO_X].min(sx)
    tn_atom[Int(base) + TNB_LO_Y].min(sy)
    tn_atom[Int(base) + TNB_LO_Z].min(sz)
    tn_atom[Int(base) + TNB_HI_X].max(sx)
    tn_atom[Int(base) + TNB_HI_Y].max(sy)
    tn_atom[Int(base) + TNB_HI_Z].max(sz)

    # Atomic increment node 0's count.
    var cnt_ptr = (temp_nodes + Int(base) + TNB_COUNT).bitcast[Atomic[U32]]()
    _ = cnt_ptr[].fetch_add(UInt32(1))


# ── selectSplits: decide leaf vs. split per open node ──


fn _select_splits_kernel(
    build_state: UnsafePointer[UInt32, MutAnyOrigin],
    node_states: UnsafePointer[UInt32, MutAnyOrigin],
    temp_nodes: UnsafePointer[UInt32, MutAnyOrigin],
    num_nodes: Int,
    make_leaf_threshold: Int,
):
    """One thread per open node: close or split, using block-local shared
    allocation for child pairs (matches cuBQL's `#if 1` optimized path)."""
    var tid = Int(thread_idx.x)
    var gid = block_idx.x * block_dim.x + thread_idx.x

    # Block-local counter for how many new nodes this block needs.
    var l_new_offset = stack_allocation[
        1, Scalar[U32], address_space=AddressSpace.SHARED
    ]()
    if tid == 0:
        l_new_offset[0] = UInt32(0)
    barrier()

    # Each thread computes its local offset within this block (if splitting).
    var t_need_write = False
    var t_local_offset = UInt32(0)
    var t_node_idx = Int(gid)

    if t_node_idx < num_nodes:
        var ns = node_states[t_node_idx]
        if ns != DONE_NODE_STATE:
            if ns == OPEN_NODE:
                # Was opened last pass — close it (pointer already installed).
                var off = temp_nodes[t_node_idx * TEMP_NODE_STRIDE + TNN_OFFSET]
                # doneNode: [offset, count=0, ...]. Slot 0 is already `off`.
                temp_nodes[t_node_idx * TEMP_NODE_STRIDE + TND_COUNT] = UInt32(0)
                node_states[t_node_idx] = DONE_NODE_STATE
            else:
                # OPEN_BRANCH: either close as leaf or split into two children.
                var count = Int(
                    temp_nodes[t_node_idx * TEMP_NODE_STRIDE + TNB_COUNT]
                )
                if count <= make_leaf_threshold:
                    # Leaf: doneNode.count = count, doneNode.offset = INT32_MAX
                    # (signed-sentinel for later signed atomicMin on sorted
                    # prim positions; cuBQL uses uint-max with unsigned atomic,
                    # but Mojo's Atomic.min is signed so we use INT32_MAX).
                    temp_nodes[
                        t_node_idx * TEMP_NODE_STRIDE + TND_OFFSET
                    ] = UInt32(0x7FFFFFFF)
                    temp_nodes[
                        t_node_idx * TEMP_NODE_STRIDE + TND_COUNT
                    ] = UInt32(count)
                    node_states[t_node_idx] = DONE_NODE_STATE
                else:
                    # Pick the widest centroid axis (tie-break → no split).
                    var lo_x = _decode_sortable(
                        temp_nodes[t_node_idx * TEMP_NODE_STRIDE + TNB_LO_X]
                    )
                    var lo_y = _decode_sortable(
                        temp_nodes[t_node_idx * TEMP_NODE_STRIDE + TNB_LO_Y]
                    )
                    var lo_z = _decode_sortable(
                        temp_nodes[t_node_idx * TEMP_NODE_STRIDE + TNB_LO_Z]
                    )
                    var hi_x = _decode_sortable(
                        temp_nodes[t_node_idx * TEMP_NODE_STRIDE + TNB_HI_X]
                    )
                    var hi_y = _decode_sortable(
                        temp_nodes[t_node_idx * TEMP_NODE_STRIDE + TNB_HI_Y]
                    )
                    var hi_z = _decode_sortable(
                        temp_nodes[t_node_idx * TEMP_NODE_STRIDE + TNB_HI_Z]
                    )

                    var widest_width = Float32(0)
                    var widest_dim = Int(-1)
                    var w_lo = Float32(0)
                    var w_hi = Float32(0)
                    var w_ctr = Float32(0)

                    var wx = hi_x - lo_x
                    if wx > widest_width:
                        widest_width = wx
                        widest_dim = 0
                        w_lo = lo_x
                        w_hi = hi_x
                        w_ctr = Float32(0.5) * (lo_x + hi_x)
                    var wy = hi_y - lo_y
                    if wy > widest_width:
                        widest_width = wy
                        widest_dim = 1
                        w_lo = lo_y
                        w_hi = hi_y
                        w_ctr = Float32(0.5) * (lo_y + hi_y)
                    var wz = hi_z - lo_z
                    if wz > widest_width:
                        widest_width = wz
                        widest_dim = 2
                        w_lo = lo_z
                        w_hi = hi_z
                        w_ctr = Float32(0.5) * (lo_z + hi_z)

                    var final_dim: Int32
                    if widest_dim < 0 or w_ctr == w_lo or w_ctr == w_hi:
                        final_dim = Int32(-1)
                    else:
                        final_dim = Int32(widest_dim)

                    # Stage split info into openNode slots; offset filled later.
                    if widest_dim >= 0:
                        temp_nodes[
                            t_node_idx * TEMP_NODE_STRIDE + TNN_POS
                        ] = bitcast[U32](w_ctr)
                    temp_nodes[
                        t_node_idx * TEMP_NODE_STRIDE + TNN_DIM
                    ] = bitcast[U32](final_dim)
                    temp_nodes[
                        t_node_idx * TEMP_NODE_STRIDE + TNN_TIEBREAK
                    ] = UInt32(0)

                    # Reserve block-local offset (finalized after barrier).
                    var lptr = l_new_offset.address_space_cast[
                        AddressSpace.GENERIC
                    ]()
                    t_local_offset = lptr.bitcast[Atomic[U32]]()[].fetch_add(
                        UInt32(2)
                    )
                    t_need_write = True
                    node_states[t_node_idx] = OPEN_NODE

    barrier()
    # Thread 0 rolls the block-local allocation up to the global counter.
    if tid == 0 and l_new_offset[0] > UInt32(0):
        var bs_ptr = build_state.bitcast[Atomic[U32]]()
        var global_base = bs_ptr[].fetch_add(l_new_offset[0])
        l_new_offset[0] = global_base
    barrier()

    if t_need_write:
        var open_offset = l_new_offset[0] + t_local_offset
        temp_nodes[t_node_idx * TEMP_NODE_STRIDE + TNN_OFFSET] = open_offset
        # Initialize both children as OPEN_BRANCH with empty box and count=0.
        var lo_enc = _encode_sortable(inf[F32]())
        var hi_enc = _encode_sortable(-inf[F32]())
        for side in range(2):
            var child = Int(open_offset) + side
            temp_nodes[child * TEMP_NODE_STRIDE + TNB_LO_X] = lo_enc
            temp_nodes[child * TEMP_NODE_STRIDE + TNB_LO_Y] = lo_enc
            temp_nodes[child * TEMP_NODE_STRIDE + TNB_LO_Z] = lo_enc
            temp_nodes[child * TEMP_NODE_STRIDE + TNB_HI_X] = hi_enc
            temp_nodes[child * TEMP_NODE_STRIDE + TNB_HI_Y] = hi_enc
            temp_nodes[child * TEMP_NODE_STRIDE + TNB_HI_Z] = hi_enc
            temp_nodes[child * TEMP_NODE_STRIDE + TNB_COUNT] = UInt32(0)
            temp_nodes[child * TEMP_NODE_STRIDE + TNB_UNUSED] = UInt32(0)
            node_states[child] = OPEN_BRANCH


# ── updatePrims_shm: shared-mem AABB accumulator (port of cuBQL) ──
# Each block keeps `_SHM_NUM_SLOTS` per-node centroid boxes + counters in
# shared memory, indexed by `(newNodeID - node_begin)`. Prims whose target
# child falls in `[node_begin, node_begin + _SHM_NUM_SLOTS)` accumulate via
# cheap shared-mem atomics; prims targeting outside the window fall back
# to global atomics. After the block is done, one thread per slot flushes
# its accumulator to the global TempNode with one global atomic per
# component (vs num_prims globals in the naive kernel).
#
# Reference: cuBQL/builder/cuda/sm_builder.h::updatePrims_shm. cuBQL uses
# 512 threads × 8 passes; we mirror that.

alias _SHM_BLOCK_SIZE: Int = 512
alias _SHM_NUM_SLOTS: Int = 512
alias _SHM_PASSES: Int = 8


fn _update_prims_shm_kernel(
    points_raw: UnsafePointer[Float32, MutAnyOrigin],
    node_states: UnsafePointer[UInt32, MutAnyOrigin],
    temp_nodes: UnsafePointer[UInt32, MutAnyOrigin],
    prim_states: UnsafePointer[UInt64, MutAnyOrigin],
    num_prims: Int,
    node_begin: Int,
):
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var lo_inf = bitcast[I32](_encode_sortable(inf[F32]()))
    var hi_inf = bitcast[I32](_encode_sortable(-inf[F32]()))

    var s_lo_x = stack_allocation[
        _SHM_NUM_SLOTS, Scalar[I32], address_space=AddressSpace.SHARED
    ]()
    var s_lo_y = stack_allocation[
        _SHM_NUM_SLOTS, Scalar[I32], address_space=AddressSpace.SHARED
    ]()
    var s_lo_z = stack_allocation[
        _SHM_NUM_SLOTS, Scalar[I32], address_space=AddressSpace.SHARED
    ]()
    var s_hi_x = stack_allocation[
        _SHM_NUM_SLOTS, Scalar[I32], address_space=AddressSpace.SHARED
    ]()
    var s_hi_y = stack_allocation[
        _SHM_NUM_SLOTS, Scalar[I32], address_space=AddressSpace.SHARED
    ]()
    var s_hi_z = stack_allocation[
        _SHM_NUM_SLOTS, Scalar[I32], address_space=AddressSpace.SHARED
    ]()
    var s_count = stack_allocation[
        _SHM_NUM_SLOTS, Scalar[U32], address_space=AddressSpace.SHARED
    ]()

    # One slot per thread (block_dim == _SHM_NUM_SLOTS).
    s_lo_x[tid] = lo_inf
    s_lo_y[tid] = lo_inf
    s_lo_z[tid] = lo_inf
    s_hi_x[tid] = hi_inf
    s_hi_y[tid] = hi_inf
    s_hi_z[tid] = hi_inf
    s_count[tid] = UInt32(0)
    barrier()

    var cloud = points_raw.bitcast[Vec3[F32]]()
    var tn_atom = temp_nodes.bitcast[Atomic[I32]]()

    var block_base = _SHM_PASSES * bid * _SHM_BLOCK_SIZE

    @parameter
    for pass_idx in range(_SHM_PASSES):
        var prim_id_idx = block_base + pass_idx * _SHM_BLOCK_SIZE + tid
        if prim_id_idx >= num_prims:
            continue

        var ps = prim_states[prim_id_idx]
        var done = ((ps >> UInt64(31)) & UInt64(1)) == UInt64(1)
        if done:
            continue

        var node_id = Int(ps >> UInt64(32))
        var ns = node_states[node_id]
        if ns == DONE_NODE_STATE:
            prim_states[prim_id_idx] = ps | (UInt64(1) << UInt64(31))
            continue

        var base = node_id * TEMP_NODE_STRIDE
        var split_offset = Int(temp_nodes[base + TNN_OFFSET])
        var split_dim = bitcast[I32](temp_nodes[base + TNN_DIM])
        var split_pos = bitcast[F32](temp_nodes[base + TNN_POS])

        var prim_id = Int(ps & UInt64(0x7FFFFFFF))
        var p = cloud[prim_id]

        var side: Int = 0
        if split_dim == Int32(-1):
            var tb_ptr = (
                temp_nodes + base + TNN_TIEBREAK
            ).bitcast[Atomic[U32]]()
            var tb = tb_ptr[].fetch_add(UInt32(1))
            side = Int(tb & UInt32(1))
        else:
            var coord: Float32
            if split_dim == Int32(0):
                coord = p.x()
            elif split_dim == Int32(1):
                coord = p.y()
            else:
                coord = p.z()
            if coord >= split_pos:
                side = 1

        var new_node = split_offset + side
        var local_idx = new_node - node_begin

        var sx = bitcast[I32](_encode_sortable(p.x()))
        var sy = bitcast[I32](_encode_sortable(p.y()))
        var sz = bitcast[I32](_encode_sortable(p.z()))

        if local_idx >= 0 and local_idx < _SHM_NUM_SLOTS:
            # Shared-mem path — cheap atomics on per-block slot.
            (s_lo_x + local_idx).address_space_cast[
                AddressSpace.GENERIC
            ]().bitcast[Atomic[I32]]()[].min(sx)
            (s_lo_y + local_idx).address_space_cast[
                AddressSpace.GENERIC
            ]().bitcast[Atomic[I32]]()[].min(sy)
            (s_lo_z + local_idx).address_space_cast[
                AddressSpace.GENERIC
            ]().bitcast[Atomic[I32]]()[].min(sz)
            (s_hi_x + local_idx).address_space_cast[
                AddressSpace.GENERIC
            ]().bitcast[Atomic[I32]]()[].max(sx)
            (s_hi_y + local_idx).address_space_cast[
                AddressSpace.GENERIC
            ]().bitcast[Atomic[I32]]()[].max(sy)
            (s_hi_z + local_idx).address_space_cast[
                AddressSpace.GENERIC
            ]().bitcast[Atomic[I32]]()[].max(sz)
            _ = (
                s_count + local_idx
            ).address_space_cast[
                AddressSpace.GENERIC
            ]().bitcast[Atomic[U32]]()[].fetch_add(UInt32(1))
        else:
            # Out-of-window — fall back to global atomics.
            var new_base = new_node * TEMP_NODE_STRIDE
            tn_atom[new_base + TNB_LO_X].min(sx)
            tn_atom[new_base + TNB_LO_Y].min(sy)
            tn_atom[new_base + TNB_LO_Z].min(sz)
            tn_atom[new_base + TNB_HI_X].max(sx)
            tn_atom[new_base + TNB_HI_Y].max(sy)
            tn_atom[new_base + TNB_HI_Z].max(sz)
            var cnt_ptr = (
                temp_nodes + new_base + TNB_COUNT
            ).bitcast[Atomic[U32]]()
            _ = cnt_ptr[].fetch_add(UInt32(1))

        var new_ps = (
            (ps & UInt64(0xFFFFFFFF)) | (UInt64(new_node) << UInt64(32))
        )
        prim_states[prim_id_idx] = new_ps

    barrier()

    # Flush this thread's slot to global. One global atomic per component
    # per active slot — bounded by 7 × num_active_slots, vs the naive
    # kernel's 7 × num_prims.
    if s_count[tid] != UInt32(0):
        var glob_node = node_begin + tid
        var new_base = glob_node * TEMP_NODE_STRIDE
        tn_atom[new_base + TNB_LO_X].min(s_lo_x[tid])
        tn_atom[new_base + TNB_LO_Y].min(s_lo_y[tid])
        tn_atom[new_base + TNB_LO_Z].min(s_lo_z[tid])
        tn_atom[new_base + TNB_HI_X].max(s_hi_x[tid])
        tn_atom[new_base + TNB_HI_Y].max(s_hi_y[tid])
        tn_atom[new_base + TNB_HI_Z].max(s_hi_z[tid])
        var cnt_ptr = (
            temp_nodes + new_base + TNB_COUNT
        ).bitcast[Atomic[U32]]()
        _ = cnt_ptr[].fetch_add(s_count[tid])


# ── writePrimsAndLeafOffsets: gather sorted primIDs, atomicMin leaf offsets ──


fn _write_prims_and_leaf_offsets_kernel(
    temp_nodes: UnsafePointer[UInt32, MutAnyOrigin],
    bvh_prim_ids: UnsafePointer[UInt32, MutAnyOrigin],
    sorted_prim_states: UnsafePointer[UInt64, MutAnyOrigin],
    num_prims: Int,
):
    """After sorting, each prim writes its primID to bvh.primIDs[offset] and
    atomicMin-s its offset into its leaf's doneNode.offset slot."""
    var offset = block_idx.x * block_dim.x + thread_idx.x
    if offset >= num_prims:
        return

    var ps = sorted_prim_states[offset]
    var prim_id = UInt32(ps & UInt64(0x7FFFFFFF))
    bvh_prim_ids[offset] = prim_id

    var node_id = Int(ps >> UInt64(32))
    # `done` prims have nodeID == 0xFFFFFFFF in cuBQL; we keep whatever was
    # written during updatePrims (never -1 for valid prims). Skip oversized.
    if node_id < 0 or node_id >= (1 << 31):
        return

    # Signed atomic min: leaf offset is initialized to INT32_MAX in
    # selectSplits; each prim in the leaf atomicMin-s its own sorted position
    # (non-negative, always < INT32_MAX for any realistic num_prims).
    var leaf_off_ptr = (
        temp_nodes + node_id * TEMP_NODE_STRIDE + TND_OFFSET
    ).bitcast[Atomic[I32]]()
    leaf_off_ptr[].min(Int32(offset))


# ── writeNodes: copy temp admin bits into final BVH node admin bitfield ──


fn _write_nodes_kernel(
    temp_nodes: UnsafePointer[UInt32, MutAnyOrigin],
    final_nodes: UnsafePointer[Float32, MutAnyOrigin],
    num_nodes: Int,
):
    """Pack `temp.doneNode.offset:48 | temp.doneNode.count:16` into the BVH
    node's admin UInt64. Bounds are initialized empty; refit fills them."""
    var gid = block_idx.x * block_dim.x + thread_idx.x
    if gid >= num_nodes:
        return

    var off = UInt64(temp_nodes[gid * TEMP_NODE_STRIDE + TND_OFFSET])
    var cnt = UInt64(temp_nodes[gid * TEMP_NODE_STRIDE + TND_COUNT])
    # Node 1 (sentinel) is already zeroed in TempNode — emit admin=0 verbatim.
    var admin_bits = (off & _OFFSET_MASK_GPU) | (cnt << _OFFSET_BITS_GPU)
    var admin_lo = bitcast[F32](UInt32(admin_bits & UInt64(0xFFFFFFFF)))
    var admin_hi = bitcast[F32](UInt32(admin_bits >> UInt64(32)))

    var base = gid * BVHNODE_F32_COUNT
    # Empty box: lo=+inf, hi=-inf. Refit fills real bounds.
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


# ── Refit (cuBQL style: refitData[n] = (parentID<<1) | counter_bit) ──


fn _refit_init_kernel(
    final_nodes: UnsafePointer[Float32, MutAnyOrigin],
    refit_data: UnsafePointer[UInt32, MutAnyOrigin],
    num_nodes: Int,
):
    """For every inner node, write each of its children's refit slot to
    `(nodeID << 1)` so the low bit serves as a 2-arrival counter at refit."""
    var gid = block_idx.x * block_dim.x + thread_idx.x
    if gid >= num_nodes:
        return
    if gid == 1:
        return
    if gid < 2:
        refit_data[0] = UInt32(0)

    # Read admin bits from final_nodes[base+8, base+9] and extract count.
    var base = gid * BVHNODE_F32_COUNT
    var admin_lo = bitcast[U32](final_nodes[base + 8])
    var admin_hi = bitcast[U32](final_nodes[base + 9])
    var admin_bits = UInt64(admin_lo) | (UInt64(admin_hi) << UInt64(32))
    var count = UInt32(admin_bits >> _OFFSET_BITS_GPU)
    if count > UInt32(0):
        return  # leaf — nothing to do during init

    var offset = UInt32(admin_bits & _OFFSET_MASK_GPU)
    var marker = UInt32(gid) << UInt32(1)
    refit_data[Int(offset) + 0] = marker
    refit_data[Int(offset) + 1] = marker


fn _refit_run_kernel(
    final_nodes: UnsafePointer[Float32, MutAnyOrigin],
    prim_ids: UnsafePointer[UInt32, MutAnyOrigin],
    points_raw: UnsafePointer[Float32, MutAnyOrigin],
    refit_data: UnsafePointer[UInt32, MutAnyOrigin],
    num_nodes: Int,
):
    """Each leaf-thread computes leaf bounds, then races upward: the second
    arrival at each parent computes the parent's bounds from both children
    and continues up. First arrival stops."""
    var gid = block_idx.x * block_dim.x + thread_idx.x
    if gid >= num_nodes:
        return
    if gid == 1:
        return

    var node_idx = Int(gid)
    var base = node_idx * BVHNODE_F32_COUNT
    var admin_lo = bitcast[U32](final_nodes[base + 8])
    var admin_hi = bitcast[U32](final_nodes[base + 9])
    var admin_bits = UInt64(admin_lo) | (UInt64(admin_hi) << UInt64(32))
    var count = UInt32(admin_bits >> _OFFSET_BITS_GPU)
    if count == UInt32(0):
        return  # inner — only leaves kick off refit

    # Compute leaf bounds from primitive coordinates.
    var offset = Int(admin_bits & _OFFSET_MASK_GPU)
    var cloud = points_raw.bitcast[Vec3[F32]]()
    var lo_x = inf[F32]()
    var lo_y = inf[F32]()
    var lo_z = inf[F32]()
    var hi_x = -inf[F32]()
    var hi_y = -inf[F32]()
    var hi_z = -inf[F32]()
    for i in range(Int(count)):
        var pid = Int(prim_ids[offset + i])
        var p = cloud[pid]
        lo_x = min(lo_x, p.x())
        lo_y = min(lo_y, p.y())
        lo_z = min(lo_z, p.z())
        hi_x = max(hi_x, p.x())
        hi_y = max(hi_y, p.y())
        hi_z = max(hi_z, p.z())

    # refit_data[leaf] was set by refit_init to (parentID<<1).
    var parent_id = Int(refit_data[node_idx]) >> 1

    while True:
        # Write current node's bounds.
        final_nodes[base + 0] = lo_x
        final_nodes[base + 1] = lo_y
        final_nodes[base + 2] = lo_z
        final_nodes[base + 4] = hi_x
        final_nodes[base + 5] = hi_y
        final_nodes[base + 6] = hi_z
        threadfence()
        if node_idx == 0:
            return

        var rd_ptr = (refit_data + parent_id).bitcast[Atomic[U32]]()
        var refit_bits = rd_ptr[].fetch_add(UInt32(1))
        if (refit_bits & UInt32(1)) == UInt32(0):
            return  # first arrival — yield to sibling

        # Second arrival — compute parent bounds from its two children.
        node_idx = parent_id
        base = node_idx * BVHNODE_F32_COUNT
        var p_admin_lo = bitcast[U32](final_nodes[base + 8])
        var p_admin_hi = bitcast[U32](final_nodes[base + 9])
        var p_admin_bits = UInt64(p_admin_lo) | (
            UInt64(p_admin_hi) << UInt64(32)
        )
        var left_idx = Int(p_admin_bits & _OFFSET_MASK_GPU)
        var left_base = left_idx * BVHNODE_F32_COUNT
        var right_base = (left_idx + 1) * BVHNODE_F32_COUNT

        lo_x = min(final_nodes[left_base + 0], final_nodes[right_base + 0])
        lo_y = min(final_nodes[left_base + 1], final_nodes[right_base + 1])
        lo_z = min(final_nodes[left_base + 2], final_nodes[right_base + 2])
        hi_x = max(final_nodes[left_base + 4], final_nodes[right_base + 4])
        hi_y = max(final_nodes[left_base + 5], final_nodes[right_base + 5])
        hi_z = max(final_nodes[left_base + 6], final_nodes[right_base + 6])

        parent_id = Int(refit_bits) >> 1


# ── Utility: zero buffers ──


fn _zero_u32_kernel(
    buf: UnsafePointer[UInt32, MutAnyOrigin], count: Int
):
    var gid = block_idx.x * block_dim.x + thread_idx.x
    if gid < count:
        buf[gid] = UInt32(0)


# ── Host entrypoint ──


fn build_spatial_median(
    ctx: DeviceContext,
    points: UnsafePointer[Vec3[F32], MutAnyOrigin],
    num_points: Int,
    config: BuildConfig = BuildConfig(),
) raises -> BinaryBVH:
    """Build BVH using cuBQL's GPU spatial-median algorithm.

    Uploads host-side points to GPU, then builds. For pre-uploaded points,
    use `build_spatial_median_device` to skip the upload overhead.
    """
    if num_points == 0:
        return BinaryBVH(ctx)

    if num_points <= config.make_leaf_threshold:
        var bvh = HostBVH[F32](num_nodes=1, num_prims=num_points)
        var box = AABB3[F32]()
        for i in range(num_points):
            bvh.prim_ids[i] = UInt32(i)
            box.grow_point(points[i])
        bvh.nodes[0] = BVHNode[F32].make_leaf(
            box, offset=0, count=num_points
        )
        return BinaryBVH.from_host(ctx, bvh, points, num_points)

    var point_floats = num_points * VEC3_F32_COUNT
    var h_points = ctx.enqueue_create_host_buffer[F32](point_floats)
    memcpy(
        dest=h_points.unsafe_ptr(),
        src=points.bitcast[Float32](),
        count=point_floats,
    )
    var d_points = ctx.enqueue_create_buffer[F32](point_floats)
    ctx.enqueue_copy(d_points, h_points)

    return build_spatial_median_device(ctx, d_points^, num_points, config)


fn build_spatial_median_device(
    ctx: DeviceContext,
    var d_points: DeviceBuffer[F32],
    num_points: Int,
    config: BuildConfig = BuildConfig(),
) raises -> BinaryBVH:
    """Build BVH from points already on GPU (skips upload overhead)."""
    if num_points == 0:
        return BinaryBVH(ctx)

    # Worst-case node allocation: cuBQL's upper bound is 2*numPrims temp nodes.
    var max_nodes = 2 * num_points

    # Work buffers
    var d_temp_nodes = ctx.enqueue_create_buffer[U32](
        max_nodes * TEMP_NODE_STRIDE
    )
    var d_node_states = ctx.enqueue_create_buffer[U32](max_nodes)
    var d_prim_states = ctx.enqueue_create_buffer[U64](num_points)
    var d_sorted_prim_states = ctx.enqueue_create_buffer[U64](num_points)
    var d_build_state = ctx.enqueue_create_buffer[U32](1)


    # initState
    ctx.enqueue_function[_init_state_kernel, _init_state_kernel](
        d_build_state,
        d_node_states,
        d_temp_nodes,
        grid_dim=1,
        block_dim=1,
    )

    # initPrims
    var prim_blocks = (num_points + BLOCK_SIZE - 1) // BLOCK_SIZE
    ctx.enqueue_function[_init_prims_kernel, _init_prims_kernel](
        d_points,
        d_temp_nodes,
        d_prim_states,
        num_points,
        grid_dim=prim_blocks,
        block_dim=BLOCK_SIZE,
    )

    # Build loop: selectSplits → updatePrims until numDone == numNodes.
    var h_build_state = ctx.enqueue_create_host_buffer[U32](1)
    var num_done: Int = 0
    var num_nodes: Int

    while True:
        ctx.enqueue_copy(h_build_state, d_build_state)
        ctx.synchronize()
        num_nodes = Int(h_build_state[0])
        if num_nodes == num_done:
            break

        var node_blocks = (num_nodes + BLOCK_SIZE - 1) // BLOCK_SIZE
        ctx.enqueue_function[_select_splits_kernel, _select_splits_kernel](
            d_build_state,
            d_node_states,
            d_temp_nodes,
            num_nodes,
            config.make_leaf_threshold,
            grid_dim=node_blocks,
            block_dim=BLOCK_SIZE,
        )

        # node_begin = old num_nodes (= num_done) — selectSplits' newly
        # allocated children land at indices [num_done, new_num_nodes).
        var node_begin = num_done
        num_done = num_nodes

        # Launch shared-mem path: each block processes _SHM_PASSES *
        # _SHM_BLOCK_SIZE = 4096 prims, slots indexed by
        # `newNodeID - node_begin`, falling back to global atomics for
        # targets outside the [node_begin, node_begin + _SHM_NUM_SLOTS) window.
        var shm_tile = _SHM_PASSES * _SHM_BLOCK_SIZE
        var shm_blocks = (num_points + shm_tile - 1) // shm_tile
        ctx.enqueue_function[
            _update_prims_shm_kernel, _update_prims_shm_kernel
        ](
            d_points,
            d_node_states,
            d_temp_nodes,
            d_prim_states,
            num_points,
            node_begin,
            grid_dim=shm_blocks,
            block_dim=_SHM_BLOCK_SIZE,
        )

    # Radix sort primStates — delegated to moradix. PrimState packing is
    # `primID:31 | done:1 | nodeID:32`; we only need to *group by nodeID*,
    # and within-leaf ordering is irrelevant. cuBQL does the same with
    # `cub::SortKeys(..., 32, 64)`. `begin_bit=32` skips 8 of 16 passes.
    # 8 passes (even count) → result returned in the *_a buffer slot.
    var d_sorted = radix_sort_keys[U64](
        ctx, d_prim_states^, d_sorted_prim_states^, num_points,
        begin_bit=32,
    )

    # Allocate bvh.primIDs and emit sorted primIDs + leaf offsets.
    var d_bvh_prim_ids = ctx.enqueue_create_buffer[U32](num_points)
    ctx.enqueue_function[
        _write_prims_and_leaf_offsets_kernel,
        _write_prims_and_leaf_offsets_kernel,
    ](
        d_temp_nodes,
        d_bvh_prim_ids,
        d_sorted,
        num_points,
        grid_dim=prim_blocks,
        block_dim=BLOCK_SIZE,
    )

    # Allocate final nodes (size = num_nodes) and emit admin bits.
    var d_final_nodes = ctx.enqueue_create_buffer[F32](
        num_nodes * BVHNODE_F32_COUNT
    )
    var final_blocks = (num_nodes + BLOCK_SIZE - 1) // BLOCK_SIZE
    ctx.enqueue_function[_write_nodes_kernel, _write_nodes_kernel](
        d_temp_nodes,
        d_final_nodes,
        num_nodes,
        grid_dim=final_blocks,
        block_dim=BLOCK_SIZE,
    )

    # Refit: init parent markers + run bottom-up.
    if num_nodes > 1:
        var d_refit = ctx.enqueue_create_buffer[U32](num_nodes)
        ctx.enqueue_function[_zero_u32_kernel, _zero_u32_kernel](
            d_refit,
            num_nodes,
            grid_dim=final_blocks,
            block_dim=BLOCK_SIZE,
        )
        ctx.enqueue_function[_refit_init_kernel, _refit_init_kernel](
            d_final_nodes,
            d_refit,
            num_nodes,
            grid_dim=final_blocks,
            block_dim=BLOCK_SIZE,
        )
        ctx.enqueue_function[_refit_run_kernel, _refit_run_kernel](
            d_final_nodes,
            d_bvh_prim_ids,
            d_points,
            d_refit,
            num_nodes,
            grid_dim=final_blocks,
            block_dim=BLOCK_SIZE,
        )

    ctx.synchronize()

    return BinaryBVH.from_device(
        d_final_nodes^,
        d_bvh_prim_ids^,
        d_points^,
        num_nodes,
        num_points,
        num_points,
        ctx,
    )
