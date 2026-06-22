"""BVH data structures: BVHNode, HostBVH, and the GPU-resident BinaryBVH."""

from std.sys.info import size_of
from std.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from std.memory import UnsafePointer, alloc, memcpy

from .aabb import AABB3
from .vec3 import Vec3


# ── Shared node struct ──


comptime _COUNT_BITS: UInt64 = 16
comptime _OFFSET_BITS: UInt64 = 64 - _COUNT_BITS
comptime _OFFSET_MASK: UInt64 = (UInt64(1) << _OFFSET_BITS) - UInt64(1)
# Max prims per leaf = 2^16 - 1 (matches cuBQL cap).
comptime MAX_LEAF_COUNT: Int = Int((UInt64(1) << _COUNT_BITS) - UInt64(1))


struct BVHNode[T: DType](TrivialRegisterPassable, Copyable):
    """A node in the binary BVH tree — wire-format matches cuBQL.

    Bit layout follows `cuBQL/bvh.h` `BinaryBVH::Node::Admin`:
    offset:48 | count:16 packed into a single UInt64.
    - count == 0  -> inner node, children at nodes[offset] and nodes[offset+1]
    - count > 0   -> leaf node, primitives in prim_ids[offset .. offset+count]
    Leaf size is capped at 2^16 - 1 = 65535, same as cuBQL.
    """

    var bounds: AABB3[Self.T]
    var offset_and_count_bits: UInt64

    @always_inline
    def __init__(out self):
        self.bounds = AABB3[Self.T]()
        self.offset_and_count_bits = UInt64(0)

    @always_inline
    def offset(self) -> UInt64:
        """Extract the 48-bit offset field."""
        return self.offset_and_count_bits & _OFFSET_MASK

    @always_inline
    def count(self) -> UInt32:
        """Extract the 16-bit count field."""
        return UInt32(self.offset_and_count_bits >> _OFFSET_BITS)

    @always_inline
    def set_offset_count(mut self, offset: UInt64, count: UInt32):
        """Pack offset and count into the single UInt64 admin field."""
        self.offset_and_count_bits = (
            (offset & _OFFSET_MASK) | (UInt64(count) << _OFFSET_BITS)
        )

    @always_inline
    def is_leaf(self) -> Bool:
        return self.count() > UInt32(0)

    @always_inline
    def child_left_idx(self) -> Int:
        return Int(self.offset())

    @always_inline
    def child_right_idx(self) -> Int:
        return Int(self.offset()) + 1

    @staticmethod
    def make_leaf(bounds: AABB3[Self.T], offset: Int, count: Int) -> BVHNode[Self.T]:
        var node = BVHNode[Self.T]()
        node.bounds = bounds
        node.set_offset_count(UInt64(offset), UInt32(count))
        return node

    @staticmethod
    def make_inner(bounds: AABB3[Self.T], left_child_idx: Int) -> BVHNode[Self.T]:
        var node = BVHNode[Self.T]()
        node.bounds = bounds
        # Inner node: count=0 sentinel, offset points to left child.
        node.set_offset_count(UInt64(left_child_idx), UInt32(0))
        return node


# ── Host-side BVH (used by CPU builders/queries and as upload source) ──


struct HostBVH[T: DType](Movable):
    """Host-side (CPU) binary BVH. Owns nodes and prim_ids on the CPU heap.

    Exported publicly as `BinaryBVH` via `mobql.cpu`.
    """

    var nodes: UnsafePointer[BVHNode[Self.T], MutAnyOrigin]
    var prim_ids: UnsafePointer[UInt32, MutAnyOrigin]
    var num_nodes: Int
    var num_prims: Int

    def __init__(out self):
        # Empty BVH: zero-size allocations (never dereferenced or freed, since
        # __del__ guards on num_* > 0). Mojo 1.0 removed the null UnsafePointer
        # default constructor, so we can no longer hold a bare null here.
        self.nodes = alloc[BVHNode[Self.T]](0)
        self.prim_ids = alloc[UInt32](0)
        self.num_nodes = 0
        self.num_prims = 0

    def __init__(out self, num_nodes: Int, num_prims: Int):
        self.num_nodes = num_nodes
        self.num_prims = num_prims
        self.nodes = alloc[BVHNode[Self.T]](num_nodes)
        self.prim_ids = alloc[UInt32](num_prims)
        for i in range(num_nodes):
            self.nodes[i] = BVHNode[Self.T]()
        for i in range(num_prims):
            self.prim_ids[i] = UInt32(0)

    def __init__(out self, *, deinit take: Self):
        self.nodes = take.nodes
        self.prim_ids = take.prim_ids
        self.num_nodes = take.num_nodes
        self.num_prims = take.num_prims

    def __del__(deinit self):
        if self.num_nodes > 0:
            self.nodes.free()
        if self.num_prims > 0:
            self.prim_ids.free()

    def root(self) -> BVHNode[Self.T]:
        return self.nodes[0]

    def is_valid(self) -> Bool:
        """Basic validity check: has nodes and prims."""
        return self.num_nodes > 0 and self.num_prims > 0


# ── GPU-resident BVH ──


comptime F32 = DType.float32
comptime U32 = DType.uint32

# Number of float32 values per BVHNode
comptime BVHNODE_F32_COUNT = size_of[BVHNode[F32]]() // size_of[Float32]()
# Number of float32 values per Vec3
comptime VEC3_F32_COUNT = size_of[Vec3[F32]]() // size_of[Float32]()


struct BinaryBVH(Movable):
    """BVH data stored in GPU device memory.

    Manages DeviceBuffers for BVH nodes, primitive indices, and the point cloud.
    Uses DeviceBuffer[DType.float32] for BVHNode and Vec3 data, and
    DeviceBuffer[DType.uint32] for primitive indices. Raw pointers are bitcast
    back to the original struct types inside GPU kernels.
    """

    var d_nodes: DeviceBuffer[F32]
    var d_prim_ids: DeviceBuffer[U32]
    var d_points: DeviceBuffer[F32]
    var num_nodes: Int
    var num_prims: Int
    var num_points: Int

    def __init__(out self, ctx: DeviceContext) raises:
        """Create an empty BinaryBVH."""
        self.d_nodes = ctx.enqueue_create_buffer[F32](1)
        self.d_prim_ids = ctx.enqueue_create_buffer[U32](1)
        self.d_points = ctx.enqueue_create_buffer[F32](1)
        self.num_nodes = 0
        self.num_prims = 0
        self.num_points = 0

    def __init__(out self, *, deinit take: Self):
        self.d_nodes = take.d_nodes^
        self.d_prim_ids = take.d_prim_ids^
        self.d_points = take.d_points^
        self.num_nodes = take.num_nodes
        self.num_prims = take.num_prims
        self.num_points = take.num_points

    @staticmethod
    def from_host(
        ctx: DeviceContext,
        bvh: HostBVH[F32],
        points: UnsafePointer[Vec3[F32], MutAnyOrigin],
        num_points: Int,
    ) raises -> BinaryBVH:
        """Upload a host-side BVH and point cloud to device memory.

        Args:
            ctx: GPU device context.
            bvh: Host-side BVH (already built).
            points: Host-side point cloud.
            num_points: Number of points.

        Returns:
            A BinaryBVH with all data on the GPU.
        """
        var result = BinaryBVH(ctx)
        result.num_nodes = bvh.num_nodes
        result.num_prims = bvh.num_prims
        result.num_points = num_points

        # Upload BVH nodes (as flat float32 via memcpy)
        var node_floats = bvh.num_nodes * BVHNODE_F32_COUNT
        var h_nodes = ctx.enqueue_create_host_buffer[F32](node_floats)
        memcpy(
            dest=h_nodes.unsafe_ptr(),
            src=bvh.nodes.bitcast[Float32](),
            count=node_floats,
        )

        result.d_nodes = ctx.enqueue_create_buffer[F32](node_floats)
        ctx.enqueue_copy(result.d_nodes, h_nodes)

        # Upload prim_ids
        var h_prim_ids = ctx.enqueue_create_host_buffer[U32](bvh.num_prims)
        memcpy(
            dest=h_prim_ids.unsafe_ptr(),
            src=bvh.prim_ids,
            count=bvh.num_prims,
        )

        result.d_prim_ids = ctx.enqueue_create_buffer[U32](bvh.num_prims)
        ctx.enqueue_copy(result.d_prim_ids, h_prim_ids)

        # Upload point cloud (as flat float32 via memcpy)
        var point_floats = num_points * VEC3_F32_COUNT
        var h_points = ctx.enqueue_create_host_buffer[F32](point_floats)
        memcpy(
            dest=h_points.unsafe_ptr(),
            src=points.bitcast[Float32](),
            count=point_floats,
        )

        result.d_points = ctx.enqueue_create_buffer[F32](point_floats)
        ctx.enqueue_copy(result.d_points, h_points)

        ctx.synchronize()
        return result^

    @staticmethod
    def from_device(
        var d_nodes: DeviceBuffer[F32],
        var d_prim_ids: DeviceBuffer[U32],
        var d_points: DeviceBuffer[F32],
        num_nodes: Int,
        num_prims: Int,
        num_points: Int,
        ctx: DeviceContext,
    ) raises -> BinaryBVH:
        """Wrap existing device buffers as a BinaryBVH (zero-copy).

        Args:
            d_nodes: Device buffer with BVHNode data as flat float32.
            d_prim_ids: Device buffer with primitive indices.
            d_points: Device buffer with point cloud as flat float32.
            num_nodes: Number of BVH nodes.
            num_prims: Number of primitives.
            num_points: Number of points.
            ctx: GPU device context (needed for empty BinaryBVH init).

        Returns:
            A BinaryBVH wrapping the provided buffers.
        """
        var result = BinaryBVH(ctx)
        result.d_nodes = d_nodes^
        result.d_prim_ids = d_prim_ids^
        result.d_points = d_points^
        result.num_nodes = num_nodes
        result.num_prims = num_prims
        result.num_points = num_points
        return result^
