"""Stack-based BVH traversal with shrinking-radius callback pattern.

Two-loop structure matches cuBQL `shrinkingRadiusQuery::forEachLeaf`
(traversal/shrinkingRadiusQuery.h:239-338):
- Outer loop: process one leaf via callback, then pop next candidate from stack.
- Inner loop: walk inner nodes downward, always descending into the nearer
  child and pushing the farther child (with its distance) to the stack when
  it's within the current cull radius. Dead-end subtrees break out to the
  outer loop's pop.

Stack entries carry `(idx, dist)` so a later pop can be rejected cheaply if
the cull radius has shrunk since the push.
"""

from std.memory import UnsafePointer, alloc
from std.collections import InlineArray
from ...vec3 import Vec3
from ...aabb import AABB3
from ...bvh import BVHNode


comptime F32 = DType.float32

# Shared CPU/GPU traversal stack depth. Matches cuBQL's stackSize constant
# (shrinkingRadiusQuery.h:261). Bumped from 64 to leave headroom on long
# degenerate chains.
comptime TRAVERSAL_STACK = 128


trait ShrinkingRadiusCallback:
    """Callback for shrinking-radius traversal queries."""

    def process(mut self, prim_id: UInt32, max_sq_dist: Scalar[F32]) -> Scalar[F32]:
        ...


def shrinking_radius_query[
    CallbackType: ShrinkingRadiusCallback,
](
    bvh_nodes: UnsafePointer[BVHNode[F32], MutAnyOrigin],
    bvh_prim_ids: UnsafePointer[UInt32, MutAnyOrigin],
    query_point: Vec3[F32],
    initial_max_sq_dist: Scalar[F32],
    mut callback: CallbackType,
) -> Scalar[F32]:
    """Traverse BVH with two-loop shrinking-radius pattern.

    Stack entries pair (idx, dist) — we encode them as two parallel arrays so
    we don't need a compound InlineArray (Mojo 0.26.2's InlineArray is
    fixed-scalar). Matches cuBQL StackEntry semantics.
    """
    var stack_idx = InlineArray[UInt32, TRAVERSAL_STACK](fill=UInt32(0))
    var stack_dist = InlineArray[Scalar[F32], TRAVERSAL_STACK](fill=Scalar[F32](0))
    var stack_ptr: Int = 0

    var sqr_cull = initial_max_sq_dist
    # Current node being explored. Start at root admin.
    var node = bvh_nodes[0]

    while True:
        # ── Inner loop: walk inner nodes downward until a leaf or dead-end ──
        while True:
            if node.count() != UInt32(0):
                # Leaf — hand off to outer-loop processing
                break

            var n0_idx = node.child_left_idx()
            var n1_idx = node.child_right_idx()
            var n0 = bvh_nodes[n0_idx]
            var n1 = bvh_nodes[n1_idx]
            var d0 = n0.bounds.sq_distance_to(query_point)
            var d1 = n1.bounds.sq_distance_to(query_point)

            var nearer: Scalar[F32]
            if d0 < d1:
                nearer = d0
            else:
                nearer = d1

            if nearer >= sqr_cull:
                # Both children too far — treat this as a dead end and pop.
                # Mark as "not a leaf" so the outer loop skips the callback.
                node.set_offset_count(UInt64(0), UInt32(0))
                break

            var far_id: Int
            if d0 < d1:
                node = n0
                far_id = n1_idx
            else:
                node = n1
                far_id = n0_idx
            var far_dist: Scalar[F32]
            if d0 > d1:
                far_dist = d0
            else:
                far_dist = d1

            if far_dist < sqr_cull:
                if stack_ptr >= TRAVERSAL_STACK:
                    # cuBQL behavior on stack overflow: bail out.
                    return sqr_cull
                stack_idx[stack_ptr] = UInt32(far_id)
                stack_dist[stack_ptr] = far_dist
                stack_ptr += 1

        # ── Process leaf (if this is a real leaf, not a dead-end marker) ──
        if node.count() != UInt32(0):
            var cnt = Int(node.count())
            var off = Int(node.offset())
            for i in range(cnt):
                var prim_id = bvh_prim_ids[off + i]
                sqr_cull = callback.process(prim_id, sqr_cull)

        # ── Pop next candidate, skipping ones culled since they were pushed ──
        var found_next = False
        while stack_ptr > 0:
            stack_ptr -= 1
            var entry_dist = stack_dist[stack_ptr]
            if entry_dist <= sqr_cull:
                node = bvh_nodes[Int(stack_idx[stack_ptr])]
                found_next = True
                break
            # else: discard — cull radius shrunk past this entry
        if not found_next:
            return sqr_cull
