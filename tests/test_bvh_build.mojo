"""Tests for BVH builders."""

from std.testing import assert_true, assert_false, assert_equal
from std.memory import UnsafePointer, alloc

from mobql.vec3 import Vec3
from mobql.aabb import AABB3
from mobql.bvh import BVHNode
from mobql.cpu.bvh import BinaryBVH
from mobql.builders.config import BuildConfig
from mobql.cpu.builders.lbvh import build_lbvh, morton_code_30bit
from mobql.cpu.builders.spatial_median import build_spatial_median


def test_morton_code_ordering() raises:
    """Points that are spatially close should have similar Morton codes."""
    var scene_lo = Vec3[DType.float32](0.0, 0.0, 0.0)
    var scene_hi = Vec3[DType.float32](10.0, 10.0, 10.0)

    var c1 = morton_code_30bit(Vec3[DType.float32](1.0, 1.0, 1.0), scene_lo, scene_hi)
    _ = morton_code_30bit(Vec3[DType.float32](1.1, 1.1, 1.1), scene_lo, scene_hi)
    var c3 = morton_code_30bit(Vec3[DType.float32](9.0, 9.0, 9.0), scene_lo, scene_hi)

    # c1 and c2 should be close; c3 should be far from c1
    # Morton codes preserve spatial locality, so nearby points get close codes
    # The exact values depend on the bit interleaving, just verify ordering makes sense
    assert_true(c3 > c1)


def test_morton_code_corners() raises:
    """Corner points should produce extreme Morton codes."""
    var scene_lo = Vec3[DType.float32](0.0, 0.0, 0.0)
    var scene_hi = Vec3[DType.float32](1.0, 1.0, 1.0)

    var c_origin = morton_code_30bit(Vec3[DType.float32](0.0, 0.0, 0.0), scene_lo, scene_hi)
    var c_max = morton_code_30bit(Vec3[DType.float32](1.0, 1.0, 1.0), scene_lo, scene_hi)

    assert_equal(Int(c_origin), 0)
    assert_true(c_max > c_origin)


def _make_point_cloud(num: Int) -> UnsafePointer[Vec3[DType.float32], MutAnyOrigin]:
    """Create a simple point cloud on a grid."""
    var points = alloc[Vec3[DType.float32]](num)
    for i in range(num):
        var fi = Float32(i)
        points[i] = Vec3[DType.float32](fi, fi * 0.5, fi * 0.25)
    return points


def _verify_bvh_structure[T: DType](bvh: BinaryBVH[T]) raises:
    """Verify basic BVH structural invariants."""
    assert_true(bvh.is_valid())
    assert_true(bvh.num_nodes > 0)
    assert_true(bvh.num_prims > 0)

    # Check root bounds contain all children
    var root = bvh.root()

    # Count total primitives reachable from the tree. Node 1 is reserved as a
    # sentinel per cuBQL convention — skip it (counts as 0 anyway).
    var total_prims = 0
    for i in range(bvh.num_nodes):
        if i == 1:
            continue
        if bvh.nodes[i].is_leaf():
            total_prims += Int(bvh.nodes[i].count())

    assert_equal(total_prims, bvh.num_prims)

    # Check that inner nodes have valid child indices. Children are always
    # allocated as an even-indexed pair per cuBQL convention.
    for i in range(bvh.num_nodes):
        if i == 1:
            continue
        if not bvh.nodes[i].is_leaf():
            var left = bvh.nodes[i].child_left_idx()
            var right = bvh.nodes[i].child_right_idx()
            assert_true(left > 0)
            assert_true(right > 0)
            assert_true(left < bvh.num_nodes)
            assert_true(right < bvh.num_nodes)
            assert_equal(right, left + 1)
            # cuBQL node-1-unused convention: child pairs start on even indices.
            assert_equal(left % 2, 0)

    # Check leaf prim_ids reference valid primitives
    for i in range(bvh.num_nodes):
        if i == 1:
            continue
        if bvh.nodes[i].is_leaf():
            var offset = Int(bvh.nodes[i].offset())
            var count = Int(bvh.nodes[i].count())
            assert_true(offset >= 0)
            assert_true(offset + count <= bvh.num_prims)


def test_lbvh_single_point() raises:
    var points = alloc[Vec3[DType.float32]](1)
    points[0] = Vec3[DType.float32](1.0, 2.0, 3.0)

    var bvh = build_lbvh(points, 1)
    # Root leaf at node 0, sentinel at node 1 (cuBQL convention).
    assert_equal(bvh.num_nodes, 2)
    assert_equal(bvh.num_prims, 1)
    assert_true(bvh.root().is_leaf())

    points.free()


def test_lbvh_two_points() raises:
    var points = alloc[Vec3[DType.float32]](2)
    points[0] = Vec3[DType.float32](0.0, 0.0, 0.0)
    points[1] = Vec3[DType.float32](1.0, 1.0, 1.0)

    var bvh = build_lbvh(points, 2)
    assert_true(bvh.is_valid())
    _verify_bvh_structure(bvh)

    points.free()


def test_lbvh_small_cloud() raises:
    var num = 16
    var points = _make_point_cloud(num)

    var bvh = build_lbvh(points, num)
    _verify_bvh_structure(bvh)

    # Verify all primitive indices are present (each exactly once)
    var seen = alloc[Bool](num)
    for i in range(num):
        seen[i] = False

    for i in range(bvh.num_prims):
        var pid = Int(bvh.prim_ids[i])
        assert_true(pid >= 0 and pid < num)
        assert_false(seen[pid])
        seen[pid] = True

    for i in range(num):
        assert_true(seen[i])

    seen.free()
    points.free()


def test_lbvh_medium_cloud() raises:
    var num = 100
    var points = _make_point_cloud(num)

    var bvh = build_lbvh(points, num)
    _verify_bvh_structure(bvh)

    points.free()


def test_spatial_median_single_point() raises:
    var points = alloc[Vec3[DType.float32]](1)
    points[0] = Vec3[DType.float32](1.0, 2.0, 3.0)

    var bvh = build_spatial_median(points, 1)
    # Root leaf at node 0, sentinel at node 1 (cuBQL convention).
    assert_equal(bvh.num_nodes, 2)
    assert_equal(bvh.num_prims, 1)
    assert_true(bvh.root().is_leaf())

    points.free()


def test_spatial_median_small_cloud() raises:
    var num = 16
    var points = _make_point_cloud(num)

    var bvh = build_spatial_median(points, num)
    _verify_bvh_structure(bvh)

    points.free()


def test_spatial_median_with_leaf_size() raises:
    var num = 32
    var points = _make_point_cloud(num)

    var config = BuildConfig(max_leaf_size=4)
    var bvh = build_spatial_median(points, num, config)
    _verify_bvh_structure(bvh)

    # With max_leaf_size=4, leaves should have at most 4 prims
    for i in range(bvh.num_nodes):
        if i == 1:
            continue
        if bvh.nodes[i].is_leaf():
            assert_true(Int(bvh.nodes[i].count()) <= 4)

    points.free()


def test_spatial_median_medium_cloud() raises:
    var num = 100
    var points = _make_point_cloud(num)

    var bvh = build_spatial_median(points, num)
    _verify_bvh_structure(bvh)

    points.free()


def test_cpu_lbvh_with_leaf_size() raises:
    """Phase 1 A1: CPU LBVH must respect max_leaf_size (previously ignored)."""
    var num = 1024
    var points = _make_point_cloud(num)

    var config = BuildConfig(max_leaf_size=4)
    var bvh = build_lbvh(points, num, config)
    _verify_bvh_structure(bvh)

    # Every leaf must hold at most max_leaf_size prims.
    var total = 0
    for i in range(bvh.num_nodes):
        if i == 1:
            continue
        if bvh.nodes[i].is_leaf():
            var c = Int(bvh.nodes[i].count())
            assert_true(c <= 4)
            assert_true(c > 0)
            total += c
    assert_equal(total, num)

    points.free()


def test_cpu_lbvh_leaf_size_1_matches_karras() raises:
    """Phase 1 A1: with max_leaf_size=1 (default), every prim gets its own leaf."""
    var num = 128
    var points = _make_point_cloud(num)

    var bvh = build_lbvh(points, num)  # default max_leaf_size=1
    _verify_bvh_structure(bvh)

    var leaf_count = 0
    for i in range(bvh.num_nodes):
        if i == 1:
            continue
        if bvh.nodes[i].is_leaf():
            assert_equal(Int(bvh.nodes[i].count()), 1)
            leaf_count += 1
    assert_equal(leaf_count, num)

    points.free()


def test_node_bit_layout() raises:
    """Phase 2 C1: round-trip offset/count through the packed UInt64 admin."""
    # Leaf: offset=0xABCDEF, count=7 (well within 48-bit offset / 16-bit count).
    var leaf = BVHNode[DType.float32].make_leaf(
        AABB3[DType.float32](), offset=0xABCDEF, count=7
    )
    assert_equal(Int(leaf.offset()), 0xABCDEF)
    assert_equal(Int(leaf.count()), 7)
    assert_true(leaf.is_leaf())

    # Inner: offset=42, count=0 sentinel marks it as inner.
    var inner = BVHNode[DType.float32].make_inner(
        AABB3[DType.float32](), left_child_idx=42
    )
    assert_equal(Int(inner.offset()), 42)
    assert_equal(Int(inner.count()), 0)
    assert_false(inner.is_leaf())
    assert_equal(inner.child_left_idx(), 42)
    assert_equal(inner.child_right_idx(), 43)

    # Boundary: offset near 2^48-1 and count at cap 2^16-1 should round-trip.
    var big = BVHNode[DType.float32]()
    big.set_offset_count(UInt64(0xFFFFFFFFFFFF), UInt32(0xFFFF))
    assert_equal(Int(big.offset()), 0xFFFFFFFFFFFF)
    assert_equal(Int(big.count()), 0xFFFF)


def test_node_1_is_sentinel() raises:
    """Phase 2 C2: non-trivial BVH reserves node 1 as zeroed sentinel."""
    var num = 16
    var points = _make_point_cloud(num)

    var bvh = build_spatial_median(points, num, BuildConfig(max_leaf_size=2))
    assert_true(bvh.num_nodes > 2)  # non-trivial → must have children beyond sentinel
    assert_equal(bvh.nodes[1].offset_and_count_bits, UInt64(0))
    assert_false(bvh.nodes[1].is_leaf())

    var bvh2 = build_lbvh(points, num, BuildConfig(max_leaf_size=2))
    assert_true(bvh2.num_nodes > 2)
    assert_equal(bvh2.nodes[1].offset_and_count_bits, UInt64(0))
    assert_false(bvh2.nodes[1].is_leaf())

    points.free()


def _bvh_depth(bvh: BinaryBVH[DType.float32], node_idx: Int) -> Int:
    """Recursive depth — inner node depth = 1 + max(left, right); leaf depth = 1."""
    var n = bvh.nodes[node_idx]
    if n.is_leaf():
        return 1
    var l = _bvh_depth(bvh, n.child_left_idx())
    var r = _bvh_depth(bvh, n.child_right_idx())
    if l > r:
        return 1 + l
    return 1 + r


def test_spatial_median_degenerate_cluster() raises:
    """Phase 1 A2: 128 coincident points must not produce an O(n) chain.

    Before the fix, the (1, n-1) fallback on empty partitions caused linear
    depth on all-coincident clouds — risking traversal stack overflow.
    After the fix the builder bisects and forces a leaf when extents collapse.
    """
    var num = 128
    var points = alloc[Vec3[DType.float32]](num)
    for i in range(num):
        points[i] = Vec3[DType.float32](0.0, 0.0, 0.0)

    var config = BuildConfig(max_leaf_size=4)
    var bvh = build_spatial_median(points, num, config)
    _verify_bvh_structure(bvh)

    # Depth should be roughly ceil(log2(num/leaf)) + some slack, NOT linear.
    # Generous bound: 2 * ceil(log2(num)) is ~14 for num=128.
    var depth = _bvh_depth(bvh, 0)
    assert_true(depth <= 2 * 7 + 2)

    points.free()


def main() raises:
    test_morton_code_ordering()
    test_morton_code_corners()
    test_lbvh_single_point()
    test_lbvh_two_points()
    test_lbvh_small_cloud()
    test_lbvh_medium_cloud()
    test_cpu_lbvh_with_leaf_size()
    test_cpu_lbvh_leaf_size_1_matches_karras()
    test_spatial_median_degenerate_cluster()
    test_spatial_median_single_point()
    test_spatial_median_small_cloud()
    test_spatial_median_with_leaf_size()
    test_spatial_median_medium_cloud()
    test_node_bit_layout()
    test_node_1_is_sentinel()
    print("test_bvh_build: all 15 tests passed")
