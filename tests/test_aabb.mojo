"""Tests for Vec3 and AABB3."""

from std.testing import assert_true, assert_false, assert_equal
from mobql.vec3 import Vec3
from mobql.aabb import AABB3


def test_vec3_basic() raises:
    var a = Vec3[DType.float32](1.0, 2.0, 3.0)
    assert_equal(a.x(), Float32(1.0))
    assert_equal(a.y(), Float32(2.0))
    assert_equal(a.z(), Float32(3.0))


def test_vec3_arithmetic() raises:
    var a = Vec3[DType.float32](1.0, 2.0, 3.0)
    var b = Vec3[DType.float32](4.0, 5.0, 6.0)

    var c = a + b
    assert_equal(c.x(), Float32(5.0))
    assert_equal(c.y(), Float32(7.0))
    assert_equal(c.z(), Float32(9.0))

    var d = b - a
    assert_equal(d.x(), Float32(3.0))
    assert_equal(d.y(), Float32(3.0))
    assert_equal(d.z(), Float32(3.0))

    var e = a * Float32(2.0)
    assert_equal(e.x(), Float32(2.0))
    assert_equal(e.y(), Float32(4.0))
    assert_equal(e.z(), Float32(6.0))


def test_vec3_dot() raises:
    var a = Vec3[DType.float32](1.0, 0.0, 0.0)
    var b = Vec3[DType.float32](0.0, 1.0, 0.0)
    assert_equal(a.dot(b), Float32(0.0))

    var c = Vec3[DType.float32](1.0, 2.0, 3.0)
    var d = Vec3[DType.float32](4.0, 5.0, 6.0)
    assert_equal(c.dot(d), Float32(32.0))


def test_vec3_cross() raises:
    var x = Vec3[DType.float32](1.0, 0.0, 0.0)
    var y = Vec3[DType.float32](0.0, 1.0, 0.0)
    var z = x.cross(y)
    assert_equal(z.x(), Float32(0.0))
    assert_equal(z.y(), Float32(0.0))
    assert_equal(z.z(), Float32(1.0))


def test_vec3_length() raises:
    var v = Vec3[DType.float32](3.0, 4.0, 0.0)
    assert_equal(v.length_squared(), Float32(25.0))
    assert_equal(v.length(), Float32(5.0))


def test_vec3_elem_min_max() raises:
    var a = Vec3[DType.float32](1.0, 5.0, 3.0)
    var b = Vec3[DType.float32](4.0, 2.0, 6.0)

    var mn = a.elem_min(b)
    assert_equal(mn.x(), Float32(1.0))
    assert_equal(mn.y(), Float32(2.0))
    assert_equal(mn.z(), Float32(3.0))

    var mx = a.elem_max(b)
    assert_equal(mx.x(), Float32(4.0))
    assert_equal(mx.y(), Float32(5.0))
    assert_equal(mx.z(), Float32(6.0))


def test_vec3_splat() raises:
    var v = Vec3[DType.float32].splat(7.0)
    assert_equal(v.x(), Float32(7.0))
    assert_equal(v.y(), Float32(7.0))
    assert_equal(v.z(), Float32(7.0))


def test_aabb_empty() raises:
    var box = AABB3[DType.float32]()
    assert_true(box.is_empty())


def test_aabb_from_point() raises:
    var p = Vec3[DType.float32](1.0, 2.0, 3.0)
    var box = AABB3[DType.float32].from_point(p)
    assert_false(box.is_empty())
    assert_true(box.contains(p))


def test_aabb_grow_point() raises:
    var box = AABB3[DType.float32]()
    box.grow_point(Vec3[DType.float32](1.0, 2.0, 3.0))
    box.grow_point(Vec3[DType.float32](4.0, 5.0, 6.0))

    assert_equal(box.lo.x(), Float32(1.0))
    assert_equal(box.lo.y(), Float32(2.0))
    assert_equal(box.lo.z(), Float32(3.0))
    assert_equal(box.hi.x(), Float32(4.0))
    assert_equal(box.hi.y(), Float32(5.0))
    assert_equal(box.hi.z(), Float32(6.0))


def test_aabb_grow_box() raises:
    var a = AABB3[DType.float32].from_point(Vec3[DType.float32](0.0, 0.0, 0.0))
    var b = AABB3[DType.float32].from_point(Vec3[DType.float32](1.0, 1.0, 1.0))
    a.grow(b)
    assert_equal(a.lo.x(), Float32(0.0))
    assert_equal(a.hi.x(), Float32(1.0))


def test_aabb_contains() raises:
    var box = AABB3[DType.float32](
        Vec3[DType.float32](0.0, 0.0, 0.0),
        Vec3[DType.float32](10.0, 10.0, 10.0),
    )
    assert_true(box.contains(Vec3[DType.float32](5.0, 5.0, 5.0)))
    assert_true(box.contains(Vec3[DType.float32](0.0, 0.0, 0.0)))
    assert_true(box.contains(Vec3[DType.float32](10.0, 10.0, 10.0)))
    assert_false(box.contains(Vec3[DType.float32](-1.0, 5.0, 5.0)))
    assert_false(box.contains(Vec3[DType.float32](5.0, 11.0, 5.0)))


def test_aabb_overlaps() raises:
    var a = AABB3[DType.float32](
        Vec3[DType.float32](0.0, 0.0, 0.0),
        Vec3[DType.float32](5.0, 5.0, 5.0),
    )
    var b = AABB3[DType.float32](
        Vec3[DType.float32](3.0, 3.0, 3.0),
        Vec3[DType.float32](8.0, 8.0, 8.0),
    )
    assert_true(a.overlaps(b))

    var c = AABB3[DType.float32](
        Vec3[DType.float32](6.0, 6.0, 6.0),
        Vec3[DType.float32](9.0, 9.0, 9.0),
    )
    assert_false(a.overlaps(c))


def test_aabb_center() raises:
    var box = AABB3[DType.float32](
        Vec3[DType.float32](0.0, 0.0, 0.0),
        Vec3[DType.float32](10.0, 10.0, 10.0),
    )
    var c = box.center()
    assert_equal(c.x(), Float32(5.0))
    assert_equal(c.y(), Float32(5.0))
    assert_equal(c.z(), Float32(5.0))


def test_aabb_surface_area() raises:
    var box = AABB3[DType.float32](
        Vec3[DType.float32](0.0, 0.0, 0.0),
        Vec3[DType.float32](1.0, 2.0, 3.0),
    )
    # SA = 2*(1*2 + 2*3 + 3*1) = 2*(2+6+3) = 22
    assert_equal(box.surface_area(), Float32(22.0))


def test_aabb_longest_axis() raises:
    var box = AABB3[DType.float32](
        Vec3[DType.float32](0.0, 0.0, 0.0),
        Vec3[DType.float32](1.0, 5.0, 3.0),
    )
    assert_equal(box.longest_axis(), 1)


def test_aabb_sq_distance_to() raises:
    var box = AABB3[DType.float32](
        Vec3[DType.float32](0.0, 0.0, 0.0),
        Vec3[DType.float32](1.0, 1.0, 1.0),
    )
    # Point inside box
    assert_equal(box.sq_distance_to(Vec3[DType.float32](0.5, 0.5, 0.5)), Float32(0.0))

    # Point outside along x axis
    assert_equal(box.sq_distance_to(Vec3[DType.float32](3.0, 0.5, 0.5)), Float32(4.0))

    # Point at corner
    var d = box.sq_distance_to(Vec3[DType.float32](2.0, 2.0, 2.0))
    assert_equal(d, Float32(3.0))


def main() raises:
    test_vec3_basic()
    test_vec3_arithmetic()
    test_vec3_dot()
    test_vec3_cross()
    test_vec3_length()
    test_vec3_elem_min_max()
    test_vec3_splat()
    test_aabb_empty()
    test_aabb_from_point()
    test_aabb_grow_point()
    test_aabb_grow_box()
    test_aabb_contains()
    test_aabb_overlaps()
    test_aabb_center()
    test_aabb_surface_area()
    test_aabb_longest_axis()
    test_aabb_sq_distance_to()
    print("test_aabb: all 17 tests passed")
