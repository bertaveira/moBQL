"""AABB3[T] - 3D axis-aligned bounding box."""

from std.math import inf
from .vec3 import Vec3


def neg_inf[T: DType]() -> Scalar[T]:
    """Return negative infinity for the given DType."""
    return -inf[T]()


struct AABB3[T: DType](TrivialRegisterPassable, Copyable, Writable):
    """3D axis-aligned bounding box defined by min/max corners."""

    var lo: Vec3[Self.T]
    var hi: Vec3[Self.T]

    @always_inline
    def __init__(out self):
        """Create an empty (inverted) box that grows on first union."""
        self.lo = Vec3[Self.T].splat(inf[Self.T]())
        self.hi = Vec3[Self.T].splat(neg_inf[Self.T]())

    @always_inline
    def __init__(out self, lo: Vec3[Self.T], hi: Vec3[Self.T]):
        self.lo = lo
        self.hi = hi

    @staticmethod
    @always_inline
    def from_point(p: Vec3[Self.T]) -> AABB3[Self.T]:
        """Box containing a single point."""
        return AABB3[Self.T](lo=p, hi=p)

    @always_inline
    def is_empty(self) -> Bool:
        """Check if the box is empty (inverted)."""
        return (
            self.lo.x() > self.hi.x()
            or self.lo.y() > self.hi.y()
            or self.lo.z() > self.hi.z()
        )

    @always_inline
    def grow(mut self, other: Self):
        """Expand to contain another box (union)."""
        self.lo = self.lo.elem_min(other.lo)
        self.hi = self.hi.elem_max(other.hi)

    @always_inline
    def grow_point(mut self, p: Vec3[Self.T]):
        """Expand to contain a point."""
        self.lo = self.lo.elem_min(p)
        self.hi = self.hi.elem_max(p)

    @always_inline
    def contains(self, p: Vec3[Self.T]) -> Bool:
        """Check if the box contains a point."""
        return (
            p.x() >= self.lo.x()
            and p.x() <= self.hi.x()
            and p.y() >= self.lo.y()
            and p.y() <= self.hi.y()
            and p.z() >= self.lo.z()
            and p.z() <= self.hi.z()
        )

    @always_inline
    def overlaps(self, other: Self) -> Bool:
        """Check if this box overlaps another."""
        return (
            self.lo.x() <= other.hi.x()
            and self.hi.x() >= other.lo.x()
            and self.lo.y() <= other.hi.y()
            and self.hi.y() >= other.lo.y()
            and self.lo.z() <= other.hi.z()
            and self.hi.z() >= other.lo.z()
        )

    @always_inline
    def center(self) -> Vec3[Self.T]:
        """Center of the box."""
        return (self.lo + self.hi) * Scalar[Self.T](0.5)

    @always_inline
    def extents(self) -> Vec3[Self.T]:
        """Size along each axis."""
        return self.hi - self.lo

    @always_inline
    def surface_area(self) -> Scalar[Self.T]:
        """Surface area of the box (used for SAH cost)."""
        var e = self.extents()
        return Scalar[Self.T](2) * (
            e.x() * e.y() + e.y() * e.z() + e.z() * e.x()
        )

    @always_inline
    def longest_axis(self) -> Int:
        """Index of the longest axis (0=x, 1=y, 2=z)."""
        var e = self.extents()
        if e.x() >= e.y() and e.x() >= e.z():
            return 0
        elif e.y() >= e.z():
            return 1
        else:
            return 2

    @always_inline
    def sq_distance_to(self, p: Vec3[Self.T]) -> Scalar[Self.T]:
        """Squared distance from a point to the nearest point on the box.

        Returns 0 if the point is inside the box. For float32 (our only
        supported T today) this is bit-identical to cuBQL's
        `fSqrDistance_rd(point, box)` — the `_rd` round-down is only
        meaningful for int/double-typed primitives where the squared
        accumulator needs conversion back to float. See
        `cuBQL/math/conservativeDistances.h`.
        """
        var dx = max(max(self.lo.x() - p.x(), p.x() - self.hi.x()), Scalar[Self.T](0))
        var dy = max(max(self.lo.y() - p.y(), p.y() - self.hi.y()), Scalar[Self.T](0))
        var dz = max(max(self.lo.z() - p.z(), p.z() - self.hi.z()), Scalar[Self.T](0))
        return dx * dx + dy * dy + dz * dz

    @always_inline
    def f_sqr_distance_rd(self, p: Vec3[Self.T]) -> Scalar[Self.T]:
        """cuBQL-named alias for `sq_distance_to`. See that method's docstring
        for why this is bit-identical for float32 (the only supported T today).
        Added to make traversal code readable alongside the cuBQL reference."""
        return self.sq_distance_to(p)

    def __str__(self) -> String:
        return String.write(self)

    def write_to[W: Writer](self, mut writer: W):
        writer.write("AABB3(lo=", self.lo, ", hi=", self.hi, ")")
