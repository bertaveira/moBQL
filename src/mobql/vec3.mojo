"""Vec3[T] - 3D geometric vector backed by SIMD[T, 4] for alignment."""

from std.math import sqrt


struct Vec3[T: DType](TrivialRegisterPassable, Copyable, Writable):
    """3D geometric vector backed by SIMD[T, 4] (padded to 4 for alignment).

    x, y, z stored in first 3 lanes; lane 3 is unused (always 0).
    """

    var data: SIMD[Self.T, 4]

    @always_inline
    def __init__(out self):
        self.data = SIMD[Self.T, 4](0)

    @always_inline
    def __init__(out self, x: Scalar[Self.T], y: Scalar[Self.T], z: Scalar[Self.T]):
        self.data = SIMD[Self.T, 4](x, y, z, 0)

    @always_inline
    def __init__(out self, data: SIMD[Self.T, 4]):
        self.data = data
        self.data[3] = 0

    @staticmethod
    @always_inline
    def splat(v: Scalar[Self.T]) -> Vec3[Self.T]:
        return Vec3[Self.T](v, v, v)

    @always_inline
    def x(self) -> Scalar[Self.T]:
        return self.data[0]

    @always_inline
    def y(self) -> Scalar[Self.T]:
        return self.data[1]

    @always_inline
    def z(self) -> Scalar[Self.T]:
        return self.data[2]

    @always_inline
    def __getitem__(self, idx: Int) -> Scalar[Self.T]:
        return self.data[idx]

    @always_inline
    def __add__(self, other: Self) -> Self:
        var r = Self()
        r.data = self.data + other.data
        return r

    @always_inline
    def __sub__(self, other: Self) -> Self:
        var r = Self()
        r.data = self.data - other.data
        return r

    @always_inline
    def __mul__(self, s: Scalar[Self.T]) -> Self:
        var r = Self()
        r.data = self.data * s
        return r

    @always_inline
    def __neg__(self) -> Self:
        var r = Self()
        r.data = -self.data
        return r

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return (
            self.data[0] == other.data[0]
            and self.data[1] == other.data[1]
            and self.data[2] == other.data[2]
        )

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    @always_inline
    def dot(self, other: Self) -> Scalar[Self.T]:
        var prod = self.data * other.data
        return prod[0] + prod[1] + prod[2]

    @always_inline
    def cross(self, other: Self) -> Self:
        return Self(
            self.y() * other.z() - self.z() * other.y(),
            self.z() * other.x() - self.x() * other.z(),
            self.x() * other.y() - self.y() * other.x(),
        )

    @always_inline
    def length_squared(self) -> Scalar[Self.T]:
        return self.dot(self)

    @always_inline
    def length(self) -> Scalar[Self.T]:
        return sqrt(self.length_squared())

    @always_inline
    def elem_min(self, other: Self) -> Self:
        """Element-wise minimum."""
        return Self(
            min(self.x(), other.x()),
            min(self.y(), other.y()),
            min(self.z(), other.z()),
        )

    @always_inline
    def elem_max(self, other: Self) -> Self:
        """Element-wise maximum."""
        return Self(
            max(self.x(), other.x()),
            max(self.y(), other.y()),
            max(self.z(), other.z()),
        )

    def __str__(self) -> String:
        return String.write(self)

    def write_to[W: Writer](self, mut writer: W):
        writer.write(
            "Vec3(",
            self.x(),
            ", ",
            self.y(),
            ", ",
            self.z(),
            ")",
        )
