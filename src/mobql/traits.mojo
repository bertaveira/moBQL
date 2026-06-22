"""Traits for BVH operations."""

from .aabb import AABB3
from .vec3 import Vec3


trait Boundable:
    """Any geometric primitive that can produce an AABB.

    Users implement this for custom primitive types (e.g., triangles, spheres).
    """

    def bounds[T: DType](self) -> AABB3[T]:
        ...
