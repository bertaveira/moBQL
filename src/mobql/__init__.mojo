"""moBQL - GPU-first BVH library for point cloud spatial queries.

Inspired by NVIDIA's cuBQL. GPU is the primary API; CPU support is in mobql.cpu.
"""

from .vec3 import Vec3
from .aabb import AABB3
from .bvh import BVHNode, BinaryBVH
from .builders.config import BuildConfig
from .builders.lbvh import build_lbvh, build_lbvh_device
from .builders.spatial_median import (
    build_spatial_median,
    build_spatial_median_device,
)
from .queries.kernels import (
    closest_point,
    closest_point_device,
    knn,
    knn_device,
    range_query,
    range_query_device,
)
