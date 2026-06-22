# moBQL

GPU-first BVH (Bounding Volume Hierarchy) library for 3D point cloud spatial queries, written in pure [Mojo](https://www.modular.com/mojo). Inspired by NVIDIA's [cuBQL](https://github.com/ingowald/cuBQL).

## Overview

moBQL builds acceleration structures over 3D point clouds and answers spatial queries against them — closest point, k-nearest neighbors, and range queries. The primary API targets GPU execution via Mojo's `gpu` package; CPU support lives under `mobql.cpu` for development, validation, and fallback use.

### Queries

| Query | GPU | CPU |
|---|---|---|
| Closest point | `closest_point` | `find_closest_point` |
| k-nearest neighbors | `knn` | `find_knn` |
| Range (radius) | `range_query` | `find_in_range` |

### Builders

| Builder | Backend | Algorithm |
|---|---|---|
| `build_lbvh` | GPU | 64-bit Morton code radix sort, top-down `findSplit` tree (cuBQL `radixBuilder` analog) |
| `build_lbvh_device` | GPU | Same as above, skips host→device upload |
| `build_spatial_median` | GPU | Iterative spatial-median splits with atomic centroid bounds (cuBQL `gpuBuilder` analog) |
| `build_spatial_median_device` | GPU | Same as above, skips host→device upload |
| `mobql.cpu.build_lbvh` | CPU | Morton code radix sort |
| `mobql.cpu.build_spatial_median` | CPU | Spatial median splits |

## Requirements

- [Pixi](https://prefix.dev/) package manager
- Mojo `==0.26.2.0` (stable, from `https://conda.modular.com/max`)
- NVIDIA GPU (for GPU paths)
- Linux x86-64

## Installation

```bash
git clone <repo>
cd moBQL
pixi install
```

## Quick Start

### GPU path (recommended)

```mojo
from gpu.host import DeviceContext
from memory import alloc
from mobql import BinaryBVH, BuildConfig, Vec3
from mobql import build_lbvh, closest_point, knn, range_query

fn main() raises:
    var ctx = DeviceContext()

    # Build point cloud
    var n = 10000
    var points = alloc[Vec3[DType.float32]](n)
    # ... fill points ...

    # Build BVH entirely on GPU
    var bvh = build_lbvh(ctx, points, n, BuildConfig(max_leaf_size=4))

    # Batch closest-point queries
    var nq = 100
    var queries = alloc[Vec3[DType.float32]](nq)
    # ... fill queries ...

    var result_ids   = alloc[UInt32](nq)
    var result_dists = alloc[Float32](nq)
    closest_point(ctx, bvh, queries, nq, result_ids, result_dists)

    # Batch k-NN (k=5). `result_counts` reports actual num_found per query.
    var k = 5
    var knn_ids    = alloc[UInt32](nq * k)
    var knn_dists  = alloc[Float32](nq * k)
    var knn_counts = alloc[UInt32](nq)
    knn(ctx, bvh, queries, nq, k, knn_ids, knn_dists, knn_counts)
```

### CPU path

```mojo
from mobql.cpu import BinaryBVH, build_spatial_median, find_closest_point, find_knn, find_in_range
from mobql import BuildConfig, Vec3
from memory import alloc

fn main() raises:
    var n = 1000
    var points = alloc[Vec3[DType.float32]](n)
    # ... fill points ...

    var bvh = build_spatial_median(points, n, BuildConfig(max_leaf_size=4))

    var query = Vec3[DType.float32](1.0, 2.0, 3.0)

    # Closest point
    var cp = find_closest_point(bvh, points, query)
    if cp.found:
        print("nearest:", cp.prim_id, "sq_dist:", cp.sq_distance)

    # k-NN
    var nn = find_knn(bvh, points, query, k=5)
    for i in range(nn.count):
        print("neighbor", nn.indices[i], "sq_dist:", nn.sq_distances[i])

    # Range
    var r = find_in_range(bvh, points, query, radius=Float32(2.5))
    print("points within radius:", r.count)
```

### CPU build → GPU query

If you have an existing CPU-built BVH and want to run GPU queries:

```mojo
from mobql.cpu import build_spatial_median
from mobql import BinaryBVH, closest_point

var cpu_bvh = build_spatial_median(points, n)
var gpu_bvh = BinaryBVH.from_host(ctx, cpu_bvh, points, n)
closest_point(ctx, gpu_bvh, queries, nq, result_ids, result_dists)
```

## API Reference

### Top-level (`mobql`)

```mojo
from mobql import Vec3, AABB3, BVHNode, BinaryBVH, BuildConfig
from mobql import build_lbvh, build_lbvh_device
from mobql import build_spatial_median, build_spatial_median_device
from mobql import closest_point, knn, range_query
```

| Symbol | Kind | Description |
|---|---|---|
| `Vec3[T]` | struct | 3D vector backed by `SIMD[T, 4]` |
| `AABB3[T]` | struct | 3D axis-aligned bounding box |
| `BVHNode[T]` | struct | Single BVH node — admin packed as `offset:48 \| count:16` in one `UInt64` (matches cuBQL) |
| `BinaryBVH` | struct | GPU-resident BVH (nodes + prim_ids + points in device buffers) |
| `BuildConfig` | struct | Builder parameters; see below for fields |
| `build_lbvh(ctx, points, n, config?)` | fn | Build GPU BVH via full-GPU LBVH pipeline |
| `build_lbvh_device(ctx, d_points, n, config?)` | fn | Same, from pre-uploaded device buffer |
| `build_spatial_median(ctx, points, n, config?)` | fn | Build GPU BVH via iterative spatial-median splits |
| `build_spatial_median_device(ctx, d_points, n, config?)` | fn | Same, from pre-uploaded device buffer |
| `closest_point(ctx, bvh, queries, nq, ids, dists)` | fn | Batch closest-point on GPU |
| `knn(ctx, bvh, queries, nq, k, ids, dists, counts)` | fn | Batch k-NN on GPU; `counts` reports num found per query |
| `range_query(ctx, bvh, queries, nq, r, max, ids, counts)` | fn | Batch range query on GPU |

`BuildConfig` fields (matching `cuBQL::BuildConfig`):

| Field | Default | Meaning |
|---|---|---|
| `make_leaf_threshold` | `1` | Below this prim count, force a leaf |
| `max_allowed_leaf_size` | `1 << 15` | Hard cap on leaf size (≤ 65535, the wire-format max) |
| `build_method` | `BuildMethod.SPATIAL_MEDIAN` | `SPATIAL_MEDIAN \| SAH \| ELH` (only `SPATIAL_MEDIAN` wired today) |

`BuildConfig(max_leaf_size=N)` is also accepted as a keyword for back-compat — it sets `make_leaf_threshold=N`.

### CPU subpackage (`mobql.cpu`)

```mojo
from mobql.cpu import BinaryBVH, build_lbvh, build_spatial_median
from mobql.cpu import find_closest_point, find_knn, find_in_range
from mobql.cpu import shrinking_radius_query, ShrinkingRadiusCallback
```

| Symbol | Kind | Description |
|---|---|---|
| `BinaryBVH[T]` | struct | Host-side BVH (owns `nodes` + `prim_ids` on CPU heap) |
| `build_lbvh(points, n, config?)` | fn | CPU LBVH builder |
| `build_spatial_median(points, n, config?)` | fn | CPU spatial median builder |
| `find_closest_point(bvh, points, query)` | fn | CPU closest-point query |
| `find_knn(bvh, points, query, k)` | fn | CPU k-NN query |
| `find_in_range(bvh, points, query, radius)` | fn | CPU range query |
| `ShrinkingRadiusCallback` | trait | Implement for custom BVH traversal |
| `shrinking_radius_query(bvh, points, query, r, cb)` | fn | Generic BVH traversal primitive |

### `BinaryBVH` (GPU struct) — construction

| Method | Description |
|---|---|
| `BinaryBVH.from_host(ctx, cpu_bvh, points, n)` | Upload a CPU-built `mobql.cpu.BinaryBVH` to GPU |
| `BinaryBVH.from_device(d_nodes, d_prim_ids, d_points, ...)` | Wrap existing device buffers zero-copy |

## Package Layout

```
src/mobql/
├── __init__.mojo           GPU API (primary)
├── vec3.mojo
├── aabb.mojo
├── bvh.mojo                BVHNode[T], HostBVH[T], BinaryBVH (GPU)
├── knn.mojo                Candidate / KNNState (mirrors cuBQL knn::Result)
├── builders/
│   ├── config.mojo         BuildConfig
│   ├── lbvh.mojo           GPU LBVH builder (cuBQL radixBuilder analog)
│   └── spatial_median.mojo GPU spatial-median builder (cuBQL gpuBuilder analog)
├── queries/
│   └── kernels.mojo        GPU query kernels
└── cpu/
    ├── __init__.mojo       CPU API
    ├── bvh.mojo            BinaryBVH[T] — host struct
    ├── builders/
    │   ├── lbvh.mojo
    │   └── spatial_median.mojo
    ├── queries/
    │   ├── closest_point.mojo
    │   ├── knn.mojo
    │   └── range.mojo
    └── traversal/
        └── traverse.mojo   ShrinkingRadiusCallback trait
```

## Running Tests

```bash
pixi run test               # all 63 tests
pixi run test-aabb          # 17 AABB tests
pixi run test-build         # 15 BVH builder tests
pixi run test-queries       # 9 CPU query tests
pixi run test-gpu           # 6 GPU query tests
pixi run test-gpu-builders  # 16 GPU builder tests
```

## Benchmarks

```bash
pixi run bench              # CPU vs GPU query throughput (queries/sec)
pixi run bench-builders     # CPU vs GPU builder comparison

# Apples-to-apples with NVIDIA's cuBQL on the same shapes
pixi run bench-cubql        # cuBQL reference (compiles bench_cubql.cu, runs it)
pixi run bench-vs-cubql     # moBQL side, identical workload + output format
```

### Correctness vs cuBQL

```bash
pixi run validate          # build cuBQL ref, run both on identical data, diff
```

`pixi run validate` builds `validate_cubql.cu` (the cuBQL reference), which
generates a deterministic point cloud + query set, answers closest-point and
kNN(k=10) queries, and dumps **both the inputs and its answers** to
`benchmarks/_val/`. `validate_vs_cubql.mojo` then builds a moBQL LBVH over the
**same** points and diffs the answers. Comparison is distance-based (two
libraries may return different IDs for equidistant points), with exact-ID
agreement reported as a stricter secondary metric. Expected output ends in
`RESULT: PASS`. Default size is 100K points × 10K queries; override with
`./validate_cubql <dir> <NP> <NQ>`.

`bench-vs-cubql` and `bench-cubql` print matching tables — builds at 10K/100K/1M/10M points for both LBVH (radixBuilder) and spatial median (gpuBuilder), closest-point on 1M points × 10K queries, and a kNN sweep over `k ∈ {1, 4, 10, 50}` × `N ∈ {100K, 1M, 10M}` (10K queries each). Run them back-to-back and pair the outputs visually.

## Performance vs cuBQL

Apples-to-apples comparison on the same hardware, same point distribution (uniform random in a unit cube), same `BuildConfig(make_leaf_threshold=4)`. Numbers are 5-run averages after one warmup, kernel-only timing on both sides (excludes upload/download). Lower is better.

### Build — LBVH (Morton + radix sort, cuBQL `radixBuilder` analog)

| N    | moBQL    | cuBQL   | ratio                         |
|-----:|---------:|--------:|:------------------------------|
| 10K  | 0.30 ms  | 0.36 ms | **0.83× (moBQL faster)**      |
| 100K | 0.50 ms  | 0.67 ms | **0.75× (moBQL faster)**      |
| 1M   | 1.76 ms  | 1.31 ms | 1.34× off                     |
| 10M  | 17.5 ms  | 6.46 ms | 2.71× off                     |

The 10M gap is essentially the radix-sort gap — see [moradix vs cub](#moradix-vs-cub) below. At small N moBQL wins because cuBQL's radix kernels carry fixed launch overhead that doesn't amortize.

### Build — Spatial Median (cuBQL `gpuBuilder` analog)

| N    | moBQL   | cuBQL   | ratio        |
|-----:|--------:|--------:|:-------------|
| 10K  | 0.90 ms | 0.62 ms | 1.45× off    |
| 100K | 1.33 ms | 1.20 ms | 1.11× off    |
| 1M   | 3.79 ms | 3.22 ms | 1.18× off    |
| 10M  | 42.6 ms | 29.0 ms | 1.47× off    |

The spatial-median build's `updatePrims` step uses a shared-memory AABB accumulator (port of cuBQL's `updatePrims_shm`): each block keeps 512 per-node centroid-AABB+counter slots in shared memory, indexed by `newNodeID − node_begin`. Prims hitting the in-window children use cheap shared-mem atomics; out-of-window targets fall back to global. After the block finishes, one thread per slot flushes its accumulator with one global atomic per component, vs `num_prims × 7` globals in the naive kernel.

### Queries — closest point (1M points, 10K queries)

| Query              | moBQL    | cuBQL    | ratio                            |
|--------------------|---------:|---------:|:---------------------------------|
| Closest point      | 0.06 ms  | 0.05 ms  | 1.20× off                        |

### Queries — kNN sweep (10K queries, avg ms)

`pixi run bench-vs-cubql` and `pixi run bench-cubql` sweep `k ∈ {1, 4, 10, 50}`
across `N ∈ {100K, 1M, 10M}` so the kNN comparison is as thorough as the build
comparison. Representative run (lower is better):

| N    | k    | moBQL    | cuBQL    | ratio                         |
|-----:|-----:|---------:|---------:|:------------------------------|
| 100K | 1    | 0.066 ms | 0.034 ms | 1.94× off                     |
| 100K | 4    | 0.108 ms | 0.246 ms | **0.44× (moBQL 2.3× faster)** |
| 100K | 10   | 0.209 ms | 0.571 ms | **0.37× (moBQL 2.7× faster)** |
| 100K | 50   | 2.207 ms | 4.824 ms | **0.46× (moBQL 2.2× faster)** |
| 1M   | 1    | 0.073 ms | 0.047 ms | 1.55× off                     |
| 1M   | 4    | 0.118 ms | 0.274 ms | **0.43× (moBQL 2.3× faster)** |
| 1M   | 10   | 0.224 ms | 0.591 ms | **0.38× (moBQL 2.6× faster)** |
| 1M   | 50   | 2.308 ms | 4.294 ms | **0.54× (moBQL 1.9× faster)** |
| 10M  | 1    | 0.080 ms | 0.068 ms | 1.18× off                     |
| 10M  | 4    | 0.145 ms | 0.278 ms | **0.52× (moBQL 1.9× faster)** |
| 10M  | 10   | 0.312 ms | 0.590 ms | **0.49× (moBQL 1.9× faster)** |
| 10M  | 50   | 2.567 ms | 4.963 ms | **0.52× (moBQL 1.9× faster)** |

There's a clear crossover at `k`: at **k=1** cuBQL is ~1.2–1.9× faster (same
story as closest-point), but at **k≥4 moBQL wins by ~1.9–2.7×** at every size.
moBQL's `K_MAX_GPU=64` register-resident sorted-array Candidates avoid the
global-memory traffic cuBQL's variable-K kernel pays, and that advantage kicks
in as soon as more than one neighbor is requested. Both sides benefit from
`GPU_TRAVERSAL_STACK=32` (anything larger spills registers to local memory; we
measured 5–15× regressions at stack 64+).

> **Scope limit — `k ≤ 64`.** The GPU kNN kernel holds each query's candidate
> list in a per-thread register array of size `K_MAX_GPU = 64`, which is what
> makes it fast (no global-memory traffic). `k > 64` is therefore **not
> supported** by this kernel — the sweep stops at `k = 50` to stay under the
> ceiling. Larger `k` (hundreds–thousands, e.g. density estimation) would
> require a different algorithm (per-query heap in global/shared memory or a
> block-cooperative kNN); it is out of scope for the current BinaryBVH path.

### moradix vs cub

The standalone radix sort lives in [`external/moradix/`](external/moradix/) — `pixi run bench-moradix` measures it; `pixi run bench-cub-radix` builds and runs the cub reference. See [`external/moradix/README.md`](external/moradix/README.md#performance-vs-cub) for the full table; in summary, moradix is consistently 2.2–3.5× off cub on full-64-bit u64 sort. moBQL's LBVH narrows that gap because (a) `end_bit=30` skips half of moradix's passes (Mortons use 10 bits × 3 axes), and (b) at small N, moradix's Mojo kernel-launch overhead is lower than cub's launch overhead. Closing the remaining LBVH-at-large-N gap requires further moradix work (warp-cooperative onesweep lookback is the next lever).

## Design Notes

**GPU-first.** The top-level `mobql` package exports the GPU API directly. CPU support is a subpackage (`mobql.cpu`), not the default.

**Two `BinaryBVH` types.** They share the name but live in different namespaces:
- `mobql.BinaryBVH` — GPU-resident, holds `DeviceBuffer[F32]` for nodes and points
- `mobql.cpu.BinaryBVH` — CPU/host-resident, holds `UnsafePointer` allocations

**cuBQL wire-format parity.** `BVHNode` admin is `offset:48 | count:16` packed in one `UInt64` (`count == 0` ⇒ inner, `count > 0` ⇒ leaf). Node 1 is a reserved zero sentinel; child pairs always start at even indices (root at 0, first children at 2/3, etc.). Access via `node.offset()` / `node.count()` methods. Max leaf size is 2^16 − 1 = 65535. This matches `cuBQL/bvh.h::BinaryBVH::Node::Admin` exactly so behavior comparisons against cuBQL are apples-to-apples.

**LBVH pipeline (GPU).** The full GPU LBVH builder runs entirely on the GPU: centroid bounds reduction, 64-bit Morton code computation (10 bits per axis, scalar `quantizeScale = (1<<10) / max_extent` shared across axes — matches `cuBQL::Quantizer<float,3>`), 4-bit radix sort over 16 passes (covers all 64 bits, matches `cub::SortPairs(0, 64)`), top-down `findSplit` tree construction, and bottom-up bounding-box refit with atomics. Only a single `UInt32` is downloaded per tree-level iteration to drive the host loop.

**Spatial-median pipeline (GPU).** Mirrors `cuBQL/builder/cuda/sm_builder.h`: alternating `selectSplits`/`updatePrims` passes with atomic centroid-box growth, then a stable radix sort of `PrimState` to group prims by leaf, then `writePrimsAndLeafOffsets` + `writeNodes` + `refit_init` / `refit_run` (the refit uses cuBQL's bit-packed `refitData[n] = parentID<<1 | counter_bit` scheme).

**Stack-based GPU traversal.** Each GPU thread traverses the BVH with two parallel `InlineArray[…, 32]` arrays (idx + dist, 8 bytes per entry) in thread-local registers — no dynamic allocation. Larger stacks spill to local memory and cost 5-15× on query throughput, so 32 is the sweet spot (covers depth-32 BVHs ≈ 4G prims if balanced). On overflow we early-return with the best-so-far result, same fail-soft as cuBQL's `shrinkingRadiusQuery.h:305-308`. The CPU traversal stack is independent and stays at 128.

**Two-loop traversal pattern.** Both CPU and GPU traversal follow `cuBQL/traversal/shrinkingRadiusQuery.h::forEachLeaf`: outer loop advances to the next leaf via an inner descent loop, then processes the leaf via callback, then pops the next stack entry with post-pop cull. Stack entries are `(idx, dist)` so a stale entry can be cheaply skipped if the cull radius shrank since it was pushed.

**`ShrinkingRadiusCallback` trait.** CPU traversal is generic: implement this trait to plug in custom query logic (closest point, kNN, and range are all built on it).

**kNN sorted-array insert.** Both CPU and GPU kNN use `cuBQL::knn::insert_linear`-style sorted ascending arrays of `Candidate{prim_id, sqr_dist}`. GPU stores them per-thread in `InlineArray[UInt32/Float32, 64]` registers, not global memory; results are returned sorted ascending by distance. The host `knn` launcher therefore takes a `result_counts` out-param (number actually found per query, ≤ k).

## License

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

moBQL ports algorithms, the BVH wire format, and traversal patterns from
NVIDIA's [cuBQL](https://github.com/ingowald/cuBQL) (Apache-2.0, © NVIDIA).
The bundled [`external/moradix`](external/moradix) radix sort is Apache-2.0
with LLVM exceptions.
