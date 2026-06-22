"""moBQL correctness cross-validation against cuBQL.

Reads the identical point cloud + query set produced by `validate_cubql.cu`,
builds a moBQL LBVH over the same points, answers the same closest-point and
kNN(k=10) queries, and diffs moBQL's answers against cuBQL's.

Comparison is **distance-based**, not ID-based: two libraries may legitimately
return different primitive IDs when several points are equidistant from a
query. A result is "correct" when the distance moBQL achieves matches the
distance cuBQL achieves (within a small relative tolerance). Exact-ID agreement
is reported separately as a stricter secondary metric.

Run via:  pixi run validate   (builds + runs the cuBQL side first)
Or:       mojo run -I src -I external/moradix/src benchmarks/validate_vs_cubql.mojo [dir]
          (expects validate_cubql to have populated `dir`, default `benchmarks/_val`)
"""

from std.sys import argv
from std.memory import UnsafePointer, alloc
from std.gpu.host import DeviceContext

from mobql.vec3 import Vec3
from mobql.builders.config import BuildConfig
from mobql.builders.lbvh import build_lbvh
from mobql.queries.kernels import closest_point, knn


comptime F32 = DType.float32
comptime K = 10


def _read_file(path: String) raises -> String:
    var s: String
    with open(path, "r") as f:
        s = f.read()
    return s


def _read_points(
    path: String, mut n: Int
) raises -> UnsafePointer[Vec3[F32], MutAnyOrigin]:
    """Parse a `points.txt`/`queries.txt` file (one "x y z" per line).

    Writes the row count to `n` and returns a heap array of that many points.
    """
    var text = _read_file(path)
    var lines = text.split("\n")
    # Last line may be empty (trailing newline).
    n = len(lines)
    while n > 0 and len(lines[n - 1].strip()) == 0:
        n -= 1
    var pts = alloc[Vec3[F32]](n)
    for i in range(n):
        var parts = lines[i].split(" ")
        pts[i] = Vec3[F32](
            Float32(Float64(parts[0])),
            Float32(Float64(parts[1])),
            Float32(Float64(parts[2])),
        )
    return pts


def _read_ints_per_line(path: String, per_line: Int) raises -> List[Int]:
    """Flatten a file of whitespace-separated ints into one list."""
    var text = _read_file(path)
    var lines = text.split("\n")
    var out = List[Int]()
    for li in range(len(lines)):
        var line = lines[li].strip()
        if len(line) == 0:
            continue
        var parts = line.split(" ")
        for p in range(len(parts)):
            if len(parts[p]) > 0:
                out.append(Int(parts[p]))
    return out^


def _sqdist(
    pts: UnsafePointer[Vec3[F32], MutAnyOrigin], i: Int, q: Vec3[F32]
) -> Float64:
    var dx = Float64(pts[i].x()) - Float64(q.x())
    var dy = Float64(pts[i].y()) - Float64(q.y())
    var dz = Float64(pts[i].z()) - Float64(q.z())
    return dx * dx + dy * dy + dz * dz


def _close(a: Float64, b: Float64) -> Bool:
    var hi = a if a > b else b
    return abs(a - b) <= 1e-4 * hi + 1e-4


def main() raises:
    var args = argv()
    var dir = String("benchmarks/_val")
    if len(args) > 1:
        dir = String(args[1])

    print("=" * 64)
    print("moBQL vs cuBQL — correctness cross-validation")
    print("=" * 64)
    print("data dir:", dir)

    var np = 0
    var points = _read_points(dir + "/points.txt", np)
    var nq = 0
    var queries = _read_points(dir + "/queries.txt", nq)
    print("points:", np, " queries:", nq)

    var ctx = DeviceContext()
    var cfg = BuildConfig(max_leaf_size=4)
    var bvh = build_lbvh(ctx, points, np, cfg)

    # ── Closest point ──────────────────────────────────────────────────────────
    var cp_ids = alloc[UInt32](nq)
    var cp_dists = alloc[Float32](nq)
    closest_point(ctx, bvh, queries, nq, cp_ids, cp_dists)

    var cub_closest = _read_ints_per_line(dir + "/cubql_closest.txt", 1)

    var cp_exact = 0
    var cp_dist_ok = 0
    var cp_bad = 0
    for i in range(nq):
        var m_id = Int(cp_ids[i])
        var c_id = cub_closest[i]
        if m_id == c_id:
            cp_exact += 1
            cp_dist_ok += 1
            continue
        # Different ID — check whether the achieved distances tie.
        var m_d = _sqdist(points, m_id, queries[i])
        var c_d = 1e300
        if c_id >= 0:
            c_d = _sqdist(points, c_id, queries[i])
        if _close(m_d, c_d):
            cp_dist_ok += 1
        else:
            cp_bad += 1
            if cp_bad <= 5:
                print(
                    "  [closest mismatch] q", i, " moBQL id", m_id,
                    "d2", m_d, " | cuBQL id", c_id, "d2", c_d,
                )

    print("\n--- Closest point (", nq, "queries ) ---")
    print("  exact ID match :", cp_exact, "/", nq)
    print("  distance match :", cp_dist_ok, "/", nq, " (ties allowed)")
    print("  real mismatches:", cp_bad)

    # ── kNN k=10 ─────────────────────────────────────────────────────────────
    var knn_ids = alloc[UInt32](nq * K)
    var knn_dists = alloc[Float32](nq * K)
    var knn_counts = alloc[UInt32](nq)
    knn(ctx, bvh, queries, nq, K, knn_ids, knn_dists, knn_counts)

    var cub_knn = _read_ints_per_line(dir + "/cubql_knn.txt", K)

    var knn_query_ok = 0  # all K distances tie
    var knn_pos_ok = 0  # per-(query,rank) distance ties
    var knn_pos_total = 0
    var knn_bad_q = 0
    for i in range(nq):
        var all_ok = True
        for j in range(K):
            var c_id = cub_knn[i * K + j]
            # moBQL squared distance at this rank (already sorted ascending).
            var m_d = Float64(knn_dists[i * K + j])
            var c_d = 1e300
            if c_id >= 0:
                c_d = _sqdist(points, c_id, queries[i])
            knn_pos_total += 1
            if _close(m_d, c_d):
                knn_pos_ok += 1
            else:
                all_ok = False
        if all_ok:
            knn_query_ok += 1
        else:
            knn_bad_q += 1
            if knn_bad_q <= 5:
                print(
                    "  [knn mismatch] q", i,
                    " moBQL d2[0..2]", Float64(knn_dists[i * K + 0]),
                    Float64(knn_dists[i * K + 1]),
                    Float64(knn_dists[i * K + 2]),
                )

    print("\n--- kNN k=", K, " (", nq, "queries ) ---")
    print("  fully-matching queries:", knn_query_ok, "/", nq)
    print("  per-rank distance match:", knn_pos_ok, "/", knn_pos_total)
    print("  mismatching queries    :", knn_bad_q)

    var cp_pass = cp_bad == 0
    var knn_pass = knn_bad_q == 0
    print("\n" + "=" * 64)
    if cp_pass and knn_pass:
        print("RESULT: PASS — moBQL matches cuBQL on all queries (dist-based)")
    else:
        print("RESULT: FAIL — see mismatches above")
    print("=" * 64)

    points.free()
    queries.free()
    _ = bvh^
