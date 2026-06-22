// validate_cubql.cu — cuBQL correctness reference for moBQL cross-validation.
//
// Generates a deterministic point cloud + query set, builds a cuBQL BVH
// (radixBuilder), answers closest-point and kNN(k=10) queries, and dumps
// BOTH the input data and the results as text so the moBQL side
// (validate_vs_cubql.mojo) can run on identical data and diff the answers.
//
// Output files (in the directory given by argv[1], default ./_val):
//   points.txt        N lines:  "x y z"          (full precision)
//   queries.txt       Q lines:  "x y z"
//   cubql_closest.txt Q lines:  "primID"         (-1 if none found)
//   cubql_knn.txt     Q lines:  "id0 ... id{k-1}" (sorted near→far, -1 padded)
//
// Build:  cd benchmarks && make validate_cubql
#include <cuBQL/bvh.h>
#include <cuBQL/builder/cuda.h>
#include <cuBQL/queries/pointData/findClosest.h>
#include <cuBQL/queries/pointData/knn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <cuda_runtime.h>

using vec3f = cuBQL::vec_t<float, 3>;
using box3f = cuBQL::box_t<float, 3>;
using bvh3f = cuBQL::BinaryBVH<float, 3>;

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err = (call);                                                   \
    if (err != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s:%d — %s\n",                               \
              __FILE__, __LINE__, cudaGetErrorString(err));                     \
      exit(1);                                                                  \
    }                                                                           \
  } while (0)

static const int K = 10;

// Host-side Wang hash → [0,1). Mirrors the device version in bench_cubql.cu so
// the data is reproducible; we also dump the exact coords, so the moBQL side
// never has to replicate this.
static float wang_hash_float(uint32_t seed) {
  seed = (seed ^ 61u) ^ (seed >> 16u);
  seed *= 9u;
  seed ^= seed >> 4u;
  seed *= 0x27d4eb2du;
  seed ^= seed >> 15u;
  return (seed & 0x00ffffffu) * (1.0f / 16777216.0f);
}

static void gen_points(std::vector<vec3f> &pts, uint32_t n, uint32_t seed) {
  pts.resize(n);
  for (uint32_t i = 0; i < n; ++i) {
    pts[i].x = wang_hash_float(seed + i * 3 + 0) * 100.0f;
    pts[i].y = wang_hash_float(seed + i * 3 + 1) * 100.0f;
    pts[i].z = wang_hash_float(seed + i * 3 + 2) * 100.0f;
  }
}

__global__ void make_boxes_kernel(box3f *boxes, const vec3f *pts, uint32_t n) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  boxes[tid].lower = pts[tid];
  boxes[tid].upper = pts[tid];
}

__global__ void query_closest_kernel(
    bvh3f bvh, const vec3f *pts, const vec3f *queries, uint32_t nq, int *out) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= nq) return;
  out[tid] = cuBQL::points::findClosest(bvh, pts, queries[tid], INFINITY);
}

__global__ void query_knn_kernel(
    bvh3f bvh, const vec3f *pts, const vec3f *queries, uint32_t nq, int *out) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= nq) return;
  cuBQL::knn::Candidate cands[K];
  cuBQL::knn::Result r =
      cuBQL::points::findKNN(cands, K, bvh, pts, queries[tid], INFINITY);
  for (int i = 0; i < K; ++i)
    out[tid * K + i] = (i < r.numFound) ? cands[i].primID : -1;
}

static int grid(int n, int block = 256) { return (n + block - 1) / block; }

int main(int argc, char **argv) {
  std::string dir = (argc > 1) ? argv[1] : "_val";
  uint32_t NP = (argc > 2) ? (uint32_t)atoi(argv[2]) : 100000;  // data points
  uint32_t NQ = (argc > 3) ? (uint32_t)atoi(argv[3]) : 10000;   // queries

  printf("cuBQL validation reference: NP=%u NQ=%u k=%d → %s/\n",
         NP, NQ, K, dir.c_str());

  // ── Generate identical data we will also dump ──────────────────────────────
  std::vector<vec3f> h_pts, h_queries;
  gen_points(h_pts, NP, 42u);
  gen_points(h_queries, NQ, 99u);

  vec3f *d_pts = nullptr, *d_queries = nullptr;
  box3f *d_boxes = nullptr;
  CUDA_CHECK(cudaMalloc(&d_pts, NP * sizeof(vec3f)));
  CUDA_CHECK(cudaMalloc(&d_queries, NQ * sizeof(vec3f)));
  CUDA_CHECK(cudaMalloc(&d_boxes, NP * sizeof(box3f)));
  CUDA_CHECK(cudaMemcpy(d_pts, h_pts.data(), NP * sizeof(vec3f),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_queries, h_queries.data(), NQ * sizeof(vec3f),
                        cudaMemcpyHostToDevice));
  make_boxes_kernel<<<grid(NP), 256>>>(d_boxes, d_pts, NP);
  CUDA_CHECK(cudaDeviceSynchronize());

  // ── Build BVH (radixBuilder), makeLeafThreshold=4 to match moBQL ───────────
  cuBQL::DeviceMemoryResource memRes;
  cuBQL::BuildConfig cfg;
  cfg.makeLeafThreshold = 4;
  bvh3f bvh;
  cuBQL::cuda::radixBuilder(bvh, d_boxes, NP, cfg, 0, memRes);
  CUDA_CHECK(cudaDeviceSynchronize());

  // ── Queries ────────────────────────────────────────────────────────────────
  int *d_closest = nullptr, *d_knn = nullptr;
  CUDA_CHECK(cudaMalloc(&d_closest, NQ * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_knn, NQ * K * sizeof(int)));
  query_closest_kernel<<<grid(NQ), 256>>>(bvh, d_pts, d_queries, NQ, d_closest);
  query_knn_kernel<<<grid(NQ), 256>>>(bvh, d_pts, d_queries, NQ, d_knn);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<int> h_closest(NQ), h_knn(NQ * K);
  CUDA_CHECK(cudaMemcpy(h_closest.data(), d_closest, NQ * sizeof(int),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_knn.data(), d_knn, NQ * K * sizeof(int),
                        cudaMemcpyDeviceToHost));

  // ── Dump ────────────────────────────────────────────────────────────────────
  std::string mkdir = "mkdir -p " + dir;
  if (system(mkdir.c_str()) != 0) { fprintf(stderr, "mkdir failed\n"); return 1; }

  auto dump_points = [&](const std::string &path, const std::vector<vec3f> &v) {
    FILE *f = fopen(path.c_str(), "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    for (auto &p : v) fprintf(f, "%.9g %.9g %.9g\n", p.x, p.y, p.z);
    fclose(f);
  };
  dump_points(dir + "/points.txt", h_pts);
  dump_points(dir + "/queries.txt", h_queries);

  {
    FILE *f = fopen((dir + "/cubql_closest.txt").c_str(), "w");
    for (uint32_t i = 0; i < NQ; ++i) fprintf(f, "%d\n", h_closest[i]);
    fclose(f);
  }
  {
    FILE *f = fopen((dir + "/cubql_knn.txt").c_str(), "w");
    for (uint32_t i = 0; i < NQ; ++i) {
      for (int j = 0; j < K; ++j)
        fprintf(f, "%d%c", h_knn[i * K + j], j + 1 < K ? ' ' : '\n');
    }
    fclose(f);
  }

  printf("wrote points.txt, queries.txt, cubql_closest.txt, cubql_knn.txt\n");

  cuBQL::cuda::free(bvh, 0, memRes);
  cudaFree(d_closest); cudaFree(d_knn);
  cudaFree(d_boxes); cudaFree(d_queries); cudaFree(d_pts);
  return 0;
}
