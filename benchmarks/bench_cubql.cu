// bench_cubql.cu — cuBQL performance benchmark
// Apples-to-apples comparison with moBQL benchmarks.
//
// Measures:
//   - radixBuilder  (Morton/LBVH analog) at 10K/100K/1M/10M points
//   - gpuBuilder    (spatial median)      at 10K/100K/1M/10M points
//   - Closest-point query:  1M points, 10K queries
//   - kNN k=10 query:       1M points, 10K queries
//
// Build with:  cd benchmarks && make bench_cubql
// Run with:    ./bench_cubql   (or: pixi run bench-cubql)
//
// Note: CUBQL_GPU_BUILDER_IMPLEMENTATION is passed by the Makefile via -D.
#include <cuBQL/bvh.h>
#include <cuBQL/builder/cuda.h>
#include <cuBQL/queries/pointData/findClosest.h>
#include <cuBQL/queries/pointData/knn.h>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

// ── Type aliases ──────────────────────────────────────────────────────────────
using vec3f = cuBQL::vec_t<float, 3>;
using box3f = cuBQL::box_t<float, 3>;
using bvh3f = cuBQL::BinaryBVH<float, 3>;

// ── CUDA error helper ─────────────────────────────────────────────────────────
#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err = (call);                                                   \
    if (err != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s:%d — %s\n",                               \
              __FILE__, __LINE__, cudaGetErrorString(err));                     \
      exit(1);                                                                  \
    }                                                                           \
  } while (0)

// ── Wang hash RNG (no curand dependency) ─────────────────────────────────────
__device__ inline float wang_hash_float(uint32_t seed) {
  seed = (seed ^ 61u) ^ (seed >> 16u);
  seed *= 9u;
  seed ^= seed >> 4u;
  seed *= 0x27d4eb2du;
  seed ^= seed >> 15u;
  // map to [0, 1)
  return (seed & 0x00ffffffu) * (1.0f / 16777216.0f);
}

// ── Kernels ───────────────────────────────────────────────────────────────────

__global__ void gen_points_kernel(vec3f *pts, uint32_t n, uint32_t seed) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  pts[tid].x = wang_hash_float(seed + tid * 3 + 0) * 100.0f;
  pts[tid].y = wang_hash_float(seed + tid * 3 + 1) * 100.0f;
  pts[tid].z = wang_hash_float(seed + tid * 3 + 2) * 100.0f;
}

__global__ void make_boxes_kernel(box3f *boxes, const vec3f *pts, uint32_t n) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  boxes[tid].lower = pts[tid];
  boxes[tid].upper = pts[tid];
}

__global__ void query_closest_kernel(
    bvh3f bvh, const vec3f *pts, const vec3f *queries, uint32_t nq, int *out)
{
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= nq) return;
  out[tid] = cuBQL::points::findClosest(bvh, pts, queries[tid], INFINITY);
}

template<int K>
__global__ void query_knn_kernel(
    bvh3f bvh, const vec3f *pts, const vec3f *queries, uint32_t nq, int *out)
{
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= nq) return;
  cuBQL::knn::Candidate cands[K];
  cuBQL::knn::Result r =
      cuBQL::points::findKNN(cands, K, bvh, pts, queries[tid], INFINITY);
  // store the nearest prim ID (or -1 if nothing found)
  out[tid] = (r.numFound > 0) ? cands[0].primID : -1;
}

// ── Timing helpers ────────────────────────────────────────────────────────────
struct Timer {
  cudaEvent_t start, stop;
  Timer() {
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
  }
  ~Timer() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
  void begin() { CUDA_CHECK(cudaEventRecord(start)); }
  float end_ms() {
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
  }
};

static int grid(int n, int block = 256) { return (n + block - 1) / block; }

// kNN timing helper: 1 warmup + n_runs timed launches, returns average ms.
template<int K>
static float bench_knn(
    bvh3f bvh, const vec3f *pts, const vec3f *q, uint32_t nq, int *out,
    int n_runs = 5)
{
  query_knn_kernel<K><<<grid(nq), 256>>>(bvh, pts, q, nq, out);  // warmup
  CUDA_CHECK(cudaDeviceSynchronize());
  Timer t;
  float total = 0.f;
  for (int r = 0; r < n_runs; ++r) {
    t.begin();
    query_knn_kernel<K><<<grid(nq), 256>>>(bvh, pts, q, nq, out);
    total += t.end_ms();
  }
  return total / n_runs;
}

// ── Build benchmark helper ────────────────────────────────────────────────────
//   Runs 1 warmup + N_RUNS timed builds, returns average ms.
//   `builder_fn` must have signature: void(bvh3f&, box3f*, uint32_t,
//                                          cuBQL::BuildConfig,
//                                          cudaStream_t, cuBQL::GpuMemoryResource&)
template<typename BuilderFn>
static float bench_build(
    BuilderFn builder_fn,
    uint32_t n,
    const box3f *d_boxes,
    cuBQL::BuildConfig cfg,
    cuBQL::DeviceMemoryResource &memRes,
    int n_runs = 5)
{
  bvh3f bvh;

  // warmup
  builder_fn(bvh, d_boxes, n, cfg, 0, memRes);
  cuBQL::cuda::free(bvh, 0, memRes);
  CUDA_CHECK(cudaDeviceSynchronize());

  Timer timer;
  float total_ms = 0.f;
  for (int r = 0; r < n_runs; ++r) {
    timer.begin();
    builder_fn(bvh, d_boxes, n, cfg, 0, memRes);
    float ms = timer.end_ms();
    cuBQL::cuda::free(bvh, 0, memRes);
    total_ms += ms;
  }
  return total_ms / n_runs;
}

// ── Main ──────────────────────────────────────────────────────────────────────
int main() {
  printf("================================================================\n");
  printf("cuBQL Benchmark (reference: moBQL comparison)\n");
  printf("================================================================\n");

  cuBQL::DeviceMemoryResource memRes;
  cuBQL::BuildConfig cfg;
  cfg.makeLeafThreshold = 4;  // match moBQL max_leaf_size=4

  // ── BUILD benchmarks ──────────────────────────────────────────────────────
  const uint32_t build_sizes[] = {10000, 100000, 1000000, 10000000};
  const char *build_labels[]   = {"10K", "100K", "1M", "10M"};
  const int n_build_sizes = 4;

  // Pre-allocate for the largest size; reuse across runs
  const uint32_t MAX_N = 10000000;
  vec3f  *d_pts  = nullptr;
  box3f  *d_boxes = nullptr;
  CUDA_CHECK(cudaMalloc(&d_pts,   MAX_N * sizeof(vec3f)));
  CUDA_CHECK(cudaMalloc(&d_boxes, MAX_N * sizeof(box3f)));

  // Generate points once at max size; subsets are contiguous prefixes
  gen_points_kernel<<<grid(MAX_N), 256>>>(d_pts, MAX_N, 42u);
  CUDA_CHECK(cudaDeviceSynchronize());
  make_boxes_kernel<<<grid(MAX_N), 256>>>(d_boxes, d_pts, MAX_N);
  CUDA_CHECK(cudaDeviceSynchronize());

  // radixBuilder
  printf("\n--- BUILD: radixBuilder (Morton/LBVH) ---\n");
  for (int i = 0; i < n_build_sizes; ++i) {
    uint32_t n = build_sizes[i];
    float ms = bench_build(
        [](bvh3f &bvh, const box3f *boxes, uint32_t num,
           cuBQL::BuildConfig c, cudaStream_t s,
           cuBQL::GpuMemoryResource &mr)
        { cuBQL::cuda::radixBuilder(bvh, boxes, num, c, s, mr); },
        n, d_boxes, cfg, memRes);
    printf("  %-8s points:  %7.2f ms\n", build_labels[i], ms);
  }

  // gpuBuilder (spatial median)
  printf("\n--- BUILD: gpuBuilder (Spatial Median) ---\n");
  for (int i = 0; i < n_build_sizes; ++i) {
    uint32_t n = build_sizes[i];
    float ms = bench_build(
        [](bvh3f &bvh, const box3f *boxes, uint32_t num,
           cuBQL::BuildConfig c, cudaStream_t s,
           cuBQL::GpuMemoryResource &mr)
        { cuBQL::gpuBuilder(bvh, boxes, num, c, s, mr); },
        n, d_boxes, cfg, memRes);
    printf("  %-8s points:  %7.2f ms\n", build_labels[i], ms);
  }

  // ── QUERY benchmarks ──────────────────────────────────────────────────────
  const uint32_t NP = 1000000;  // 1M data points
  const uint32_t NQ = 10000;    // 10K queries

  // Build BVH over first NP points
  bvh3f bvh_q;
  cuBQL::cuda::radixBuilder(bvh_q, d_boxes, NP, cfg, 0, memRes);

  // Generate query points
  vec3f *d_queries = nullptr;
  CUDA_CHECK(cudaMalloc(&d_queries, NQ * sizeof(vec3f)));
  gen_points_kernel<<<grid(NQ), 256>>>(d_queries, NQ, 99u);
  CUDA_CHECK(cudaDeviceSynchronize());

  int *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, NQ * sizeof(int)));

  const int N_QRUNS = 5;
  Timer timer;

  // closest-point
  // warmup
  query_closest_kernel<<<grid(NQ), 256>>>(bvh_q, d_pts, d_queries, NQ, d_out);
  CUDA_CHECK(cudaDeviceSynchronize());

  float cp_total = 0.f;
  for (int r = 0; r < N_QRUNS; ++r) {
    timer.begin();
    query_closest_kernel<<<grid(NQ), 256>>>(bvh_q, d_pts, d_queries, NQ, d_out);
    cp_total += timer.end_ms();
  }
  float cp_ms = cp_total / N_QRUNS;

  printf("\n--- QUERIES: %uK points, %uK queries ---\n", NP/1000, NQ/1000);
  printf("  Closest Point:  %7.2f ms  (%.0f k q/s)\n",
         cp_ms,  (float)NQ / cp_ms);

  // ── kNN sweep: k in {1,4,10,50} × N in {100K,1M,10M} ───────────────────────
  const uint32_t sweep_sizes[]  = {100000, 1000000, 10000000};
  const char    *sweep_labels[] = {"100K", "1M", "10M"};
  const int n_sweep = 3;

  printf("\n--- kNN SWEEP: %uK queries, avg ms (k along columns) ---\n", NQ/1000);
  printf("  %-8s %9s %9s %9s %9s\n", "N", "k=1", "k=4", "k=10", "k=50");
  for (int i = 0; i < n_sweep; ++i) {
    uint32_t n = sweep_sizes[i];
    bvh3f bvh_s;
    cuBQL::cuda::radixBuilder(bvh_s, d_boxes, n, cfg, 0, memRes);
    CUDA_CHECK(cudaDeviceSynchronize());
    float t1  = bench_knn<1 >(bvh_s, d_pts, d_queries, NQ, d_out, N_QRUNS);
    float t4  = bench_knn<4 >(bvh_s, d_pts, d_queries, NQ, d_out, N_QRUNS);
    float t10 = bench_knn<10>(bvh_s, d_pts, d_queries, NQ, d_out, N_QRUNS);
    float t50 = bench_knn<50>(bvh_s, d_pts, d_queries, NQ, d_out, N_QRUNS);
    printf("  %-8s %9.3f %9.3f %9.3f %9.3f\n",
           sweep_labels[i], t1, t4, t10, t50);
    cuBQL::cuda::free(bvh_s, 0, memRes);
  }

  // ── Cleanup ───────────────────────────────────────────────────────────────
  cuBQL::cuda::free(bvh_q, 0, memRes);
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_queries));
  CUDA_CHECK(cudaFree(d_boxes));
  CUDA_CHECK(cudaFree(d_pts));

  printf("\n================================================================\n");
  printf("Done.\n");
  return 0;
}
