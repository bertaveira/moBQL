// bench_cub_radix.cu — cub::DeviceRadixSort performance benchmark
// Apples-to-apples comparison with moradix.
//
// Measures cub::DeviceRadixSort::SortKeys (u64) and SortPairs (u64+u32)
// at 10K/100K/1M/10M elements with N_RUNS averaging (after warmup).
// Timing covers the sort kernels only — temp-storage alloc and the input
// fill are outside the timed section.
//
// Build with:  cd benchmarks && make bench_cub_radix
// Run with:    ./bench_cub_radix
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err = (call);                                                   \
    if (err != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s:%d — %s\n",                               \
              __FILE__, __LINE__, cudaGetErrorString(err));                     \
      exit(1);                                                                  \
    }                                                                           \
  } while (0)

// Wang hash → 32-bit pseudo-random
__device__ inline uint32_t wang_hash_u32(uint32_t seed) {
  seed = (seed ^ 61u) ^ (seed >> 16u);
  seed *= 9u;
  seed ^= seed >> 4u;
  seed *= 0x27d4eb2du;
  seed ^= seed >> 15u;
  return seed;
}

__global__ void fill_random_u64(uint64_t *out, uint32_t n, uint32_t seed) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  uint32_t hi = wang_hash_u32(seed + tid * 2 + 0);
  uint32_t lo = wang_hash_u32(seed + tid * 2 + 1);
  out[tid] = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__global__ void fill_iota_u32(uint32_t *out, uint32_t n) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  out[tid] = tid;
}

struct Timer {
  cudaEvent_t start, stop;
  Timer()  { CUDA_CHECK(cudaEventCreate(&start));
             CUDA_CHECK(cudaEventCreate(&stop)); }
  ~Timer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
  void  begin() { CUDA_CHECK(cudaEventRecord(start)); }
  float end_ms() {
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return ms;
  }
};

static int grid(int n, int block = 256) { return (n + block - 1) / block; }

// ── Sort-keys benchmark ─────────────────────────────────────────────────────
static float bench_sort_keys(uint32_t n, int n_runs = 5) {
  uint64_t *d_seed = nullptr, *d_keys_in = nullptr, *d_keys_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_seed,     n * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_keys_in,  n * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_keys_out, n * sizeof(uint64_t)));

  fill_random_u64<<<grid(n), 256>>>(d_seed, n, 42u + n);
  CUDA_CHECK(cudaDeviceSynchronize());

  // Determine cub temp-storage size.
  void  *d_temp = nullptr;
  size_t temp_bytes = 0;
  cub::DeviceRadixSort::SortKeys(
      d_temp, temp_bytes, d_keys_in, d_keys_out, n);
  CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));

  // warmup
  CUDA_CHECK(cudaMemcpy(d_keys_in, d_seed, n * sizeof(uint64_t),
                        cudaMemcpyDeviceToDevice));
  cub::DeviceRadixSort::SortKeys(
      d_temp, temp_bytes, d_keys_in, d_keys_out, n);
  CUDA_CHECK(cudaDeviceSynchronize());

  Timer timer;
  float total_ms = 0.f;
  for (int r = 0; r < n_runs; ++r) {
    CUDA_CHECK(cudaMemcpy(d_keys_in, d_seed, n * sizeof(uint64_t),
                          cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    timer.begin();
    cub::DeviceRadixSort::SortKeys(
        d_temp, temp_bytes, d_keys_in, d_keys_out, n);
    total_ms += timer.end_ms();
  }

  CUDA_CHECK(cudaFree(d_temp));
  CUDA_CHECK(cudaFree(d_keys_out));
  CUDA_CHECK(cudaFree(d_keys_in));
  CUDA_CHECK(cudaFree(d_seed));
  return total_ms / n_runs;
}

// ── Sort-pairs benchmark ────────────────────────────────────────────────────
static float bench_sort_pairs(uint32_t n, int n_runs = 5) {
  uint64_t *d_seed_k = nullptr, *d_keys_in = nullptr, *d_keys_out = nullptr;
  uint32_t *d_seed_v = nullptr, *d_vals_in = nullptr, *d_vals_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_seed_k,   n * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_keys_in,  n * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_keys_out, n * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_seed_v,   n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_vals_in,  n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_vals_out, n * sizeof(uint32_t)));

  fill_random_u64<<<grid(n), 256>>>(d_seed_k, n, 1234u + n);
  fill_iota_u32   <<<grid(n), 256>>>(d_seed_v, n);
  CUDA_CHECK(cudaDeviceSynchronize());

  void  *d_temp = nullptr;
  size_t temp_bytes = 0;
  cub::DeviceRadixSort::SortPairs(
      d_temp, temp_bytes,
      d_keys_in, d_keys_out, d_vals_in, d_vals_out, n);
  CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));

  // warmup
  CUDA_CHECK(cudaMemcpy(d_keys_in, d_seed_k, n * sizeof(uint64_t),
                        cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(d_vals_in, d_seed_v, n * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice));
  cub::DeviceRadixSort::SortPairs(
      d_temp, temp_bytes,
      d_keys_in, d_keys_out, d_vals_in, d_vals_out, n);
  CUDA_CHECK(cudaDeviceSynchronize());

  Timer timer;
  float total_ms = 0.f;
  for (int r = 0; r < n_runs; ++r) {
    CUDA_CHECK(cudaMemcpy(d_keys_in, d_seed_k, n * sizeof(uint64_t),
                          cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_vals_in, d_seed_v, n * sizeof(uint32_t),
                          cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    timer.begin();
    cub::DeviceRadixSort::SortPairs(
        d_temp, temp_bytes,
        d_keys_in, d_keys_out, d_vals_in, d_vals_out, n);
    total_ms += timer.end_ms();
  }

  CUDA_CHECK(cudaFree(d_temp));
  CUDA_CHECK(cudaFree(d_vals_out));
  CUDA_CHECK(cudaFree(d_vals_in));
  CUDA_CHECK(cudaFree(d_seed_v));
  CUDA_CHECK(cudaFree(d_keys_out));
  CUDA_CHECK(cudaFree(d_keys_in));
  CUDA_CHECK(cudaFree(d_seed_k));
  return total_ms / n_runs;
}

int main() {
  printf("================================================================\n");
  printf("cub::DeviceRadixSort Benchmark (reference: moradix comparison)\n");
  printf("================================================================\n");

  const uint32_t sizes[]      = {10000, 100000, 1000000, 10000000};
  const char    *labels[]     = {"10K", "100K", "1M", "10M"};
  const int      n_sizes      = 4;

  printf("\n--- SORT KEYS: u64 keys (full 64 bits) ---\n");
  for (int i = 0; i < n_sizes; ++i) {
    float ms = bench_sort_keys(sizes[i]);
    printf("  %-8s elements: %7.2f ms\n", labels[i], ms);
  }

  printf("\n--- SORT PAIRS: u64 keys + u32 values (full 64 bits) ---\n");
  for (int i = 0; i < n_sizes; ++i) {
    float ms = bench_sort_pairs(sizes[i]);
    printf("  %-8s elements: %7.2f ms\n", labels[i], ms);
  }

  printf("\n================================================================\n");
  printf("Done.\n");
  return 0;
}
