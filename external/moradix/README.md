# moradix

GPU radix sort for [Mojo](https://www.modular.com/mojo). Algorithm port of NVIDIA's [cub](https://github.com/NVIDIA/cccl/tree/main/cub) `DeviceRadixSort`.

## Status

v0. Currently supports `UInt64` keys, with optional `UInt32` parallel value array, on a single NVIDIA GPU. Default code path is a cub-style onesweep / decoupled-lookback implementation with `begin_bit` / `end_bit` support. Signed-int and float keys are on the roadmap (sortable-bit encoding, comptime-dispatched).

## Usage

```mojo
from gpu.host import DeviceContext
from moradix import radix_sort_keys, radix_sort_pairs

fn main() raises:
    var ctx = DeviceContext()
    var n = 1_000_000

    # Key-only sort.
    var keys_a = ctx.enqueue_create_buffer[DType.uint64](n)
    var keys_b = ctx.enqueue_create_buffer[DType.uint64](n)
    # ... fill keys_a ...
    var sorted = radix_sort_keys[DType.uint64](ctx, keys_a^, keys_b^, n)

    # Key + value (e.g. for sort-by-key with a primID payload).
    var ka = ctx.enqueue_create_buffer[DType.uint64](n)
    var kb = ctx.enqueue_create_buffer[DType.uint64](n)
    var va = ctx.enqueue_create_buffer[DType.uint32](n)
    var vb = ctx.enqueue_create_buffer[DType.uint32](n)
    # ... fill ka, va ...
    var (skeys, svals) = radix_sort_pairs[DType.uint64, DType.uint32](
        ctx, ka^, kb^, va^, vb^, n
    )

    # Skip leading/trailing zero bits — e.g. 30-bit Morton codes packed
    # in a u64 only need 8 of moradix's 16 default passes.
    var morton_sorted = radix_sort_keys[DType.uint64](
        ctx, ka^, kb^, n, end_bit=30
    )
```

`begin_bit` and `end_bit` keyword arguments mirror cub's `SortKeys(..., begin_bit, end_bit)` — only passes covering that bit range run. Use them to skip leading/trailing zero bits when you know your keys don't span the full DType.

## Building / running tests

```bash
cd external/moradix
pixi install
pixi run test          # correctness tests
pixi run test-stress   # 5× random trials × 8 size/shape combos = 40 sorts
pixi run bench         # standalone perf benchmark (see Performance below)
```

## Algorithm

LSB-first radix sort, **8-bit radix** per pass (8 passes for a full 64-bit key; fewer when `begin_bit` / `end_bit` narrow the bit range). The default path is **onesweep / decoupled lookback** — cub's SM70+ implementation from [`agent_radix_sort_onesweep.cuh`](https://github.com/NVIDIA/cccl/blob/main/cub/cub/agent/agent_radix_sort_onesweep.cuh) using `RADIX_RANK_MATCH_EARLY_COUNTS_ANY`:

- **Setup (once per sort):** an all-passes histogram kernel reads the input once and tallies per-digit counts for *all* active passes simultaneously (digit counts are permutation-invariant, so one input scan suffices). A separate small kernel then does an exclusive scan within each pass row to produce global digit-start offsets.

- **Per pass:** a single onesweep kernel combines per-block histogram + decoupled-lookback prefix + scatter:
  1. Each block acquires a logical block ID by atomic-incrementing a per-pass queue counter (cub's [`single_pass_scan_operators.cuh::TempStorageInit`](https://github.com/NVIDIA/cccl/blob/main/cub/cub/agent/single_pass_scan_operators.cuh) trick) so lookback predecessors are valid even when the GPU schedules blocks out of order.
  2. Each thread loads `ITEMS_PER_THREAD=12` keys (striped layout). Per-iteration warp ranking uses `_match_any_native`, which calls the `llvm.nvvm.match.any.sync.i32` LLVM intrinsic — a single PTX instruction on sm_70+ (`match.any.sync.b32`). Mojo's stdlib doesn't yet expose `match_any` (only `vote` / `shuffle_*` / `prefix_sum` / `sum`), so we drop down to `llvm_intrinsic` directly using the same pattern as `_vote_nvidia_helper` in the stdlib. A pre-Volta fallback `_match_any[bits]` is kept that emulates the same semantics with `RADIX_BITS` ballots + AND-combines (cub's [`util_ptx.cuh::MatchAny<Bits>`](https://github.com/NVIDIA/cccl/blob/main/cub/cub/util_ptx.cuh) trick).
  3. Per-block digit aggregates are published as `(PARTIAL << 30) | block_count` to a global tile-descriptor table (status:2 | value:30 packed UInt32), via `Atomic.store[ordering=Consistency.RELEASE]` plus a device-wide `threadfence()`.
  4. Lookback walks back over predecessor descriptors via `Atomic.load[ordering=Consistency.ACQUIRE]`, summing `PARTIAL` aggregates until an `INCLUSIVE` entry. The block then publishes its own `(INCLUSIVE << 30) | (predecessor_prefix + block_count)`.
  5. Items are scattered to a shared-memory exchange at their per-block rank; a barrier later, threads re-read the exchange in striped layout and write coalesced to the final global position `digit_start[d] + predecessor_prefix[d] + within_d`.

This drops the kernel-launch count from `6 × num_passes` (per-pass histogram + scan + 3 zero-buffer kernels + scatter) to `5 + num_passes` (one zero + one all-passes histogram + one all-passes scan + N onesweeps).

The legacy multi-pass implementation (`radix_sort_keys_multipass` / `radix_sort_pairs_multipass`) — three separate kernels per pass with a stable shared-mem scatter — is kept as a fallback / debugging aid.

`begin_bit` / `end_bit` mirror cub's `SortKeys(..., begin_bit, end_bit)` and skip passes outside the requested range. Useful when keys don't span the full DType: e.g. moBQL's LBVH passes `end_bit=30` (10-bit-per-axis Morton × 3 axes) to halve the work, and the spatial-median builder passes `begin_bit=32` to skip primID/done bits and sort by nodeID only.

## Performance vs cub

`pixi run bench` measures moradix; on the moBQL parent project, `pixi run bench-cub-radix` builds and runs the cub reference. Both benches measure 5-run averages (after one warmup) of kernel-only time on the same hardware, sorting random `UInt64` keys (and sequential `UInt32` values for pairs). Lower is better.

### `radix_sort_keys` — full 64-bit u64

| N    | moradix | cub     | ratio        |
|-----:|--------:|--------:|:-------------|
| 10K  | 0.15 ms | 0.06 ms | 2.53× off    |
| 100K | 0.18 ms | 0.09 ms | 1.94× off    |
| 1M   | 0.27 ms | 0.11 ms | 2.42× off    |
| 10M  | 1.65 ms | 0.80 ms | **2.07× off** |

### `radix_sort_pairs` — u64 keys + u32 values, full 64-bit

| N    | moradix | cub     | ratio        |
|-----:|--------:|--------:|:-------------|
| 10K  | 0.15 ms | 0.08 ms | 1.93× off    |
| 100K | 0.18 ms | 0.09 ms | 2.04× off    |
| 1M   | 0.35 ms | 0.14 ms | 2.49× off    |
| 10M  | 2.13 ms | 1.40 ms | **1.52× off** |

Caveat: cub's onesweep uses a **warp-cooperative lookback** (`single_pass_scan_operators.cuh::WarpReduceLookback`) where 32 lanes peek at 32 predecessors per cycle and ballot-reduce to find the most-recent `INCLUSIVE`. We ported that pattern (`vote` + `warp_sum` + `count_trailing_zeros`) and benchmarked it against the current 1-thread-per-digit serial walk; on sm_120 it regressed by **29–49% at N=10M** and was a wash at small N. Two factors:

1. The per-cycle warp-op cost (2× `vote` + `warp_sum` + `ctz`) ≈ the atomic-load cost itself, so the 32× theoretical speedup only pays out when the walk is latency-bound. Ours appears to be L2-bandwidth-bound (descriptors are striped by `RADIX_BUCKETS=16`, so each lane's load lands on a different cache line), not latency-bound.
2. With 32-lane batched loads, *any* one lane seeing `INVALID` forces all 32 to retry the whole batch. The serial walk stalls only the affected lane.

The serial path keeps 16 independent walks running in lockstep across warp 0 (one lane per digit). The GPU pipelines those 16 atomic loads per cycle automatically with no warp-reduce overhead, so it's hard for warp-coop to outperform it on this descriptor layout. A `[digit][block]`-major descriptor table would let warp-coop loads coalesce — that's the most likely next experiment for closing the remaining gap, along with profiling to confirm whether scatter ranking or lookback is actually the dominant cost.

When `begin_bit` / `end_bit` halve the active pass count (e.g. moBQL's LBVH at `end_bit=30`), moradix's effective gap to cub narrows correspondingly because both libraries skip the same fraction of passes.

### What we've tried and what's left

Phase 12 (current) is the bundled cub-style refactor: `RADIX_BITS=8` (8 passes instead of 16), `BLOCK_SIZE=256`, `ITEMS_PER_THREAD=8`, integrated rank+counts via `BlockRadixRankMatchEarlyCounts<WARP_MATCH_ANY>` (`s_warp_buf` overlapped as histograms ⊕ offsets, HIGH-leader `atomicAdd` matching cub `block_radix_rank.cuh:1102`). Closed the cub gap on keys 10M from 2.84× → **2.07×** and pairs 10M from 2.13× → **1.52×**. Pairs at 100K is **1.94× off cub**.

The path here was rocky — we tried each piece in isolation and they each individually regressed (the integrated rank costs more per pass at 4-bit; warp-cooperative lookback regressed 29–49%; raw IPT bumps blew up shared mem). It's the *combination* that wins: 8-bit radix halves the pass count, the integrated rank pattern frees the shared mem to fit 8-bit's 256-bucket tables, and Mojo-tuned IPT=8 (vs cub's 23 on sm_120 — we have higher register pressure than NVCC) keeps occupancy up.

We left `cub` at IPT=23 and `cub` itself uses `RADIX_BITS=8`; the only deliberate parameter divergence is our `IPT=8` instead of `23`, justified by Mojo's higher register-spill rate at large IPT (cub itself tunes IPT per `sm_*` policy).

Open future work, in rough order of expected payoff:
- **PTX/SASS diff vs cub on the hot path** — the remaining ~2× gap is most likely codegen (Mojo's compiler vs NVCC). Confirming where the cycles go would let us close it deliberately rather than by sweep.
- **Reduce register pressure at IPT=23** — cub's tuning policy uses 23 for u64 on sm_120; we couldn't follow it because we hit register spills. Identifying what Mojo doesn't fold (and either restructuring the kernel or improving the compiler) would let us approach cub's IPT.
- **`cp.async` for the load** — overlaps global→shared movement with compute. Not yet wired through Mojo's `gpu.memory` cleanly enough to attempt without a stdlib-side change.

## Attribution

Algorithm ported from NVIDIA cub (now part of [CCCL](https://github.com/NVIDIA/cccl)), Apache-2.0 with LLVM exceptions. The Mojo port reimplements the same algorithm using only Mojo stdlib primitives — no cub source code is included verbatim. References to specific cub files appear in the kernel-level comments where the algorithm choices warrant it.

Mojo's `vote()` is the equivalent of CUDA's `__ballot_sync`. Mojo's stdlib doesn't yet expose `__match_any_sync`; we call `llvm.nvvm.match.any.sync.i32` directly via `llvm_intrinsic` in `_match_any_native` (same pattern stdlib uses internally for `_vote_nvidia_helper`). Adding `match_any` as a public stdlib primitive is a candidate ~20 LOC PR to `gpu/primitives/warp.mojo` — would benefit any GPU radix-sort port, not just moradix.

## License

Apache-2.0 with LLVM exceptions, matching cub and the Mojo standard library. See [LICENSE](LICENSE).
