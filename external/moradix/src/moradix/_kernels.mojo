# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Bernardo Taveira. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Algorithm port of NVIDIA cub `DeviceRadixSort`. cub is also under
# Apache-2.0 with LLVM exceptions:
# https://github.com/NVIDIA/cccl/blob/main/cub/cub
# ===----------------------------------------------------------------------=== #
"""GPU kernels for moradix radix sort.

LSB-first 8-bit radix per pass (8 passes for a 64-bit key) — onesweep with
decoupled lookback, matching cub's `RADIX_RANK_MATCH_EARLY_COUNTS_ANY`
tuning policy for u64 sort on sm_120-class hardware. Per pass:

1. `_radix_global_histogram_passes_kernel` (one launch covers all 8 passes
   in a single input scan — histograms are permutation-invariant).
2. `_radix_global_scan_passes_kernel` (per-pass exclusive scan over the
   256 digit counts to give global digit-start offsets).
3. `_radix_onesweep_keys_kernel` / `_radix_onesweep_pairs_u32_kernel`
   (per-pass: cub-style integrated rank+counts, decoupled lookback,
   shared-mem exchange + global scatter).

The onesweep agent matches cub's `BlockRadixRankMatchEarlyCounts` —
`ComputeHistogramsWarp` (per-warp digit histograms via shared atomicAdd),
`ComputeOffsetsWarpUpsweep`, block-wide exclusive scan over 256 bins,
`ComputeOffsetsWarpDownsweep`, then `ComputeRanksItem` (per-item
match_any + warp-leader atomicAdd + shfl).
"""

from gpu import thread_idx, block_idx, block_dim
from gpu.sync import barrier
from gpu.primitives.warp import (
    prefix_sum as warp_prefix_sum,
    shuffle_idx as warp_shuffle_idx,
    vote,
)
from gpu.intrinsics import threadfence
from gpu.memory import AddressSpace
from sys.intrinsics import llvm_intrinsic
from memory import UnsafePointer, stack_allocation
from os.atomic import Atomic, Consistency
from bit import pop_count, count_leading_zeros
from collections import InlineArray


alias U32 = DType.uint32
alias U64 = DType.uint64

# Phase 12 — bundled refactor matching cub's onesweep tuning policy for
# u64 sort on sm_120-class hardware (`tuning_radix_sort.cuh`):
#   BLOCK_THREADS = 256, ITEMS_PER_THREAD = 21, ONESWEEP_RADIX_BITS = 8,
#   RANK_ALGORITHM = RADIX_RANK_MATCH_EARLY_COUNTS_ANY.
# The three changes are interlocked: 8-bit radix needs 256 buckets per
# pass, which won't fit in shared memory under our previous 3D
# `s_iter_per_warp_counts[IPT][N_WARPS][R]` scheme; dropping that to a
# 2D `s_warp_buf[N_WARPS][R]` (cub's pattern) frees enough shared
# mem to hold the 256-bucket histograms AND push IPT to 21 (5×). 8 passes
# of 8 bits replace 16 passes of 4 bits.
alias BLOCK_SIZE: Int = 256
alias RADIX_BITS: Int = 8
alias RADIX_BUCKETS: Int = 1 << RADIX_BITS  # 256
alias ITEMS_PER_THREAD: Int = 8
alias TILE_SIZE: Int = BLOCK_SIZE * ITEMS_PER_THREAD

alias SCAN_BLOCK_SIZE: Int = 256
alias SCAN_WARPS: Int = 8
alias N_WARPS_PER_BLOCK: Int = BLOCK_SIZE // 32  # 8

# Number of 8-bit radix passes for a 64-bit key.
alias NUM_PASSES_U64: Int = (64 + RADIX_BITS - 1) // RADIX_BITS

# Decoupled-lookback tile descriptor: status:2 | value:30 packed UInt32.
# Mirrors cub `single_pass_scan_operators.cuh` (status bits in the high two,
# 30-bit value).
alias _DESC_INVALID:   UInt32 = 0
alias _DESC_PARTIAL:   UInt32 = 1
alias _DESC_INCLUSIVE: UInt32 = 2
alias _DESC_VALUE_MASK: UInt32 = (UInt32(1) << UInt32(30)) - UInt32(1)


# ── match_any helpers ──


fn _match_any[bits: Int](label: UInt32, in_bounds: Bool) -> UInt32:
    """Emulate `__match_any_sync(FULL_MASK, label)` for `bits`-bit labels.

    Returns a 32-bit mask of warp lanes whose `label` bit-pattern equals the
    caller's. Out-of-bounds lanes (`not in_bounds`) never appear in any
    in-bounds lane's match mask, and their own returned mask is zero.

    Algorithm: AND together one ballot per bit. For each bit position `b`:
    let `set_b = ballot(label.bit[b] == 1)`. Lanes with `label.bit[b] == 1`
    must AND in `set_b`; lanes with `label.bit[b] == 0` AND in `~set_b`.
    After `bits` iterations the running mask isolates exactly the lanes
    whose entire `bits`-wide label matches mine. O(bits) ballots vs the
    O(2^bits) per-digit ballot loop.

    This is the pre-Volta fallback. On sm_70+ we use `_match_any_native`
    which is a single PTX instruction.

    Reference: `cub/util_ptx.cuh::MatchAny<Bits>`.
    """
    var match_mask = vote[U32](in_bounds)
    @parameter
    for b in range(bits):
        var my_bit_set = (
            ((label >> UInt32(b)) & UInt32(1)) == UInt32(1)
        )
        var bit_set_mask = vote[U32](my_bit_set and in_bounds)
        if my_bit_set:
            match_mask &= bit_set_mask
        else:
            match_mask &= ~bit_set_mask
    return match_mask


@always_inline
fn _match_any_native(label: UInt32, in_bounds: Bool) -> UInt32:
    """Single-instruction `__match_any_sync(FULL_MASK, label)` via
    `match.any.sync.b32` (sm_70+). Returns a 32-bit mask of warp lanes
    whose 32-bit `label` bit-pattern equals the caller's, with OOB lanes
    masked out.

    Mojo's stdlib doesn't yet expose `match_any` (only `vote`,
    `shuffle_*`, `prefix_sum`, `sum`, etc.), so we drop down to the
    `llvm.nvvm.match.any.sync.i32` LLVM intrinsic directly. Same pattern
    as `_vote_nvidia_helper` in `gpu/primitives/warp.mojo:1384`.

    Out-of-bounds lanes' input `label` may be garbage (e.g. read-past-
    end key). We can't suppress their participation in the intrinsic
    (all lanes must enter for sync correctness), but we AND with
    `vote(in_bounds)` so OOB lanes never appear in any in-bounds peer
    mask. OOB lanes' own returned mask is unspecified — callers gate on
    `in_bounds` before reading it.
    """
    var raw = llvm_intrinsic[
        "llvm.nvvm.match.any.sync.i32",
        UInt32,
        UInt32,
        UInt32,
        has_side_effect=False,
    ](UInt32(0xFFFFFFFF), label)
    return raw & vote[U32](in_bounds)


fn _radix_zero_u32_kernel(
    buf: UnsafePointer[UInt32, MutAnyOrigin],
    n: Int,
):
    """Set `buf[0..n)` to 0. Used to reset the descriptor table + queue
    counter between passes."""
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var idx = bid * Int(block_dim.x) + tid
    if idx < n:
        buf[idx] = UInt32(0)


fn _radix_global_histogram_kernel(
    keys: UnsafePointer[UInt64, MutAnyOrigin],
    d_global_hist: UnsafePointer[UInt32, MutAnyOrigin],
    num_elements: Int,
    shift: Int,
):
    """Tally global digit counts for one pass into `d_global_hist[R]`.

    Each block computes its tile histogram in shared memory, then atomically
    folds it into the global counter. `d_global_hist` must be zeroed by the
    host before launch (one per pass since the per-pass digit distribution
    differs).
    """
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var tile_base = bid * TILE_SIZE

    var s_hist = stack_allocation[
        RADIX_BUCKETS, Scalar[U32], address_space=AddressSpace.SHARED
    ]()
    if tid < RADIX_BUCKETS:
        s_hist[tid] = UInt32(0)
    barrier()

    @parameter
    for i in range(ITEMS_PER_THREAD):
        var gid = tile_base + i * BLOCK_SIZE + tid
        if gid < num_elements:
            var key = keys[gid]
            var digit = Int(
                (key >> UInt64(shift)) & UInt64(RADIX_BUCKETS - 1)
            )
            var sptr = (
                s_hist + digit
            ).address_space_cast[AddressSpace.GENERIC]()
            _ = sptr.bitcast[Atomic[U32]]()[].fetch_add(UInt32(1))
    barrier()

    if tid < RADIX_BUCKETS and s_hist[tid] != UInt32(0):
        var gptr = (d_global_hist + tid).bitcast[Atomic[U32]]()
        _ = gptr[].fetch_add(s_hist[tid])


fn _radix_global_scan_kernel(
    d_global_hist: UnsafePointer[UInt32, MutAnyOrigin],
):
    """In-place exclusive prefix scan over `d_global_hist[R]`. After this
    runs, `d_global_hist[d]` is the global output offset where digit d
    starts. Single block, single thread; runtime loop so the unroll doesn't
    explode at RADIX_BUCKETS=256.
    """
    if Int(thread_idx.x) == 0:
        var prev = UInt32(0)
        for d in range(RADIX_BUCKETS):
            var c = d_global_hist[d]
            d_global_hist[d] = prev
            prev += c


# ── All-passes precomputation (cub-style) ────────────────────────────────
# A single global-histogram kernel computes counts for all NUM_PASSES_U64
# passes from one input scan, then an all-passes scan kernel exclusive-
# scans each pass row independently. Per-pass onesweep then needs only its
# slice of digit offsets. This drops the kernel-launch count from
# 6 × NUM_PASSES_U64 (= 96) to 2 + NUM_PASSES_U64 (= 18).
#
# Histograms are permutation-invariant — pass `p`'s digit counts depend
# only on the multi-set of keys, not their order — so reading the original
# input once is sufficient.


fn _radix_global_histogram_passes_kernel(
    keys: UnsafePointer[UInt64, MutAnyOrigin],
    d_global_hist: UnsafePointer[UInt32, MutAnyOrigin],
    num_elements: Int,
    pass_first: Int,
    num_passes: Int,
):
    """Tally per-digit counts for `num_passes` consecutive passes starting
    at logical pass index `pass_first`. Output layout:
    `d_global_hist[pidx * R + d]` for `pidx in [0, num_passes)` — caller is
    responsible for the per-pass slice.

    Pass `pass_first + pidx` extracts bits
    `[(pass_first + pidx) * RADIX_BITS, (pass_first + pidx + 1) * RADIX_BITS)`.

    Caller must size `d_global_hist >= num_passes * RADIX_BUCKETS` and zero
    it before launch. Histograms are permutation-invariant — one input scan
    is enough for any consecutive subset of passes.
    """
    var tid = Int(thread_idx.x)
    var bid = Int(block_idx.x)
    var tile_base = bid * TILE_SIZE

    # Shared mem sized for max pass count; only the first num_passes * R
    # entries are accessed when num_passes < NUM_PASSES_U64.
    alias _MAX_BUCKETS: Int = NUM_PASSES_U64 * RADIX_BUCKETS
    var s_hist = stack_allocation[
        _MAX_BUCKETS, Scalar[U32], address_space=AddressSpace.SHARED
    ]()

    var active_buckets = num_passes * RADIX_BUCKETS

    @parameter
    for i in range((_MAX_BUCKETS + BLOCK_SIZE - 1) // BLOCK_SIZE):
        var idx = tid + i * BLOCK_SIZE
        if idx < active_buckets:
            s_hist[idx] = UInt32(0)
    barrier()

    @parameter
    for it in range(ITEMS_PER_THREAD):
        var gid = tile_base + it * BLOCK_SIZE + tid
        if gid < num_elements:
            var key = keys[gid]
            for pidx in range(num_passes):
                var shift = (pass_first + pidx) * RADIX_BITS
                var digit = Int(
                    (key >> UInt64(shift)) & UInt64(RADIX_BUCKETS - 1)
                )
                var sptr = (
                    s_hist + pidx * RADIX_BUCKETS + digit
                ).address_space_cast[AddressSpace.GENERIC]()
                _ = sptr.bitcast[Atomic[U32]]()[].fetch_add(UInt32(1))
    barrier()

    @parameter
    for i in range((_MAX_BUCKETS + BLOCK_SIZE - 1) // BLOCK_SIZE):
        var idx = tid + i * BLOCK_SIZE
        if idx < active_buckets and s_hist[idx] != UInt32(0):
            var gptr = (d_global_hist + idx).bitcast[Atomic[U32]]()
            _ = gptr[].fetch_add(s_hist[idx])


fn _radix_global_scan_passes_kernel(
    d_global_hist: UnsafePointer[UInt32, MutAnyOrigin],
):
    """In-place exclusive scan within each pass-row of `d_global_hist`.

    Launched as `grid_dim=num_passes, block_dim=32` — block `p` scans its
    row of `RADIX_BUCKETS` entries. Single-thread sequential scan;
    runtime loop (not `@parameter for`) so RADIX_BUCKETS=256 doesn't blow
    up unrolled PTX size.
    """
    if Int(thread_idx.x) == 0:
        var p = Int(block_idx.x)
        var base = p * RADIX_BUCKETS
        var prev = UInt32(0)
        for d in range(RADIX_BUCKETS):
            var c = d_global_hist[base + d]
            d_global_hist[base + d] = prev
            prev += c


@always_inline
fn _onesweep_lookback_serial(
    d_descriptors: UnsafePointer[UInt32, MutAnyOrigin],
    bid: Int,
    digit: Int,
) -> UInt32:
    """One-thread-per-digit serial lookback. With BLOCK_SIZE == RADIX_BUCKETS
    == 256, all 256 threads each walk one digit's chain — the GPU pipelines
    these atomic loads in lockstep (within each warp) without warp-reduce
    overhead, and a stalled lane doesn't force its 31 peers to re-load."""
    var prefix = UInt32(0)
    var look = bid - 1
    while look >= 0:
        var dptr = d_descriptors + look * RADIX_BUCKETS + digit
        var desc = Atomic[U32].load[ordering=Consistency.ACQUIRE](dptr)
        var status = desc >> UInt32(30)
        var value = desc & _DESC_VALUE_MASK
        if status == _DESC_INCLUSIVE:
            prefix += value
            break
        elif status == _DESC_PARTIAL:
            prefix += value
            look -= 1
    return prefix


# NOTE — we tried a warp-cooperative lookback (32 lanes peek at 32
# predecessors per cycle, ballot-reduce to find the first INCLUSIVE)
# matching cub's `WarpReduceLookback`. On this hardware (sm_120) it was a
# 29–49% regression at N=10M, while small-N was a wash. Best guesses why:
#   (a) the per-cycle warp-op cost (2× `vote` + `warp_sum` + `ctz`) ≈
#       30 cycles on top of the atomic load, vs ~30 cycles for the serial
#       atomic-load path — so the 32× theoretical chain-length speedup
#       only shows up if the walk is truly latency-bound, but ours is
#       L2-bandwidth-bound (descriptors are strided by RADIX_BUCKETS=16).
#   (b) any one lane seeing INVALID forces all 32 to retry; the serial
#       version stalls only the affected thread.
# The serial path keeps 16 lookbacks running in lockstep across warp 0
# (one lane per digit). The GPU pipelines those 16 atomic loads per cycle
# automatically, with no warp-reduce overhead — that's the win we'd need
# warp-coop to match before it can pay back its overhead.

# History: we initially shipped 4-bit radix + leader-write + cross-(iter,
# warp) scan ranking (the "v1" path). When isolated, swapping to cub's
# `RADIX_RANK_MATCH_EARLY_COUNTS_ANY` at the same RADIX_BITS=4 regressed
# 23% at 10M because the per-item shared-mem `atomicAdd` + `shfl` cost
# more than v1's leader-write+scan saved per pass. Phase 12 is the
# bundle: dropping the IPT axis from histograms unlocks RADIX_BITS=8
# (256 buckets, 8 passes instead of 16) and IPT=21, so the per-pass cost
# is amortized across half as many passes and 5× larger tiles. That's
# the structural change that makes the cub-style rank pay back its cost.


# ── Onesweep keys-only kernel (Phase 12, cub-style integrated rank+counts) ──


fn _radix_onesweep_keys_kernel(
    keys_in: UnsafePointer[UInt64, MutAnyOrigin],
    keys_out: UnsafePointer[UInt64, MutAnyOrigin],
    d_global_hist: UnsafePointer[UInt32, MutAnyOrigin],
    d_descriptors: UnsafePointer[UInt32, MutAnyOrigin],
    d_queue: UnsafePointer[UInt32, MutAnyOrigin],
    num_elements: Int,
    shift: Int,
):
    """Onesweep keys-only — port of cub `agent_radix_sort_onesweep.cuh`
    `Process()` with `RADIX_RANK_MATCH_EARLY_COUNTS_ANY`. Each block:

      1. Acquire a logical block id via the queue counter.
      2. Warp-strided load of `BLOCK_SIZE * IPT` keys into per-thread
         registers + extract the active 8-bit digit.
      3. ComputeHistogramsWarp: every in-bounds item shared-mem-atomic-adds
         to `s_warp_buf[my_warp][digit]`. After this pass,
         `s_warp_buf[w][d]` is warp w's count of digit d across the
         tile.
      4. ComputeOffsetsWarpUpsweep: thread `tid` (BINS_PER_THREAD == 1)
         sums `s_warp_buf[*][tid]` across warps to get the block
         count `bins`, replacing `s_warp_buf[w][tid]` with the per-
         warp exclusive prefix.
      5. Publish PARTIAL — `(_DESC_PARTIAL << 30) | bins[d]` — early so
         successor blocks can begin lookback.
      6. Block-wide exclusive scan over `bins` (256 elements) using a
         warp prefix-sum + cross-warp-totals scan → `s_block_digit_prefix[d]`,
         the in-block-rank-space offset where digit d starts.
      7. ComputeOffsetsWarpDownsweep: fold `s_block_digit_prefix[d]` into
         every `s_warp_buf[w][d]`.
      8. ComputeRanksItem: for each item, `match_any` → leader-only
         `atomicAdd(s_warp_buf[my_warp][digit], popc_total)` → shfl
         the pre-add value to all peers → rank = pre-add + popc - 1.
      9. Scatter into `s_keys_out[rank] = key`.
     10. Lookback: walk back over predecessor descriptors to derive
         `predecessor_prefix[d]`. Publish INCLUSIVE. Update
         `s_global_off[d] = d_global_hist[d] + predecessor_prefix[d]
                               - s_block_digit_prefix[d]`.
     11. Striped read from `s_keys_out` + global write at
         `s_global_off[digit(key)] + striped_idx`.

    All-passes precomputation (one input scan + per-pass exclusive scan)
    has already populated `d_global_hist` with the digit-start offsets.
    Caller is responsible for zeroing `d_descriptors` (8 * num_blocks * R
    UInt32 entries) and `d_queue` (1 UInt32 per pass) before each pass.
    """
    var tid = Int(thread_idx.x)
    var lane = tid & 31
    var warp = tid >> 5
    var lane_le_mask = (UInt32(1) << UInt32(lane + 1)) - UInt32(1)

    # Acquire logical block id in launch order. Keeps lookback predecessors
    # valid even when the GPU schedules blocks out of physical-bid order.
    # cub's `single_pass_scan_operators.cuh::TempStorageInit` trick.
    var s_bid_storage = stack_allocation[
        1, Scalar[U32], address_space=AddressSpace.SHARED
    ]()
    if tid == 0:
        var qptr = d_queue.bitcast[Atomic[U32]]()
        s_bid_storage[0] = qptr[].fetch_add(UInt32(1))
    barrier()
    var bid = Int(s_bid_storage[0])

    # Warp-strided tile base: each warp owns a contiguous range of
    # 32 * ITEMS_PER_THREAD = 672 input positions.
    var warp_tile_base = (
        bid * TILE_SIZE + warp * 32 * ITEMS_PER_THREAD
    )

    # Shared memory. `s_warp_buf` is the cub-style union — used as
    # `warp_histograms[N_WARPS][R]` during phase B, then in-place
    # repurposed as `warp_offsets[N_WARPS][R]` from phase C onwards
    # (cub `block_radix_rank.cuh:924-928`).
    var s_warp_buf = stack_allocation[
        N_WARPS_PER_BLOCK * RADIX_BUCKETS,
        Scalar[U32], address_space=AddressSpace.SHARED,
    ]()
    var s_block_digit_prefix = stack_allocation[
        RADIX_BUCKETS, Scalar[U32], address_space=AddressSpace.SHARED
    ]()
    var s_global_off = stack_allocation[
        RADIX_BUCKETS, Scalar[U32], address_space=AddressSpace.SHARED
    ]()
    var s_warp_totals = stack_allocation[
        N_WARPS_PER_BLOCK, Scalar[U32], address_space=AddressSpace.SHARED
    ]()
    var s_keys_out = stack_allocation[
        TILE_SIZE, Scalar[U64], address_space=AddressSpace.SHARED
    ]()

    # tid maps directly to bin (BLOCK_SIZE == RADIX_BUCKETS == 256).
    var bin = tid

    # Init global-offset cache.
    s_global_off[bin] = d_global_hist[bin]

    # Zero per-warp histogram rows: 8 warps × 256 bins = 2048 slots. Each
    # thread zeros its column of the table.
    @parameter
    for w in range(N_WARPS_PER_BLOCK):
        s_warp_buf[w * RADIX_BUCKETS + bin] = UInt32(0)
    barrier()

    var local_keys = InlineArray[UInt64, ITEMS_PER_THREAD](fill=UInt64(0))
    var local_digits = InlineArray[UInt32, ITEMS_PER_THREAD](fill=UInt32(0))
    var local_in_bounds = InlineArray[Bool, ITEMS_PER_THREAD](fill=False)

    # Phase A: warp-strided load.
    @parameter
    for i in range(ITEMS_PER_THREAD):
        var gid = warp_tile_base + i * 32 + lane
        var in_bounds = gid < num_elements
        var key = UInt64(0)
        var digit: Int = 0
        if in_bounds:
            key = keys_in[gid]
            digit = Int(
                (key >> UInt64(shift)) & UInt64(RADIX_BUCKETS - 1)
            )
        local_keys[i] = key
        local_digits[i] = UInt32(digit)
        local_in_bounds[i] = in_bounds

    # Phase B: ComputeHistogramsWarp — per-warp digit histograms.
    @parameter
    for i in range(ITEMS_PER_THREAD):
        if local_in_bounds[i]:
            var d = Int(local_digits[i])
            var hist_ptr = (
                s_warp_buf + warp * RADIX_BUCKETS + d
            ).address_space_cast[AddressSpace.GENERIC]()
            _ = hist_ptr.bitcast[Atomic[U32]]()[].fetch_add(UInt32(1))
    barrier()

    # Phase C: ComputeOffsetsWarpUpsweep — in-place transform on s_warp_buf:
    # read histograms, write per-warp exclusive prefix offsets. cub does
    # this same in-place trick via the warp_offsets/warp_histograms union.
    var bins_count = UInt32(0)
    @parameter
    for w in range(N_WARPS_PER_BLOCK):
        var c = s_warp_buf[w * RADIX_BUCKETS + bin]
        s_warp_buf[w * RADIX_BUCKETS + bin] = bins_count
        bins_count += c

    # Phase D: publish PARTIAL.
    var packed_partial = (_DESC_PARTIAL << UInt32(30)) | bins_count
    Atomic[U32].store[ordering=Consistency.RELEASE](
        d_descriptors + bid * RADIX_BUCKETS + bin, packed_partial
    )

    # Phase E: block-wide exclusive scan over 256 `bins_count` values
    # (one per thread). Algorithm: warp-inclusive prefix → store warp
    # totals → thread-0 sequential scan over 8 totals → fold back.
    var warp_inclusive = warp_prefix_sum(bins_count)
    if lane == 31:
        s_warp_totals[warp] = warp_inclusive
    barrier()
    if tid == 0:
        var cum = UInt32(0)
        @parameter
        for w in range(N_WARPS_PER_BLOCK):
            var t = s_warp_totals[w]
            s_warp_totals[w] = cum
            cum += t
    barrier()
    var exclusive_digit_prefix = (
        warp_inclusive - bins_count + s_warp_totals[warp]
    )
    s_block_digit_prefix[bin] = exclusive_digit_prefix

    # Phase F: ComputeOffsetsWarpDownsweep — fold the digit's block-rank-
    # space start into every warp's offset for that digit.
    @parameter
    for w in range(N_WARPS_PER_BLOCK):
        s_warp_buf[w * RADIX_BUCKETS + bin] += exclusive_digit_prefix
    barrier()

    # Phase G: ComputeRanksItem — per item, leader of each peer group
    # atomically reserves `popc_total` slots in s_warp_buf[my_warp][d];
    # the pre-add value is broadcast to peers and combined with each
    # peer's within-group rank.
    var local_ranks = InlineArray[UInt32, ITEMS_PER_THREAD](fill=UInt32(0))
    @parameter
    for i in range(ITEMS_PER_THREAD):
        var d = Int(local_digits[i])
        var in_bounds = local_in_bounds[i]
        var peer_mask = _match_any_native(UInt32(d), in_bounds)
        var popc = UInt32(pop_count(Int(peer_mask & lane_le_mask)))
        # cub `block_radix_rank.cuh:1102`: leader is the HIGHEST set lane
        # in peer_mask, so the leader's `popc(peer & lanemask_le)` already
        # equals the full peer count (no separate `popc_total` needed).
        # clz(0)=32 → leader = -1; `& 31` clamps to 31. OOB lanes get a
        # valid lane index but their atomic and rank store are gated off.
        var leader = (
            Int(31) - Int(count_leading_zeros(peer_mask))
        ) & 31

        var warp_offset_pre = UInt32(0)
        if in_bounds and Int(lane) == leader:
            var off_ptr = (
                s_warp_buf + warp * RADIX_BUCKETS + d
            ).address_space_cast[AddressSpace.GENERIC]()
            warp_offset_pre = (
                off_ptr.bitcast[Atomic[U32]]()[].fetch_add(popc)
            )
        warp_offset_pre = warp_shuffle_idx(warp_offset_pre, UInt32(leader))
        if in_bounds:
            local_ranks[i] = warp_offset_pre + popc - UInt32(1)
    barrier()

    # Phase H: scatter to s_keys_out at block-rank.
    @parameter
    for i in range(ITEMS_PER_THREAD):
        if local_in_bounds[i]:
            s_keys_out[Int(local_ranks[i])] = local_keys[i]

    # Phase I: lookback — walk back over predecessors and derive
    # predecessor_prefix[bin]. Publish INCLUSIVE. Adjust s_global_off so
    # the final write address is `s_global_off[d] + striped_idx`.
    var prefix_lookback = _onesweep_lookback_serial(
        d_descriptors, bid, bin
    )
    var packed_inclusive = (
        (_DESC_INCLUSIVE << UInt32(30)) | (prefix_lookback + bins_count)
    )
    Atomic[U32].store[ordering=Consistency.RELEASE](
        d_descriptors + bid * RADIX_BUCKETS + bin, packed_inclusive
    )
    s_global_off[bin] = (
        s_global_off[bin] + prefix_lookback - exclusive_digit_prefix
    )
    barrier()

    # Phase J: striped read + global scatter.
    var tile_n = num_elements - bid * TILE_SIZE
    if tile_n > TILE_SIZE:
        tile_n = TILE_SIZE
    elif tile_n < 0:
        tile_n = 0

    @parameter
    for i in range(ITEMS_PER_THREAD):
        var rank = i * BLOCK_SIZE + tid
        if rank < tile_n:
            var k = s_keys_out[rank]
            var d = Int(
                (k >> UInt64(shift)) & UInt64(RADIX_BUCKETS - 1)
            )
            var pos = Int(s_global_off[d] + UInt32(rank))
            keys_out[pos] = k


# ── Onesweep keys+u32-values kernel (Phase 12) ──


fn _radix_onesweep_pairs_u32_kernel(
    keys_in: UnsafePointer[UInt64, MutAnyOrigin],
    keys_out: UnsafePointer[UInt64, MutAnyOrigin],
    vals_in: UnsafePointer[UInt32, MutAnyOrigin],
    vals_out: UnsafePointer[UInt32, MutAnyOrigin],
    d_global_hist: UnsafePointer[UInt32, MutAnyOrigin],
    d_descriptors: UnsafePointer[UInt32, MutAnyOrigin],
    d_queue: UnsafePointer[UInt32, MutAnyOrigin],
    num_elements: Int,
    shift: Int,
):
    """Onesweep key+u32-value variant. Same flow as the keys-only kernel
    with a parallel u32 value channel through a second shared exchange.
    """
    var tid = Int(thread_idx.x)
    var lane = tid & 31
    var warp = tid >> 5
    var lane_le_mask = (UInt32(1) << UInt32(lane + 1)) - UInt32(1)

    var s_bid_storage = stack_allocation[
        1, Scalar[U32], address_space=AddressSpace.SHARED
    ]()
    if tid == 0:
        var qptr = d_queue.bitcast[Atomic[U32]]()
        s_bid_storage[0] = qptr[].fetch_add(UInt32(1))
    barrier()
    var bid = Int(s_bid_storage[0])
    var warp_tile_base = (
        bid * TILE_SIZE + warp * 32 * ITEMS_PER_THREAD
    )

    # Unified shared mem (cub `block_radix_rank.cuh:924` warp_offsets ⊕
    # warp_histograms union): used as histograms in Phase B, then in-place
    # repurposed as warp_offsets from Phase C onwards.
    var s_warp_buf = stack_allocation[
        N_WARPS_PER_BLOCK * RADIX_BUCKETS,
        Scalar[U32], address_space=AddressSpace.SHARED,
    ]()
    var s_block_digit_prefix = stack_allocation[
        RADIX_BUCKETS, Scalar[U32], address_space=AddressSpace.SHARED
    ]()
    var s_global_off = stack_allocation[
        RADIX_BUCKETS, Scalar[U32], address_space=AddressSpace.SHARED
    ]()
    var s_warp_totals = stack_allocation[
        N_WARPS_PER_BLOCK, Scalar[U32], address_space=AddressSpace.SHARED
    ]()
    var s_keys_out = stack_allocation[
        TILE_SIZE, Scalar[U64], address_space=AddressSpace.SHARED
    ]()
    var s_vals_out = stack_allocation[
        TILE_SIZE, Scalar[U32], address_space=AddressSpace.SHARED
    ]()

    var bin = tid
    s_global_off[bin] = d_global_hist[bin]

    @parameter
    for w in range(N_WARPS_PER_BLOCK):
        s_warp_buf[w * RADIX_BUCKETS + bin] = UInt32(0)
    barrier()

    var local_keys = InlineArray[UInt64, ITEMS_PER_THREAD](fill=UInt64(0))
    var local_vals = InlineArray[UInt32, ITEMS_PER_THREAD](fill=UInt32(0))
    var local_digits = InlineArray[UInt32, ITEMS_PER_THREAD](fill=UInt32(0))
    var local_in_bounds = InlineArray[Bool, ITEMS_PER_THREAD](fill=False)

    @parameter
    for i in range(ITEMS_PER_THREAD):
        var gid = warp_tile_base + i * 32 + lane
        var in_bounds = gid < num_elements
        var key = UInt64(0)
        var value = UInt32(0)
        var digit: Int = 0
        if in_bounds:
            key = keys_in[gid]
            value = vals_in[gid]
            digit = Int(
                (key >> UInt64(shift)) & UInt64(RADIX_BUCKETS - 1)
            )
        local_keys[i] = key
        local_vals[i] = value
        local_digits[i] = UInt32(digit)
        local_in_bounds[i] = in_bounds

    @parameter
    for i in range(ITEMS_PER_THREAD):
        if local_in_bounds[i]:
            var d = Int(local_digits[i])
            var hist_ptr = (
                s_warp_buf + warp * RADIX_BUCKETS + d
            ).address_space_cast[AddressSpace.GENERIC]()
            _ = hist_ptr.bitcast[Atomic[U32]]()[].fetch_add(UInt32(1))
    barrier()

    var bins_count = UInt32(0)
    @parameter
    for w in range(N_WARPS_PER_BLOCK):
        var c = s_warp_buf[w * RADIX_BUCKETS + bin]
        s_warp_buf[w * RADIX_BUCKETS + bin] = bins_count
        bins_count += c

    var packed_partial = (_DESC_PARTIAL << UInt32(30)) | bins_count
    Atomic[U32].store[ordering=Consistency.RELEASE](
        d_descriptors + bid * RADIX_BUCKETS + bin, packed_partial
    )

    var warp_inclusive = warp_prefix_sum(bins_count)
    if lane == 31:
        s_warp_totals[warp] = warp_inclusive
    barrier()
    if tid == 0:
        var cum = UInt32(0)
        @parameter
        for w in range(N_WARPS_PER_BLOCK):
            var t = s_warp_totals[w]
            s_warp_totals[w] = cum
            cum += t
    barrier()
    var exclusive_digit_prefix = (
        warp_inclusive - bins_count + s_warp_totals[warp]
    )
    s_block_digit_prefix[bin] = exclusive_digit_prefix

    @parameter
    for w in range(N_WARPS_PER_BLOCK):
        s_warp_buf[w * RADIX_BUCKETS + bin] += exclusive_digit_prefix
    barrier()

    var local_ranks = InlineArray[UInt32, ITEMS_PER_THREAD](fill=UInt32(0))
    @parameter
    for i in range(ITEMS_PER_THREAD):
        var d = Int(local_digits[i])
        var in_bounds = local_in_bounds[i]
        var peer_mask = _match_any_native(UInt32(d), in_bounds)
        var popc = UInt32(pop_count(Int(peer_mask & lane_le_mask)))
        # cub HIGH leader (see keys kernel for details).
        var leader = (
            Int(31) - Int(count_leading_zeros(peer_mask))
        ) & 31

        var warp_offset_pre = UInt32(0)
        if in_bounds and Int(lane) == leader:
            var off_ptr = (
                s_warp_buf + warp * RADIX_BUCKETS + d
            ).address_space_cast[AddressSpace.GENERIC]()
            warp_offset_pre = (
                off_ptr.bitcast[Atomic[U32]]()[].fetch_add(popc)
            )
        warp_offset_pre = warp_shuffle_idx(warp_offset_pre, UInt32(leader))
        if in_bounds:
            local_ranks[i] = warp_offset_pre + popc - UInt32(1)
    barrier()

    @parameter
    for i in range(ITEMS_PER_THREAD):
        if local_in_bounds[i]:
            var r = Int(local_ranks[i])
            s_keys_out[r] = local_keys[i]
            s_vals_out[r] = local_vals[i]

    var prefix_lookback = _onesweep_lookback_serial(
        d_descriptors, bid, bin
    )
    var packed_inclusive = (
        (_DESC_INCLUSIVE << UInt32(30)) | (prefix_lookback + bins_count)
    )
    Atomic[U32].store[ordering=Consistency.RELEASE](
        d_descriptors + bid * RADIX_BUCKETS + bin, packed_inclusive
    )
    s_global_off[bin] = (
        s_global_off[bin] + prefix_lookback - exclusive_digit_prefix
    )
    barrier()

    var tile_n = num_elements - bid * TILE_SIZE
    if tile_n > TILE_SIZE:
        tile_n = TILE_SIZE
    elif tile_n < 0:
        tile_n = 0

    @parameter
    for i in range(ITEMS_PER_THREAD):
        var rank = i * BLOCK_SIZE + tid
        if rank < tile_n:
            var k = s_keys_out[rank]
            var v = s_vals_out[rank]
            var d = Int(
                (k >> UInt64(shift)) & UInt64(RADIX_BUCKETS - 1)
            )
            var pos = Int(s_global_off[d] + UInt32(rank))
            keys_out[pos] = k
            vals_out[pos] = v


