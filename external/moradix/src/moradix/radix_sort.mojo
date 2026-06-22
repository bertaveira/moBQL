# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Bernardo Taveira. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
# ===----------------------------------------------------------------------=== #
"""moradix public API: `radix_sort_keys` and `radix_sort_pairs`.

The functions are templated on key (and value) DType for forward-compatible
API. v0 implements only `DType.uint64` keys and `DType.uint32` values.
Other DTypes will be added in subsequent phases (signed int + float via
sortable-bit encoding/decoding wrappers).

Phase 5 added a cub-style onesweep / decoupled-lookback path (`*_onesweep`)
which is now the default. The legacy multi-pass entry points (`*_multipass`)
are kept as a fallback / debugging aid.

Phase 6 added `begin_bit`/`end_bit` kwargs (mirrors cub's
`SortKeys(..., begin_bit, end_bit)`) so callers can skip passes over bits
known to be zero or constant. Big win for moBQL's spatial-median builder
(begin_bit=32 to skip primID/done bits) and LBVH (end_bit=30 since cuBQL-
style Mortons use 10 bits per axis × 3 axes).
"""

from gpu.host import DeviceContext, DeviceBuffer

from ._kernels import (
    _radix_global_histogram_passes_kernel,
    _radix_global_scan_passes_kernel,
    _radix_zero_u32_kernel,
    _radix_onesweep_keys_kernel,
    _radix_onesweep_pairs_u32_kernel,
    BLOCK_SIZE,
    ITEMS_PER_THREAD,
    RADIX_BITS,
    RADIX_BUCKETS,
    SCAN_BLOCK_SIZE,
    TILE_SIZE,
    NUM_PASSES_U64,
)


alias U32 = DType.uint32
alias U64 = DType.uint64

# Block size for the tiny zero-buffer init kernel. Anything reasonable
# works since it's bandwidth-bound.
alias _ZERO_BLOCK_SIZE: Int = 256


@always_inline
fn _pass_range(begin_bit: Int, end_bit: Int) -> Tuple[Int, Int]:
    """Return `(pass_first, num_passes)` for the bit range `[begin_bit,
    end_bit)`. `pass_first * RADIX_BITS` gives the LSB of the first pass,
    `(pass_first + num_passes - 1) * RADIX_BITS` the LSB of the last.

    Behaviour:
      - `end_bit <= begin_bit`: returns `(0, 0)` — no passes to run.
      - Otherwise: pass `p` extracts bits
        `[p*RADIX_BITS, (p+1)*RADIX_BITS)`. We round outwards: a partial
        pass at the high end is included even if it covers a few bits
        beyond `end_bit` (those are presumed zero by the caller).
    """
    if end_bit <= begin_bit:
        return (0, 0)
    var pf = begin_bit // RADIX_BITS
    var pl = (end_bit - 1) // RADIX_BITS
    return (pf, pl - pf + 1)


# ── Public API: defaults to onesweep ─────────────────────────────────────


fn radix_sort_keys[
    KeyDType: DType,
](
    ctx: DeviceContext,
    var keys_a: DeviceBuffer[KeyDType],
    var keys_b: DeviceBuffer[KeyDType],
    n: Int,
    *,
    begin_bit: Int = 0,
    end_bit: Int = 64,
) raises -> DeviceBuffer[KeyDType]:
    """Sort `n` keys ascending in-place across two ping-pong buffers.

    Returns the buffer that holds the sorted output. The caller may move the
    other buffer (now containing scratch data) for reuse or let it drop.

    `begin_bit` / `end_bit` (mirrors cub `SortKeys(..., begin_bit, end_bit)`)
    restrict the sort to the half-open bit range `[begin_bit, end_bit)`.
    Defaults cover the full 64-bit key. v0 supports `KeyDType == DType.uint64`
    only — other DTypes raise a compile-time error.
    """
    return radix_sort_keys_onesweep[KeyDType](
        ctx, keys_a^, keys_b^, n,
        begin_bit=begin_bit, end_bit=end_bit,
    )


fn radix_sort_pairs[
    KeyDType: DType,
    ValueDType: DType,
](
    ctx: DeviceContext,
    var keys_a: DeviceBuffer[KeyDType],
    var keys_b: DeviceBuffer[KeyDType],
    var vals_a: DeviceBuffer[ValueDType],
    var vals_b: DeviceBuffer[ValueDType],
    n: Int,
    *,
    begin_bit: Int = 0,
    end_bit: Int = 64,
) raises -> Tuple[DeviceBuffer[KeyDType], DeviceBuffer[ValueDType]]:
    """Sort `n` key+value pairs ascending in-place across ping-pong buffers.

    Returns `(keys_sorted, vals_sorted)` — the ping-pong buffers carrying the
    sorted output. v0 supports `KeyDType == DType.uint64` and
    `ValueDType == DType.uint32` only.
    """
    return radix_sort_pairs_onesweep[KeyDType, ValueDType](
        ctx, keys_a^, keys_b^, vals_a^, vals_b^, n,
        begin_bit=begin_bit, end_bit=end_bit,
    )


# ── Onesweep / decoupled-lookback impl (Phase 5) ─────────────────────────


fn radix_sort_keys_onesweep[
    KeyDType: DType,
](
    ctx: DeviceContext,
    var keys_a: DeviceBuffer[KeyDType],
    var keys_b: DeviceBuffer[KeyDType],
    n: Int,
    *,
    begin_bit: Int = 0,
    end_bit: Int = 64,
) raises -> DeviceBuffer[KeyDType]:
    """Onesweep key-only sort (cub `agent_radix_sort_onesweep.cuh` port).

    Setup (once): zero combined state buffer; tally histograms for the
    active passes from a single input scan; exclusive-scan each pass row.
    Per pass: a single onesweep kernel that combines per-block histogram +
    decoupled-lookback + scatter; reads its slice of the global digit
    offsets and uses its slice of the descriptor table + queue counter.
    """
    constrained[
        KeyDType == U64,
        "moradix v0 only supports DType.uint64 keys",
    ]()

    if n <= 1:
        return keys_a^

    var (pass_first, num_passes) = _pass_range(begin_bit, end_bit)
    if num_passes == 0:
        return keys_a^

    var num_blocks = (n + TILE_SIZE - 1) // TILE_SIZE
    var per_pass_desc = num_blocks * RADIX_BUCKETS
    var per_pass_hist = RADIX_BUCKETS

    # Persistent buffers, sized only for the active pass count.
    var d_global_hist = ctx.enqueue_create_buffer[U32](
        num_passes * per_pass_hist
    )
    var d_descriptors = ctx.enqueue_create_buffer[U32](
        num_passes * per_pass_desc
    )
    var d_queue = ctx.enqueue_create_buffer[U32](num_passes)

    var hist_total = num_passes * per_pass_hist
    var desc_total = num_passes * per_pass_desc
    var hist_grid = (hist_total + _ZERO_BLOCK_SIZE - 1) // _ZERO_BLOCK_SIZE
    ctx.enqueue_function[
        _radix_zero_u32_kernel, _radix_zero_u32_kernel
    ](
        d_global_hist, hist_total,
        grid_dim=hist_grid, block_dim=_ZERO_BLOCK_SIZE,
    )
    var desc_grid = (desc_total + _ZERO_BLOCK_SIZE - 1) // _ZERO_BLOCK_SIZE
    ctx.enqueue_function[
        _radix_zero_u32_kernel, _radix_zero_u32_kernel
    ](
        d_descriptors, desc_total,
        grid_dim=desc_grid, block_dim=_ZERO_BLOCK_SIZE,
    )
    ctx.enqueue_function[
        _radix_zero_u32_kernel, _radix_zero_u32_kernel
    ](
        d_queue, num_passes,
        grid_dim=1, block_dim=_ZERO_BLOCK_SIZE,
    )

    # Active-passes histogram + scan run once over keys_a (the input).
    ctx.enqueue_function[
        _radix_global_histogram_passes_kernel,
        _radix_global_histogram_passes_kernel,
    ](
        keys_a, d_global_hist, n, pass_first, num_passes,
        grid_dim=num_blocks, block_dim=BLOCK_SIZE,
    )
    ctx.enqueue_function[
        _radix_global_scan_passes_kernel,
        _radix_global_scan_passes_kernel,
    ](
        d_global_hist,
        grid_dim=num_passes, block_dim=32,
    )

    var hist_ptr = d_global_hist.unsafe_ptr()
    var desc_ptr = d_descriptors.unsafe_ptr()
    var queue_ptr = d_queue.unsafe_ptr()

    for p in range(num_passes):
        var shift = (pass_first + p) * RADIX_BITS
        var hist_slice = hist_ptr + p * per_pass_hist
        var desc_slice = desc_ptr + p * per_pass_desc
        var queue_slice = queue_ptr + p

        if p % 2 == 0:
            ctx.enqueue_function[
                _radix_onesweep_keys_kernel, _radix_onesweep_keys_kernel
            ](
                keys_a.unsafe_ptr(), keys_b.unsafe_ptr(),
                hist_slice, desc_slice, queue_slice,
                n, shift,
                grid_dim=num_blocks, block_dim=BLOCK_SIZE,
            )
        else:
            ctx.enqueue_function[
                _radix_onesweep_keys_kernel, _radix_onesweep_keys_kernel
            ](
                keys_b.unsafe_ptr(), keys_a.unsafe_ptr(),
                hist_slice, desc_slice, queue_slice,
                n, shift,
                grid_dim=num_blocks, block_dim=BLOCK_SIZE,
            )

    if num_passes % 2 == 0:
        return keys_a^
    else:
        return keys_b^


fn radix_sort_pairs_onesweep[
    KeyDType: DType,
    ValueDType: DType,
](
    ctx: DeviceContext,
    var keys_a: DeviceBuffer[KeyDType],
    var keys_b: DeviceBuffer[KeyDType],
    var vals_a: DeviceBuffer[ValueDType],
    var vals_b: DeviceBuffer[ValueDType],
    n: Int,
    *,
    begin_bit: Int = 0,
    end_bit: Int = 64,
) raises -> Tuple[DeviceBuffer[KeyDType], DeviceBuffer[ValueDType]]:
    """Onesweep key+value sort. See `radix_sort_keys_onesweep`."""
    constrained[
        KeyDType == U64,
        "moradix v0 only supports DType.uint64 keys",
    ]()
    constrained[
        ValueDType == U32,
        "moradix v0 only supports DType.uint32 values",
    ]()

    if n <= 1:
        return (keys_a^, vals_a^)

    var (pass_first, num_passes) = _pass_range(begin_bit, end_bit)
    if num_passes == 0:
        return (keys_a^, vals_a^)

    var num_blocks = (n + TILE_SIZE - 1) // TILE_SIZE
    var per_pass_desc = num_blocks * RADIX_BUCKETS
    var per_pass_hist = RADIX_BUCKETS

    var d_global_hist = ctx.enqueue_create_buffer[U32](
        num_passes * per_pass_hist
    )
    var d_descriptors = ctx.enqueue_create_buffer[U32](
        num_passes * per_pass_desc
    )
    var d_queue = ctx.enqueue_create_buffer[U32](num_passes)

    var hist_total = num_passes * per_pass_hist
    var desc_total = num_passes * per_pass_desc
    var hist_grid = (hist_total + _ZERO_BLOCK_SIZE - 1) // _ZERO_BLOCK_SIZE
    ctx.enqueue_function[
        _radix_zero_u32_kernel, _radix_zero_u32_kernel
    ](
        d_global_hist, hist_total,
        grid_dim=hist_grid, block_dim=_ZERO_BLOCK_SIZE,
    )
    var desc_grid = (desc_total + _ZERO_BLOCK_SIZE - 1) // _ZERO_BLOCK_SIZE
    ctx.enqueue_function[
        _radix_zero_u32_kernel, _radix_zero_u32_kernel
    ](
        d_descriptors, desc_total,
        grid_dim=desc_grid, block_dim=_ZERO_BLOCK_SIZE,
    )
    ctx.enqueue_function[
        _radix_zero_u32_kernel, _radix_zero_u32_kernel
    ](
        d_queue, num_passes,
        grid_dim=1, block_dim=_ZERO_BLOCK_SIZE,
    )

    ctx.enqueue_function[
        _radix_global_histogram_passes_kernel,
        _radix_global_histogram_passes_kernel,
    ](
        keys_a, d_global_hist, n, pass_first, num_passes,
        grid_dim=num_blocks, block_dim=BLOCK_SIZE,
    )
    ctx.enqueue_function[
        _radix_global_scan_passes_kernel,
        _radix_global_scan_passes_kernel,
    ](
        d_global_hist,
        grid_dim=num_passes, block_dim=32,
    )

    var hist_ptr = d_global_hist.unsafe_ptr()
    var desc_ptr = d_descriptors.unsafe_ptr()
    var queue_ptr = d_queue.unsafe_ptr()

    for p in range(num_passes):
        var shift = (pass_first + p) * RADIX_BITS
        var hist_slice = hist_ptr + p * per_pass_hist
        var desc_slice = desc_ptr + p * per_pass_desc
        var queue_slice = queue_ptr + p

        if p % 2 == 0:
            ctx.enqueue_function[
                _radix_onesweep_pairs_u32_kernel,
                _radix_onesweep_pairs_u32_kernel,
            ](
                keys_a.unsafe_ptr(), keys_b.unsafe_ptr(),
                vals_a.unsafe_ptr(), vals_b.unsafe_ptr(),
                hist_slice, desc_slice, queue_slice,
                n, shift,
                grid_dim=num_blocks, block_dim=BLOCK_SIZE,
            )
        else:
            ctx.enqueue_function[
                _radix_onesweep_pairs_u32_kernel,
                _radix_onesweep_pairs_u32_kernel,
            ](
                keys_b.unsafe_ptr(), keys_a.unsafe_ptr(),
                vals_b.unsafe_ptr(), vals_a.unsafe_ptr(),
                hist_slice, desc_slice, queue_slice,
                n, shift,
                grid_dim=num_blocks, block_dim=BLOCK_SIZE,
            )

    if num_passes % 2 == 0:
        return (keys_a^, vals_a^)
    else:
        return (keys_b^, vals_b^)


