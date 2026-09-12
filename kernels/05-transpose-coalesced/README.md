# Matrix Transpose (Coalesced)

## Problem

Same operation as [`04-transpose-naive`](../04-transpose-naive): flip a
square matrix across its diagonal. This version stages the transpose
through a shared-memory tile so both the read and the write to global
memory end up coalesced.

## Design decisions

Each block owns one `TileSize x TileSize` tile. Unlike tiled matmul, there's
no loop over tiles — a transpose doesn't accumulate anything, so one block
handles exactly one input tile and writes exactly one output tile:

1. Every thread reads one element of its input tile into shared memory,
   using plain (non-transposed) coordinates. Consecutive threads read
   consecutive addresses — coalesced.
2. `__syncthreads()`.
3. Every thread writes to the **mirrored** output tile — `blockIdx.x` and
   `blockIdx.y` are swapped for this half, which is what relocates the tile
   to its transposed position in the grid. Consecutive threads write
   consecutive output addresses — also coalesced. The actual transpose
   happens by reading the shared tile with `threadIdx.x` and `threadIdx.y`
   swapped, which is cheap because shared memory tolerates non-sequential
   access far better than DRAM does.

`TileSize` and `Pad` are both template parameters (`TileSize=32`, `Pad` is 0
or 1), so one file builds all four configurations tested below without
duplicating the kernel.

**The padding:** shared memory is split into 32 banks. `tile[32][32]` puts
element `[r][c]` at offset `r*32+c`, bank `c` — so the swapped-index read in
step 3 (fixed `c`, `r` varying across a warp) hits the same bank 32 times,
serializing what should be one instruction into 32. `tile[32][33]` changes
the offset to `r*33+c`, bank `(r+c)%32` — now that same access spreads
across all 32 banks.

## Complexity

Memory-bound, same as the naive version — tiling doesn't add or remove any
arithmetic, it only changes whether the global-memory access pattern is
coalesced and whether the shared-memory access pattern hits bank conflicts.

## Results

### Bank conflicts — this is the real finding

From `ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`
(full output in `benchmarks/profiling/transpose_coalesced_bank_conflicts_ncu.txt`):

| Size | Load conflicts, Pad=1 | Load conflicts, Pad=0 | Ratio |
|---|---|---|---|
| 4096x4096 | 76,517 | 16,291,330 | 213x |
| 8192x8192 | 322,662 | 65,164,921 | 202x |

That's not a rounding-error difference — removing the padding produces
about **200x more shared-memory bank conflicts** on the read. This is the
cleanest, most direct confirmation in this repo of a specific hardware
mechanism actually mattering, measured with a real counter instead of
inferred from timing.

### Memory throughput

From `ncu --set basic` (full output in
`benchmarks/profiling/transpose_coalesced_ncu.txt`), at 4096x4096:

| Config | Memory Throughput | DRAM Throughput | Compute Throughput |
|---|---|---|---|
| Pad=1 (padded) | 54.85% | 54.85% | 30.20% |
| Pad=0 (unpadded) | 54.97% | 32.01% | 17.67% |
| naive (for reference) | 59.86% | 40.98% | 14.46% |

This is the more interesting number than the bank-conflict count alone:
**Memory Throughput is nearly identical between Pad=0 and Pad=1 (~55%
either way), but DRAM Throughput is not.** For Pad=1, DRAM Throughput equals
Memory Throughput — DRAM is genuinely the bottleneck, which is the correct
outcome. For Pad=0, DRAM Throughput drops to 32%, well below the 55%
Memory Throughput ceiling — meaning the bottleneck for the unpadded version
isn't DRAM at all, it's the shared-memory pipe itself, backed up by bank
conflicts. The kernel *looks* similarly memory-bound either way until you
check which part of the memory system is actually saturated.

### Wall-clock bandwidth (`cudaEvent_t`, at 4096x4096)

| Kernel | Bandwidth | % of 288 GB/s peak |
|---|---|---|
| naive | ~130-136 GB/s | ~45-47% |
| coalesced, Pad=0 | ~113-126 GB/s | ~39-44% |
| coalesced, Pad=1 | ~155-167 GB/s | ~54-58% |

Consistent with the profiler: coalescing without fixing the bank conflicts
(`Pad=0`) doesn't clearly beat naive — it can even be slightly worse. The
padding is what actually earns the improvement, at roughly 1.2-1.3x over
naive. That's smaller than the 5-10x a textbook would predict, in the same
pattern as the tiled matmul kernel: this GPU's 3 MB L2 cache is already
absorbing some of the naive kernel's bad access pattern, so there's a
smaller gap left for tiling to close.

(8192x8192 wall-clock numbers were too noisy run-to-run to trust — see the
profiler numbers above instead, which come from a controlled replay rather
than a single timed pass.)

## What could be optimized next

Each thread currently moves one `float` (4 bytes) per shared-memory
transaction. Loading `float4` (16 bytes) at a time would cut the number of
transactions per tile by 4x, which is the next lever once tiling and
padding are both in place.

## References

- PMPP §5 (Performance Considerations) — shared memory banking
- CUDA C++ Best Practices Guide §9: Memory Optimizations
