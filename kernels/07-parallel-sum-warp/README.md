# Parallel Sum (Warp Shuffle)

## Problem

Same as [`06-parallel-sum-naive`](../06-parallel-sum-naive): sum a large
`float` array. This version uses warp shuffle intrinsics instead of a
shared-memory tree.

## Design decisions

`warpReduceSum` adds values across the 32 lanes of a warp with
`__shfl_down_sync(0xffffffff, value, offset)` for `offset = 16, 8, 4, 2, 1`.
Each step reads a register straight from another lane, so there's no shared
memory traffic and no `__syncthreads()` inside the warp. After 5 steps lane
0 has the warp's total.

A 256-thread block has 8 warps. Each warp's lane 0 writes its total to an
8-slot shared array, one `__syncthreads()`, then warp 0 reduces those 8
values with the same shuffle function and does one `atomicAdd`.

`ElementsPerThread` is a template parameter. With 1, the only change from
the naive kernel is the shuffle. With 8, each thread first adds 8 elements
(strided by `blockDim.x`, so each warp's loads stay coalesced) before the
shuffle starts, and the grid is 8x smaller. Both are run so the two effects
can be seen separately.

## Complexity

Same `O(N)` work. The fixed cost per block drops from 8 barrier-separated
shared-memory steps to 10 shuffles and one barrier.

## Results

20-launch average after a warm-up, two runs:

| Config | Elements | Time | Bandwidth | % of 288 GB/s | Correct |
|---|---|---|---|---|---|
| elems=1 | 1M | ~0.036-0.039 ms | ~108-117 GB/s | ~39% | yes |
| elems=1 | 16M | 0.31-0.36 ms | ~185-218 GB/s | ~64-76% | yes |
| elems=1 | 64M | 1.46-1.75 ms | ~153-184 GB/s | ~53-64% | yes |
| elems=8 | 1M | ~0.034-0.037 ms | ~115-123 GB/s | ~41% | yes |
| elems=8 | 16M | 0.24-0.53 ms | ~127-276 GB/s | ~44-96% | yes |
| elems=8 | 64M | 0.96 ms | ~280 GB/s | **~97%** | yes |

From `ncu` at 64M elements (base clocks), against the naive kernel:

| Metric | naive | warp, elems=1 | warp, elems=8 |
|---|---|---|---|
| Duration | 5.15 ms | 2.45 ms | **0.96 ms** |
| Speedup vs naive | 1.0x | 2.1x | **5.4x** |
| Executed instructions | 211M | 68M | 19M |
| Compute (SM) throughput | 90.5% | 61.8% | 35.6% |
| DRAM throughput | 18.2% | 38.2% | **97.7%** |

The plan expected 1.5-2x from shuffle alone; that held (2.1x). The bigger
win is from 8 elements per thread. The naive kernel was instruction-bound,
and every change here is really about cutting instructions per element:
211M → 68M → 19M. Once it gets to 19M, the SMs are a third busy and DRAM is
at 97.7% — the kernel is now limited by the memory bus, which is the
correct place for a reduction to be limited.

At 1M elements the three versions all land around 0.035-0.04 ms. 4 MB is
too small to fill the GPU, and launch overhead dominates.

## What could be optimized next

Not much on the DRAM side — 97% is close to the ceiling. Loading `float4`
instead of `float` would cut load instructions by 4x, which might help at
16M where the numbers are noisy. The `atomicAdd` per block could be
replaced by a second reduction pass if a deterministic result is needed.

## References

- CUDA C++ Programming Guide, Warp Shuffle Functions
- Mark Harris, "Optimizing Parallel Reduction in CUDA"
- NVIDIA blog, "Faster Parallel Reductions on Kepler"
