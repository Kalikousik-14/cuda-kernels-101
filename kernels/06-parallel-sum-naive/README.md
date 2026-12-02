# Parallel Sum (Naive Tree Reduction)

## Problem

Sum every element of a large `float` array into one number. It's the
simplest reduction, and the baseline for
[`07-parallel-sum-warp`](../07-parallel-sum-warp).

## Design decisions

One thread per input element, 256 threads per block. Each thread loads one
element into a shared array, then the block halves the active range every
step (`stride = 128, 64, ..., 1`) with a `__syncthreads()` after each step.
Thread 0 adds the block's result into the global total with `atomicAdd`.

This is the "sequential addressing" version from Mark Harris's reduction
slides, not the first interleaved version. Active threads are always the
low `stride` threads, so whole warps drop out together instead of
diverging inside a warp (ncu reports 31.8 of 32 threads active per warp).

`atomicAdd` on a float means the order of additions changes between runs,
so the result is checked against a `double` CPU sum with a relative
tolerance of `1e-4` instead of exact equality.

## Complexity

`O(N)` work and `O(log 256)` steps per block. One read per element, so the
best case is DRAM-bound at 288 GB/s.

## Results

20-launch average after a warm-up, two runs:

| Elements | Time | Bandwidth | Correct |
|---|---|---|---|
| 1M | 0.04 ms* | ~98 GB/s | yes |
| 16M | 0.60-0.97 ms | ~69-111 GB/s | yes |
| 64M | 3.30-3.48 ms | ~77-81 GB/s | yes |

\*One run had 0.32 ms at 1M, which looks like a clock-ramp outlier.

At 64M this reaches ~28% of peak bandwidth. From `ncu` at 64M
(`benchmarks/profiling/parallel_sum_naive_ncu.txt`):

| Metric | Value |
|---|---|
| Duration (base clocks) | 5.15 ms |
| DRAM throughput | 18.2% |
| Compute (SM) throughput | 90.5% |
| Executed instructions | 211M |

So the kernel is not memory-bound at all — it's busy executing
instructions. Each element costs a shared store, eight rounds of
load-add-store with a `__syncthreads()`, and the loop overhead, for one
float of useful data. ncu counts warp-level instructions: 211M across 2M
warps is about 100 instructions per warp, to add up 32 floats.

## What could be optimized next

Two things, both done in [`07-parallel-sum-warp`](../07-parallel-sum-warp):
do the last steps inside a warp with `__shfl_down_sync` (no shared memory,
no `__syncthreads()`), and have each thread add up several elements before
the tree starts, so the fixed cost of the tree is spread over more data.

## References

- Mark Harris, "Optimizing Parallel Reduction in CUDA"
- PMPP Chapter 10 (Reduction)
