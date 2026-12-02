# Softmax (Numerically Stable, Row-wise)

## Problem

Compute softmax over each row of a `rows x cols` matrix:
`out[c] = exp(x[c] - max) / sum(exp(x[j] - max))`. Each row is an
independent 1D softmax — the same shape as the softmax over attention
scores, one row per query.

## Design decisions

One block per row, 256 threads, each thread strides across the row. Both
kernels reuse the warp-shuffle reduction from
[`07-parallel-sum-warp`](../07-parallel-sum-warp), wrapped as
`blockReduceMax` / `blockReduceSum` (shuffle inside each warp, 8 warp
results through shared memory, shuffle again in warp 0).

**Why subtract the max.** Inputs here are random in `[0, 200)`. `expf(89)`
already overflows a `float`, so `exp(x) / sum(exp(x))` without the max
gives `inf / inf = NaN`. Subtracting the row max first makes every
exponent `<= 0`, so every `exp` is in `(0, 1]`. The result is
mathematically the same.

Two versions:

- **`online=0` (three-pass):** pass 1 finds the row max, pass 2 sums
  `exp(x - max)`, pass 3 writes the output. Reads the row three times.
- **`online=1` (online softmax):** pass 1 keeps a running `(max, sum)` per
  thread. When a new value raises the max, the old sum is rescaled by
  `exp(oldMax - newMax)`. The same rule merges two `(max, sum)` pairs
  inside the warp shuffle. Pass 2 writes the output. Reads the row twice.
  This is the trick from Milakov & Gimelshein, and the core of
  FlashAttention.

Correctness is checked against a `double` CPU softmax on every element,
plus a check that every row sums to 1. torch isn't installed in this
environment, so there's no `torch.softmax` comparison — the CPU reference
does the same job.

## Complexity

`O(cols)` per row. Minimum traffic is one read and one write per element,
and the bandwidth numbers below use that minimum (`2 x bytes`), so extra
passes show up as lower "effective" bandwidth.

## Results

20-launch average after a warm-up, two runs:

| Shape | Version | Time | Effective bandwidth | Correct |
|---|---|---|---|---|
| 4096 x 1024 | three-pass | 0.128-0.29 ms* | ~117-262 GB/s | yes |
| 4096 x 1024 | online | 0.131-0.137 ms | ~246-256 GB/s | yes |
| 1024 x 32768 | three-pass | 2.42-2.45 ms | ~110 GB/s | yes |
| 1024 x 32768 | online | 1.65-1.67 ms | ~161-162 GB/s | yes |

\*This is the first case the binary runs, and the whole timed loop is under
3 ms. Over several runs it lands at either ~0.14 ms or ~0.28 ms, depending on
whether the GPU clock has ramped up yet. One warm-up launch isn't enough
for kernels this short. The `ncu` numbers below are at locked clocks and
are the better comparison.

From `ncu` (`benchmarks/profiling/softmax_1d_ncu.txt`, base clocks):

| Shape | Version | Duration | DRAM read | DRAM write | Read / input size |
|---|---|---|---|---|---|
| 4096 x 1024 | three-pass | 163 us | 16.8 MB | 15.3 MB | 1.0x |
| 4096 x 1024 | online | 181 us | 16.8 MB | 16.3 MB | 1.0x |
| 1024 x 32768 | three-pass | 2.06 ms | 402.7 MB | 133.8 MB | **3.0x** |
| 1024 x 32768 | online | 1.57 ms | 268.5 MB | 132.8 MB | **2.0x** |

With 1024 columns a row is 4 KB. It stays in L1/L2 between passes, so DRAM
only sees each input byte once no matter how many passes the kernel makes,
and the two versions are about the same speed. Online is even slightly
slower under `ncu`, since it does two `expf` per element in the first
pass instead of one.

With 32768 columns a row is 128 KB, and the rows being worked on at once
don't fit in cache. Now every pass goes back to DRAM — the read counts are
exactly 3x and 2x the input. Both kernels run DRAM at ~90%, so time is
proportional to bytes: online moves 401 MB vs 536 MB, and is ~1.3-1.5x
faster.

So the online trick only matters when the row is too big for the cache,
which is exactly the attention case for long sequences.

## What could be optimized next

- For short rows, one warp per row instead of one block per row would skip
  the shared-memory step and `__syncthreads()` entirely.
- `__expf` (fast intrinsic) instead of `expf`, if the accuracy is enough.
- Keep the row in registers/shared memory between the two passes when it
  fits, so the second read never leaves the SM.

## References

- Milakov & Gimelshein, "Online normalizer calculation for softmax" (2018)
- PMPP Chapter 10 (Reduction)
