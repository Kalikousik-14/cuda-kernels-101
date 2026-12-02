# Histogram (Atomics: Global vs Shared Memory)

## Problem

Count how many times each byte value (0-255) appears in a large array of
`unsigned char` — a 256-bin histogram, like the one you'd compute over an
8-bit grayscale image.

## Design decisions

Two kernels, same grid (8 blocks per SM, 240 blocks on this GPU, 256
threads each) and the same grid-stride loop over the input:

- **`histogramGlobal`**: every thread does `atomicAdd(&bins[value], 1)`
  straight into the 256 global bins.
- **`histogramShared`**: each block keeps its own 256 bins in shared
  memory, does the atomics there, and at the end adds its non-zero bins
  into the global bins. Global atomics go from one per element to at most
  256 per block.

Each is run on two inputs:

- **uniform**: every byte value equally likely.
- **skewed**: 90% of the bytes are the value 42, the rest random. This is
  the high-contention case — most atomics hit the same address.

The result is checked bin-by-bin against a CPU histogram. Integer atomics
are exact, so this is an exact match, not a tolerance.

## Complexity

`O(N)` work, one byte read per element. The limit should be the atomic
unit, not DRAM.

## Results

20-launch average after a warm-up, two runs. "Bandwidth" is input bytes
read per second.

| Kernel | Input | 16M elements | 64M elements | Correct |
|---|---|---|---|---|
| global | uniform | 5.9-8.3 ms (~2-2.8 GB/s) | 23.5 ms (~2.9 GB/s) | yes |
| global | skewed | 11.6 ms (~1.45 GB/s) | 46.7 ms (~1.44 GB/s) | yes |
| shared | uniform | 0.20-0.22 ms (~76-85 GB/s) | 0.77-0.91 ms (~74-88 GB/s) | yes |
| shared | skewed | 0.20-0.35 ms (~48-86 GB/s) | 0.90-0.92 ms (~73-74 GB/s) | yes |

At 64M, uniform input, shared is ~26-30x faster than global. On skewed
input it's ~50x faster.

From `ncu` at 64M, uniform input (base clocks):

| Metric | global | shared |
|---|---|---|
| Duration | 41.77 ms | 1.15 ms |
| DRAM throughput | 0.95% | 20.3% |
| L1/TEX throughput | 13.1% | 43.3% |
| L2 throughput | 9.8% | 9.6% |
| Compute (SM) throughput | 1.1% | 29.6% |

The global version has every unit nearly idle and still takes 42 ms. That
means it's not limited by throughput, it's limited by waiting: 64M atomics
all go to the same 256 addresses in L2, and atomics to one address get
done one after another. Skewed input makes it twice as slow because now
most of them are queued on one address.

Shared memory atomics are much faster, and each block only fights with
its own 256 threads instead of the whole GPU. The skewed case barely hurts
it, which I didn't expect. My guess is the hardware combines same-address
shared atomics inside a warp, but I haven't confirmed that.

The shared version still only gets ~20% of DRAM bandwidth, so it isn't
memory-bound yet either.

## What could be optimized next

- Read 4 bytes at a time (`uchar4`) so each thread does more work per load.
- Give each warp its own copy of the bins in shared memory (privatisation
  per warp instead of per block) to cut contention further, at the cost of
  more shared memory.
- Try more blocks per SM — 8 was a guess, not tuned.

## References

- PMPP Chapter 9 (Parallel Histogram)
- NVIDIA blog, "GPU Pro Tip: Fast Histograms Using Shared Atomics on Maxwell"
