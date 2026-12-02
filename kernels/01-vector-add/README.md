# Vector Add

## Problem

Compute `result[i] = inputA[i] + inputB[i]` for every element in two large arrays.

## Design decisions

One thread per element, 1D grid and block. Block size is 256 threads — a
multiple of the 32-thread warp size, small enough to schedule many blocks per
SM concurrently, and not tied to any shared memory or register pressure
concern since this kernel uses neither. There's no meaningful indexing
choice to make here beyond `blockIdx.x * blockDim.x + threadIdx.x`; the
interesting decisions start in the matrix multiply kernel.

## Complexity

Memory-bound. Each thread does one floating point add (1 FLOP) but touches
three 4-byte values — two reads, one write, 12 bytes total. That's an
arithmetic intensity of 1/12 FLOP per byte, far below what this GPU needs to
saturate its compute units before it saturates memory bandwidth. The kernel's
speed is set entirely by how fast data moves between global memory and the
SMs, not by how fast the SMs can add numbers.

## Results

Measured on this machine (RTX 3060 Laptop GPU, see [`docs/hardware.md`](../../docs/hardware.md)
for peak calculations), from `benchmarks/results/baseline.csv`. Each number
is the average of 20 timed launches after one untimed warm-up launch.

| Elements | Time | Bandwidth | % of peak (288 GB/s) | Correct |
|---|---|---|---|---|
| 1,000,000 | 0.049 ms | ~241-248 GB/s | ~84-86% | yes |
| 10,000,000 | 0.45-0.60 ms | ~201-269 GB/s | ~70-93% | yes |
| 100,000,000 | 5.13-5.30 ms | ~226-234 GB/s | ~79-81% | yes |

The first version of this table had 1M at 10.45 GB/s (3.6% of peak) and
10M swinging between 92 and 209 GB/s. Both were measurement bugs, not
kernel behaviour: the timed region was a single launch, and it was the
*first* launch in the process, so it paid for CUDA module loading and for
the GPU ramping up from its 210 MHz idle clock. Adding one untimed warm-up
launch and averaging 20 timed launches moved 1M from ~10 GB/s to ~245 GB/s
with no change to the kernel itself.

100M now reads ~230 GB/s instead of the earlier single-shot 258 GB/s. With
20 back-to-back launches this is a sustained number (each launch moves
1.2 GB), so the laptop's power/thermal limits are part of it. I'd trust the
averaged figure more than the old single launch.

10M still varies run to run (~205 vs ~269 GB/s), in two fairly stable
clusters, which looks like the GPU settling at different boost clocks
between processes rather than random noise.

## What could be optimized next

Not much, for this specific kernel — it's already memory-bound with fully
coalesced access and no redundant global memory traffic, so there's little
headroom left at 100M elements. The more useful next step is testing whether
pinned host memory and `cudaMemcpyAsync` close the gap at smaller sizes,
where the current pageable-memory transfer is the likely bottleneck rather
than the kernel itself.

## References

- PMPP Chapter 2: Heterogeneous Data Parallel Computing
- CUDA C++ Programming Guide §3.2.1: Kernels
