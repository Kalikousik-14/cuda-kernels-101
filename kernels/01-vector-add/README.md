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
for peak calculations), from `benchmarks/results/baseline.csv`:

| Elements | Time | Bandwidth | % of peak (288 GB/s) | Correct |
|---|---|---|---|---|
| 1,000,000 | 1.15 ms | 10.45 GB/s | 3.6% | yes |
| 10,000,000 | 0.61 ms | 196.82 GB/s | 68.3% | yes |
| 100,000,000 | 4.65 ms | 258.25 GB/s | 89.7% | yes |

The 1M case is not a real bandwidth measurement — at that size the kernel
runs in under a millisecond and launch overhead (grid setup, event recording)
is a large fraction of the measured time, which is why the number is noisy
run to run (7–13 GB/s across runs). The 10M case is also noisier than I'd
like: across repeated runs it landed anywhere from 92 to 209 GB/s, while 1M
and 100M stayed comparatively consistent. The likely cause is GPU boost
clock state — `nvidia-smi` shows this GPU idles down to 210 MHz between
kernel launches, and 10M sits right in the window where the clock may or
may not have finished ramping up by the time the kernel runs. 100M runs long
enough that this stops mattering, which is probably why it's the most
stable and closest to peak of the three (90% of the measured 288 GB/s
ceiling).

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
