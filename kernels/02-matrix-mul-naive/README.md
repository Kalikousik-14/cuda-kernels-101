# Matrix Multiply (Naive)

## Problem

Compute `matrixResult = matrixA * matrixB` for square matrices, one thread
per output element.

## Design decisions

2D grid and 2D thread blocks, block size 16x16 (256 threads, still a warp
multiple). `row` comes from `blockIdx.y`/`threadIdx.y`, `col` from
`blockIdx.x`/`threadIdx.x`, matching how the matrices are laid out in memory
(row-major) and how the problem is naturally indexed — this is the standard
approach for 2D data in PMPP Chapter 3. Each thread computes one output
element by looping over `k` and accumulating into a local register, so the
inner loop never touches global memory more than the two reads per
iteration it needs.

## Complexity

Compute-bound in theory, memory-bound in practice. The raw FLOP count is
`2*N^3` against `N^2` unique input elements, which looks like it should
favor compute. But this kernel does no data reuse — every thread
independently re-reads a full row of `matrixA` and a full column of
`matrixB` from global memory, so each element of `matrixA` gets read `N`
times and each element of `matrixB` gets read `N` times, once per output
element that needs it. There's no shared memory tiling to cut that down, so
the achieved performance tracks memory traffic rather than the theoretical
FLOP count, which is exactly what the results below show.

## Results

Measured on this machine (RTX 3060 Laptop GPU, see [`docs/hardware.md`](../../docs/hardware.md)
for peak calculations), from `benchmarks/results/baseline.csv`. 64x64 is a
correctness check against a CPU reference, not a throughput measurement.
Each number is the average of 20 timed launches after one warm-up launch.

| Size | Time | GFLOPS | % of peak (9846 GFLOPS) | Correct |
|---|---|---|---|---|
| 64x64 | 0.009 ms | ~47-65 | ~0.6% | yes (CPU-verified) |
| 1024x1024 | 4.0-4.3 ms | ~500-540 | ~5.3% | not checked (too slow on CPU) |
| 2048x2048 | 33-38 ms | ~455-515 | ~5.0% | not checked (too slow on CPU) |

GFLOPS barely moves between 1024 and 2048 — it plateaus instead of climbing
toward the compute ceiling as problem size grows. Doubling `N` doesn't
change the ratio of redundant reads to useful work, so there's no reason
to expect GFLOPS to scale.

### What `ncu` says (2048x2048)

From `benchmarks/profiling/matrix_mul_naive_ncu.txt`:

| Metric | Value |
|---|---|
| Duration (ncu locks clocks to base) | 59.89 ms |
| L1/TEX throughput | 99.0% |
| L1/TEX hit rate | 87.2% |
| DRAM throughput | 18.6% |
| Achieved occupancy | 99.5% |

This corrects what I assumed above. The kernel isn't DRAM-bound — DRAM
sits at under 20%. The redundant reads mostly hit **L1** (87% hit rate),
so the hardware is already doing a lot of the reuse that tiling is meant
to add. The real ceiling is the L1/TEX pipe at 99%: the kernel issues so
many load instructions that the L1 unit can't serve them any faster. That
is why the tiled version only gains ~1.5x here (see
[`03-matrix-mul-tiled`](../03-matrix-mul-tiled)).

## What could be optimized next

Shared memory tiling is the obvious next step: load square tiles of
`matrixA` and `matrixB` into shared memory once per block and have every
thread in the block reuse them, instead of every thread hitting global
memory independently. That directly attacks the redundant-read problem
described above and should move this kernel from memory-bound toward
compute-bound.

See [`kernels/03-matrix-mul-tiled`](../03-matrix-mul-tiled) for the result —
tiling does help, but only about 1.2-1.3x here, well short of the 3-4x a
textbook would predict. The likely reason is this GPU's 3 MB L2 cache
already absorbing some of the naive kernel's redundant reads; see that
kernel's README for the full reasoning.

## References

- PMPP Chapter 3: Multidimensional Grids and Data
- CUDA C++ Programming Guide §2: Programming Model
