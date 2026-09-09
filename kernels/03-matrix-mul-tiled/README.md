# Matrix Multiply (Tiled)

## Problem

Same problem as [`02-matrix-mul-naive`](../02-matrix-mul-naive): compute
`matrixResult = matrixA * matrixB` for square matrices. This version adds
shared memory tiling to cut down the redundant global memory reads the naive
kernel does.

## Design decisions

Each block loads a `TileSize x TileSize` tile of `matrixA` and `matrixB`
into shared memory, syncs, has every thread in the block reuse that tile for
its partial sum, syncs again, and moves to the next tile along `k`. This is
the standard PMPP §4.4 pattern. `TileSize` is a template parameter rather
than a `#define`, so one file builds both configurations (`TileSize=16` and
`TileSize=32`) without a preprocessor flag or a second file — `main()` just
instantiates the template twice.

Block size is `TileSize x TileSize`, so `TileSize=32` means 1024
threads/block — the max this GPU allows per block. `TileSize=16` means 256
threads/block, same as the naive kernel. Both configurations use boundary
checks (`row < matrixSize`, `col < matrixSize`) so the kernel works correctly
even when `matrixSize` isn't a multiple of `TileSize`, though none of the
sizes tested here actually hit that path (256, 1024, 2048 all divide evenly
by both 16 and 32).

Correctness is checked against the same CPU reference the naive kernel uses,
at 256x256 rather than 64x64 — big enough that a tiling bug (wrong tile
boundary, missing `__syncthreads()`) would actually show up, small enough to
verify on CPU in a few seconds.

## Complexity

Still memory-bound, but less so than the naive kernel. Tiling doesn't change
the total FLOP count — it changes how many times each byte of `matrixA` and
`matrixB` gets pulled from global memory. Instead of every thread
re-reading a full row/column, each element is loaded into shared memory once
per tile and reused by every thread in the block that needs it. That should
cut global memory traffic by roughly a factor of `TileSize`, which is why
the naive kernel's README predicted this as the obvious next step.

## Results

Measured on this machine (RTX 3060 Laptop GPU), from
`benchmarks/results/baseline.csv`. `benchmark.sh` runs naive and tiled back
to back, so the "vs naive" comparison below is against a same-session
baseline, not older numbers from a different run. See
[`docs/hardware.md`](../../docs/hardware.md) for peak calculations. Repeated
runs land in the same range as below, occasionally noisier at 1024x1024,
which matches the GPU clock-ramp effect already documented in
[`notes/memory-coalescing.md`](../../notes/memory-coalescing.md) and the
vector_add README.

| Config | Size | Time | GFLOPS | vs naive (same run) | Correct |
|---|---|---|---|---|---|
| TILE=16 | 256x256 | 0.96 ms | 34.88 | — (too small) | yes (CPU-verified) |
| TILE=16 | 1024x1024 | 2.77 ms | 776.16 | 1.31x | not checked |
| TILE=16 | 2048x2048 | 21.55 ms | 797.19 | 1.32x | not checked |
| TILE=32 | 256x256 | 0.14 ms | 237.99 | — (too small) | yes (CPU-verified) |
| TILE=32 | 1024x1024 | 3.14 ms | 684.16 | 1.15x | not checked |
| TILE=32 | 2048x2048 | 24.02 ms | 715.10 | 1.18x | not checked |

Naive in this same run: 594.18 GFLOPS at 1024x1024, 605.62 at 2048x2048.

Two things here don't match what the plan this kernel was written from
expected (3-4x over naive):

The speedup is real but small, about 1.2-1.3x instead of 3-4x. My guess is
this GPU's 3 MB L2 cache (see `docs/hardware.md`) is already catching a
chunk of the naive kernel's "redundant" reads before they hit DRAM, tiling
or not. Tiling still helps because it guarantees reuse instead of hoping for
a cache hit, but the gap it closes is smaller here than the textbook number
assumes. That 3-4x figure comes from GPUs where the naive kernel's reads
mostly missed cache — this GPU's L2 is big enough that fewer of them do.

TILE=32 is slower than TILE=16, not faster, which is backwards from what I
expected — a bigger tile means fewer tile-loop iterations and fewer
`__syncthreads()` calls. Best guess: TILE=32 uses 1024 threads per block,
this GPU's per-block max, so fewer blocks can be resident on an SM at once
than with TILE=16's 256-thread blocks. Fewer resident blocks means less
work to hide memory latency behind, and that seems to cost more than the
shorter loop saves. I haven't confirmed this with real occupancy numbers
yet, so treat it as a guess, not a finding.

## What could be optimized next

Pull real occupancy numbers for TILE=16 vs TILE=32 with `ncu` (now working
on this machine, see `benchmarks/profiling/README.md`) before trusting the
guess above. If occupancy really is the problem at TILE=32, the fix is
rectangular tiles or register blocking — each thread computing more than
one output element — rather than just a bigger square tile, since that adds
arithmetic per shared-memory load without pushing threads/block to the
limit.

## References

- PMPP §4.4: Tiled Matrix Multiplication
- CUDA C++ Best Practices Guide §9: Memory Optimizations
