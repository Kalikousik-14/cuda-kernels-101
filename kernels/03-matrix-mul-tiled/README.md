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

### Wall-clock (`cudaEvent_t`, 20-launch average after a warm-up)

Measured on this machine (RTX 3060 Laptop GPU). Ranges are across four
separate runs, because this laptop GPU's boost clock moves around by
±20% between processes.

| Config | Size | GFLOPS (range over 4 runs) | vs naive (same run) | Correct |
|---|---|---|---|---|
| TILE=16 | 256x256 | ~620 | — | yes (CPU-verified) |
| TILE=16 | 1024x1024 | ~630-920 | 1.2-1.8x | not checked |
| TILE=16 | 2048x2048 | ~615-700 | 1.2-1.4x | not checked |
| TILE=32 | 256x256 | ~675 | — | yes (CPU-verified) |
| TILE=32 | 1024x1024 | ~690-800 | 1.3-1.6x | not checked |
| TILE=32 | 2048x2048 | ~700-870 | 1.5-1.7x | not checked |

The first version of this table had TILE=16 at 256x256 taking 3.85 ms and
TILE=32 taking 0.24 ms for the same problem. That 16x gap was a timing bug:
the TILE=16 256x256 call was the first kernel launch in the process, so it
absorbed module load and GPU clock ramp-up. With a warm-up launch both
configs land around 0.05 ms at 256x256.

Wall-clock alone can't separate TILE=16 from TILE=32 on this GPU — the
run-to-run swing is bigger than the difference. So the comparison below
uses `ncu`, which locks the clocks to base and replays the kernel.

One open question: at 2048x2048 wall-clock leans slightly towards TILE=32
in most runs, while `ncu` at locked base clocks has TILE=16 ahead by ~5%.
I haven't pinned down why the ranking can flip with clock speed, so the
`ncu` result is the one I'd quote, with that caveat.

### What `ncu` says (2048x2048, locked clocks)

Full output: `benchmarks/profiling/matrix_mul_tiled_tile16_ncu.txt`,
`matrix_mul_tiled_tile32_ncu.txt`, and `matrix_mul_naive_ncu.txt`.

| Metric | naive | TILE=16 | TILE=32 |
|---|---|---|---|
| Duration | 59.89 ms | **40.85 ms** | 43.11 ms |
| Speedup vs naive | 1.0x | **1.47x** | 1.39x |
| L1/TEX (incl. shared) throughput | 99.0% | 97.8% | 83.7% |
| DRAM throughput | 18.6% | 23.9% | 11.7% |
| Theoretical occupancy | 100% | 100% | **66.7%** |
| Achieved occupancy | 99.5% | 99.5% | 66.7% |
| Block limit (warps) | — | 6 blocks/SM | **1 block/SM** |

**Why TILE=32 loses (confirmed).** The earlier guess was right. An SM on
sm_86 holds at most 48 warps. A TILE=32 block is 1024 threads = 32 warps,
so only one block fits per SM, and the other 16 warp slots sit empty —
theoretical occupancy is capped at 66.7%. TILE=16 blocks are 8 warps, six
of them fit, and occupancy is 100%. Fewer resident warps means less to
switch to while a warp waits at `__syncthreads()`, and that costs more
than the shorter tile loop saves.

**Why tiling only gives ~1.5x and not 3-4x.** The earlier guess (L2 cache
absorbing the naive reads) was wrong in the detail. `ncu` shows the naive
kernel already has an **87% L1 hit rate**: most of its "redundant" global
reads are served by L1, not DRAM. Both kernels are limited by the same
unit — L1/TEX at ~98-99% — because on Ampere, L1 and shared memory are the
same hardware. Tiling swaps cached global loads for shared-memory loads,
which are cheaper (no tag check, no address coalescing), but the inner loop
still does two shared loads per FMA. The bottleneck moves a little; it
doesn't go away. DRAM is never the limit — it sits under 25% for all three.

So the plan's 3x checkpoint doesn't hold on this GPU with a
one-output-per-thread kernel. The measured gain is 1.47x, and the profile
explains why.

## What could be optimized next

The profile points at one fix: get more FMAs out of every shared-memory
load. **Register blocking** (thread coarsening) does that — each thread
computes a small block of outputs (e.g. 4x4 or 8x8) and keeps them in
registers. A value loaded from shared memory then feeds 4-8 FMAs instead
of one, so the L1/shared pipe stops being the ceiling. This is the step
from "PMPP tiled" to the kernels in Simon Boehm's SGEMM worklog, and it's
also why TILE=32 isn't the answer: a bigger square tile adds threads,
not work per thread.

## References

- PMPP §4.4: Tiled Matrix Multiplication
- CUDA C++ Best Practices Guide §9: Memory Optimizations
