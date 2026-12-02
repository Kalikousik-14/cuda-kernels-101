# cuda-kernels-101

Hardware: NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM, sm_86 (Ampere)

This is a set of CUDA kernels built and benchmarked from scratch, with
performance measured on this specific GPU rather than assumed from theory.
Every kernel folder has its own README with design reasoning and real
timing/throughput numbers from this machine. See
[`docs/hardware.md`](docs/hardware.md) for the full hardware spec and how
the theoretical peak numbers used throughout this repo are derived.

| Kernel | Description |
|---|---|
| [`kernels/01-vector-add`](kernels/01-vector-add) | Element-wise addition of two large arrays |
| [`kernels/02-matrix-mul-naive`](kernels/02-matrix-mul-naive) | Square matrix multiplication, one thread per output element, no shared memory tiling |
| [`kernels/03-matrix-mul-tiled`](kernels/03-matrix-mul-tiled) | Square matrix multiplication with shared memory tiling, TILE=16 and TILE=32 compared |
| [`kernels/04-transpose-naive`](kernels/04-transpose-naive) | Matrix transpose, direct global memory access |
| [`kernels/05-transpose-coalesced`](kernels/05-transpose-coalesced) | Matrix transpose via shared memory tile, with and without bank-conflict padding |
| [`kernels/06-parallel-sum-naive`](kernels/06-parallel-sum-naive) | Sum reduction, shared-memory tree, one element per thread |
| [`kernels/07-parallel-sum-warp`](kernels/07-parallel-sum-warp) | Sum reduction with `__shfl_down_sync`, 1 vs 8 elements per thread |
| [`kernels/08-histogram-atomic`](kernels/08-histogram-atomic) | 256-bin byte histogram, global atomics vs per-block shared-memory bins |
| [`kernels/09-softmax-1d`](kernels/09-softmax-1d) | Numerically stable row-wise softmax, three-pass vs online |
| [`kernels/10-streamed-pipeline`](kernels/10-streamed-pipeline) | H2D / kernel / D2H split across CUDA streams, pinned memory, nsys timeline |

Notes: [`memory-coalescing.md`](notes/memory-coalescing.md),
[`warp_primitives.md`](notes/warp_primitives.md).
