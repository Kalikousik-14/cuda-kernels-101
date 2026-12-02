# Streamed Pipeline (Copy / Compute Overlap)

## Problem

Copy 128 MB of floats to the GPU, run a kernel on it, copy 128 MB back —
and try to hide the copies behind the kernel by splitting the work into
chunks on several CUDA streams.

## Design decisions

- Host buffers use `cudaMallocHost` (pinned memory). `cudaMemcpyAsync`
  from normal pageable memory isn't truly async, so pinned memory is
  required for any overlap.
- The data is split into `streamCount` equal chunks. Chunk `s` goes on
  stream `s`: H2D copy, kernel, D2H copy. In theory, while chunk 1 is
  copying in, chunk 0's kernel can run, and so on.
- `streams=1` is the baseline — one chunk, everything in order.
- The kernel evaluates a polynomial with `iters` steps of `y = y*x + 0.5`
  per element. `iters` controls how much compute there is to hide:
  - `iters=64`: kernel ~1 ms, copies ~46 ms. Almost nothing to overlap.
  - `iters=4096`: kernel ~30 ms, copies ~46 ms. Perfect overlap would
    bring the total from ~76 ms down to ~50 ms.
- The output is checked against a CPU version on every 101st element
  (the full check at `iters=4096` would take minutes on CPU).

## Results

32M floats (128 MB each way), 5-run average after a warm-up:

| iters | streams=1 | streams=2 | streams=4 | streams=8 | Correct |
|---|---|---|---|---|---|
| 64 | ~47.1 ms | ~47.2-47.4 ms | ~47.6-48.1 ms | ~48.8-49.1 ms | yes |
| 4096 | ~75.0-75.2 ms | ~78-85 ms | ~80.6-82.3 ms | ~78.6-81.8 ms | yes |

**Streams didn't help at all — `streams=1` is the fastest in every case.**

The nsys timeline explains it. I exported the per-operation GPU trace
(`nsys stats -r cuda_gpu_trace`) and added up, per run, how long kernels
and copies actually run at the same time. The summary totals are in
`benchmarks/profiling/streamed_pipeline_nsys_stats.txt`.

| Config | Kernel | H2D | D2H | Kernel overlapping a copy | H2D overlapping D2H |
|---|---|---|---|---|---|
| iters=4096, streams=1 | 29.7 ms | 23.3 ms | 23.5 ms | 0 ms | 0 ms |
| iters=4096, streams=4 | 34.8 ms | 26.5 ms | 29.4 ms | **0 ms** | **0 ms** |

Zero. The streams are set up correctly, but nothing runs concurrently —
every copy and kernel goes one after another.

Two reasons:

1. **One copy engine.** `cudaDeviceProp::asyncEngineCount` is 1 on this
   GPU, so H2D and D2H can never run at the same time. That alone is
   expected for a GeForce laptop part.
2. **No copy/compute overlap under WSL2.** One copy engine should still
   allow a copy to run next to a kernel. It doesn't here. This machine
   runs CUDA through WSL2, where the GPU is driven by the Windows (WDDM)
   driver, and my best guess is that its scheduling serialises the work.
   I can't confirm that without running the same binary on native Linux.

The kernel also gets slower when split into chunks (29.7 ms → 34.8 ms at
4 streams). Each chunk launch is smaller, and with no overlap there's
nothing to gain in exchange.

PCIe throughput itself is ~5.4-5.8 GB/s per direction (from the nsys
memcpy numbers), well below the PCIe 4.0 x8/x16 theoretical rate. That is
probably WSL2 as well, but again I haven't compared against native Linux.

## What could be optimized next

- Run the same binary on native Linux (or Windows native) to separate
  "WSL2 limitation" from "my code".
- If the GPU work is inside a bigger pipeline, the better fix on this
  setup is to avoid the round trips altogether — keep data on the GPU
  between kernels instead of copying out and back.

## References

- CUDA C++ Programming Guide §3.2.8 (Asynchronous Concurrent Execution)
- NVIDIA blog, "How to Overlap Data Transfers in CUDA C/C++"
