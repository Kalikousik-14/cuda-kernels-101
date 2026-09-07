# Hardware

Everything in this repo is measured on one machine:

- GPU: NVIDIA GeForce RTX 3060 Laptop GPU
- Architecture: Ampere, compute capability 8.6 (sm_86)
- VRAM: 6 GB (6144 MiB reported)
- SMs: 30, 128 FP32 cores per SM → 3840 CUDA cores
- Base clock (queried via `cudaGetDeviceProperties`): 1282 MHz
- Memory: GDDR6, 192-bit bus, 6001 MHz (driver-reported)
- Power limit: 100 W (this is a TGP-limited mobile part, not the desktop RTX 3060)
- Environment: WSL2 on Windows, driver 596.49, CUDA toolkit 12.6

## Theoretical peaks

I don't use spec-sheet numbers for these — I queried `cudaDeviceProp` directly on
this machine and computed peaks from what the runtime actually reports, since
that's more trustworthy than a marketing page and matches how this GPU is
actually running under WSL2's virtualized clocks.

**Memory bandwidth**

```
peak_GBps = 2 * memoryClockRate_kHz * 1000 * (memoryBusWidth / 8) / 1e9
          = 2 * 6001e6 * (192 / 8) / 1e9
          = 288 GB/s
```

This is the standard NVIDIA `deviceQuery`-style formula (the factor of 2 accounts
for DDR). Note this is lower than the ~360 GB/s figure often quoted for "RTX
3060" — that number is for the desktop 12 GB card, which uses faster GDDR6 on
the same 192-bit bus. The laptop part in this machine is memory-clocked lower.

**FP32 compute**

```
peak_GFLOPS = cores * 2 FLOPs/cycle (FMA) * clock_GHz
            = 3840 * 2 * 1.282
            = 9846 GFLOPS  (~9.85 TFLOPS)
```

The 2 FLOPs/cycle accounts for fused multiply-add. I used the base clock from
`cudaGetDeviceProperties` rather than `nvidia-smi`'s reported max clock (2100
MHz), because that max-clock figure is unrealistic for this chip and looks
like a WSL2 passthrough artifact — `nvidia-smi` under WSL2 doesn't reliably
report real GPU clock state. The 1282 MHz base clock is also the number the
runtime itself uses for scheduling, so it's the more defensible baseline even
if actual boost clock under load is somewhat higher.

## Why this matters

A kernel's raw time or GFLOPS number means nothing on its own — "584 GFLOPS"
sounds fine until you know the ceiling is 9846 GFLOPS and this kernel is
using 6% of it. Every results table in this repo reports percent of one of
these two peaks, because that's the only way to tell whether a kernel is
actually good or just running.

These peaks are also two different ceilings for two different failure modes:
a kernel bottlenecked on memory traffic should be judged against the 288 GB/s
bandwidth ceiling, and a kernel bottlenecked on arithmetic should be judged
against the 9846 GFLOPS compute ceiling. Which ceiling applies depends on the
kernel's arithmetic intensity — see each kernel's README for that
classification.

## Profiling limitations

`ncu` and `nsys` are both installed (CUDA 12.6 toolkit) but neither gives full
GPU-level counter data in this WSL2 setup — `ncu` fails with
`ERR_NVGPUCTRPERM` (no permission to read GPU performance counters), and
`nsys` skips CUDA kernel/memory trace sections entirely. Details and what
partial data I could capture are in `benchmarks/profiling/README.md`. All
numbers in this repo come from `cudaEvent_t` wall-clock timing, not from a
profiler.
