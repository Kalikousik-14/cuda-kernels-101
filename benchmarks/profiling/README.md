## Profiling status on this machine

Both `ncu` and `nsys` work now, but getting there took two separate fixes —
they were blocked for different reasons.

**`ncu`** failed with `ERR_NVGPUCTRPERM` at first — no permission to read GPU
performance counters. That's not fixable from inside WSL2 with a modprobe
option like on native Linux, since the driver here is owned by the Windows
host. The actual fix: on Windows, open NVIDIA Control Panel → Desktop menu →
enable "Developer Settings" → "Manage GPU Performance Counters" → allow
access to all users. After that, `ncu --set basic ./vector_add` runs clean
and returns real counters (memory throughput, compute throughput, occupancy,
register usage, all of it).

**`nsys`** needed a different fix. The default `nsys` on PATH is version
2024.5.1, bundled with the CUDA 12.6 toolkit, and it still can't capture
GPU-side data even with the `ncu` permission fixed — every run prints
`SKIPPED: does not contain CUDA kernel data`. That's a known WSL2-specific
bug: CUPTI's GPU↔CPU timestamp conversion breaks under WSL2's virtualized
clocks, and it wasn't fixed until Nsight Systems 2024.7+. There's a newer
build already on this machine that isn't on PATH:
`/opt/nvidia/nsight-systems/2025.6.3/bin/nsys`. That one captures real
kernel timing and memcpy breakdowns. Use that path instead of the bare
`nsys` command until PATH gets updated to point at it.

Older logs in this folder (`vector_add_nsys_stats.txt`,
`matrix_mul_naive_nsys_stats.txt`) are from before either fix, so they only
have CPU-side API timing (`cuda_api_sum`, `osrt_sum`) — no kernel data. Kept
them as-is rather than rewriting history; they're dated by what worked at
the time. New profiling runs should use the working setup above and land in
this folder as fresh logs.

The bandwidth and GFLOPS numbers in the kernel READMEs still come from
`cudaEvent_t` wall-clock timing, not from the profiler — that part hasn't
changed. What's new is that `ncu`/`nsys` can now confirm or challenge those
numbers with real hardware counters instead of guesses.

First real payoff: `transpose_naive_ncu.txt`, `transpose_coalesced_ncu.txt`,
and `transpose_coalesced_bank_conflicts_ncu.txt` (from
`kernels/05-transpose-coalesced`) show the shared-memory bank-conflict
counter directly — the unpadded tile has about 200x more load conflicts
than the padded one. That's the first number in this repo measured with a
real hardware counter instead of inferred from timing alone.
