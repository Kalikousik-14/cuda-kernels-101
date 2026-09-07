## Profiling status on this machine

`nsys` and `ncu` are both installed (CUDA 12.6 toolkit), but neither gives full
GPU-level data in this WSL2 setup:

- `ncu --set basic ./vector_add` fails with `ERR_NVGPUCTRPERM` — the user does
  not have permission to access GPU performance counters. This normally needs
  either running as root or setting `NVreg_RestrictProfilingToAdminUsers=0` on
  the NVIDIA kernel module. Under WSL2 the driver is owned by the Windows
  host, so this isn't something I can fix from inside the Linux side without
  changing Windows-level driver settings.
- `nsys profile` runs and produces a report, but `cuda_gpu_kern_sum`,
  `cuda_gpu_mem_time_sum`, and `cuda_gpu_mem_size_sum` are all skipped —
  "does not contain CUDA kernel data." `nsys status -e` confirms system-wide
  profiling is disabled in this environment (`CPU Profiling Environment
  (system-wide): Fail`).

What `nsys` does capture is the CPU-side CUDA API trace (`cuda_api_sum`,
`osrt_sum`) — timings for `cudaMalloc`, `cudaMemcpy`, `cudaLaunchKernel`,
etc. Those are saved as text in this folder:

- `vector_add_nsys_stats.txt`
- `matrix_mul_naive_nsys_stats.txt`

No kernel-level occupancy, achieved-bandwidth-%, or SM-utilization numbers
are in this repo, because I couldn't actually measure them here. The
bandwidth and GFLOPS numbers in the kernel READMEs come from `cudaEvent_t`
wall-clock timing around the kernel launch, not from the profiler.

If I get GPU counter access working later (likely means running native
Linux, or finding the right WSL2/driver permission flag), I'll add real
`ncu` output here instead of this note.
