# Matrix Transpose (Naive)

## Problem

`output[col][row] = input[row][col]` for a square matrix. No arithmetic at
all — every element is read once and written once, so this kernel is pure
memory movement. That's the point of writing it: unlike matmul, there's
nothing else to blame if it's slow.

## Design decisions

2D grid and 16x16 thread blocks, same shape as `matrix_mul_naive`. One
thread per element, no loop — the whole kernel body is one read and one
write. Correctness is checked with an exact `!=` comparison against a CPU
reference rather than a float tolerance, since transpose does no arithmetic
that could introduce rounding error.

## Complexity

Memory-bound, and specifically bad at it: the read is coalesced (consecutive
threads read consecutive addresses from `input`), but the write is not.
`output[col * height + row]` — consecutive threads (varying `col`) write to
addresses `height` floats apart, not adjacent. The memory controller can't
combine those into one transaction, so the write is the bottleneck.

## Results

From `ncu --set basic` (see `benchmarks/profiling/transpose_naive_ncu.txt`
for the full output):

| Size | Memory Throughput | DRAM Throughput | Compute Throughput |
|---|---|---|---|
| 4096x4096 | 59.86% | 40.98% | 14.46% |
| 8192x8192 | 60.34% | 38.16% | 14.03% |

Wall-clock (`cudaEvent_t`, 20-launch average) bandwidth at 4096x4096:
~118-153 GB/s across runs, about 41-53% of this GPU's 288 GB/s peak.

The gap between "Memory Throughput" (~60%, the speed-of-light metric across
the whole memory hierarchy) and "DRAM Throughput" (~39-41%, the actual bus)
is the tell: this kernel isn't even fully DRAM-bound. Something upstream in
the memory pipeline — the L1TEX unit handling the scattered write pattern —
is the real ceiling, and DRAM itself is sitting under-used below it.

## What could be optimized next

See [`05-transpose-coalesced`](../05-transpose-coalesced) — staging the
transpose through a shared-memory tile fixes the write pattern, and the
profiling there shows exactly what changes.

## References

- PMPP §4 (Memory and Data Locality) — coalescing
- CUDA C++ Best Practices Guide §9: Memory Optimizations
