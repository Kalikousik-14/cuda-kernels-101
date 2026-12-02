# Memory coalescing

When a warp issues a global memory instruction, the 32 threads in that warp
each want to read or write their own address. The memory controller doesn't
serve 32 separate requests — it serves them as a small number of memory
transactions, each covering a contiguous chunk of memory (typically 32 or
128 bytes). If the 32 addresses the warp asks for happen to fall inside one
of those chunks, the hardware satisfies the whole warp with one transaction.
If they're scattered across memory instead, the hardware has to issue one
transaction per distinct chunk touched, and the effective bandwidth drops
proportionally. That's memory coalescing: whether a warp's access pattern
lines up with how the memory controller actually moves data.

The vector add kernel in this repo (`kernels/01-vector-add`) is a clean
example of what coalescing looks like when it works. Thread `i` reads
`inputA[i]` and `inputB[i]` and writes `result[i]` — consecutive threads
touch consecutive addresses, so every warp's access is a single contiguous
128-byte-ish block. At 100,000,000 elements this kernel sustains ~230 GB/s
(20-launch average) against a computed peak of 288 GB/s on this GPU — about
80% of peak. That's close
to the ceiling because there's nothing for the access pattern to lose:
every byte moved off the bus is a byte the kernel actually needed.

The naive matrix multiply (`kernels/02-matrix-mul-naive`) shows the other
side of this. `matrixA[row * matrixSize + k]` is read with `row` varying
across threads in a warp while `k` is fixed for a given loop iteration —
since `matrixSize` is much larger than the warp's thread span in that
dimension, adjacent threads in a warp end up reading addresses that are
`matrixSize` floats apart, not adjacent. That's a strided access, and it
does not coalesce. The `matrixB` read is coalesced (threads vary in `col`,
which is the fast-moving index), but the `matrixA` read isn't, and the
kernel has no shared memory to cache either one across threads. Combined
with the redundant re-reads described in that kernel's README, this is a
big part of why it only reaches about 6% of this GPU's FP32 peak instead of
something closer to compute-bound territory.

The practical takeaway: coalescing isn't a micro-optimization to bolt on
later, it's a property of how you assign array indices to `threadIdx`. Get
that assignment right — so that consecutive threads read consecutive
addresses — and you get most of the achievable bandwidth for free, no
special tricks required. Get it wrong and no amount of raw compute
throughput will save you, because the kernel is waiting on memory
transactions the whole time.
