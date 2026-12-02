# Warp primitives

A warp is 32 threads that the SM schedules together. They share one
instruction stream, so when one thread in a warp runs an instruction, all
32 run it (or sit masked off). Warp primitives are instructions that use
that fact to let the 32 threads talk to each other directly, without going
through shared memory.

## Shuffle

`__shfl_down_sync(mask, value, offset)` — every thread gets `value` from the
thread `offset` lanes above it. Lane 0 gets lane 4's value when `offset = 4`,
lane 1 gets lane 5's, and so on. Lanes near the top that have no lane above
them just get their own value back.

That's all a reduction needs:

```
offset 16: lane i adds lane i+16  -> lanes 0-15 hold sums of 2
offset 8:  lane i adds lane i+8   -> lanes 0-7 hold sums of 4
...
offset 1:  lane 0 adds lane 1     -> lane 0 holds the sum of 32
```

5 instructions, no shared memory, no `__syncthreads()`. The data moves
register to register inside the SM.

The other variants work the same way: `__shfl_up_sync` (from the lane
below, used for scans), `__shfl_xor_sync` (from lane `i ^ offset`, which
leaves the result in every lane instead of only lane 0), and `__shfl_sync`
(from any lane you name, i.e. a broadcast).

## The mask

The first argument says which lanes take part. `0xffffffff` means all 32.
Since Volta, threads in a warp can be at different points in the code, so
the hardware can't assume all 32 are there — the mask is how you promise
they are. If a lane in the mask doesn't reach the shuffle, the result is
undefined. That's why the old `__shfl_down` without `_sync` is gone.

## Vote and ballot

- `__ballot_sync(mask, pred)` — returns a 32-bit int, bit `i` set if lane
  `i`'s `pred` was true.
- `__any_sync` / `__all_sync` — true if any / all lanes had `pred` true.
- `__popc(__ballot_sync(...))` counts how many lanes said yes.

These are useful for things like stream compaction (each lane works out
where to write by counting the set bits below it), or for skipping work
when no lane in the warp needs it.

## What I measured

From [`07-parallel-sum-warp`](../kernels/07-parallel-sum-warp), at 64M
floats under `ncu`:

| Version | Duration | Instructions |
|---|---|---|
| Shared-memory tree (`06`) | 5.15 ms | 211M |
| Warp shuffle, 1 element/thread | 2.45 ms | 68M |
| Warp shuffle, 8 elements/thread | 0.96 ms | 19M |

The shuffle alone gave 2.1x, by cutting instructions about 3x. The naive
tree wasn't memory-bound — it was busy doing shared loads, stores and
barriers. The last version hits 97.7% DRAM throughput, so there's nothing
left to win there.

[`09-softmax-1d`](../kernels/09-softmax-1d) reuses the same shuffle for
both max and sum. The online version shuffles a `(max, sum)` pair, which
shows the pattern isn't only for `+` — any operation that combines two
partial results in any order works.

## Things that tripped me up

- `blockDim.x / 32` warps per block, and the second-level reduction only
  reads that many slots. Lanes above that have to put in the identity
  value (`0` for sum, `-FLT_MAX` for max), or they add garbage.
- After a block reduction that writes the result to `scratch[0]`, you need
  a `__syncthreads()` after everyone reads it, before the next reduction
  reuses `scratch`. Otherwise warp 0 can overwrite it while another warp
  is still reading.
