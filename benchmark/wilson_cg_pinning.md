# Wilson CG with one CPU available to CUDA

A Linux process restricted to a single CPU could spend several milliseconds
waiting for a GPU operation that took a fraction of a millisecond. This
affected the [earlier 1.3.0 development measurements](wilson_cg_versions.md#additional-gpu-check-on-12⁴).
The solver now checks the calling thread's allowed CPUs once per solve.
It leaves the process affinity and global CUDA settings unchanged.

## Time to convergence

All 268 measured solves took **46 iterations**. We independently applied
D and D† to the solution after timing. The maximum relative residual was
below 8.146e-11 for a tolerance of 1e-10. The [individual samples](wilson_cg_pinning.csv)
include both the recurrence and independently evaluated residuals.

![Median CUDA solve times before and after the fix](wilson_cg_pinning.svg)

The table shows median milliseconds per solve. Speedup is the median
before the fix divided by the median after it.

| Execution | 12⁴ before | 12⁴ after | Speedup | 24⁴ before | 24⁴ after | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| CPU, 1 thread | 627.13 | 482.00 | 1.30× | 7,781.22 | 7,844.81 | 0.99× |
| CPU, 8 threads | 75.41 | 74.68 | 1.01× | 1,734.25 | 1,729.47 | 1.00× |
| CUDA, CPU 15 | 321.95 | 14.37 | 22.40× | 1,340.23 | 84.42 | 15.88× |
| CUDA, CPUs 14–15 | 24.63 | 21.43 | 1.15× | 105.47 | 99.78 | 1.06× |
| CUDA, unrestricted | 18.88 | 15.09 | 1.25× | 105.24 | 99.85 | 1.05× |

The 12⁴ single-thread CPU results varied substantially across processes.
The three run medians were 473.27, 635.54 and 627.13 ms before the fix and
474.69, 486.63 and 469.00 ms after it. We do not attribute the pooled
12⁴ CPU difference to a change in the algorithm.
In a separate comparison of the optimized LLVM output for the native CPU
CG loop, the instruction counts by opcode and sequence of direct calls
matched. The CUDA dispatch helpers compiled away. Treat small differences
in the CPU medians as inconclusive.

## Why CPU affinity mattered

CUDA.jl 6.6.0 briefly polls for completion in its default stream wait.
If the GPU is still busy, GPUToolbox can hand the wait to a worker.
With all threads sharing one CPU, scheduling that worker and resuming
the caller can dominate a short GPU operation. The asynchronous Wilson
applications queue D and D† back to back. A subsequent synchronous JACC
reduction can therefore encounter more outstanding work than a reduction
in isolation.

We tested this with the [wait probe](wilson_cg_wait.jl) on GPU 1.
These are medians in **microseconds** across 50 calls, with blocking
stream waits delimiting the timed operation. We changed the allowed CPUs
of all host threads in the same Julia process.

| Operation | 12⁴ CPU 12 | 12⁴ CPUs 11–12 | 24⁴ CPU 12 | 24⁴ CPUs 11–12 |
|---|---:|---:|---:|---:|
| D†D | 144 | 144 | 1,058 | 1,064 |
| Dot alone | 53 | 54 | 90 | 96 |
| D†D then dot | 6,999 | 229 | 6,999 | 1,382 |
| D†D then blocking stream wait then dot | 199 | 200 | 1,192 | 1,219 |
| D†D then default stream wait | 6,999 | 164 | 6,999 | 1,304 |
| Standalone axpby! | 38 | 38 | 6,999 | 149 |

A default wait reproduced the delay even without a dot product. Waiting
directly on the stream removed the delay. On 24⁴ the standalone vector
update also crossed the polling threshold, so adding a barrier only
after D†D left much of the slowdown in place.

## Solver change and scope

The CUDA extension queues vector updates on the operator stream and reuses
one JACC reduction workspace per solve. Before reading each scalar it waits
on that stream, using `blocking=true` when Linux reports one available CPU.
With multiple CPUs the wait remains cooperative. Halo invalidation and
the MPI sum after each local dot product are preserved.

This path covers `cg!` and its explicit-workspace `solve!` wrapper for
`DdagDOp(WilsonDiracOperator4D(...), temp)` with matching ComplexF64 CUDA
spinors, three colors, four spins and halo width one. CPU and generic
operator solves keep their ordinary linear algebra methods. The same
fallback applies if the JACC reducer or CUDA blocking wait is unavailable.
Standalone `dot`, `axpby!` and user-supplied operators retain their prior
synchronization behavior.

As an additional check we changed GPU 1's process affinity between solves
on 12⁴. The medians of ten solves each were 14.28 ms on CPU 12, 19.01 ms
on CPUs 10–12 and 14.26 ms back on CPU 12.

## Reproduction

We used the [same driver](wilson_cg_versions.jl) and [problem setup](wilson_cg_versions.md#setup)
as the version comparison on 2026-12-17. This includes random SU(3) links,
κ = 0.12, native storage, one rank, a zero initial guess and all halo updates.
Timing includes the solver's internal reduction workspace setup and ends at
GPU completion. The CPU is a Xeon Gold 6526Y and GPU 0 is an RTX PRO 6000
Blackwell Max-Q. Julia 1.12.7, JACC 1.5.1 and CUDA.jl 6.6.0 were identical
across the runs.

Run the following commands once per project in each pass. Pass one used
the original revision `2933565` followed by the fix. Pass two ran the fix
first and reversed the GPU command order. Given the variation on 12⁴,
we also repeated the single-thread CPU command alone in a third pass,
original first. All measurements are included. The second pass used `a2909e2`,
which also checks matching local sizes and skips the unused search direction
update at the iteration limit. Neither case was triggered by these solves.
Each command started a fresh process and warmed up once per size. CPU and
GPU measurements could overlap on this shared host. Small differences can
reflect run-to-run variation.

```sh
export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
CG_TRIALS=3 taskset -c 13 julia -t1 --project=CPU_ENV benchmark/wilson_cg_versions.jl
CG_TRIALS=5 taskset -c 16-18,21-25 julia -t8 --project=CPU_ENV benchmark/wilson_cg_versions.jl
CG_TRIALS=8 taskset -c 15 julia -t1 --project=GPU_ENV benchmark/wilson_cg_versions.jl
CG_TRIALS=8 taskset -c 14-15 julia -t1 --project=GPU_ENV benchmark/wilson_cg_versions.jl
CG_TRIALS=8 julia -t1 --project=GPU_ENV benchmark/wilson_cg_versions.jl
```

The combined CSV adds `revision`, `run` and `affinity` to the driver output.
A plus sign joins CPU ranges in the affinity column.
Run `julia benchmark/plot_wilson_cg.jl` to regenerate the charts. For a
standalone check of each wait mode, run the probe with the desired host
CPU masks.

```sh
CUDA_VISIBLE_DEVICES=1 taskset -c 12 julia -t1 --project=GPU_ENV benchmark/wilson_cg_wait.jl
CUDA_VISIBLE_DEVICES=1 taskset -c 11-12 julia -t1 --project=GPU_ENV benchmark/wilson_cg_wait.jl
```
