# Wilson conjugate gradient in 1.2.11 and 1.3.0 dev

These measurements predate the CUDA wait fix. See the
[updated comparison against 1.2.11](wilson_cg_retest.md) for the current
results and the [CPU affinity investigation](wilson_cg_pinning.md)
for the effect of the fix within 1.3.0 dev.

The [benchmark](wilson_cg_versions.jl) calls `LatticeMatrices.cg!` on
`DdagDOp(WilsonDiracOperator4D(U, κ), temp)`. It solves **D†D x = b**
from a zero initial guess with native storage and no preconditioner.
The times below are measured end to end, including halo refreshes, the
initial operator application, vector updates, dot products, convergence
checks and final synchronization.

All 304 timed solves in the main comparison converged in **46 iterations**. After each
solve we evaluated D and D† again and checked `norm(D†D x - b) / norm(b)`.
The largest recomputed relative residual was
8.145e-11, below the requested 1e-10.

![Median Wilson CG solve times relative to 1.2.11](wilson_cg_versions.svg)

The tables show the median of all timed solves per configuration. Time
change is relative to 1.2.11. Speedup is the old median divided by the
new median.

## 24⁴

| Device | 1.2.11 (ms) | 1.3.0 dev (ms) | Time change | Speedup |
|---|---:|---:|---:|---:|
| CPU, 1 thread | 10171.54 | 7821.99 | -23.1% | 1.30× |
| CPU, 8 threads | 2613.67 | 1734.21 | -33.6% | 1.51× |
| GPU | 111.63 | 105.21 | -5.7% | 1.06× |

## 12⁴

| Device | 1.2.11 (ms) | 1.3.0 dev (ms) | Time change | Speedup |
|---|---:|---:|---:|---:|
| CPU, 1 thread | 648.16 | 488.01 | -24.7% | 1.33× |
| CPU, 8 threads | 198.28 | 74.47 | -62.4% | 2.66× |
| GPU | 21.17 | 22.85 | +7.9% | 0.93× |

## Run-to-run variation

Each run used a fresh Julia process. The first two runs per configuration
followed the order 1.2.11, 1.3.0 dev, 1.3.0 dev, 1.2.11. At 12⁴ the first
two GPU runs of 1.3.0 dev disagreed on the size and direction of the
change. We added a third run of each GPU version, development first,
keeping all samples. [Per-solve times, iteration counts and residuals](wilson_cg_versions.csv)
are available for both sizes.

| Device | Lattice | Version | First (ms) | Second (ms) | Third (ms) |
|---|---|---|---:|---:|---:|
| CPU, 1 thread | 24⁴ | 1.2.11 | 10207.51 | 10135.58 | — |
| CPU, 1 thread | 24⁴ | 1.3.0 | 7787.52 | 7849.13 | — |
| CPU, 1 thread | 12⁴ | 1.2.11 | 646.60 | 648.37 | — |
| CPU, 1 thread | 12⁴ | 1.3.0 | 485.74 | 505.50 | — |
| CPU, 8 threads | 24⁴ | 1.2.11 | 2613.62 | 2613.71 | — |
| CPU, 8 threads | 24⁴ | 1.3.0 | 1730.50 | 1738.70 | — |
| CPU, 8 threads | 12⁴ | 1.2.11 | 207.80 | 183.83 | — |
| CPU, 8 threads | 12⁴ | 1.3.0 | 74.76 | 73.83 | — |
| GPU | 24⁴ | 1.2.11 | 111.88 | 111.45 | 111.53 |
| GPU | 24⁴ | 1.3.0 | 105.32 | 104.18 | 105.31 |
| GPU | 12⁴ | 1.2.11 | 21.18 | 21.13 | 21.16 |
| GPU | 12⁴ | 1.3.0 | 23.35 | 16.89 | 23.23 |

## Additional GPU check on 12⁴

To check the sensitivity of the 12⁴ result, we pinned the GPU process
to CPU 15 and ran 200 consecutive solves per version on GPU 0, starting
with 1.2.11. Both the host affinity and run length changed. These
[400 extra samples](wilson_cg_gpu_check.csv) are separate from the
main comparison. Each solve took 46 iterations and passed the same
independent residual test.

| Version | First 20 (ms) | Remaining 180 (ms) | All 200 (ms) |
|---|---:|---:|---:|
| 1.2.11 | 20.90 | 21.23 | 21.08 |
| 1.3.0 | 324.72 | 322.96 | 322.96 |

Run the following once per CUDA environment to repeat this check.

```sh
CUDA_VISIBLE_DEVICES=0 taskset -c 15 julia -t1 --project=GPU_ENV -e 'include("benchmark/wilson_cg_versions.jl"); benchmark(12, 0.12, 200)'
```

### Changing CPU affinity within one CUDA process

We started one process per version with `taskset -c 15 julia -t1` on
GPU 0. After a warmup solve, we changed the allowed CPUs of **all host
threads** of that process with `taskset -apc` in the order shown. We
kept the Julia thread count at one, reused the same problem and ran
one untimed solve followed by 20 measured solves at each step.

| Version | CPUs 14–15 | CPU 15 | CPUs 14–15 again | CPUs 0–31 |
|---|---:|---:|---:|---:|
| 1.2.11 | 20.68 | 20.72 | 22.60 | 22.65 |
| 1.3.0 | 22.76 | 317.37 | 22.16 | 22.78 |

The medians in milliseconds and [individual observations](wilson_cg_affinity.csv)
show a large slowdown when the entire 1.3.0 dev CUDA process is
restricted to one CPU. Allowing two cores again restored the earlier
timing in the same process. The test isolates sensitivity to CPU affinity
on this host. It does not identify the underlying runtime mechanism.

## Setup

- Registered LatticeMatrices 1.2.11 and development revision `0cee8e4`
  used the same dependencies, including Julia 1.12.7 and JACC 1.5.1.
  CUDA used CUDA.jl 6.6.0. Measurements were taken on 2026-12-17.
- ComplexF64, Nc = 3, κ = 0.12, halo width one, periodic gauge links,
  antiperiodic time boundary for spinors. The driver generates the same
  Gaussian source and random SU(3) links on the host with Xoshiro seed
  163 for each size. The links are fixed across iterations and solves.
  Each size uses a single hot gauge field. Performance on equilibrated
  gauge ensembles can differ.
- The stopping rule uses `rtol=1e-10`, `atol=0`, `maxiter=5000`.
  Each solve used 47 applications of D†D including the initial residual.
  Gauge construction, workspace allocation, zeroing the initial guess,
  one warmup solve per size and run, and independent residual checks
  are outside the measured time.
- One rank on a shared host. The two CPU series ran on separate sockets
  of an Intel Xeon Gold 6526Y system. The GPU series used an NVIDIA RTX
  PRO 6000 Blackwell Max-Q (GPU 0). Measurements could overlap across
  devices and clock rates were unlocked. Compare versions within a row.
  The GPU timer measures host elapsed time through device completion.
- The [single Wilson application](wilson_versions.md) used κ = 0.08 and
  a different workload. Its speedup does not directly predict time to
  convergence.

## Reproduction

Use the current driver with a Julia project for each version and backend.
For the timing order above, repeat each CPU command twice per version
and the GPU command three times per version. Save each run separately.

```sh
CG_TRIALS=3 taskset -c 15 julia -t1 --project=CPU_ENV benchmark/wilson_cg_versions.jl
CG_TRIALS=5 taskset -c 16-18,21-25 julia -t8 --project=CPU_ENV benchmark/wilson_cg_versions.jl
CG_TRIALS=20 CUDA_VISIBLE_DEVICES=0 julia -t1 --project=GPU_ENV benchmark/wilson_cg_versions.jl
```

The driver writes CSV to stdout and warmup diagnostics to stderr. The
combined CSV adds a `run` column numbering the processes within each
version and device. Run `julia benchmark/plot_wilson_cg.jl` to regenerate
the chart from the combined data.
