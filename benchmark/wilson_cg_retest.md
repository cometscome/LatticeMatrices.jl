# Wilson CG in 1.2.11 and 1.3.0 dev after the CUDA wait fix

This comparison uses fresh runs of the registered 1.2.11 release and
1.3.0 development revision `e21070f` including the [CUDA wait fix](wilson_cg_pinning.md).
The [earlier version comparison](wilson_cg_versions.md) used a different
development revision. No timings from that comparison enter these results.

![Median Wilson CG times for two CPU thread counts and two CUDA host affinity settings](wilson_cg_retest.svg)

## Time to convergence

Times are medians of all measured solves in milliseconds. The speedup
is the median for 1.2.11 divided by the median for 1.3.0 dev in the same
row. Each bar uses its own row's 1.2.11 time as the reference.

### 24⁴

| Execution | 1.2.11 (ms) | 1.3.0 dev (ms) | Time change | Speedup |
|---|---:|---:|---:|---:|
| CPU, 1 thread | 10,200.39 | 7,884.53 | -22.7% | 1.29× |
| CPU, 8 threads | 2,624.33 | 1,732.21 | -34.0% | 1.52× |
| GPU, unrestricted | 110.31 | 100.14 | -9.2% | 1.10× |
| GPU, CPU 15 only | 1,639.16 | 85.54 | -94.8% | 19.16× |

### 12⁴

| Execution | 1.2.11 (ms) | 1.3.0 dev (ms) | Time change | Speedup |
|---|---:|---:|---:|---:|
| CPU, 1 thread | 650.77 | 481.23 | -26.1% | 1.35× |
| CPU, 8 threads | 185.64 | 73.66 | -60.3% | 2.52× |
| GPU, unrestricted | 20.74 | 21.38 | +3.1% | 0.97× |
| GPU, CPU 15 only | 20.75 | 14.28 | -31.2% | 1.45× |

### Effect of CPU affinity on CUDA

On 24⁴, restricting all host threads to one CPU changed the median from
110.31 to 1,639.16 ms in 1.2.11 and from 100.14 to 85.54 ms
in 1.3.0 dev. The large speedup under pinning mainly reflects the
slowdown of the older build with a single host CPU. With unrestricted
host affinity the speedup was 1.10×. These are elapsed solve times
including CPU waits. They do not measure the throughput of the Wilson
kernel alone.

The CUDA wait fix queues vector updates on the operator stream and
reuses a reduction workspace. When only one Linux CPU is available,
the calling thread waits for each scalar result directly. See the
[wait measurements and scope](wilson_cg_pinning.md#why-cpu-affinity-mattered).

## Individual runs

Each cell lists the median of one Julia process in milliseconds.
All 256 main solves converged in **46 iterations**. We recomputed
`norm(D†D x - b) / norm(b)` independently after every timed call.
The largest value was below 8.146e-11, within the requested 1e-10.
[Download the per-solve data](wilson_cg_retest.csv) including both
residuals and the iteration count.

| Execution | Lattice | 1.2.11 run 1 | 1.2.11 run 2 | 1.3.0 run 1 | 1.3.0 run 2 |
|---|---|---:|---:|---:|---:|
| CPU, 1 thread | 24⁴ | 10,178.73 | 10,233.81 | 7,937.83 | 7,849.93 |
| CPU, 8 threads | 24⁴ | 2,636.03 | 2,617.29 | 1,739.44 | 1,726.11 |
| GPU, unrestricted | 24⁴ | 110.65 | 109.64 | 100.14 | 100.17 |
| GPU, CPU 15 only | 24⁴ | 1,640.69 | 1,635.20 | 85.51 | 85.58 |
| CPU, 1 thread | 12⁴ | 651.46 | 645.52 | 481.76 | 480.69 |
| CPU, 8 threads | 12⁴ | 186.22 | 182.60 | 73.64 | 74.04 |
| GPU, unrestricted | 12⁴ | 20.79 | 20.63 | 20.94 | 21.66 |
| GPU, CPU 15 only | 12⁴ | 20.83 | 20.65 | 14.27 | 14.29 |

### Longer run on 12⁴ with unrestricted GPU host affinity

The unrestricted 12⁴ GPU medians were close in the main comparison.
To check sensitivity to the process and run length we started one
more unrestricted process per version on GPU 0 and timed 200 consecutive
solves each, starting with 1.3.0 dev. These [400 additional samples](wilson_cg_retest_long.csv)
are separate from the main tables and chart. All took 46 iterations
and passed the independent residual check.

| Version | Median (ms) | 10th percentile (ms) | 90th percentile (ms) |
|---|---:|---:|---:|
| 1.2.11 | 20.60 | 20.53 | 20.92 |
| 1.3.0 | 20.29 | 19.24 | 21.15 |

The main comparison measured a 3.1% increase for 1.3.0 dev, while the
longer check measured a 1.5% decrease. The direction changed between
processes. These runs do not establish a consistent speedup for an
unrestricted GPU process on 12⁴.

Run this command once with each GPU project to repeat that check.

```sh
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 julia -t1 --project="$GPU_ENV" -e 'include("benchmark/wilson_cg_versions.jl"); benchmark(12, 0.12, 200)'
```

## Method

- Tested on 2026-12-17 with Julia 1.12.7, JACC 1.5.1, CUDA.jl 6.6.0,
  Intel Xeon Gold 6526Y CPUs and NVIDIA RTX PRO 6000 Blackwell Max-Q
  GPU 0. The two projects for each backend used the same dependency
  versions apart from LatticeMatrices.
- One rank, native storage, ComplexF64, three colors, four spins and a
  one-site halo. The [driver](wilson_cg_versions.jl) constructs a Gaussian
  source and hot SU(3) links with Xoshiro seed 163 for each size. The
  gauge field is periodic and the spinor is antiperiodic in time.
- `cg!` solves `D†D x = b` from zero with κ = 0.12, no preconditioner,
  `rtol=1e-10`, `atol=0` and `maxiter=5000`. The time includes 47 D†D
  applications counting the initial residual, halo refreshes, vector
  updates, reductions, solver-internal setup and final synchronization.
  Field construction, clearing the initial guess, one warmup solve per
  size per process and independent residual checks are outside the timer.
- For each condition the process order was 1.2.11, 1.3.0, 1.3.0, 1.2.11.
  CPU runs used 3 solves per size per process with one thread and 5 with
  eight threads. GPU runs used 12, always with one Julia compute thread.
  In the first pass the pinned process ran first for each version.
  We reversed the two affinity settings in the second pass.
- GPU runs used the same device sequentially. The unrestricted processes
  could use CPUs 0–31. For the pinned runs, `taskset` restricted the whole
  process to CPU 15 from startup. CPU and GPU runs could overlap on this
  shared host. Clock rates were unlocked. A single gauge configuration
  and these two sizes do not characterize all workloads.

## Reproduction

Set `CPU_ENV` and `GPU_ENV` to the Julia project paths for the target
version with the JACC Threads and CUDA backends respectively. Repeat the
commands in the order above and save the output from each process separately.

```sh
export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
driver=benchmark/wilson_cg_versions.jl
CG_TRIALS=3 taskset -c 13 julia -t1 --project="$CPU_ENV" "$driver"
CG_TRIALS=5 taskset -c 16-18,21-25 julia -t8 --project="$CPU_ENV" "$driver"
CG_TRIALS=12 taskset -c 15 julia -t1 --project="$GPU_ENV" "$driver"
CG_TRIALS=12 julia -t1 --project="$GPU_ENV" "$driver"
```

The combined CSV adds `run` and `affinity` to the driver's columns.
`normal` means unrestricted and `+` joins CPU ranges. Regenerate the
chart from the combined data with `julia benchmark/plot_wilson_cg.jl`.
