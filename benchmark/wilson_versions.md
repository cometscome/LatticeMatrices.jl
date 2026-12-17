# Wilson D with native storage in 1.2.11 and 1.3.0 dev

Both versions use the default spinor and gauge field constructors, without
a `layout` keyword. The comparison measures the effect of upgrading for
existing callers. For a full solve with convergence and residual checks,
see [Wilson conjugate gradient](wilson_cg_versions.md).
See [layout choices](../LAYOUTS.md#wilson-benchmarks)
for separate experiments with alternative storage.

![CPU and GPU times for the two package versions, grouped by halo update](wilson_versions.svg)

Each row compares median times per full `mul!(y, D, x)`. Time change
is relative to 1.2.11. Speedup is the old time divided by the new time.
The spinor-only update represents a solver with a fixed gauge field.

## 24⁴

| Device | Input halos refreshed | 1.2.11 (ms) | 1.3.0 dev (ms) | Time change | Speedup |
|---|---|---:|---:|---:|---:|
| CPU | None | 63.3445 | 45.5340 | -28.1% | 1.39× |
| CPU | Spinor | 72.6119 | 48.8274 | -32.8% | 1.49× |
| CPU | Spinor + 4 links | 100.6714 | 76.6627 | -23.8% | 1.31× |
| GPU | None | 0.6266 | 0.5572 | -11.1% | 1.12× |
| GPU | Spinor | 0.8169 | 0.6317 | -22.7% | 1.29× |
| GPU | Spinor + 4 links | 1.0625 | 0.9627 | -9.4% | 1.10× |

## 12⁴

| Device | Input halos refreshed | 1.2.11 (ms) | 1.3.0 dev (ms) | Time change | Speedup |
|---|---|---:|---:|---:|---:|
| CPU | None | 3.8928 | 2.6892 | -30.9% | 1.45× |
| CPU | Spinor | 4.7210 | 2.9064 | -38.4% | 1.62× |
| CPU | Spinor + 4 links | 7.0318 | 5.2529 | -25.3% | 1.34× |
| GPU | None | 0.0767 | 0.0699 | -8.8% | 1.10× |
| GPU | Spinor | 0.1181 | 0.0751 | -36.4% | 1.57× |
| GPU | Spinor + 4 links | 0.2610 | 0.2173 | -16.7% | 1.20× |

## Measurement details

- The registered 1.2.11 source matched Julia General's tree hash
  `8bd3edeca6497b680d355c2b4d1f15dae76c0185`. The 1.3.0 development
  code was at `1f7a362`. Only the benchmark driver was updated for
  this comparison. Both environments used the same dependency versions.
- On 2026-12-17, the Threads backend used one Julia thread pinned to
  CPU 15 of an Intel Xeon Gold 6526Y. CUDA used GPU 0 of an NVIDIA RTX
  PRO 6000 Blackwell Max-Q. Julia 1.12.7, JACC 1.5.1, CUDA.jl 6.6.0.
- One MPI rank, ComplexF64, three colors, four spins, κ = 0.08, halo
  width one, antiperiodic time for spinors and periodic links. Each run
  used the same random inputs (Xoshiro seed 163). Halo refreshes were
  local copies. No inter-rank transfers were measured.
- The [driver](wilson_layouts.jl) marks selected fields dirty outside
  the timed interval. The actual halo updates happen inside `mul!`.
  The CPU timer includes synchronization. CUDA events delimit each
  application on the stream. No output halo refresh is included.
- Each backend ran four fresh processes in the order 1.2.11, 1.3.0 dev,
  1.3.0 dev, 1.2.11. After three warmups per condition, each process
  measured 30 CPU or 600 GPU trials per size and condition. Medians
  pool the two runs per version. The [CSV](wilson_versions.csv)
  includes each run's median and the pooled 10th and 90th percentiles.
  Clocks were unlocked on this shared host.
- Validation compared the full complex output at every site against
  the first 1.2.11 run on the same backend and lattice size. The largest
  absolute difference across all cases was 9.16e-16.

## Reproduction

Use the current driver for both versions. Set `OLD` and `NEW` to the
two Julia project directories for the same backend. Repeat for the
other backend. Use 600 trials and omit `taskset -c 15` on CUDA.

```sh
ref=$(mktemp -d)
export WILSON_TRIALS=30
run_wilson() {
    taskset -c 15 julia -t1 --project="$1" benchmark/wilson_layouts.jl --native-only --with-halo
}
WILSON_WRITE_REFERENCE="$ref" run_wilson "$OLD" > old1.csv
WILSON_READ_REFERENCE="$ref" run_wilson "$NEW" > new1.csv
WILSON_READ_REFERENCE="$ref" run_wilson "$NEW" > new2.csv
WILSON_READ_REFERENCE="$ref" run_wilson "$OLD" > old2.csv
```

Group the `ms` column by version, backend, lattice size and operation.
Run `julia benchmark/plot_wilson_layouts.jl` to regenerate the chart
from the summary CSV.
