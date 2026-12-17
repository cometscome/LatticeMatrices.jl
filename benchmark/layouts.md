# Standard layout on the CPU and GPU

Measured on 2026-12-17 with Julia 1.12.7 and JACC 1.5.1. Both fields use
ComplexF64, three colors, four spins, a halo of one and one rank. The default
field is a `LatticeMatrix_standard`. The general field is a
`LatticeMatrix_general` with `StandardLayout()`. Both pass the same native
array and indexer types to the same kernels. The benchmark compares the
results after warmup.

## Elapsed time per operation

Entries are median ± median absolute deviation in milliseconds. The last
column is the median of the paired changes, 100 × (general/default − 1).
Pairing accounts for timing drift between the two runs.
The table pools two runs per backend. The CPU used one Julia thread pinned
to CPU 15 on an Intel Xeon Gold 6526Y. The GPU used CUDA.jl 6.6.0 on one
NVIDIA RTX PRO 6000 Blackwell Max-Q. The GPU was shared with other jobs.
The variation in the reduction timings limits conclusions about small
performance differences.

| Backend | L | Operation | Default (ms) | General (ms) | Paired change |
|---|---:|---|---:|---:|---:|
| threads | 12 | axpby | 1.040509 ± 0.037987 | 1.043518 ± 0.041716 | +0.35% |
| threads | 12 | dot | 0.397223 ± 0.021882 | 0.392993 ± 0.025084 | -2.27% |
| threads | 12 | halo | 0.243563 ± 0.014255 | 0.243813 ± 0.011759 | -0.05% |
| threads | 12 | wilson | 2.955311 ± 0.165874 | 2.969554 ± 0.161080 | -1.79% |
| threads | 24 | axpby | 18.995813 ± 1.298055 | 18.901291 ± 1.279094 | +0.30% |
| threads | 24 | dot | 10.986962 ± 0.495504 | 11.062240 ± 0.521759 | +0.49% |
| threads | 24 | halo | 3.856605 ± 0.114421 | 3.849601 ± 0.154429 | +0.37% |
| threads | 24 | wilson | 48.407856 ± 2.735006 | 49.041533 ± 2.760904 | -0.15% |
| cuda | 12 | axpby | 0.053152 ± 0.016064 | 0.051952 ± 0.015136 | -0.03% |
| cuda | 12 | dot | 0.341632 ± 0.233920 | 0.328224 ± 0.220896 | -0.09% |
| cuda | 12 | halo | 0.012512 ± 0.001536 | 0.012704 ± 0.001600 | +0.87% |
| cuda | 12 | wilson | 0.063552 ± 0.001568 | 0.063584 ± 0.001536 | +0.05% |
| cuda | 24 | axpby | 0.607488 ± 0.225040 | 0.606736 ± 0.226592 | -0.18% |
| cuda | 24 | dot | 0.537232 ± 0.302944 | 0.501568 ± 0.261456 | -0.13% |
| cuda | 24 | halo | 0.030960 ± 0.008080 | 0.031024 ± 0.008144 | -0.25% |
| cuda | 24 | wilson | 0.510128 ± 0.002400 | 0.512064 ± 0.002432 | +0.37% |

## Reproduction

Run [layouts.jl](layouts.jl) in environments pointing at this checkout, one
configured for JACC Threads and one for JACC CUDA. The latter must also have
CUDA.jl installed. Each measurement uses a lattice of size L⁴. The benchmark
excludes construction, data transfer, compilation and four warmups. Each
pair alternates which field runs first. Wilson uses resident links and an
input field with clean halos. The halo benchmark measures local boundary
updates separately.

```sh
julia -t1 --project=PATH_TO_THREADS_ENV benchmark/layouts.jl
julia -t1 --project=PATH_TO_CUDA_ENV benchmark/layouts.jl --events
```

The CPU uses 31 synchronized host samples per run, each averaging three calls
at L=12 or one at L=24. CUDA events bracket individual calls, with 201
samples per run. The event timings include any waits between the events.
They do not measure MPI communication.

[Per-run statistics](layout_timings.csv) also include synchronized host timings on
the original ed750ad checkout (use `--baseline` with the same script) and a
host-timed CUDA run after implementation. Shared GPU time varied substantially
across runs. Compare like clocks and use the alternating pairs within each
run to assess layout overhead. The second run includes the final changes to
packed fields and the domain-wall operator. Neither run times a packed field.
