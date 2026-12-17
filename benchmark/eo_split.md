# Even-odd split-complex Wilson kernel

The full SU(3) operator uses the same [split-complex specialization](../src/Operators/WilsonSplitComplex.jl)
for both site orders. Each parity contains an integer number of blocks.
The existing address calculation selects the parity and block before the
kernel reads the scalar planes. The operator still computes both output
parities in one launch. For one output parity see [Wilson hopping](../LAYOUTS.md#parity-views-and-wilson-hopping).

## Reading the tables

All times are median milliseconds per `mul!(y, D, x)`. **Native** omits
the layout keyword, **EO** uses `EvenOddLayout()`, **Split** uses
`SplitComplexLayout{32}()` and **EO + Split** uses
`EvenOddLayout(SplitComplexLayout{32}())`. Matched links follow the
spinor layout. Native links always retain the original gauge storage.

The last three columns compare EO + Split on commit `03a6965` with the
specialized kernel, measured separately on the same machine. Negative
changes indicate less time. The first three timings come from the
updated run. [Full results and P10–P90 ranges](eo_split_timings.csv)
are available for all four layouts in both runs.

## Spinor halo update

Only the spinor halo is stale, as in a solver with unchanged gauge links.

### 24⁴

| Device | Links | Native | EO | Split | EO + Split before | EO + Split after | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 48.9291 | 44.8712 | 118.7718 | 160.0408 | 132.4449 | -17.2% |
| CPU | Native | 49.9961 | 44.3578 | 82.7873 | 111.0371 | 92.0224 | -17.1% |
| GPU | Matched | 0.6319 | 0.6725 | 0.6424 | 0.7254 | 0.6559 | -9.6% |
| GPU | Native | 0.6491 | 0.6386 | 0.5622 | 0.6472 | 0.5606 | -13.4% |

### 12⁴

| Device | Links | Native | EO | Split | EO + Split before | EO + Split after | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 3.2887 | 3.0478 | 5.8190 | 9.4757 | 6.5121 | -31.3% |
| CPU | Native | 3.3350 | 3.0909 | 5.1822 | 6.7475 | 5.3247 | -21.1% |
| GPU | Matched | 0.0763 | 0.0855 | 0.0855 | 0.0896 | 0.0874 | -2.5% |
| GPU | Native | 0.0798 | 0.0844 | 0.0831 | 0.0864 | 0.0835 | -3.4% |

At 24⁴, the specialization reduced EO + Split time by about 17% on
the CPU and 10–13% on the GPU. Native links gave the shortest EO + Split
times on both devices. Plain EO remained faster on the CPU.

## Spinor and four link halo updates

All five input halos are stale. Native links still need refreshing here.

### 24⁴

| Device | Links | Native | EO | Split | EO + Split before | EO + Split after | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 77.5767 | 71.1127 | 159.1594 | 195.2902 | 172.2671 | -11.8% |
| CPU | Native | 76.9641 | 71.3738 | 108.8891 | 136.6028 | 118.3362 | -13.4% |
| GPU | Matched | 1.2364 | 0.9117 | 0.7782 | 0.8665 | 0.7946 | -8.3% |
| GPU | Native | 1.0120 | 1.0150 | 0.9418 | 1.0329 | 0.9365 | -9.3% |

### 12⁴

| Device | Links | Native | EO | Split | EO + Split before | EO + Split after | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 6.6893 | 5.8348 | 9.4535 | 13.2917 | 10.4088 | -21.7% |
| CPU | Native | 5.7557 | 5.4753 | 7.6529 | 9.1686 | 7.6898 | -16.1% |
| GPU | Matched | 0.2813 | 0.1626 | 0.1536 | 0.1597 | 0.1556 | -2.5% |
| GPU | Native | 0.2564 | 0.2607 | 0.2592 | 0.2279 | 0.2593 | +13.8% |

At 12⁴ on the GPU with native links, the absolute EO + Split median
increased from 0.2279 to 0.2593 ms. The native control in the same runs
also increased from 0.2174 to 0.2564 ms. These timings alone cannot
separate a kernel change from system load or clock variation.

## GPU cross-check on 24⁴

A separate run on GPU 1 of the same model rotated three configurations
in one process for 600 trials each. Median times are in milliseconds.

| Spinors | Gauge links | Spinor halo | All five halos |
|---|---|---:|---:|
| Native | Native | 0.6015 | 1.1112 |
| EO + Split | EO + Split | 0.6048 | 0.7764 |
| EO + Split | Native | 0.5184 | 1.0354 |

With only the spinor halo refreshed, EO + Split spinors with native links
took 14% less time than native fields. With all five halos refreshed,
matching EO + Split layouts took 30% less time than native fields.
Run the [three-way comparison](wilson_split_repeat.jl) with
`julia -t1 --project=PATH_TO_ENV benchmark/wilson_split_repeat.jl --with-halo --eo-split`.

## Clean halos

### 24⁴

| Device | Links | Native | EO | Split | EO + Split before | EO + Split after | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 45.0685 | 38.1048 | 106.9057 | 146.7682 | 120.4273 | -17.9% |
| CPU | Native | 46.1512 | 37.4561 | 71.4504 | 99.6600 | 80.8439 | -18.9% |
| GPU | Matched | 0.5652 | 0.6292 | 0.5592 | 0.6379 | 0.5626 | -11.8% |
| GPU | Native | 0.5552 | 0.5567 | 0.4824 | 0.5662 | 0.4807 | -15.1% |

### 12⁴

| Device | Links | Native | EO | Split | EO + Split before | EO + Split after | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 2.9128 | 2.3888 | 4.7898 | 8.3598 | 5.4271 | -35.1% |
| CPU | Native | 2.8615 | 2.3445 | 4.1018 | 5.5935 | 4.2284 | -24.4% |
| GPU | Matched | 0.0709 | 0.0736 | 0.0700 | 0.0733 | 0.0708 | -3.4% |
| GPU | Native | 0.0722 | 0.0731 | 0.0672 | 0.0691 | 0.0672 | -2.8% |

## Reproduction

Measurements on 2026-12-17 used Julia 1.12.7, JACC 1.5.1, CUDA.jl 6.6.0,
one Julia thread on CPU 15 of an Intel Xeon Gold 6526Y or CUDA events on
GPU 0 of an NVIDIA RTX PRO 6000 Blackwell Max-Q. This was a shared host
with unlocked clocks. One MPI rank performs local boundary copies. Each
case uses ComplexF64, κ = 0.08, halo width one, periodic links, a spinor
antiperiodic in time and random seed 163. The benchmark invalidates
halos before timing and includes their refresh in D. Timings exclude
reordering and the output halo update. All checked outputs and padded
spinors agreed exactly with native storage on their respective backends.

Load the target package revision in a Threads or CUDA project. Use the
current [driver](wilson_layouts.jl) for both revisions. It runs three
warmups and rotates measurement order. The four-layout suite uses 20 CPU
or 120 GPU trials per case. CPU runs used `taskset -c 15`.

```sh
julia -t1 --project=PATH_TO_ENV benchmark/wilson_layouts.jl --with-halo --eo-split > matched.csv
julia -t1 --project=PATH_TO_ENV benchmark/wilson_layouts.jl --with-halo --eo-split --spinor-only > native.csv
```

For the unaffected layouts we compared CPU assembly and CUDA PTX of
the Wilson site kernel at both sizes. After normalizing generated names
and addresses, native, site-first, blocked, plain EO, EO site-first and
EO blocked were unchanged. Standalone split storage also had unchanged
PTX. Its CPU assembly differed only in temporary stack locations.

The [guide charts](../LAYOUTS.md#wilson-benchmarks) use an independent
nine-layout run. Replace `--eo-split` with `--all-layouts` in the two
commands above for 18 CPU or 126 GPU trials per case. The additional
layouts change the timing order, so use comparisons within a run. The
[summary](wilson_all_layouts.csv) gives the median and inclusive 10th
and 90th percentiles over trials grouped by backend, L, operation,
links and layout. Run `julia benchmark/plot_wilson_layouts.jl` to
regenerate both charts from that file.
