# Wilson D including halo updates

All entries are medians in milliseconds. Each sample times a single
`mul!(y, D, x)` including any halo updates that the operator performs.
The columns distinguish three states immediately before the call.

- **Clean** means the input and links already have up-to-date halos.
- **Spinor** means the input spinor requires a halo update. The four gauge
  links are unchanged. This represents repeated applications at fixed gauge.
- **All** means the input spinor and all four links require halo updates.
  Link storage stays fixed even when the contents are marked dirty.

Dirty flags are set before timing. Neither the preceding core writes nor a
refresh of the output halo is timed. The output is ready for local reads.
These are direct measurements, so cache reuse and launch ordering can affect
the difference between columns. On one rank an update is a local boundary
copy. This experiment does not measure inter-rank communication.

## 24⁴

### Spinors and gauge links in the same layout

| Spinor | CPU clean | CPU spinor | CPU all | GPU clean | GPU spinor | GPU all |
|---|---:|---:|---:|---:|---:|---:|
| Original | 45.0069 | 48.5583 | 76.0125 | 0.5100 | 0.5376 | 0.6973 |
| General standard | 44.9051 | 48.5156 | 76.0227 | 0.5106 | 0.5374 | 0.6954 |
| Even-odd | 37.7018 | 44.5371 | 71.0884 | 0.5756 | 0.6355 | 0.8508 |
| Site-first | 61.5572 | 69.2533 | 94.8676 | 0.5534 | 0.5922 | 0.7050 |
| Blocked 8 | 57.9228 | 65.7744 | 92.9043 | 0.5553 | 0.6037 | 0.7406 |
| Blocked 32 | 73.9150 | 81.8987 | 107.5309 | 0.5506 | 0.5885 | 0.7073 |

### Original gauge links, varying spinor layout

| Spinor | CPU clean | CPU spinor | CPU all | GPU clean | GPU spinor | GPU all |
|---|---:|---:|---:|---:|---:|---:|
| Original | 44.7502 | 48.3625 | 75.6486 | 0.5023 | 0.5293 | 0.6830 |
| General standard | 44.7763 | 48.4352 | 75.7936 | 0.5024 | 0.5308 | 0.6831 |
| Even-odd | 36.6378 | 43.5436 | 70.7664 | 0.5085 | 0.5709 | 0.7292 |
| Site-first | 46.7204 | 54.5104 | 81.7649 | 0.4895 | 0.5211 | 0.6806 |
| Blocked 8 | 49.1518 | 57.4365 | 84.5085 | 0.4855 | 0.5286 | 0.6907 |
| Blocked 32 | 51.9344 | 60.0313 | 87.1321 | 0.4860 | 0.5209 | 0.6806 |

## 12⁴

### Spinors and gauge links in the same layout

| Spinor | CPU clean | CPU spinor | CPU all | GPU clean | GPU spinor | GPU all |
|---|---:|---:|---:|---:|---:|---:|
| Original | 2.9653 | 3.4195 | 6.7965 | 0.0657 | 0.0685 | 0.5320 |
| General standard | 2.9652 | 3.4187 | 6.7891 | 0.0656 | 0.0685 | 0.4649 |
| Even-odd | 2.3865 | 3.1321 | 5.8845 | 0.0679 | 0.0888 | 0.1658 |
| Site-first | 3.2774 | 3.9058 | 6.2929 | 0.0674 | 0.0763 | 0.1114 |
| Blocked 8 | 3.7208 | 4.4975 | 7.2376 | 0.0675 | 0.0780 | 0.1129 |
| Blocked 32 | 4.3207 | 5.1084 | 7.7722 | 0.0674 | 0.0763 | 0.1118 |

### Original gauge links, varying spinor layout

| Spinor | CPU clean | CPU spinor | CPU all | GPU clean | GPU spinor | GPU all |
|---|---:|---:|---:|---:|---:|---:|
| Original | 2.7658 | 3.2346 | 5.5051 | 0.0640 | 0.0681 | 0.1690 |
| General standard | 2.7671 | 3.2355 | 5.5031 | 0.0638 | 0.0682 | 0.1692 |
| Even-odd | 2.2808 | 3.0379 | 5.3049 | 0.0640 | 0.0865 | 0.1890 |
| Site-first | 2.4397 | 3.1851 | 5.4336 | 0.0636 | 0.0741 | 0.1750 |
| Blocked 8 | 2.9022 | 3.6855 | 5.9403 | 0.0637 | 0.0744 | 0.1765 |
| Blocked 32 | 3.1598 | 3.9404 | 6.2061 | 0.0638 | 0.0742 | 0.1748 |

## Even-odd kernel experiment at 24⁴

The [prototype](wilson_evenodd.jl) traverses half the lattice per launch.
For this experiment the first dimension is compressed. A thread recovers
its x coordinate from the requested output parity and the other three
coordinates. It reuses the package's Wilson projection, link product and
reconstruction. Both the original and even-odd link layouts are supported.
The prototype assumes one rank, even extents in all four directions,
three colors, unit halo width and four-dimensional checkerboarding.

| Device | Links | Full D | Full D split | Odd output only | Even Schur |
|---|---|---:|---:|---:|---:|
| CPU | Even-odd | 44.7836 | 55.9740 | 28.9630 | 60.5623 |
| CPU | Original | 43.1353 | 65.1247 | 34.0569 | 70.5391 |
| GPU | Even-odd | 0.6334 | 0.8555 | 0.4365 | 0.8974 |
| GPU | Original | 0.5700 | 0.7694 | 0.3977 | 0.8135 |

Every sample starts with a stale input spinor halo and clean links.
The first two columns compute the same full Wilson output. The split
version launches two kernels and refreshes the input halo once. Splitting
the full application increased its median in all four 24⁴ comparisons.

For `D = I − κH`, the odd-only operation computes `zₒ = κ Hₒₑ xₑ`.
The even Schur operation computes `xₑ − κ Hₑₒ zₒ` and refreshes the
intermediate halo as well. The prototype uses full spinor halo updates
for both fields. These two columns represent different operations from
full D. They cannot establish the speed of a preconditioned solve.
A solver comparison would also include the transformed right-hand side,
iteration count at equal residual, and reconstruction of the odd solution.

The full split result agreed exactly with the original layout. The
opposite output parity stayed untouched for the restricted kernels.
The reference for the Schur result applies the original `Donly` twice
with its factor of 1/2 accounted for. The largest absolute error was
8.88e-16.

## Sampling and reproduction

Measured on 2026-12-17 with Julia 1.12.7, JACC 1.5.1 and CUDA.jl 6.6.0.
The [layout script](wilson_layouts.jl) uses the [same inputs](wilson_layouts.md#method)
for all layouts. All full Wilson results agreed exactly with the original
clean-halo output on their own backend. The runs used ComplexF64, κ = 0.08,
one rank, periodic links and antiperiodic time for spinors. The six
layouts rotate through the measurement order after three warmups.

CPU times use an Intel Xeon Gold 6526Y with a single Julia thread pinned
to CPU 15. The layout tables pool three batches of 18 synchronized
samples. Run-to-run variation was visible even for identical inputs.
For the original 24⁴ layout with spinor halo updates, batch medians were
52.91, 48.55, 48.40 ms in the matched series and 48.39, 48.18, 48.38 ms
in the original-link series. Compare layouts within each table.
The separate parity experiment uses 18 CPU samples per case.

GPU timings use 120 synchronized CUDA event samples per case on a shared
NVIDIA RTX PRO 6000 Blackwell Max-Q. Some trials had long delays,
especially when updating all four links. Small differences among GPU
medians do not establish a ranking. The [CSV](wilson_halo_timings.csv)
includes P10, P90, median absolute deviation and the ratio to the original
layout for the same operation and series. The parity experiment has its
own full D control and no ratio for unlike operators.

Use a Threads or CUDA project loading this checkout. For the CPU layout
tables collect three batches, including fresh allocations for each batch.
The parity experiment runs once per backend and link choice.

```sh
julia -t1 --project=PATH_TO_ENV benchmark/wilson_layouts.jl --with-halo > matched.csv
julia -t1 --project=PATH_TO_ENV benchmark/wilson_layouts.jl --with-halo --spinor-only > fixed.csv
julia -t1 --project=PATH_TO_ENV benchmark/wilson_evenodd.jl > parity.csv
julia -t1 --project=PATH_TO_ENV benchmark/wilson_evenodd.jl --spinor-only > parity-fixed.csv
```
