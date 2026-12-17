# Wilson D across storage layouts

See the [follow-up measurements after address reuse](wilson_address.md).

The original layout and the explicit general standard layout were fastest
on both backends. Every candidate produced the same logical Wilson output
as its backend's original field at both sizes. The maximum absolute difference
was zero. This comparison covers the implementation at e67a2a1.

## Spinors and gauge links in the same layout

Each cell gives the median in milliseconds per full Wilson application and
the ratio to the original median on the same device and grid. Lower is faster.

| Layout | CPU 12⁴ | CPU 24⁴ | GPU 12⁴ | GPU 24⁴ |
|---|---:|---:|---:|---:|
| Original | 2.9376 (1.00×) | 44.8294 (1.00×) | 0.0657 (1.00×) | 0.5124 (1.00×) |
| General standard | 2.9586 (1.01×) | 44.6189 (1.00×) | 0.0657 (1.00×) | 0.5138 (1.00×) |
| Even-odd | 31.4688 (10.71×) | 509.6202 (11.37×) | 0.2416 (3.68×) | 6.4704 (12.63×) |
| Site-first | 29.7778 (10.14×) | 666.7707 (14.87×) | 0.2316 (3.52×) | 5.6239 (10.98×) |
| Blocked 8 | 30.5969 (10.42×) | 488.4670 (10.90×) | 0.2259 (3.44×) | 5.7720 (11.26×) |
| Blocked 32 | 33.3852 (11.36×) | 576.6766 (12.86×) | 0.2216 (3.37×) | 5.8509 (11.42×) |

At 24⁴ the CUDA measurements for packed fields had long tails. This GPU
was shared with other processes. The 10th to 90th percentile intervals
overlap, so these data do not establish a reliable ranking between packed
layouts. The original layout retained a clear advantage.

| CUDA 24⁴ | P10 (ms) | Median (ms) | P90 (ms) |
|---|---:|---:|---:|
| Original | 0.5083 | 0.5124 | 0.5166 |
| General standard | 0.5081 | 0.5138 | 0.5189 |
| Even-odd | 3.6303 | 6.4704 | 8.0497 |
| Site-first | 3.4472 | 5.6239 | 7.7752 |
| Blocked 8 | 3.5464 | 5.7720 | 7.9727 |
| Blocked 32 | 3.3518 | 5.8509 | 7.7517 |

## Only the input and output spinors change layout

The four gauge links stay in the original layout. This is a separate run
with its own baseline. Keeping links in native order reduced the packed
spinor cost, although the original spinors remained faster.

| Layout | CPU 12⁴ | CPU 24⁴ | GPU 12⁴ | GPU 24⁴ |
|---|---:|---:|---:|---:|
| Original | 2.7777 (1.00×) | 44.9209 (1.00×) | 0.0655 (1.00×) | 0.5058 (1.00×) |
| General standard | 2.7735 (1.00×) | 44.8392 (1.00×) | 0.0655 (1.00×) | 0.5060 (1.00×) |
| Even-odd | 14.0232 (5.05×) | 224.6220 (5.00×) | 0.1562 (2.39×) | 5.1970 (10.27×) |
| Site-first | 11.6211 (4.18×) | 206.1109 (4.59×) | 0.1562 (2.39×) | 5.1379 (10.16×) |
| Blocked 8 | 12.7618 (4.59×) | 201.6370 (4.49×) | 0.1548 (2.37×) | 5.1953 (10.27×) |
| Blocked 32 | 13.7054 (4.93×) | 230.4101 (5.13×) | 0.1533 (2.34×) | 5.1248 (10.13×) |

The [Wilson link reader](../src/Operators/WilsonDiracOperator.jl#L214)
uses a logical linear offset and reads the three rows of each SU(3) link.
For a packed array, each linear access goes back through Cartesian coordinates
and the [physical index mapping](../src/layouts.jl#L119). The same mapping
also runs on spinor accesses. The mixed-layout comparison suggests testing
a kernel that computes addresses once per site or neighbor and reuses them
across components. It does not isolate the individual costs of address
arithmetic and memory traffic.

## Local spinor halo update

These timings measure a separate forced update of the input spinor halo.
The packed path makes multiple face launches with synchronization. On this
shared GPU, waiting between launches can dominate the result. The halo times
are excluded from the Wilson tables.

| Layout | CPU 12⁴ | CPU 24⁴ | GPU 12⁴ | GPU 24⁴ |
|---|---:|---:|---:|---:|
| Original | 0.4086 (1.00×) | 3.6752 (1.00×) | 0.0064 (1.00×) | 0.0325 (1.00×) |
| General standard | 0.4251 (1.04×) | 3.6590 (1.00×) | 0.0064 (0.99×) | 0.0324 (1.00×) |
| Even-odd | 4.6208 (11.31×) | 33.8123 (9.20×) | 1.8827 (294.17×) | 2.1875 (67.22×) |
| Site-first | 4.5026 (11.02×) | 38.0811 (10.36×) | 1.8084 (282.56×) | 2.8548 (87.72×) |
| Blocked 8 | 4.4610 (10.92×) | 34.1470 (9.29×) | 2.4316 (379.94×) | 2.0880 (64.16×) |
| Blocked 32 | 4.5428 (11.12×) | 36.0293 (9.80×) | 1.7634 (275.53×) | 1.8876 (58.00×) |

## Method

- 2026-12-17, Julia 1.12.7, JACC 1.5.1, one rank, ComplexF64, three colors,
  four spins, κ = 0.08, halo width one. Spinors have antiperiodic temporal
  boundaries. Links are periodic. The inputs use identical Gaussian values
  seeded with 163, with four independent link fields.
- One full `mul!(y, D, x)` with clean halos per trial. Even-odd changes
  storage order only. All cases compute both parities without preconditioning.
  Allocation, reordering, transfers and correctness checks precede timing.
- CPU on Intel Xeon Gold 6526Y, one Julia thread pinned to CPU 15, 18
  synchronized wall-clock samples per case. GPU on one NVIDIA RTX PRO 6000
  Blackwell Max-Q with CUDA.jl 6.6.0, 120 CUDA event measurements per case.
- Three warmups per layout. The measurement order rotates through all six
  positions and reshuffles every six trials. The [timings CSV](wilson_layout_timings.csv)
  includes medians, median absolute deviations, P10/P90 and two comparisons.
  The tables use the ratio of medians. The last CSV column gives the median
  of within-round ratios.

## Reproduction

Use JACC projects configured for Threads and CUDA that load this checkout.
Run [the script](wilson_layouts.jl) with each project. The CUDA environment
also needs CUDA.jl. Set `WILSON_TRIALS` to override the sample count.

```sh
julia -t1 --project=PATH_TO_ENV benchmark/wilson_layouts.jl > matched.csv
julia -t1 --project=PATH_TO_ENV benchmark/wilson_layouts.jl --spinor-only > spinor.csv
```
