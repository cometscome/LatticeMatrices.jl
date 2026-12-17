# Wilson D after reusing physical site addresses

See the [follow-up measurements with halo updates and parity kernels](wilson_halo.md).

The 24⁴ CPU median for even-odd storage fell from 509.62 to 38.29 ms.
The original layout took 44.83 ms. On CUDA the original took 0.510 ms,
and the four packed configurations took 0.549 to 0.576 ms when gauge
links and spinors shared the layout.

For three colors, each packed spinor or link site supplies a base offset
and a component stride. Projection reuses the address for all 12 spinor
components and matrix multiplication reuses it for all nine link entries.
The four forward links share one center address when their layout matches.
The center spinor and output also share an address. No lattice-sized table
is allocated. The original and general standard fields use native array
indexing. Custom layouts keep their logical indexing.

## Matched spinor and link layouts

Each time is a median in milliseconds for a full Wilson application with
clean halos. Speedup divides the [previous median](wilson_layouts.md)
by the new median for that configuration. The GPU was shared, and the
previous packed timings had long tails. These ratios describe the two
runs on this system. For choosing a layout, compare the current medians
within the same run.

### 24⁴

| Layout | CPU before | CPU now | Speedup | GPU before | GPU now | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Original | 44.8294 | 44.8301 | 1.00× | 0.5124 | 0.5100 | 1.00× |
| General standard | 44.6189 | 44.7528 | 1.00× | 0.5138 | 0.5100 | 1.01× |
| Even-odd | 509.6202 | 38.2854 | 13.31× | 6.4704 | 0.5757 | 11.24× |
| Site-first | 666.7707 | 60.9423 | 10.94× | 5.6239 | 0.5569 | 10.10× |
| Blocked 8 | 488.4670 | 57.4992 | 8.50× | 5.7720 | 0.5589 | 10.33× |
| Blocked 32 | 576.6766 | 73.9418 | 7.80× | 5.8509 | 0.5491 | 10.65× |

### 12⁴

| Layout | CPU before | CPU now | Speedup | GPU before | GPU now | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Original | 2.9376 | 2.9324 | 1.00× | 0.0657 | 0.0655 | 1.00× |
| General standard | 2.9586 | 2.9615 | 1.00× | 0.0657 | 0.0656 | 1.00× |
| Even-odd | 31.4688 | 2.4062 | 13.08× | 0.2416 | 0.0678 | 3.56× |
| Site-first | 29.7778 | 3.2375 | 9.20× | 0.2316 | 0.0673 | 3.44× |
| Blocked 8 | 30.5969 | 3.7016 | 8.27× | 0.2259 | 0.0674 | 3.35× |
| Blocked 32 | 33.3852 | 4.2777 | 7.80× | 0.2216 | 0.0674 | 3.29× |

With matched links, the general standard median was within 1% of the
original in all four cases. The CPU native code for the original single-site
Wilson kernel matched the version at `e1c467b` at both sizes with debugging
information omitted. The CUDA PTX differed. The original CUDA medians
changed from 0.0657 to 0.0655 ms at 12⁴ and from 0.5124 to 0.5100 ms at 24⁴.

## Original link storage, varying spinor storage

### 24⁴

| Layout | CPU before | CPU now | Speedup | GPU before | GPU now | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Original | 44.9209 | 44.5213 | 1.01× | 0.5058 | 0.5061 | 1.00× |
| General standard | 44.8392 | 44.6901 | 1.00× | 0.5060 | 0.5061 | 1.00× |
| Even-odd | 224.6220 | 36.5012 | 6.15× | 5.1970 | 0.5144 | 10.10× |
| Site-first | 206.1109 | 47.0223 | 4.38× | 5.1379 | 0.4940 | 10.40× |
| Blocked 8 | 201.6370 | 51.3440 | 3.93× | 5.1953 | 0.4937 | 10.52× |
| Blocked 32 | 230.4101 | 54.7421 | 4.21× | 5.1248 | 0.4916 | 10.42× |

With original links, even-odd spinors were fastest on the CPU. On CUDA
the three site-first and blocked results were within 3% of the original.
The 24⁴ CUDA Blocked 32 P10–P90 range was 0.4873–0.7171 ms.
Small differences in these medians should be interpreted cautiously.

## Forced spinor halo update

### 24⁴

| Layout | CPU before | CPU now | Speedup | GPU before | GPU now | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Original | 3.6752 | 3.5372 | 1.04× | 0.0325 | 0.0313 | 1.04× |
| General standard | 3.6590 | 3.5570 | 1.03× | 0.0324 | 0.0319 | 1.02× |
| Even-odd | 33.8123 | 6.8516 | 4.93× | 2.1875 | 0.0638 | 34.27× |
| Site-first | 38.0811 | 7.7438 | 4.92× | 2.8548 | 0.0408 | 69.97× |
| Blocked 8 | 34.1470 | 8.0682 | 4.23× | 2.0880 | 0.0515 | 40.57× |
| Blocked 32 | 36.0293 | 7.9786 | 4.52× | 1.8876 | 0.0430 | 43.92× |

This separate measurement calls `set_halo!` on the input spinor. For a
single rank, four-dimensional packed fields with boundary factors in
{−1, 0, 1} copy faces, edges and corners directly from the core in one
launch. Other boundary factors and distributed fields keep the slab
exchange. The Wilson tables exclude these times.

## Measurement and reproduction

The [benchmark script](wilson_layouts.jl) and [method](wilson_layouts.md#method)
are unchanged. The 2026-12-17 run used Julia 1.12.7, JACC 1.5.1, one
rank, ComplexF64, three colors, four spins and κ = 0.08. Even-odd changes
the order in memory. Each application evaluates both parities.
The CPU was an Intel Xeon Gold 6526Y with one thread pinned to CPU 15.
CUDA.jl 6.6.0 used one shared NVIDIA RTX PRO 6000 Blackwell Max-Q.
After three warmups, each configuration had 18 synchronized CPU samples
or 120 CUDA event samples. Every output had zero maximum absolute error
against the original on the same backend. All input halos matched exactly.

The [results CSV](wilson_address_timings.csv) includes both sizes for
all three comparisons, dispersion and ratios to the original layout in
the same run. The [prior CSV](wilson_layout_timings.csv) uses the same
column order. Its `links` and `layout` headers were corrected to match
the existing data. Run both [commands](wilson_layouts.md#reproduction)
in each backend environment to collect new samples.
