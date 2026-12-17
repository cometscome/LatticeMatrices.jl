# Wilson D with lexicographic split-complex storage

These measurements use `SplitComplexLayout{32}()` directly. The core
stores 32 consecutive real parts followed by 32 imaginary parts per
component. All five layouts follow lexicographic site order. Each call
applies the complete Wilson operator on both parities.

At 24⁴ with a changed input spinor and unchanged links, the split layout
took 3.14 times the original CPU time with matched links and 2.18 times
with original links. On the GPU the corresponding ratios were 1.088 and
0.996. With original links the GPU P10–P90 ranges overlapped substantially
(0.5820–0.6529 ms for split storage and 0.5505–0.6478 ms for the original).
This difference in medians does not establish a speedup.

Each table gives milliseconds per call, using the median. **Matched** uses
the spinor layout for all four links. **Original links** keeps native gauge
storage while changing the spinors. Those two series ran in separate
processes. Use the original row in the same column for comparisons.

## Spinor halo update

Input spinors need a halo refresh before each application. Link halos
remain valid, as in repeated applications within a fixed gauge field.

### 24⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 48.9550 | 49.1053 | 0.6298 | 0.6355 |
| General standard | 48.5543 | 49.2619 | 0.6288 | 0.6358 |
| Site-first | 68.9532 | 55.9323 | 0.6666 | 0.6231 |
| Blocked 32 | 83.2984 | 62.9626 | 0.6669 | 0.6249 |
| Split complex 32 | 153.4930 | 106.9932 | 0.6852 | 0.6329 |

### 12⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 3.4447 | 3.2469 | 0.0761 | 0.0799 |
| General standard | 3.4609 | 3.2604 | 0.0763 | 0.0796 |
| Site-first | 3.8843 | 3.2172 | 0.0779 | 0.0782 |
| Blocked 32 | 5.0837 | 3.9639 | 0.0791 | 0.0784 |
| Split complex 32 | 9.4502 | 6.5416 | 0.0893 | 0.0903 |

## Spinor and all four link halo updates

Here the operator refreshes all five input fields. In the original-links
series the storage policy remains fixed even when link halos are stale.
At 24⁴ the matched split layout reduced GPU time by about 29% compared
with the original. This result applies only to the all-fields refresh
case. Site-first and blocked storage had lower medians in that column.

### 24⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 76.7882 | 77.3008 | 1.1498 | 0.9613 |
| General standard | 76.3955 | 77.5326 | 1.1429 | 0.9708 |
| Site-first | 96.4907 | 84.0691 | 0.7491 | 0.9491 |
| Blocked 32 | 109.4927 | 91.6624 | 0.7534 | 0.9437 |
| Split complex 32 | 191.5224 | 135.1997 | 0.8186 | 1.0072 |

### 12⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 6.8802 | 5.6608 | 0.2293 | 0.2562 |
| General standard | 6.9126 | 5.6477 | 0.2266 | 0.2562 |
| Site-first | 6.3709 | 5.6577 | 0.1167 | 0.2538 |
| Blocked 32 | 7.8079 | 6.4239 | 0.1174 | 0.2542 |
| Split complex 32 | 13.2623 | 8.9989 | 0.1573 | 0.2659 |

## Clean halos

### 24⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 45.3345 | 45.2301 | 0.5604 | 0.5482 |
| General standard | 44.9429 | 45.4677 | 0.5713 | 0.5544 |
| Site-first | 61.3130 | 48.1140 | 0.5982 | 0.5536 |
| Blocked 32 | 75.3092 | 54.3675 | 0.5993 | 0.5409 |
| Split complex 32 | 142.3727 | 94.7593 | 0.6150 | 0.5577 |

### 12⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 3.0085 | 2.8213 | 0.0702 | 0.0720 |
| General standard | 3.0252 | 2.8032 | 0.0707 | 0.0720 |
| Site-first | 3.2369 | 2.4871 | 0.0712 | 0.0711 |
| Blocked 32 | 4.3606 | 3.2385 | 0.0723 | 0.0709 |
| Split complex 32 | 8.3308 | 5.4853 | 0.0734 | 0.0747 |

## Measurement and reproduction

The [benchmark](wilson_layouts.jl) invalidates the selected halos before
the timed interval, then measures a single `mul!(y, D, x)` including the
actual refreshes. These times exclude input preparation, reordering and
a subsequent update of the output halo. With one rank, boundary updates
are local copies. The [summary CSV](split_complex_timings.csv) records
dispersion and ratios for all 120 cases. The validation runs had zero
maximum absolute error against the original output on each backend and
identical padded input spinors.

Measurements on 2026-12-17 used the merged source at `e06850d`, Julia
1.12.7, JACC 1.5.1, ComplexF64, three colors, four spins, κ = 0.08,
unit halo width, antiperiodic time for the spinor and periodic links.
The seed was 163. After three warmups per case, each layout occupied
each measurement position equally often. CPU timing used 20 synchronized
trials with one Julia thread pinned to CPU 15 of an Intel Xeon Gold 6526Y.
GPU timing used 120 CUDA event trials on GPU 0, an NVIDIA RTX PRO 6000
Blackwell Max-Q, with CUDA.jl 6.6.0. The machine was shared and clock
rates were not fixed.

Use a Threads or CUDA project loading this checkout. For CUDA, use 120
trials and omit CPU pinning. The second command selects native links.

```sh
WILSON_TRIALS=20 taskset -c 15 julia -t1 --project=PATH_TO_ENV benchmark/wilson_layouts.jl --with-halo --split-complex > matched.csv
WILSON_TRIALS=20 taskset -c 15 julia -t1 --project=PATH_TO_ENV benchmark/wilson_layouts.jl --with-halo --split-complex --spinor-only > original-links.csv
```
