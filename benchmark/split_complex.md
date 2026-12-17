# Wilson D with lexicographic split-complex storage

These measurements use `SplitComplexLayout{32}()` directly. The core
stores 32 consecutive real parts followed by 32 imaginary parts per
component. All five layouts follow lexicographic site order. Each call
applies the complete Wilson operator on both parities.

## Effect of the split-complex kernel

The [specialization](../src/Operators/WilsonSplitComplex.jl) computes the
two scalar plane addresses once per site. The CPU uses fixed strides for
core and ghost projections and SIMD across the projected spins. The GPU
keeps the real and imaginary accumulators for both spins separate. No
field conversion or auxiliary lattice is needed.

Times are medians in milliseconds. The tables below compare the same
split spinors before (commit `24b38be`, remeasured) and after specialization.
"Spinor only" refreshes the input spinor halo. "All fields" also refreshes
the four link halos. Negative changes indicate shorter execution times.

### 24⁴

| Backend | Link layout | Spinor only, before | After | Change | All fields, before | After | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Split | 150.7919 | 117.0186 | -22.4% | 187.8558 | 154.3027 | -17.9% |
| CPU | Original | 103.8790 | 81.8713 | -21.2% | 130.4133 | 109.9808 | -15.7% |
| GPU | Split | 0.6827 | 0.6412 | -6.1% | 0.8224 | 0.7693 | -6.5% |
| GPU | Original | 0.6420 | 0.5194 | -19.1% | 1.0703 | 0.9118 | -14.8% |

### 12⁴

| Backend | Link layout | Spinor only, before | After | Change | All fields, before | After | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Split | 9.1346 | 6.1573 | -32.6% | 12.8345 | 9.7880 | -23.7% |
| CPU | Original | 6.4076 | 5.0988 | -20.4% | 8.7402 | 7.4382 | -14.9% |
| GPU | Split | 0.0900 | 0.0877 | -2.5% | 0.1579 | 0.1509 | -4.4% |
| GPU | Original | 0.0887 | 0.0811 | -8.6% | 0.2296 | 0.2169 | -5.6% |

At 24⁴ with fixed links, retaining the original link layout gives the
lowest split-complex times on both backends. The CPU still favors the
native spinor layout. On the GPU, refreshing all five fields instead
favors split links over native links.

### GPU cross-check at 24⁴

A [separate run](wilson_split_repeat.jl) rotated three configurations in the same process for
600 trials per configuration, using the same data, event timing and
halo preparation. The two split configurations shared spinors and the
two original-link configurations shared links. Times below are medians
with P10–P90 in parentheses, in milliseconds.

| Spinor / links | Spinor halo | All five halos |
|---|---:|---:|
| Original / original | 0.6161 (0.5475–0.6386) | 1.0792 (0.9502–1.1181) |
| Split / split | 0.6188 (0.5683–0.6419) | 0.7632 (0.7216–0.7757) |
| Split / original | 0.5437 (0.4904–0.5615) | 1.0176 (0.8872–1.0435) |

With just the spinor halo refreshed, split spinors with original links
took about 12% less time than native fields in this run. The two matched
configurations were close. When all halos were refreshed, matching split
layouts took about 29% less time than native fields.

A second 600-trial run gave the same ordering. With just the spinor
halo refreshed, the medians for native, split and split with original
links were 0.6080, 0.6132 and 0.5258 ms. With all five halos refreshed
they were 1.0676, 0.7625 and 0.9933 ms.

## Comparison with the other layouts

All tables below use the updated implementation. **Matched** uses the
spinor layout for all four links. **Original links** keeps native gauge
storage while changing the spinors. Those two series ran in separate
processes. Use the original row in the same column for comparisons.

### Spinor halo update

Input spinors need a halo refresh before each application. Link halos
remain valid, as in repeated applications within a fixed gauge field.

#### 24⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 48.7582 | 50.2623 | 0.6389 | 0.6301 |
| General standard | 48.3667 | 50.0891 | 0.5784 | 0.5858 |
| Site-first | 69.1047 | 55.0280 | 0.6363 | 0.6192 |
| Blocked 32 | 82.0781 | 64.2881 | 0.6587 | 0.5557 |
| Split complex 32 | 117.0186 | 81.8713 | 0.6412 | 0.5194 |

#### 12⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 3.3834 | 3.3500 | 0.0813 | 0.0755 |
| General standard | 3.3891 | 3.3149 | 0.0809 | 0.0756 |
| Site-first | 3.9019 | 3.2213 | 0.0798 | 0.0765 |
| Blocked 32 | 5.0743 | 4.1117 | 0.0807 | 0.0765 |
| Split complex 32 | 6.1573 | 5.0988 | 0.0877 | 0.0811 |

### Spinor and all four link halo updates

Here the operator refreshes all five input fields. In the original-links
series the storage policy remains fixed even when link halos are stale.
At 24⁴ the matched split layout reduced GPU time by about 35% compared
with the original. This result applies only to the all-fields refresh
case. Site-first and blocked storage had lower medians in that column.

#### 24⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 76.2387 | 78.4510 | 1.1788 | 0.9775 |
| General standard | 75.7395 | 77.9622 | 1.1872 | 0.9668 |
| Site-first | 96.8422 | 83.4905 | 0.7557 | 0.9724 |
| Blocked 32 | 107.7586 | 92.5067 | 0.7613 | 0.9402 |
| Split complex 32 | 154.3027 | 109.9808 | 0.7693 | 0.9118 |

#### 12⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 6.7457 | 5.6680 | 0.2676 | 0.2114 |
| General standard | 6.7665 | 5.6265 | 0.2683 | 0.2116 |
| Site-first | 6.2919 | 5.5358 | 0.1161 | 0.2117 |
| Blocked 32 | 7.7705 | 6.4755 | 0.1167 | 0.2117 |
| Split complex 32 | 9.7880 | 7.4382 | 0.1509 | 0.2169 |

### Clean halos

#### 24⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 45.1249 | 46.7283 | 0.5598 | 0.5599 |
| General standard | 44.7662 | 46.5082 | 0.5486 | 0.5510 |
| Site-first | 63.0528 | 47.6269 | 0.5873 | 0.5361 |
| Blocked 32 | 73.8614 | 56.7341 | 0.5924 | 0.5295 |
| Split complex 32 | 105.6972 | 70.4468 | 0.5634 | 0.4969 |

#### 12⁴

| Spinor layout | CPU matched | CPU original links | GPU matched | GPU original links |
|---|---:|---:|---:|---:|
| Original | 2.9471 | 2.8795 | 0.0734 | 0.0702 |
| General standard | 2.9311 | 2.8491 | 0.0733 | 0.0702 |
| Site-first | 3.1768 | 2.4655 | 0.0744 | 0.0684 |
| Blocked 32 | 4.3211 | 3.3085 | 0.0741 | 0.0684 |
| Split complex 32 | 5.0707 | 4.0028 | 0.0734 | 0.0652 |

## Measurement and reproduction

The [benchmark](wilson_layouts.jl) invalidates the selected halos before
the timed interval, then measures a single `mul!(y, D, x)` including the
actual refreshes. These times exclude input preparation, reordering and
a subsequent update of the output halo. With one rank, boundary updates
are local copies. The [summary CSV](split_complex_timings.csv) records
dispersion and ratios for all 120 cases. The validation runs had zero
maximum absolute error against the original output on each backend and
identical padded input spinors.

Measurements on 2026-12-17 used Julia 1.12.7, JACC 1.5.1, ComplexF64, three colors, four spins, κ = 0.08,
unit halo width, antiperiodic time for the spinor and periodic links.
The seed was 163. After three warmups per case, each layout occupied
each measurement position equally often. CPU timing used 20 synchronized
trials with one Julia thread pinned to CPU 15 of an Intel Xeon Gold 6526Y.
GPU timing used 120 CUDA event trials on GPU 0, an NVIDIA RTX PRO 6000
Blackwell Max-Q, with CUDA.jl 6.6.0. The machine was shared and clock
rates were not fixed. Before and after runs are independent. Small
differences can reflect clock and system load variations. CPU assembly
and CUDA PTX for the native, site-first, blocked-32 and even-odd Wilson
site kernels matched across revisions at both sizes after normalizing
generated symbol names and process-specific addresses. Standard storage
uses the native site kernel.

Use a Threads or CUDA project loading this checkout. For CUDA, use 120
trials and omit CPU pinning. The second command selects native links.

```sh
WILSON_TRIALS=20 taskset -c 15 julia -t1 --project=PATH_TO_ENV benchmark/wilson_layouts.jl --with-halo --split-complex > matched.csv
WILSON_TRIALS=20 taskset -c 15 julia -t1 --project=PATH_TO_ENV benchmark/wilson_layouts.jl --with-halo --split-complex --spinor-only > original-links.csv
```

To repeat the three-way GPU check, run the following in the CUDA project.
The three timing columns are in milliseconds.

```sh
julia -t1 --project=PATH_TO_ENV benchmark/wilson_split_repeat.jl --with-halo > repeat.csv
```
