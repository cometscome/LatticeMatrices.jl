# Composed even-odd layouts in Wilson kernels

For current full Wilson results with the specialized even-odd split kernel,
see [the layout guide](../LAYOUTS.md#wilson-benchmarks). The measurements
below predate that change and include the separate one-parity hop.

The CPU favored plain even-odd storage. For GPU hops at 24⁴, blocking
32 sites gave a small improvement. Separating the real and imaginary
parts had little additional effect with matched links. The fastest GPU
full D median at 24⁴ used complex blocks with original links. The GPU
was shared, so small differences should be interpreted cautiously.

These are medians in milliseconds. **D** computes both parities with
`mul!(y, D, x)`. **Hop** computes only the odd output of `κ H_oe x_e`
with `wilson_hop!`. Compare times within each operation.

- **Original D** uses the original native field and links in both series.
- **EO** uses `EvenOddLayout()`.
- **Blocked** uses `EvenOddLayout(BlockedLayout{32}())`.
- **Split** uses `EvenOddLayout(SplitComplexLayout{32}())`.
- **Matched** links use the spinor layout for each case. **Original**
  links stay in native storage for all cases.

## 24⁴

### Input spinor changed

| Device | Links | Original D | EO D | Blocked D | Split D | EO hop | Blocked hop | Split hop |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 49.1256 | 45.6864 | 90.2447 | 158.8031 | 20.4274 | 40.6407 | 68.3224 |
| CPU | Original | 48.4507 | 43.5672 | 63.9622 | 108.7145 | 26.3997 | 31.6359 | 40.7848 |
| GPU | Matched | 0.5294 | 0.6275 | 0.5740 | 0.6312 | 0.2730 | 0.2642 | 0.2643 |
| GPU | Original | 0.5309 | 0.5703 | 0.5205 | 0.5717 | 0.2803 | 0.2704 | 0.2666 |

### Input halo ready

| Device | Links | Original D | EO D | Blocked D | Split D | EO hop | Blocked hop | Split hop |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 45.3682 | 38.7964 | 81.1919 | 146.3558 | 20.4299 | 40.4959 | 68.0189 |
| CPU | Original | 45.0556 | 36.9544 | 56.3206 | 97.8077 | 26.4953 | 31.7283 | 40.9166 |
| GPU | Matched | 0.5022 | 0.5653 | 0.5310 | 0.5734 | 0.2729 | 0.2620 | 0.2642 |
| GPU | Original | 0.5022 | 0.5077 | 0.4851 | 0.5098 | 0.2792 | 0.2689 | 0.2665 |

## 12⁴

### Input spinor changed

| Device | Links | Original D | EO D | Blocked D | Split D | EO hop | Blocked hop | Split hop |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 3.4115 | 3.1722 | 5.1262 | 9.3601 | 0.8732 | 2.3109 | 2.6857 |
| CPU | Original | 3.2888 | 3.0797 | 4.0215 | 6.7072 | 1.0887 | 1.6508 | 2.0785 |
| GPU | Matched | 0.0686 | 0.0902 | 0.0762 | 0.0869 | 0.0632 | 0.0614 | 0.0615 |
| GPU | Original | 0.0683 | 0.0865 | 0.0744 | 0.0842 | 0.0636 | 0.0612 | 0.0613 |

### Input halo ready

| Device | Links | Original D | EO D | Blocked D | Split D | EO hop | Blocked hop | Split hop |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 2.9695 | 2.4261 | 4.2337 | 8.2687 | 0.8661 | 2.3077 | 2.6501 |
| CPU | Original | 2.8027 | 2.2974 | 3.2339 | 5.6094 | 1.0638 | 1.6184 | 2.0545 |
| GPU | Matched | 0.0656 | 0.0680 | 0.0673 | 0.0697 | 0.0635 | 0.0617 | 0.0618 |
| GPU | Original | 0.0640 | 0.0641 | 0.0635 | 0.0637 | 0.0636 | 0.0612 | 0.0612 |

## Measurement details

The [script](wilson_hop.jl) now uses public field constructors and
operators for all three inner layouts. The [earlier measurements](wilson_hop.md)
used experimental buffers for the blocked cases. There is no timed
conversion. On one rank full D updates the input halo inside the timer
when it is stale. Direct hops read the wrapped core. Link halos are
already valid. The output halo is left for the next consumer.

The [CSV](composed_layout_timings.csv) includes the previous coordinate
kernel as `prototype` and reports median absolute deviations and P10/P90.
`complex32` and `real32` are hops with 32 lanes. Both use double
precision. The corresponding full applications have a `_full` suffix.
The timing ratio compares with plain EO in the same series, using `wilson`
for full D and `direct` for a hop. The original clean full operator
and twice κ times the native Donly operator restricted to the odd sites
provided the reference values. All maximum absolute errors were zero,
including the check that the even half of hop output remained zero.

Measured on 2026-12-17 with Julia 1.12.7, JACC 1.5.1 and CUDA.jl 6.6.0.
One rank, ComplexF64, three colors, four spins, κ = 0.08, unit halo
width, antiperiodic time for spinors, periodic links, seed 163.
After three warmups per case, eight cases rotated through each timing
position equally often. CPU timing used 24 synchronized trials on one
thread pinned to CPU 15 of an Intel Xeon Gold 6526Y. GPU timing used
120 CUDA event samples on a shared NVIDIA RTX PRO 6000 Blackwell Max-Q.

Run the following commands with a Threads project loading this checkout.
For the CUDA project use 120 trials and omit CPU pinning.

```sh
WILSON_TRIALS=24 taskset -c 15 julia -t1 --project=PATH_TO_ENV benchmark/wilson_hop.jl > matched.csv
WILSON_TRIALS=24 taskset -c 15 julia -t1 --project=PATH_TO_ENV benchmark/wilson_hop.jl --spinor-only > original-links.csv
```
