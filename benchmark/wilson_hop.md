# Wilson hopping from even to odd sites

This report covers the prototype buffers at `14d089b`. See the
[public layout measurements](composed_layouts.md) for the current benchmark.

The public `wilson_hop!(odd, D, even)` computes `κ H_oe x_e` for the
convention `D = I − κH`. Reversing the views selects the other direction.
It writes half the output sites, with no diagonal term. A complete Wilson
application, a single hop and a Schur complement have different outputs.
The ratios below compare time, without claiming a solver speedup.

Each time is a median in milliseconds. **Original D** is the original
full-field implementation on native spinors and links. **EO D** is the
full operator with even-odd spinors. **Prototype** performs the same hop as
**Direct** with the [earlier kernel](wilson_evenodd.jl). Both use even-odd
spinors. The reference for the percentage column is EO D in the same row.
**Matched** assigns links the same storage as the spinors for each kernel.
**Original** keeps all links in native order.

## 24⁴

### Input spinor changed, links unchanged

| Backend | Links | Original D | EO D | Prototype | Direct | Direct / EO D | Complex 32 | Split 32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 48.2666 | 45.2161 | 28.7866 | 20.2739 | 44.8% | 39.6999 | 61.8388 |
| CPU | Original | 48.4854 | 43.8056 | 34.3812 | 26.5125 | 60.5% | 31.5482 | 36.7771 |
| GPU | Matched | 0.5308 | 0.6332 | 0.4387 | 0.2748 | 43.4% | 0.2683 | 0.2686 |
| GPU | Original | 0.5293 | 0.5701 | 0.3995 | 0.2804 | 49.2% | 0.2706 | 0.2666 |

### All halos ready

| Backend | Links | Original D | EO D | Prototype | Direct | Direct / EO D | Complex 32 | Split 32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 44.6852 | 38.3976 | 22.5190 | 20.2402 | 52.7% | 39.7838 | 61.8508 |
| CPU | Original | 44.8058 | 36.7645 | 27.8017 | 26.3908 | 71.8% | 31.2318 | 36.6119 |
| GPU | Matched | 0.5037 | 0.5734 | 0.3810 | 0.2745 | 47.9% | 0.2694 | 0.2704 |
| GPU | Original | 0.5037 | 0.5078 | 0.3404 | 0.2809 | 55.3% | 0.2726 | 0.2667 |

## 12⁴

### Input spinor changed, links unchanged

| Backend | Links | Original D | EO D | Prototype | Direct | Direct / EO D | Complex 32 | Split 32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 3.2365 | 2.8531 | 1.5755 | 0.8597 | 30.1% | 2.2633 | 2.4795 |
| CPU | Original | 3.2092 | 2.8880 | 1.6778 | 1.0380 | 35.9% | 1.5018 | 1.8854 |
| GPU | Matched | 0.0683 | 0.0885 | 0.0846 | 0.0634 | 71.6% | 0.0613 | 0.0615 |
| GPU | Original | 0.0684 | 0.0863 | 0.0800 | 0.0635 | 73.5% | 0.0614 | 0.0614 |

### All halos ready

| Backend | Links | Original D | EO D | Prototype | Direct | Direct / EO D | Complex 32 | Split 32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | Matched | 2.8820 | 2.2968 | 1.1556 | 0.8522 | 37.1% | 2.2577 | 2.4749 |
| CPU | Original | 2.8503 | 2.3277 | 1.2425 | 1.0476 | 45.0% | 1.4761 | 1.8866 |
| GPU | Matched | 0.0647 | 0.0660 | 0.0638 | 0.0634 | 96.0% | 0.0612 | 0.0614 |
| GPU | Original | 0.0637 | 0.0638 | 0.0619 | 0.0634 | 99.4% | 0.0600 | 0.0613 |

## Boundary handling

For the changed-input cases the benchmark invalidates the spinor halo
outside the timer. The full and prototype operators refresh it inside
the timer. The direct kernel reads the wrapped core and applies the
boundary factor during hopping. The input halo stays stale. A later
operator that needs a full halo will refresh it. The experimental block
buffers hold only the core and follow the same wrap rule. No output
halo update or layout conversion is included.

Each work item writes a contiguous spinor at its existing half-volume
index. Two neighboring x coordinates share a compressed x coordinate.
The other three axes use half the strides of a full lexicographic lattice.
Original links use the corresponding padded site indices. The kernel
needs no neighbor table. With MPI the package uses one parity of the
inner faces when all face areas are even and compact buffers are supported.
The measurements above cover one rank only.

## GPU layout experiment

Bridge++ 2.1.3 defines `NWP = 32` in
`src/lib_alt_Accel/inline/define_params.h`. The spinor and link indices in
`inline/define_index.h` of that backend group 32 real values before
32 imaginary values. The checkerboard loop in
`BridgeOpenACC/src/mult_Wilson_eo_openacc-inc.h` works on a half volume.
These measurements use the same Julia projection and reconstruction
for all direct variants. They do not time the Bridge++ library.

- **Complex 32** groups 32 sites within each parity and stores 32 complex
  values for a component together. The package's existing `BlockedLayout{32}`
  groups sites in lexicographic order.
- **Split 32** uses the scalar grouping described above on the same
  even-odd site sequence. Both experiments require a multiple of 32 sites
  per parity and reuse buffers packed before timing.

The GPU differences between these two layouts are small compared with the
cost of changing storage on the CPU. The measurements support keeping
the direct kernel as the default for the new API. At the time of this run both
block variants were benchmark experiments. They are now available through
[`EvenOddLayout`](../README.md#physical-layouts).

## Method

Julia 1.12.7, JACC 1.5.1, ComplexF64, three colors, four spins, κ = 0.08,
periodic links, antiperiodic time for spinors, halo width one, seed 163.
The benchmark uses the [same input generator](wilson_layouts.jl) for all
variants. The reference for each hop is twice κ times the original
`WilsonDiracOperator4D_Donly` result restricted to odd sites. The untouched
half was initialized to zero and checked too. All maximum absolute errors
were zero.

After three warmups, all six cases rotated through each measurement
position equally. CPU measurements used 30 synchronized samples pinned
to CPU 15 on an Intel Xeon Gold 6526Y. GPU measurements used 120 CUDA
event samples on a shared NVIDIA RTX PRO 6000 Blackwell Max-Q with
CUDA.jl 6.6.0. The [summary CSV](wilson_hop_timings.csv) reports P10,
P90 and median absolute deviation. Small GPU differences can vary with
load. Input conversion and one-time packing are excluded.

Run the benchmark at `14d089b` in the Threads and CUDA environments
loading this checkout. Use 120 trials on CUDA.

```sh
WILSON_TRIALS=30 julia -t1 --project=PATH_TO_ENV benchmark/wilson_hop.jl > matched.csv
WILSON_TRIALS=30 julia -t1 --project=PATH_TO_ENV benchmark/wilson_hop.jl --spinor-only > original-links.csv
```
