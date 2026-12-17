# Physical layouts in LatticeMatrices.jl

The `layout` keyword controls the order of values in memory. Logical
coordinates, matrix indices and the Wilson operator API stay the same.
Spinors and gauge links can use different layouts.

[Available layouts](#available-layouts) · [Layout diagrams](#layout-diagrams) ·
[Version comparison](#version-comparison) ·
[Wilson benchmarks](#wilson-benchmarks) ·
[Examples](#examples) · [Parity views](#parity-views-and-wilson-hopping) ·
[Custom permutations](#custom-permutations) · [README](README.md)

## Available layouts

All four component layouts work inside `EvenOddLayout`.
The wrapper places all even sites first, followed by all odd sites, and
applies the component layout independently to each half.

| Component layout | Lexicographic order | Even-odd order | Fastest varying index in the core |
|---|---|---|---|
| Standard | `StandardLayout()` | `EvenOddLayout()` | Matrix component |
| Site-first | `SiteFirstLayout()` | `EvenOddLayout(SiteFirstLayout())` | Site |
| Blocked | `BlockedLayout{B}()` | `EvenOddLayout(BlockedLayout{B}())` | Site within a block of B, then component |
| Split complex | `SplitComplexLayout{B}()` | `EvenOddLayout(SplitComplexLayout{B}())` | Site within a block of B, then real or imaginary part, then component |

**Native** means the `layout` keyword is omitted. It shares the padded
array order and computational kernels of `StandardLayout()`.
`EvenOddLayout()` is shorthand for `EvenOddLayout(StandardLayout())`.
For a local volume `V = prod(x.PN)`, the positive block width `B` must
divide `V` in lexicographic order or `V ÷ 2` in even-odd order. Blocks
never straddle the two halves. A [custom layout](#custom-permutations)
can define a different permutation of the core.

## Layout diagrams

All three diagrams use a 4 × 2 lattice on one rank with two `ComplexF64`
components, A and B, per site and no halo (`nw=0`). Site numbers follow
Julia's column-major order, so x varies first. A3 is component A at site 3
in every layout.

### Component order

Follow A1 and A2 from left to right. In standard order, B1 sits between
them. Site-first order puts all eight A values together. With two sites
per block, blocked order groups A1 and A2 before B1 and B2. The bottom
two rows expand that first block to show where the real and imaginary
parts go.

![Standard, site-first and blocked orders for eight sites, with the real and imaginary parts of the first block interleaved or split.](docs/figures/component-order.svg)

### Even-odd order

`EvenOddLayout` groups sites by the parity of their global coordinates
before applying the inner layout to each half. Here, sites 1 and 3 have
even `x + y`, so they share the first two-site block. The odd half starts
a new block at site 2.

![The checkerboard becomes two groups of sites, 1 3 6 8 and 2 4 5 7. The first split-complex block contains sites 1 and 3.](docs/figures/even-odd.svg)

### GPU memory access

Return to lexicographic site order. Suppose four neighboring GPU threads
each read the real part of A at one of sites 1–4. We use a block width
of four here so all four reads fit in one split-complex block. The arrows
show the requested scalars in the first 128 bytes of each array.

![Threads T0 through T3 read real parts at byte offsets 0, 32, 64, 96 in standard order, 0, 16, 32, 48 in site-first order, and 0, 8, 16, 24 in split-complex order.](docs/figures/gpu-access.svg)

In this example a site occupies 32 bytes, a complex value 16 bytes and a
real scalar 8 bytes. With `SplitComplexLayout{32}()`, the same pattern
extends to 32 consecutive real parts within a block. Actual memory
transactions and throughput depend on the kernel and hardware. See the
[Wilson benchmarks](#wilson-benchmarks) for measured timings.

## Version comparison

Keeping the original field constructors, Wilson D on 24⁴ took **32.8%
less time on the CPU** and **22.7% less time on the GPU** in 1.3.0 dev
than in 1.2.11 when refreshing only the spinor halo. Both spinors and
gauge links used native storage in both versions.

![Native Wilson D times in 1.2.11 and 1.3.0 dev with zero, one or five halo updates](benchmark/wilson_versions.svg)

The version comparison used separate runs from the nine-layout study
below. See [12⁴ and 24⁴ timings and reproduction steps](benchmark/wilson_versions.md)
and the [per-run medians and percentiles](benchmark/wilson_versions.csv).

### Wilson CG solver

The full solver uses `cg!` on D†D with native spinors and gauge links,
κ = 0.12 and a relative tolerance of 1e-10. All timed solves converged
in 46 iterations.

The [comparison against 1.2.11](benchmark/wilson_cg_retest.md) uses the
1.3.0 dev build with the [CUDA wait fix](benchmark/wilson_cg_pinning.md).
On 24⁴, speedups were 1.29× with one CPU thread, 1.52× with eight threads
and 1.10× on CUDA with unrestricted host affinity. With the GPU process
pinned to one CPU, the median fell from 1,639.16 to 85.54 ms. The large
difference in that case reflects the high cost of host waits in 1.2.11.
On 12⁴ with unrestricted GPU host affinity, the main comparison and the
[longer run](benchmark/wilson_cg_retest.md#longer-run-on-12⁴-with-unrestricted-gpu-host-affinity)
gave small differences in opposite directions.

![Wilson CG times for 1.2.11 and 1.3.0 dev with the CUDA wait fix](benchmark/wilson_cg_retest.svg)

See the [before and after measurements](benchmark/wilson_cg_pinning.md)
for the effect of the fix within 1.3.0 and the [original comparison](benchmark/wilson_cg_versions.md)
for the earlier build. The single-application and CG benchmarks use
different gauge fields and κ values.

## Wilson benchmarks

These charts show median milliseconds per full `mul!(y, D, x)` call.
Shorter bars mean less time. CPU and GPU panels have separate scales.
**Matched** means that the spinor and all four gauge links use the row's
layout. With **native links**, only the spinor layout changes.
Each series includes its own native reference. **EO + Split 32** is
`EvenOddLayout(SplitComplexLayout{32}())`. The highlight marks this
configuration throughout.

### Spinor halo update

Each call refreshes the input spinor halo. Gauge halos remain valid,
as in a solver with a fixed gauge field.

![Wilson time by spinor layout with the spinor halo refreshed on CPU and GPU](benchmark/wilson_layouts_spinor.svg)

For this workload, plain even-odd spinors with native links had the
lowest CPU median (42.98 ms). On the GPU, EO + Split 32, Blocked 32 and
Split 32 with native links were close (0.556–0.561 ms). The differences
between those three medians are small relative to run-to-run variation.

### Spinor and link halo updates

The four gauge halos also need refreshing. Even in the native-links series
the operator updates these halos.

![Wilson time by spinor layout with all five input halos refreshed on CPU and GPU](benchmark/wilson_layouts_all.svg)

Refreshing all five halos changes the GPU comparison. EO + Split 32
took 0.795 ms with matching links and 0.972 ms with native links.
On the CPU, native links remained faster for EO + Split 32.

The 24⁴ measurements use one rank, ComplexF64, three colors, four
spins, halo width one and an antiperiodic time boundary for the spinor.
The CPU is an Intel Xeon Gold 6526Y using one Julia thread. The GPU is
an NVIDIA RTX PRO 6000 Blackwell Max-Q. Halo updates are local copies
on one rank. The times exclude conversions and the output halo refresh.
Even-odd storage still computes both parities of D. See
[Wilson hopping](#parity-views-and-wilson-hopping) for a single parity.

[All measurements for 12⁴ and 24⁴](benchmark/wilson_all_layouts.csv) ·
[Even-odd split kernel before and after](benchmark/eo_split.md) ·
[Reproduction instructions](benchmark/eo_split.md#reproduction)

## Examples

Omitting `layout` keeps the original `LatticeMatrix_standard` type. Supplying
a layout constructs a distinct `LatticeMatrix_general`. The following example
uses one rank.

```julia
import JACC
JACC.@init_backend
using LatticeMatrices, LinearAlgebra
dims, grid = (8,8,8,8), (1,1,1,1)
x = LatticeMatrix(3,4,4,dims,grid)
y = LatticeMatrix(3,4,4,dims,grid; layout=StandardLayout())
z = LatticeMatrix(3,4,4,dims,grid; layout=EvenOddLayout())
reorder!(z, x)
axpby!(1.0, evenodd_view(z,true), 0.5, evenodd_view(z,true))
reorder!(y, z)
ensure_halo!(y)
```

`similar` and materialized shifts preserve the layout. `reorder!` copies the
core between fields with matching local geometry, matrix shape and halo width.
It leaves the destination's boundary phases in effect and invalidates its
halo. `lattice_layout(x)` returns the policy. The standard policy hands the
same padded backend arrays and indexers to the existing kernels.

## Lexicographic and even-odd storage

Use `SplitComplexLayout{32}()` directly to keep the usual site order and
store the real and imaginary parts of 32 sites separately. Gauge links and
spinors can have different layouts. This one-rank example uses native
links and an antiperiodic spinor in time.

```julia
layout = SplitComplexLayout{32}()
q = LatticeMatrix(3,4,4,dims,grid; layout, phases=(1,1,1,-1))
reorder!(q, x)
U = [LatticeMatrix(3,3,4,dims,grid) for _ in 1:4]
D = WilsonDiracOperator4D(U, 0.08)
result = similar(q)
mul!(result, D, q)
```

Pass `layout=layout` to each link constructor to use the same layout
for all fields. See the [Wilson timings with halo updates](benchmark/split_complex.md)
for both choices.

Wrap a component layout in `EvenOddLayout` to group sites by parity first.
Each choice is part of the concrete Julia type.

```julia
blocked = EvenOddLayout(BlockedLayout{32}())
split = EvenOddLayout(SplitComplexLayout{32}())
psi = LatticeMatrix(3,4,4,dims,grid; layout=blocked)
chi = LatticeMatrix(3,4,4,dims,grid; layout=split)
reorder!(psi, z)
reorder!(chi, psi)
native_result = similar(chi)
mul!(native_result, D, chi)
Us = [LatticeMatrix(3,3,4,dims,grid; layout=split) for _ in 1:4]
for d in 1:4
    reorder!(Us[d], U[d])
end
Ds = WilsonDiracOperator4D(Us, 0.08)
matched_result = similar(chi)
mul!(matched_result, Ds, chi)
```

## Storage and access

For a packed field `x`, `x.A` exposes the original logical padded axes to kernels.
`Array(x.A)` returns a logical host copy. Use `vec(layout_storage(x))` to
access the native physical order. With local volume `V = prod(x.PN)` and
`C = x.NC1*x.NC2`, the first `C*V` entries form the packed core. The remaining
entries store all ghost cells in column-major order, including corners. Call
`mark_halo_dirty!(x)` after writing through either accessor. Use `reorder!`
or `substitute!` for bulk transfers on accelerators.

Split storage requires an isbits complex element type. Each component of
a block stores B consecutive real parts followed by B imaginary parts.
The underlying complex allocation has the same size as for other layouts.
Inspect scalar entries through `reinterpret(real(eltype(chi.A)), vec(layout_storage(chi)))`.
Ghost cells retain interleaved real and imaginary parts. Use `chi.A` for
logical complex values.

For SU(3) Wilson spinors with ComplexF64 storage and a halo, both
site orders select the [split-complex kernel](src/Operators/WilsonSplitComplex.jl)
automatically. The kernel uses a constant component stride for each CPU
projection and separate real and imaginary accumulators on the GPU.

## Parity views and Wilson hopping

Parity uses one-based global coordinates. The first even local extent among
the selected dimensions is compressed by two. At least one such extent is
required. `EvenOddLayout(parity_ndims=4)` excludes the fifth coordinate from
the parity sum for domain-wall fields. This also works with
`EvenOddLayout(BlockedLayout{8}(); parity_ndims=4)`.
`evenodd_view(x, true)` and
`evenodd_view(x, false)` support `axpby!`, `dot` and `clear_matrix!` on a
single contiguous half. The two operands of a parity dot product or
`axpby!` can use different inner layouts. Use matching parity definitions
and geometry. The layout leaves the choice of preconditioner to the solver.

For three-color Wilson fermions, use opposite parity views to compute
the positive hopping term in `D = I - κH`. For example, given a Wilson
operator `D` and the even-odd spinor `z` above, the following writes
`κ H_oe z_e` and leaves the even sites of `out` untouched.

```julia
out = similar(z)
wilson_hop!(evenodd_view(out, false), D, evenodd_view(z, true))
```

Use four even global extents and an even local x extent. The direct
single-rank kernel supports standard and even-odd periodic links and
spinor boundary factors in {-1, 0, 1}. It reads the core directly, even
when the input halo is stale. The halo path requires `nw ≥ 1`. It updates
one parity on the inner faces where compact communication buffers and
even face areas permit it. Other cases use the regular halo exchange.
A partial update leaves the full halo marked dirty. See the
[CPU and GPU comparisons](benchmark/composed_layouts.md).

## Custom permutations

To define a custom core permutation, subtype `AbstractLatticeLayout` with an
isbits type and implement `LatticeMatrices.layout_index`. The mapping must be
a bijection onto `1:C*V`, valid in an inbounds device kernel. For example,
this policy reverses the site order of a two-dimensional lattice.

```julia
struct Reverse2D <: AbstractLatticeLayout end
@inline function LatticeMatrices.layout_index(::Reverse2D, c, x, dims, coords, C)
    site = x[1] + dims[1]*(x[2]-1)
    return c + C*(prod(dims)-site)
end
r = LatticeMatrix(3,4,2,(8,8),(1,1); layout=Reverse2D())
```

The component `c` and local core coordinates `x` are one-based. The MPI
Cartesian coordinates `coords` are zero-based. Test custom permutations on
the host before using them in kernels. See [layout tests](test/layouts.jl)
and the [comparison benchmark](benchmark/layouts.jl).
