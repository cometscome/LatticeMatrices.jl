# Run with a JACC Threads or CUDA project containing this checkout.
# Example: julia -t1 --project=../cpu benchmark/wilson_layouts.jl --with-halo > samples.csv
# Add --spinor-only to keep all gauge links in the original layout.
# --native-only runs the same workload on releases without the layout API.
import JACC
JACC.@init_backend
using LatticeMatrices, LinearAlgebra, Random

const GPU = string(JACC.backend) == "cuda"
if GPU
    @eval import CUDA
    CUDA.allowscalar(false)
end

# --split-complex compares lexicographic layouts. --eo-split isolates
# the effects of parity ordering and split-complex storage on the full D.
# --all-layouts also exercises each built-in inner layout in both orders.
const ALL_LAYOUTS = "--all-layouts" in ARGS
const EO_SPLIT = "--eo-split" in ARGS
const SPLIT_COMPLEX = "--split-complex" in ARGS
const NATIVE_ONLY = "--native-only" in ARGS
const POLICIES = if NATIVE_ONLY
    (("default", nothing),)
elseif ALL_LAYOUTS
    (("default", nothing), ("standard", StandardLayout()),
     ("site_first", SiteFirstLayout()), ("blocked_32", BlockedLayout{32}()),
     ("split_32", SplitComplexLayout{32}()), ("even_odd", EvenOddLayout()),
     ("eo_site_first", EvenOddLayout(SiteFirstLayout())),
     ("eo_blocked_32", EvenOddLayout(BlockedLayout{32}())),
     ("eo_split_32", EvenOddLayout(SplitComplexLayout{32}())))
elseif EO_SPLIT
    (("default", nothing), ("even_odd", EvenOddLayout()),
     ("split_32", SplitComplexLayout{32}()),
     ("eo_split_32", EvenOddLayout(SplitComplexLayout{32}())))
elseif SPLIT_COMPLEX
    (("default", nothing), ("standard", StandardLayout()),
     ("site_first", SiteFirstLayout()), ("blocked_32", BlockedLayout{32}()),
     ("split_32", SplitComplexLayout{32}()))
else
    (
        ("default", nothing), ("standard", StandardLayout()),
        ("even_odd", EvenOddLayout()), ("site_first", SiteFirstLayout()),
        ("blocked_8", BlockedLayout{8}()), ("blocked_32", BlockedLayout{32}()),
    )
end
# Keep complete rotations for each suite.
const DEFAULT_TRIALS = if ALL_LAYOUTS
    GPU ? "126" : "18"
else
    GPU ? "120" : (SPLIT_COMPLEX || EO_SPLIT ? "20" : "18")
end
const TRIALS = parse(Int, get(ENV, "WILSON_TRIALS", DEFAULT_TRIALS))
const SPINOR_ONLY = "--spinor-only" in ARGS
# Compare actual mul! calls with clean, stale spinor and stale spinor + link halos.
const OPS = if "--with-halo" in ARGS
    (:wilson, :wilson_spinor_halo, :wilson_all_halos)
else
    SPINOR_ONLY ? (:wilson,) : (:wilson, :halo)
end

function fields(n, layout, reference)
    dims = ntuple(_ -> n, 4)
    options = layout === nothing ? (;) : (; layout)
    make(k, phases) = LatticeMatrix(3, k, 4, dims, (1,1,1,1);
        options..., phases, nw=1, elementtype=ComplexF64)
    x = make(4, (1,1,1,-1))
    y = similar(x)
    links = if SPINOR_ONLY && reference !== nothing
        reference.D.U
    else
        [make(3, (1,1,1,1)) for _ in 1:4]
    end
    if reference === nothing
        rng = Xoshiro(163)
        for f in (x, links...)
            copyto!(f.A, JACC.array(randn(rng, ComplexF64, size(f.A))))
            mark_halo_dirty!(f)
        end
    else
        reorder!(x, reference.x)
        if !SPINOR_ONLY
            for (u, src) in zip(links, reference.D.U)
                reorder!(u, src)
            end
        end
    end
    ensure_halo!(x)
    foreach(ensure_halo!, links)
    return (; x, y, D=WilsonDiracOperator4D(links, 0.08))
end

prepare!(op, f) = nothing
prepare!(::Val{:wilson_spinor_halo}, f) = mark_halo_dirty!(f.x)
function prepare!(::Val{:wilson_all_halos}, f)
    mark_halo_dirty!(f.x)
    foreach(mark_halo_dirty!, f.D.U)
end

apply!(::Union{Val{:wilson},Val{:wilson_spinor_halo},Val{:wilson_all_halos}}, f) = mul!(f.y, f.D, f.x)
apply!(::Val{:halo}, f) = set_halo!(f.x)

function sample(op, f, events)
    # Simulate prior changes to the core outside the measured interval.
    # The operator itself must perform any required exchanges.
    prepare!(op, f)
    if GPU
        start, stop = events
        CUDA.record(start)
        apply!(op, f)
        CUDA.record(stop)
        CUDA.synchronize(stop)
        return CUDA.elapsed(start, stop) * 1e3
    else
        t = time_ns()
        apply!(op, f)
        JACC.synchronize()
        return (time_ns() - t) * 1e-6
    end
end

function validate(f, expected, ref, events)
    errors = Float64[]
    for op in OPS
        for _ in 1:3
            sample(Val(op), f, events)
        end
        @assert !halo_is_dirty(f.x) && all(!halo_is_dirty(u) for u in f.D.U)
        @assert Array(f.x.A) == Array(ref.x.A)
        actual = gather_matrix(f.y)
        @assert all(isfinite, actual)
        err = maximum(abs, actual .- expected)
        @assert err <= 1e-12 * maximum(abs, expected)
        push!(errors, err)
    end
    return errors
end

function benchmark(n)
    events = GPU ? (CUDA.CuEvent(), CUDA.CuEvent()) : nothing
    reference = fields(n, nothing, nothing)
    cases = Any[reference]
    sample(Val(:wilson), reference, events)
    expected = gather_matrix(reference.y)
    # Compare every site against another release outside the timed interval.
    # A different file is used for each size and JACC backend.
    file = "wilson-$(JACC.backend)-$n.bin"
    if haskey(ENV, "WILSON_READ_REFERENCE")
        open(joinpath(ENV["WILSON_READ_REFERENCE"], file)) do io
            read!(io, expected)
            @assert eof(io)
        end
    elseif haskey(ENV, "WILSON_WRITE_REFERENCE")
        write(joinpath(ENV["WILSON_WRITE_REFERENCE"], file), expected)
    end
    @assert !iszero(expected)
    errors = Vector{Float64}[]
    for (k, (name, layout)) in enumerate(POLICIES)
        k > 1 && push!(cases, fields(n, layout, reference))
        err = validate(cases[k], expected, reference, events)
        push!(errors, err)
        println(stderr, "L=", n, " ", name, " max_abs_error=", err)
        flush(stderr)
    end
    GC.gc()
    JACC.synchronize()
    order = collect(eachindex(cases))
    rng = Xoshiro(31)
    for (i, op) in enumerate(OPS)
        times = Matrix{Float64}(undef, length(cases), TRIALS)
        for trial in 1:TRIALS
            # Each layout occupies each position once per rotation.
            if mod1(trial, length(order)) == 1
                shuffle!(rng, order)
            end
            for j in eachindex(order)
                k = order[mod1(j + trial - 1, length(order))]
                times[k,trial] = sample(Val(op), cases[k], events)
            end
            if trial == 1 || trial == TRIALS
                println(stderr, "L=",n," ",op," trial=",trial," ms=",times[:,trial])
                flush(stderr)
            end
        end
        for k in eachindex(cases), trial in 1:TRIALS
            println(join((JACC.backend, n, op, POLICIES[k][1],
                SPINOR_ONLY ? "default" : "matched", trial, times[k,trial], errors[k][i]), ','))
        end
        flush(stdout)
    end
end

function print_header()
    println(stderr, "Julia ", VERSION, " JACC ", pkgversion(JACC), " ",
        GPU ? CUDA.name(CUDA.device()) : Sys.CPU_NAME, " threads=", Threads.nthreads(),
        " LatticeMatrices=", pkgversion(LatticeMatrices), " package=", pathof(LatticeMatrices))
    println("backend,L,operation,layout,links,trial,ms,max_abs_error")
end

if abspath(PROGRAM_FILE) == @__FILE__
    print_header()
    for n in (12, 24)
        benchmark(n)
        GC.gc()
        GPU && CUDA.reclaim()
    end
end
