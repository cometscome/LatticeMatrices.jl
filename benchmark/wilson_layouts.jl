# Run with a JACC Threads or CUDA project containing this checkout.
# Example: julia -t1 --project=../cpu benchmark/wilson_layouts.jl > samples.csv
import JACC
JACC.@init_backend
using LatticeMatrices, LinearAlgebra, Random

const GPU = string(JACC.backend) == "cuda"
if GPU
    @eval import CUDA
    CUDA.allowscalar(false)
end

const POLICIES = (
    ("default", nothing), ("standard", StandardLayout()),
    ("even_odd", EvenOddLayout()), ("site_first", SiteFirstLayout()),
    ("blocked_8", BlockedLayout{8}()), ("blocked_32", BlockedLayout{32}()),
)
const TRIALS = parse(Int, get(ENV, "WILSON_TRIALS", GPU ? "120" : "18"))
const SPINOR_ONLY = "--spinor-only" in ARGS

function fields(n, layout, reference)
    dims = ntuple(_ -> n, 4)
    make(k, phases) = LatticeMatrix(3, k, 4, dims, (1,1,1,1);
        layout, phases, nw=1, elementtype=ComplexF64)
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

apply!(::Val{:wilson}, f) = mul!(f.y, f.D, f.x)
apply!(::Val{:halo}, f) = set_halo!(f.x)

function sample(op, f, events)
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

function validate(f, ref, events)
    for _ in 1:3
        sample(Val(:halo), f, events)
        sample(Val(:wilson), f, events)
    end
    @assert !halo_is_dirty(f.x) && all(!halo_is_dirty(u) for u in f.D.U)
    # Compare every site in logical order, including the full input halo.
    @assert Array(f.x.A) == Array(ref.x.A)
    actual = gather_matrix(f.y)
    expected = gather_matrix(ref.y)
    @assert all(isfinite, actual) && !iszero(expected)
    err = maximum(abs, actual .- expected)
    @assert err <= 1e-12 * maximum(abs, expected)
    return err
end

function benchmark(n)
    events = GPU ? (CUDA.CuEvent(), CUDA.CuEvent()) : nothing
    reference = fields(n, nothing, nothing)
    cases = Any[reference]
    errors = Float64[]
    for (k, (name, layout)) in enumerate(POLICIES)
        k > 1 && push!(cases, fields(n, layout, reference))
        err = validate(cases[k], reference, events)
        push!(errors, err)
        println(stderr, "L=", n, " ", name, " max_abs_error=", err)
        flush(stderr)
    end
    GC.gc()
    JACC.synchronize()
    order = collect(eachindex(cases))
    rng = Xoshiro(31)
    for op in (:wilson, :halo)
        SPINOR_ONLY && op == :halo && continue
        times = Matrix{Float64}(undef, length(cases), TRIALS)
        for trial in 1:TRIALS
            # Each layout occupies each position once per six rounds.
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
                SPINOR_ONLY ? "default" : "matched", trial, times[k,trial], errors[k]), ','))
        end
        flush(stdout)
    end
end

println(stderr, "Julia ", VERSION, " JACC ", pkgversion(JACC), " ",
    GPU ? CUDA.name(CUDA.device()) : Sys.CPU_NAME, " threads=", Threads.nthreads(),
    " package=", pathof(LatticeMatrices))
println("backend,L,operation,layout,links,trial,ms,max_abs_error")
for n in (12, 24)
    benchmark(n)
    GC.gc()
    GPU && CUDA.reclaim()
end
