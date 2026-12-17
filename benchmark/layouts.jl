# Run in an environment configured for JACC Threads or CUDA.
# Pass --baseline to measure the default constructor on an unmodified checkout.
import JACC
JACC.@init_backend
using LatticeMatrices, LinearAlgebra, Random, Test
const LM = LatticeMatrices
const USE_EVENTS = "--events" in ARGS
if USE_EVENTS
    @assert string(JACC.backend) == "cuda"
    @eval import CUDA
end

function fields(n, options)
    dims = ntuple(_ -> n, 4)
    make(k) = LatticeMatrix(3,k,4,dims,(1,1,1,1); options...)
    x = make(4)
    y = similar(x)
    links = [make(3) for _ in 1:4]
    rng = Xoshiro(163)
    for f in (x, y, links...)
        copyto!(f.A, JACC.array(randn(rng, ComplexF64, size(f.A))))
        mark_halo_dirty!(f)
        ensure_halo!(f)
    end
    return (; x, y, D=WilsonDiracOperator4D(links, 0.08))
end

apply!(::Val{:axpby}, f) = axpby!(0.75, f.x, 0.25, f.y)
apply!(::Val{:dot}, f) = dot(f.x, f.y)
apply!(::Val{:halo}, f) = set_halo!(f.x)
apply!(::Val{:wilson}, f) = mul!(f.y, f.D, f.x)
function elapsed_ms(op, f, batch)
    if USE_EVENTS
        start_event, stop_event = CUDA.CuEvent(), CUDA.CuEvent()
        CUDA.record(start_event)
        apply!(op, f)
        CUDA.record(stop_event)
        CUDA.synchronize(stop_event)
        return CUDA.elapsed(start_event, stop_event)*1e3
    end
    JACC.synchronize()
    start = time_ns()
    for _ in 1:batch
        apply!(op, f)
    end
    JACC.synchronize()
    return (time_ns()-start)*1e-6 / batch
end

median(v) = sort(v)[cld(length(v),2)]
function bench(op::Val{kind}, n, a, b, batch, trials) where kind
    for _ in 1:4
        elapsed_ms(op, a, batch)
        b === nothing || elapsed_ms(op, b, batch)
    end
    if b !== nothing
        if kind == :dot
            @test apply!(op,a) ≈ apply!(op,b)
        end
        @test Array(a.y.A) == Array(b.y.A)
        @test Array(a.x.A) == Array(b.x.A)
    end
    t = zeros(trials)
    u = similar(t)
    GC.gc()
    for i in 1:trials
        if b !== nothing && isodd(i)
            u[i] = elapsed_ms(op, b, batch)
        end
        t[i] = elapsed_ms(op, a, batch)
        if b !== nothing && iseven(i)
            u[i] = elapsed_ms(op, b, batch)
        end
    end
    for (label,v) in (("default",t), ("general",u))
        b === nothing && label=="general" && continue
        m = median(v)
        println(join((JACC.backend,n,kind,label,batch,trials,m,median(abs.(v .- m)),v...),','))
    end
    flush(stdout)
end

function run(n)
    a = fields(n,(;))
    b = "--baseline" in ARGS ? nothing : fields(n,(;layout=StandardLayout()))
    if b !== nothing
        @assert typeof(a.x) != typeof(b.x)
        @assert b.x isa LatticeMatrix_general
        @assert typeof(a.x.A) === typeof(b.x.A)
        @assert typeof(a.x.indexer) === typeof(b.x.indexer)
    end
    for kind in (:axpby,:dot,:halo,:wilson)
        batch = string(JACC.backend) == "threads" ? (n <= 12 ? 3 : 1) : (n <= 12 ? 20 : 5)
        bench(Val(kind),n,a,b,USE_EVENTS ? 1 : batch,USE_EVENTS ? 201 : 31)
    end
end

println("# clock ", USE_EVENTS ? "CUDA events" : "host with synchronization")
println("# Julia ", VERSION, ", threads ",Threads.nthreads(),", ",pathof(LM))
println("backend,L,operation,type,batch,trials,median_ms,mad_ms,samples_ms...")
run(12)
run(24)
