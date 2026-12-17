# Compare full D and a single even -> odd hop using the public field layouts.
include("wilson_evenodd.jl")

apply!(::Val{:prototype}, f) = apply!(Val(:hop_oe), f)
apply!(::Val{:direct}, f) = wilson_hop!(f.odd, f.D, f.even)

function hop_fields(n, inner, ref)
    x,y,D = fields(n, EvenOddLayout(inner), ref)
    tmp = similar(x)
    return (; x,y,D,tmp,idx=LM.DIndexer((n÷2,n,n,n)),
            even=evenodd_view(x,true), odd=evenodd_view(tmp,false))
end

function measure(op, f, dirty, events)
    dirty ? mark_halo_dirty!(f.x) : ensure_halo!(f.x)
    return sample(op, f, events)
end

function benchmark_hop(n)
    ref = fields(n, nothing, nothing)
    expected = reference_results(ref)
    plain = hop_fields(n,StandardLayout(),ref)
    blocked = hop_fields(n,BlockedLayout{32}(),ref)
    split = hop_fields(n,SplitComplexLayout{32}(),ref)
    cases = (
        (:original,Val(:wilson),ref), (:wilson,Val(:wilson),plain),
        (:prototype,Val(:prototype),plain), (:direct,Val(:direct),plain),
        (:complex32,Val(:direct),blocked), (:real32,Val(:direct),split),
        (:complex32_full,Val(:wilson),blocked), (:real32_full,Val(:wilson),split),
    )
    events = GPU ? (CUDA.CuEvent(), CUDA.CuEvent()) : nothing
    for dirty in (false,true)
        errors = Float64[]
        for (label,op,f) in cases
            op !== Val(:wilson) && fill!(layout_storage(f.tmp), 0)
            for _ in 1:3
                measure(op, f, dirty, events)
            end
            if op === Val(:wilson)
                err = maximum(abs, gather_matrix(f.y) .- expected.full)
            else
                err = check_result(:hop_oe, f, expected; dirty=dirty && op === Val(:direct))
            end
            println(stderr, "L=",n," dirty=",dirty," ",label," error=",err)
            flush(stderr)
            @assert err < 1e-12
            push!(errors,err)
        end
        GC.gc()
        JACC.synchronize()
        times = zeros(length(cases),TRIALS)
        for trial in 1:TRIALS, j in eachindex(cases)
            k = mod1(j+trial-1,length(cases))
            _,op,f = cases[k]
            times[k,trial] = measure(op,f,dirty,events)
        end
        for (k,(label,_,_)) in enumerate(cases), trial in 1:TRIALS
            println(join((JACC.backend,n,SPINOR_ONLY ? "default" : "matched",dirty,
                label,trial,times[k,trial],errors[k]),','))
        end
        flush(stdout)
    end
end
println("backend,L,links,dirty,operation,trial,ms,max_abs_error")
for n in (12,24)
    benchmark_hop(n)
    GC.gc()
    GPU && CUDA.reclaim()
end
