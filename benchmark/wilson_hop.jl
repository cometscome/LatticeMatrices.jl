# Measure a single even -> odd hop alongside full Wilson D on identical data.
include("wilson_evenodd.jl")

# Experimental core buffers. Both preserve parity order and group 32 sites.
# Float64 groups the 32 real parts before the 32 imaginary parts.
# ComplexF64 keeps each real/imaginary pair together as a control.
struct Blocks32{A}
    data::A
end
LM.Adapt.@adapt_structure Blocks32
Base.eltype(::Blocks32) = ComplexF64
@inline split_parts(a::Blocks32) = eltype(a.data) === Float64
@inline function Base.getindex(a::Blocks32, j)
    @inbounds return split_parts(a) ? complex(a.data[j], a.data[j+32]) : a.data[j]
end
@inline function Base.setindex!(a::Blocks32, v, j)
    @inbounds if split_parts(a)
        a.data[j] = real(v)
        a.data[j+32] = imag(v)
    else
        a.data[j] = v
    end
    return v
end

@inline function block_addr(a,site,nc)
    stride = split_parts(a) ? 64 : 32
    return LM._SiteAddress((site >> 5)*(stride*nc) + (site & 31), stride)
end
@inline LM._parity_spinor(a::Blocks32, site) = LM._WilsonSpinorSite(a,block_addr(a,site,12))
@inline LM._wilson_link(u::LM._ParityLinks{<:Blocks32}, site, mu) =
    (u.data,block_addr(u.data,site,9))

function toblocks(f, split)
    @assert prod(f.PN) % 64 == 0 && f.layout isa EvenOddLayout
    nc = f.NC1*f.NC2
    core = vec(Array(layout_storage(f)))[1:nc*prod(f.PN)]
    raw = split ? permutedims(reshape(reinterpret(Float64,core),2,nc,32,:), (3,1,2,4)) :
                  permutedims(reshape(core,nc,32,:), (2,1,3))
    return Blocks32(JACC.array(vec(raw)))
end

function fromblocks!(f, blocks)
    nc = f.NC1*f.NC2
    raw = Array(blocks.data)
    data = if split_parts(blocks)
        reim = permutedims(reshape(raw,32,2,nc,:), (2,3,1,4))
        reinterpret(ComplexF64,vec(reim))
    else
        vec(permutedims(reshape(raw,32,nc,:), (2,1,3)))
    end
    copyto!(vec(layout_storage(f)),1,JACC.array(collect(data)),1,length(data))
    mark_halo_dirty!(f)
end

function block_fields(x,D,split)
    links = SPINOR_ONLY ? map(layout_storage,D.U) : map(u -> toblocks(u,split),D.U)
    input = toblocks(x,split)
    return (; links, input, output=Blocks32(similar(input.data)))
end

apply!(::Val{:original}, f) = mul!(f.ref.y, f.ref.D, f.ref.x)
apply!(::Val{:prototype}, f) = apply!(Val(:hop_oe), f)
apply!(::Val{:direct}, f) = wilson_hop!(f.odd, f.D, f.even)
apply!(::Val{:real32}, f) = apply_blocks!(f, f.real32)
apply!(::Val{:complex32}, f) = apply_blocks!(f, f.complex32)
function apply_blocks!(f,b)
    u = b.links
    kernel = LM._BoundMutatingKernel(LM._parity_hop_kernel!, (b.output,u[1],u[2],u[3],u[4],b.input,
        f.D.κ,LM._hop_boundary(real.(Tuple(f.x.phases))),LM._parity_dims_val(f.x.A),
        Val(true),Val(!SPINOR_ONLY),Val(f.x.nw)))
    JACC.parallel_for(JACC.launch_spec(sync=false),prod(f.x.PN)÷2,kernel)
end

const HOP_CASES = (:original, :wilson, :prototype, :direct, :complex32, :real32)
function measure(op, f, dirty, events)
    x = op === :original ? f.ref.x : f.x
    dirty ? mark_halo_dirty!(x) : ensure_halo!(x)
    # Neither the direct nor the blocked kernel requires a ghost copy.
    return sample(Val(op), f, events)
end

function benchmark_hop(n)
    ref = fields(n, nothing, nothing)
    expected = reference_results(ref)
    x, y, D = fields(n, EvenOddLayout(), ref)
    tmp = similar(x)
    f = (; x, y, D, tmp, ref, idx=LM.DIndexer((n÷2,n,n,n)),
         real32=block_fields(x,D,true), complex32=block_fields(x,D,false),
         even=evenodd_view(x,true), odd=evenodd_view(tmp,false))
    events = GPU ? (CUDA.CuEvent(), CUDA.CuEvent()) : nothing
    for dirty in (false,true)
        errors = Float64[]
        for op in HOP_CASES
            fill!(layout_storage(tmp), 0)
            blocked = op in (:complex32, :real32)
            blocked && fill!(getproperty(f,op).output.data, 0)
            for _ in 1:3
                measure(op, f, dirty, events)
            end
            if op in (:original, :wilson)
                err = maximum(abs, gather_matrix(op === :original ? ref.y : y) .- expected.full)
            else
                blocked && fromblocks!(tmp, getproperty(f,op).output)
                err = check_result(:hop_oe, f, expected; dirty=dirty && op !== :prototype)
            end
            println(stderr, "L=",n," dirty=",dirty," ",op," error=",err)
            flush(stderr)
            @assert err < 1e-12
            push!(errors,err)
        end
        GC.gc()
        JACC.synchronize()
        times = zeros(length(HOP_CASES),TRIALS)
        for trial in 1:TRIALS, j in eachindex(HOP_CASES)
            k = mod1(j+trial-1,length(HOP_CASES))
            times[k,trial] = measure(HOP_CASES[k],f,dirty,events)
        end
        for (k,op) in enumerate(HOP_CASES), trial in 1:TRIALS
            println(join((JACC.backend,n,SPINOR_ONLY ? "default" : "matched",dirty,
                op,trial,times[k,trial],errors[k]),','))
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
