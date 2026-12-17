# Benchmark-only prototype. One rank, even L^4, halo width one, Nc=3.
# Run with the same projects and --spinor-only flag as wilson_layouts.jl.
include("wilson_layouts.jl")
const LM = LatticeMatrices
const EO_OPS = (:wilson_spinor_halo, :split_full, :hop_oe, :schur_even)

# The first axis is compressed in the packed core. Recover the coordinate
# for the requested OUTPUT parity, without launching threads for other sites.
function parity_kernel!(i, dst, u1, u2, u3, u4, src, diag, coeff, idx,
                        ::Val{ODD}, copy_input) where ODD
    a, y, z, t = LM.delinearize(idx, i)
    x = 2a - xor(ODD, isodd(y+z+t))
    pos = (x+1, y+1, z+1, t+1)
    hop = LM._wilson_hopping_accumulator3(u1,u2,u3,u4,src,pos,Val(-1))
    LM._write_wilson_result3!(dst,diag,pos,hop,coeff,copy_input)
    return nothing
end

function parity_step!(dst, f, src, coefficient, odd, copy_input)
    u = f.D.U
    LM._parallel_for_mutating!(dst, JACC.launch_spec(sync=false),
        prod(dst.PN) ÷ 2, parity_kernel!, dst.A, u[1].A, u[2].A, u[3].A, u[4].A,
        src.A, f.x.A, coefficient, f.idx, odd, copy_input)
end

prepare!(::Union{Val{:split_full},Val{:hop_oe},Val{:schur_even}}, f) =
    mark_halo_dirty!(f.x)

function apply!(::Val{:split_full}, f)
    LM._ensure_wilson_halo!(f.D.U, f.x)
    parity_step!(f.y, f, f.x, -f.D.κ, Val(false), Val(true))
    parity_step!(f.y, f, f.x, -f.D.κ, Val(true), Val(true))
end

function apply!(::Val{:hop_oe}, f)
    LM._ensure_wilson_halo!(f.D.U, f.x)
    parity_step!(f.tmp, f, f.x, f.D.κ, Val(true), Val(false))
end

function apply!(::Val{:schur_even}, f)
    apply!(Val(:hop_oe), f)
    # The intermediate field needs its own exchange before the second hop.
    ensure_halo!(f.tmp)
    parity_step!(f.y, f, f.tmp, -f.D.κ, Val(false), Val(true))
end

# The existing Donly operator computes H/2 in the convention D = I - κH.
function reference_results(ref)
    mul!(ref.y, ref.D, ref.x)
    full = gather_matrix(ref.y)
    h = WilsonDiracOperator4D_Donly(ref.D.U)
    tmp = similar(ref.x)
    mul!(tmp, h, ref.x)
    hop = (2 * ref.D.κ) .* gather_matrix(tmp)
    mul!(ref.y, h, tmp)
    schur = gather_matrix(ref.x) .- (2 * ref.D.κ)^2 .* gather_matrix(ref.y)
    return (; full, hop, schur)
end

function check_result(op, f, expected; dirty=false)
    @assert halo_is_dirty(f.x) == dirty
    if op in (:split_full, :wilson_spinor_halo)
        return maximum(abs, gather_matrix(f.y) .- expected.full)
    end
    odd = op == :hop_oe
    odd || @assert !halo_is_dirty(f.tmp)
    result = gather_matrix(odd ? f.tmp : f.y)
    reference = odd ? expected.hop : expected.schur
    err = 0.0
    for I in CartesianIndices(f.x.PN)
        target = isodd(sum(Tuple(I))) == odd
        for s in 1:4, c in 1:3
            r = target ? reference[c,s,I] : zero(eltype(result))
            err = max(err, abs(result[c,s,I] - r))
        end
    end
    return err
end

function benchmark_eo(n)
    @assert iseven(n)
    ref = fields(n, nothing, nothing)
    @assert all(isone, ref.x.dims)
    expected = reference_results(ref)
    x, y, D = fields(n, EvenOddLayout(), ref)
    tmp = similar(x)
    f = (; x, y, D, tmp, idx=LM.DIndexer((n÷2,n,n,n)))
    events = GPU ? (CUDA.CuEvent(), CUDA.CuEvent()) : nothing
    errors = Float64[]
    for op in EO_OPS
        # Start the parity-restricted destinations at zero to check that
        # the opposite half remains untouched.
        fill!(layout_storage(tmp), 0)
        fill!(layout_storage(y), 0)
        for _ in 1:3
            sample(Val(op), f, events)
        end
        err = check_result(op, f, expected)
        println(stderr, "L=", n, " ", op, " max_abs_error=", err)
        @assert err < 1e-12
        push!(errors, err)
    end
    GC.gc()
    JACC.synchronize()
    times = zeros(length(EO_OPS), TRIALS)
    for trial in 1:TRIALS, j in eachindex(EO_OPS)
        k = mod1(trial+j-1, length(EO_OPS))
        times[k,trial] = sample(Val(EO_OPS[k]), f, events)
    end
    for (k, op) in enumerate(EO_OPS), trial in 1:TRIALS
        println(join((JACC.backend, n, op, "even_odd", SPINOR_ONLY ? "default" : "matched",
                      trial, times[k,trial], errors[k]), ','))
    end
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    print_header()
    for n in (12,24)
        benchmark_eo(n)
        GC.gc()
        GPU && CUDA.reclaim()
    end
end
