# Temporal Wilson projectors depend on only two spin components. For private
# CG scratch fields exchange those combinations on the physical face. Never
# mark these projected ghosts clean: they cannot serve a different stencil.
@inline function _wilson_time_pack!(i, a, low, high, indexer, nt, pm, left, right)
    x,y,z = delinearize(indexer, (i-1) ÷ 6 + 1, 1)
    c = (i-1) % 3 + 1
    s = ((i-1) ÷ 3) % 2 + 1
    @inbounds begin
        low[i] = left * (a[c,s,x,y,z,2] - pm * a[c,s+2,x,y,z,2])
        high[i] = right * (a[c,s,x,y,z,nt+1] + pm * a[c,s+2,x,y,z,nt+1])
    end
    return nothing
end

@inline function _wilson_time_unpack!(i, a, low, high, indexer, nt)
    x,y,z = delinearize(indexer, (i-1) ÷ 6 + 1, 1)
    c = (i-1) % 3 + 1
    s = ((i-1) ÷ 3) % 2 + 1
    # The ordinary projector applied to (h₁,h₂,0,0) returns (h₁,h₂).
    @inbounds begin
        a[c,s,x,y,z,1] = low[i]
        a[c,s,x,y,z,nt+2] = high[i]
        a[c,s+2,x,y,z,1] = zero(eltype(a))
        a[c,s+2,x,y,z,nt+2] = zero(eltype(a))
    end
    return nothing
end

function _wilson_projected_time!(ψ, pm)
    # Specialize the JACC loops once per face shape, outside the component loop.
    return _wilson_projected_time!(ψ, pm, DIndexer(ψ.PN[1:3]))
end

function _wilson_projected_time!(ψ, pm, idx::DIndexer{3})
    count = 6prod(ψ.PN[1:3])
    nt = ψ.PN[4]
    left = ψ.coords[4] == 0 ? real(ψ.phases[4]) : 1.0
    right = ψ.coords[4] == ψ.dims[4]-1 ? real(ψ.phases[4]) : 1.0
    sm, rm, sp, rp = ntuple(k -> view(vec(ψ.buf[12+k]), 1:count), 4)
    JACC.parallel_for(JACC.launch_spec(sync=false), count, _wilson_time_pack!,
        ψ.A, sm, sp, idx, nt, pm, left, right)
    _exchange_packed_halo_buffers!(ψ, 4, sm, rm, sp, rp;
        send_minus_tag=4, recv_minus_tag=8, send_plus_tag=8, recv_plus_tag=4)
    _wilson_local_halo!(ψ, false)
    JACC.parallel_for(JACC.launch_spec(sync=false), count, _wilson_time_unpack!,
        ψ.A, rm, rp, idx, nt)
end

function _wilson_scratch_step!(out, D, ψ, pm, kernel)
    _wilson_projected_time!(ψ, pm)
    U = D.U
    _parallel_for_mutating!(out, JACC.launch_spec(sync=false), prod(ψ.PN), kernel,
        out.A, U[1].A, U[2].A, U[3].A, U[4].A, D.κ, ψ.A, Val(3), Val(1), ψ.indexer)
end

# x and tmp must be private scratch spinors. The general path supports all
# process grids and transports; the projected path requires compact buffers.
function wilson_normal_scratch!(out, D::WilsonDiracOperator4D, x, tmp)
    if x.dims[4] > 1 && all(isone, x.dims[1:3]) && !_uses_full_halo_buffers(x.A) &&
       x.nw == 1 && x.NC1 == 3 && x.NC2 == 4 && length(x.A) <= typemax(Int32) &&
       all(p -> p in (-1,0,1), x.phases)
        foreach(ensure_halo!, D.U)
        mark_halo_dirty!(x)
        _wilson_scratch_step!(tmp, D, x, -1, kernel_WilsonDiracOperator4D!)
        _wilson_scratch_step!(out, D, tmp, 1, kernel_adjoint_WilsonDiracOperator4D!)
    else
        mul!(tmp, D, x)
        mul!(out, D', tmp)
    end
    return nothing
end
