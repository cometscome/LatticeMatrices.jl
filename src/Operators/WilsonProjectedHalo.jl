# A private Wilson input needs just the two projected spins on each physical
# face. Its ghosts are specific to one stencil and must never be marked clean.
@inline function _wilson_pack_face!(i, a, low, high, idx, n, mu::Val{d},
                                    ::Val{pm}, left, right) where {d,pm}
    site, color = divrem(i - 1, 3)
    lo = delinearize(idx, site + 1, 1)
    hi = Base.setindex(lo, n + 1, d)
    # A low face becomes the neighbour's forward ghost, a high face its
    # backward ghost. Apply the boundary sign only on a global wrap.
    l1, l2 = _wilson_half_project3(a, color+1, lo, Val(pm), mu)
    h1, h2 = _wilson_half_project3(a, color+1, hi, Val(-pm), mu)
    j = 6site + color + 1
    @inbounds begin
        low[j] = left * l1
        low[j+3] = left * l2
        high[j] = right * h1
        high[j+3] = right * h2
    end
    return nothing
end

@inline function _wilson_unpack_face!(i, a, low, high, idx, n, ::Val{d}) where d
    x = delinearize(idx, i, 1)
    lo = Base.setindex(x, 1, d)
    hi = Base.setindex(x, n + 2, d)
    l = @inbounds LinearIndices(a)[1,1,lo...] - 1
    h = @inbounds LinearIndices(a)[1,1,hi...] - 1
    # Every Wilson projector returns (h1,h2) on input (h1,h2,0,0).
    @inbounds @simd for k in 1:6
        a[l+k] = low[6(i-1)+k]
        a[h+k] = high[6(i-1)+k]
        a[l+k+6] = zero(eltype(a))
        a[h+k+6] = zero(eltype(a))
    end
    return nothing
end

# Only face interiors are read by a nearest-neighbour stencil. In particular
# no local copy depends on an outstanding receive in another dimension.
@inline function _wilson_local_face!(i, a, idx, n, ::Val{d}, phase) where d
    x = delinearize(idx, i, 1)
    j = @inbounds LinearIndices(a)[1,1,x...] - 1
    stride = 12
    for k in 1:d-1
        stride *= size(a, k+2)
    end
    @inbounds @simd for k in 1:12
        a[j+k-stride] = phase * a[j+k+(n-1)*stride]
        a[j+k+n*stride] = phase * a[j+k]
    end
    return nothing
end

# Specialize once on the runtime face/box shape before entering the
# JACC loop. Otherwise the single-thread path can dispatch per component.
@noinline function _wilson_launch!(count, kernel::F, args::Vararg{Any,N}) where {F,N}
    JACC.parallel_for(JACC.launch_spec(sync=false), count, kernel, args...)
    return nothing
end

function _wilson_post_face!(ψ, mu::Val{d}, pm) where d
    shape = Base.setindex(ψ.PN, 1, d)
    count = 6prod(shape)
    offset = 4(d-1)
    sm, rm, sp, rp = ntuple(k -> view(vec(ψ.buf[offset+k]), 1:count), 4)
    device = (; send_minus=sm, recv_minus=rm, send_plus=sp, recv_plus=rp)
    host = map((a,b) -> _active_face_buffer(a,b),
               ntuple(k -> ψ.buf_host[offset+k], 4), values(device))
    staging = NamedTuple{keys(device)}(host)
    tags = (; send_minus=d, recv_minus=d+4, send_plus=d+4, recv_plus=d)
    left = ψ.coords[d] == 0 ? real(ψ.phases[d]) : 1.0
    right = ψ.coords[d] == ψ.dims[d]-1 ? real(ψ.phases[d]) : 1.0
    _wilson_launch!(3prod(shape), _wilson_pack_face!,
        ψ.A, sm, sp, DIndexer(shape), ψ.PN[d], mu, pm, left, right)
    requests = _post_packed_halo_exchange!(ψ, d, device, staging, tags)
    return (; requests, device, staging)
end

# Reuse the ordinary D/D† kernels. A boundary box contains both faces of
# one split axis, skipping the already computed sites between them.
struct _WilsonBox{I}
    indexer::I
    offset::NTuple{4,Int}
    gap::NTuple{4,Int}
end

@inline function delinearize(box::_WilsonBox, i::Integer, nw::Integer)
    p = delinearize(box.indexer, i)
    return ntuple(Val(4)) do d
        p[d] + nw + box.offset[d] + (p[d]-1) * box.gap[d]
    end
end

function _wilson_box!(out, D, ψ, kernel, shape, offset, gap)
    count = prod(shape)
    iszero(count) && return nothing
    U = D.U
    box = _WilsonBox(DIndexer(shape), offset, gap)
    _wilson_launch!(count, kernel,
        out.A, U[1].A, U[2].A, U[3].A, U[4].A, D.κ, ψ.A, Val(3), Val(1), box)
    return nothing
end

function _wilson_projected_step!(out, D, ψ, pm, kernel; check=false)
    split = ntuple(d -> ψ.dims[d] > 1, 4)
    offset = ntuple(d -> Int(split[d]), 4)
    core = ntuple(d -> max(0, ψ.PN[d] - 2offset[d]), 4)
    mark_halo_dirty!(ψ)
    mark_halo_dirty!(out)
    pending = (nothing, nothing, nothing, nothing)
    try
        for d in 1:4
            split[d] || continue
            pending = Base.setindex(pending, _wilson_post_face!(ψ, Val(d), pm), d)
        end
        for d in 1:4
            split[d] && continue
            shape = Base.setindex(ψ.PN, 1, d)
            _wilson_launch!(prod(shape),
                _wilson_local_face!, ψ.A, DIndexer(shape), ψ.PN[d], Val(d), real(ψ.phases[d]))
        end
        _wilson_box!(out, D, ψ, kernel, core, offset, (0,0,0,0))
    finally
        for d in 1:4
            face = pending[d]
            isnothing(face) && continue
            _finish_packed_halo_exchange!(ψ, d, face.requests, face.device, face.staging)
        end
    end
    for d in 1:4
        face = pending[d]
        isnothing(face) && continue
        shape = Base.setindex(ψ.PN, 1, d)
        _wilson_launch!(prod(shape), _wilson_unpack_face!,
            ψ.A, face.device.recv_minus, face.device.recv_plus, DIndexer(shape), ψ.PN[d], Val(d))
    end
    if check && !iszero(_allreduce_sum(Int(any(isnan, ψ)), ψ.comm))
        # Unused corners of recycled scratch may be stale. Recheck a complete
        # halo on the exceptional path, with all ranks participating together.
        set_halo!(ψ)
        iszero(_allreduce_sum(Int(any(isnan, ψ)), ψ.comm)) || error("NaN detected in array temp!")
    end
    # Expand one axis at a time so sites adjacent to multiple remote faces
    # are computed exactly once, including local extents of one or two.
    for d in 1:4
        split[d] || continue
        width = min(2, ψ.PN[d])
        gap = Base.setindex((0,0,0,0), ψ.PN[d]-width, d)
        offset = Base.setindex(offset, 0, d)
        _wilson_box!(out, D, ψ, kernel, Base.setindex(core, width, d), offset, gap)
        core = Base.setindex(core, ψ.PN[d], d)
    end
    return nothing
end

function _wilson_compact_faces(x)
    return any(>(1), x.dims) && !_uses_full_halo_buffers(x.A) &&
        x.nw == 1 && x.NC1 == 3 && x.NC2 == 4 && length(x.A) <= typemax(Int32) &&
        all(p -> p in (-1,0,1), x.phases)
end

_wilson_can_project(x) = eltype(x.A) === ComplexF64 && _wilson_compact_faces(x)

# Public D†D: only tmp is private. Never replace the input's complete halo
# by a projection, and return all faces, edges and corners on the output.
function try_wilson_normal!(out, D::WilsonDiracOperator4D, x, tmp)
    _wilson_can_project(tmp) || return false
    (out.A === tmp.A || x.A === tmp.A) && return false
    mul!(tmp, D, x)
    _wilson_projected_step!(out, D, tmp, Val(1), kernel_adjoint_WilsonDiracOperator4D!; check=true)
    set_halo!(out)
    return true
end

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

# CG owns x and tmp. Keep the existing time-only path with one stencil
# launch per step. For spatial splits, project all remote faces together
# and compute the interior while the messages are in flight.
function wilson_normal_scratch!(out, D::WilsonDiracOperator4D, x, tmp)
    if x.dims[4] > 1 && all(isone, x.dims[1:3]) && _wilson_compact_faces(x)
        foreach(ensure_halo!, D.U)
        mark_halo_dirty!(x)
        _wilson_scratch_step!(tmp, D, x, -1, kernel_WilsonDiracOperator4D!)
        _wilson_scratch_step!(out, D, tmp, 1, kernel_adjoint_WilsonDiracOperator4D!)
    elseif _wilson_can_project(x)
        foreach(ensure_halo!, D.U)
        _wilson_projected_step!(tmp, D, x, Val(-1), kernel_WilsonDiracOperator4D!)
        _wilson_projected_step!(out, D, tmp, Val(1), kernel_adjoint_WilsonDiracOperator4D!)
    else
        mul!(tmp, D, x)
        mul!(out, D', tmp)
    end
    return nothing
end
