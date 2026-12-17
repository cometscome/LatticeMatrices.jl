# A link site is already a zero-based physical offset in units of matrices.
struct _ParityLinks{A}
    data::A
end
@inline _wilson_link(u::_ParityLinks, site, mu) = (u.data, 9site)
@inline _parity_spinor(a, site) = _WilsonSpinorSite(a, _SiteAddress(12site, 1))

# The site number already includes the parity offset. Use the field's
# own block width for each spinor and link, including mixed layouts.
@inline _hop_data(f) = layout_storage(f)
@inline function _hop_data(f::LatticeMatrix_general{D,T,A,M,N,W,I,L}) where
        {D,T,A,M,N,W,I,L<:EvenOddLayout}
    _inner_layout(f.layout) isa StandardLayout && return layout_storage(f)
    return _hop_slots(_parity_slots(f.A,Val(M*N)))
end

# The direct kernel only reads the core. Resolve the split scalar offsets
# once per site, without checking the halo boundary on every component.
struct _SplitCore{B,A}
    values::A
end
function Adapt.adapt_structure(to, a::_SplitCore{B}) where B
    values = Adapt.adapt(to,a.values)
    return _SplitCore{B,typeof(values)}(values)
end
@inline Base.eltype(a::_SplitCore) = Complex{eltype(a.values)}
@inline function Base.getindex(a::_SplitCore{B},j) where B
    @inbounds return complex(a.values[j],a.values[j+B])
end
@inline function Base.setindex!(a::_SplitCore{B},v,j) where B
    @inbounds a.values[j] = real(v)
    @inbounds a.values[j+B] = imag(v)
    return a
end
@inline _hop_slots(a) = a
@inline function _hop_slots(a::_ParitySlots{B,NC,<:_SplitBuffer}) where {B,NC}
    raw = a.data.values
    core = _SplitCore{B,typeof(raw)}(raw)
    return _ParitySlots{B,NC,typeof(core)}(core)
end
@inline _hop_address(::_ParitySlots{B,NC,<:_SplitCore},site) where {B,NC} =
    _SiteAddress(_block_offset(site,2NC,B),2B)
@inline _hop_address(::_ParitySlots{B,NC},site) where {B,NC} =
    _SiteAddress(_block_offset(site,NC,B),B)
@inline _parity_spinor(a::_ParitySlots,site) = _WilsonSpinorSite(a.data,_hop_address(a,site))
@inline _wilson_link(u::_ParityLinks{<:_ParitySlots},site,mu) =
    (u.data.data,_hop_address(u.data,site))

@inline function _parity_term(acc, u, psi, link, src, phase, pm, mu, adj)
    h = _wilson_half_matvec3(_ParityLinks(u), _parity_spinor(psi, src),
                             link, (), pm, mu, adj)
    signed = phase == 1 ? h : map(v -> phase*v, h)
    return _wilson_reconstruct_add3(acc, signed, pm, mu)
end

# The source is on the opposite checkerboard. In x the two neighbors
# are in the same pair and the adjacent pair. For y,z,t the strides
# are half those of the full lattice. Wrap inside the same parity block.
@inline function _parity_axis(acc, u, psi, center, base, coord, n, stride,
                              padded_stride, phase, mu::Val{M}, ::Val{PACKED}) where {M,PACKED}
    lo, hi = coord == 0, coord == n-1
    delta = M == 1 ? coord & 1 : stride
    span = M == 1 ? n ÷ 2 : n*stride
    plus = base + delta - ifelse(hi, span, 0)
    minus = base + (M == 1 ? delta-1 : -stride) + ifelse(lo, span, 0)
    back = PACKED ? minus : center - padded_stride + ifelse(lo, n*padded_stride, 0)
    acc = _parity_term(acc, u, psi, center, plus, ifelse(hi, phase, one(phase)),
                       Val(-1), mu, Val(false))
    return _parity_term(acc, u, psi, back, minus, ifelse(lo, phase, one(phase)),
                        Val(1), mu, Val(true))
end

@inline function _parity_xyz(j, dims, odd)
    nx, ny, nz, _ = dims
    q, a = divrem(j, nx ÷ 2)
    q, y = divrem(q, ny)
    t, z = divrem(q, nz)
    return 2a + xor(odd, isodd(y+z+t)), y, z, t
end

# Specialize the common periodic and antiperiodic cases to remove
# boundary multiplications along axes where the phase is always one.
@inline function _hop_boundary(phases)
    phases == (1,1,1,-1) && return Val((1,1,1,-1))
    phases == (1,1,1,1) && return Val((1,1,1,1))
    return phases
end
@inline _hop_phases(::Val{P}) where P = P
@inline _hop_phases(p) = p

function _parity_hop_kernel!(i, dst, u1, u2, u3, u4, src, coeff, bc,
                             ::Val{DIMS}, ::Val{ODD}, packed::Val{PACKED}, ::Val{W}) where {DIMS,ODD,PACKED,W}
    phases = _hop_phases(bc)
    j = Int(i)-1
    nx, ny, nz, nt = DIMS
    half = prod(DIMS) ÷ 2
    out = j + (ODD ? half : 0)
    base = j + (ODD ? 0 : half)
    x,y,z,t = _parity_xyz(j, DIMS, ODD)
    sx, sy, sz = nx+2W, ny+2W, nz+2W
    center = PACKED ? out : (x+W) + sx*((y+W) + sy*((z+W) + sz*(t+W)))
    acc = ntuple(_ -> zero(eltype(src)), Val(12))
    acc = _parity_axis(acc,u1,src,center,base,x,nx,1,1,phases[1],Val(1),packed)
    acc = _parity_axis(acc,u2,src,center,base,y,ny,nx÷2,sx,phases[2],Val(2),packed)
    acc = _parity_axis(acc,u3,src,center,base,z,nz,nx*ny÷2,sx*sy,phases[3],Val(3),packed)
    acc = _parity_axis(acc,u4,src,center,base,t,nt,nx*ny*nz÷2,sx*sy*sz,phases[4],Val(4),packed)
    _write_wilson_result3!(_parity_spinor(dst,out), nothing, (), acc, coeff, Val(false))
    return nothing
end

# Nearest-neighbor hopping only reads the inner layer of each face.
# Compress an even transverse extent so the same lane on the sender
# and receiver identifies the same global checkerboard site.
@inline function _parity_face_site(face, plane, odd, ::Val{D}, ::Val{K}) where {D,K}
    pos = Base.setindex(face, plane, D)
    bit = xor(odd, isodd(sum(pos) - pos[K]))
    return Base.setindex(pos, 2pos[K] - bit, K)
end

function _parity_face!(i, a::_LayoutArray{T,6,PN,W}, lo, hi, indexer, odd,
                       d::Val{D}, k, left, right, ::Val{MODE}) where {T,PN,W,D,MODE}
    face = delinearize(indexer, i)
    n = PN[D]
    j = 12*(i-1)
    if MODE !== :unpack
        l = _parity_face_site(face,1,odd,d,k)
        r = _parity_face_site(face,n,odd,d,k)
        src_lo = _core_address(a,l,12)
        src_hi = _core_address(a,r,12)
    end
    if MODE !== :pack
        l = _parity_face_site(face,0,odd,d,k)
        r = _parity_face_site(face,n+1,odd,d,k)
        dst_lo = 12*_halo_site(l,PN,W)
        dst_hi = 12*_halo_site(r,PN,W)
    end
    @inbounds for c in 1:12
        if MODE === :pack
            lo[j+c] = a.data[src_lo.offset+1+(c-1)*src_lo.stride]
            hi[j+c] = a.data[src_hi.offset+1+(c-1)*src_hi.stride]
        elseif MODE === :unpack
            a.data[dst_lo+c] = left * lo[j+c]
            a.data[dst_hi+c] = right * hi[j+c]
        else
            a.data[dst_lo+c] = left * a.data[src_hi.offset+1+(c-1)*src_hi.stride]
            a.data[dst_hi+c] = right * a.data[src_lo.offset+1+(c-1)*src_lo.stride]
        end
    end
    return nothing
end

function _parity_face_buffers(buffers, d, count)
    sm, rm, sp, rp = ntuple(j -> view(vec(buffers[4d-4+j]), 1:count), 4)
    return (; send_minus=sm, recv_minus=rm, send_plus=sp, recv_plus=rp)
end

# Bind the runtime face indexer before the per-site loop.
function _launch_parity_face!(n, data, lo, hi, args, mode)
    kernel = _BoundMutatingKernel(_parity_face!, (data,lo,hi,args...,mode))
    JACC.parallel_for(n,kernel)
end

function _ensure_parity_faces!(x, odd)
    halo_is_dirty(x) || return
    # Odd-area faces can have unequal counts. Retain the general exchange
    # for these geometries and backends requiring full staging buffers.
    if count(iseven,x.PN) < 2 || _uses_full_halo_buffers(layout_storage(x))
        return ensure_halo!(x)
    end
    for d in 1:4
        k = first(j for j in 1:4 if j != d && iseven(x.PN[j]))
        shape = ntuple(j -> j == d ? 1 : j == k ? x.PN[j]÷2 : x.PN[j], 4)
        left = iszero(x.coords[d]) ? _inverse_boundary_phase(x.phases[d]) : one(eltype(x.A))
        right = x.coords[d] == x.dims[d]-1 ? x.phases[d] : one(eltype(x.A))
        args = (DIndexer(shape),odd,Val(d),Val(k),left,right)
        n = prod(shape)
        if x.dims[d] == 1
            _launch_parity_face!(n,x.A,nothing,nothing,args,Val(:local))
        else
            dev = _parity_face_buffers(x.buf,d,12n)
            host = _parity_face_buffers(x.buf_host,d,12n)
            _launch_parity_face!(n,x.A,dev.send_minus,dev.send_plus,args,Val(:pack))
            tags = (send_minus=d,recv_minus=d+4,send_plus=d+4,recv_plus=d)
            req = _post_packed_halo_exchange!(x,d,dev,host,tags)
            _finish_packed_halo_exchange!(x,d,req,dev,host)
            _launch_parity_face!(n,x.A,dev.recv_minus,dev.recv_plus,args,Val(:unpack))
        end
    end
    # Other ghosts are still stale. Never mark the full field clean here.
    return nothing
end

# A rank's origin can have odd parity even with even global extents.
function _parity_halo_kernel!(i, dst, u1, u2, u3, u4, src, coeff,
                              ::Val{DIMS}, odd, ::Val{W}) where {DIMS,W}
    x = _parity_xyz(Int(i)-1, DIMS, odd)
    pos = ntuple(d -> x[d]+1+W, Val(4))
    acc = _wilson_hopping_accumulator3(u1,u2,u3,u4,src,pos,Val(-1))
    _write_wilson_result3!(dst, src, pos, acc, coeff, Val(false))
    return nothing
end

@inline _parity_dims_val(::_LayoutArray{T,N,PN}) where {T,N,PN} = Val(PN)

"""
    wilson_hop!(dst, D::WilsonDiracOperator4D, src)

Write the positive hopping term κH of D = I - κH between opposite
`evenodd_view`s. Only the destination parity is written. Requires four
even global extents, even local x and Nc=3. With periodic standard or even-odd
links and boundary factors in {-1, 0, 1} on one rank, read the wrapped core directly,
leaving the source halo state unchanged. The halo path requires positive
width and updates only the required source faces when they have even
area and compact buffers are supported.
"""
function wilson_hop!(dst::EvenOddParityView{E}, D::WilsonDiracOperator4D,
                     src::EvenOddParityView{F}) where {E,F}
    E != F || throw(ArgumentError("Wilson hopping requires opposite parities"))
    y, x = parent(dst), parent(src)
    U = D.U
    length(x.PN) == 4 && x.NC1 == 3 && x.NC2 == 4 && iseven(x.PN[1]) &&
        all(iseven,x.gsize) && _parity_dims(x.layout,x.PN) == 4 ||
        throw(ArgumentError("expected a 4D checkerboard with even global extents, even local x and 3×4 spinors"))
    typeof(y) === typeof(x) && y.PN == x.PN && y.coords == x.coords && y.dims == x.dims ||
        throw(DimensionMismatch("incompatible spinor checkerboards"))
    length(U) == 4 && all(u -> u.PN == x.PN && u.coords == x.coords && u.dims == x.dims &&
        u.NC1 == u.NC2 == 3 && u.nw == x.nw, U) ||
        throw(DimensionMismatch("incompatible Wilson links"))
    packed = lattice_layout(U[1]) isa EvenOddLayout
    direct = all(isone,x.dims) && all(p -> p in (-1,0,1), x.phases) &&
        all(u -> all(isone,u.phases) && (packed ?
            lattice_layout(u) isa EvenOddLayout && _parity_dims(lattice_layout(u),u.PN) == 4 :
            lattice_layout(u) isa StandardLayout), U)
    dims = _parity_dims_val(x.A)
    n = prod(x.PN) ÷ 2
    spec = JACC.launch_spec(sync=false)
    if direct
        kernel = _BoundMutatingKernel(_parity_hop_kernel!, (_hop_data(y),
            _hop_data(U[1]),_hop_data(U[2]),_hop_data(U[3]),_hop_data(U[4]),
            _hop_data(x), D.κ, _hop_boundary(real.(Tuple(x.phases))), dims, Val(!E), Val(packed), Val(x.nw)))
    else
        x.nw > 0 || throw(ArgumentError("this Wilson hopping configuration needs a halo"))
        foreach(ensure_halo!, U)
        odd = xor(!E, isodd(sum(x.coords .* x.PN)))
        _ensure_parity_faces!(x, !odd)
        kernel = _BoundMutatingKernel(_parity_halo_kernel!, (y.A,
            U[1].A,U[2].A,U[3].A,U[4].A,x.A,D.κ,dims,odd,Val(x.nw)))
    end
    _parallel_for_mutating!(y, spec, n, kernel)
    return dst
end
export wilson_hop!
