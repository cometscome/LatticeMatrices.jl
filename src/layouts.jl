export AbstractLatticeLayout, StandardLayout, EvenOddLayout, SiteFirstLayout, BlockedLayout, SplitComplexLayout
export LatticeMatrix_general, lattice_layout, layout_index, layout_storage, reorder!
export evenodd_view, evenodd_site_range

"""A concrete, device-compatible mapping from logical core coordinates to storage."""
abstract type AbstractLatticeLayout end
"""Use the original padded column-major array and native kernels."""
struct StandardLayout <: AbstractLatticeLayout end
"""Store all sites of each matrix component consecutively."""
struct SiteFirstLayout <: AbstractLatticeLayout end
"""Interleave blocks of B consecutive sites across matrix components."""
struct BlockedLayout{B} <: AbstractLatticeLayout end

"""Group B sites per component, storing B real parts followed by B imaginary parts."""
struct SplitComplexLayout{B} <: AbstractLatticeLayout end

const _InnerLayout = Union{StandardLayout,SiteFirstLayout,BlockedLayout,SplitComplexLayout}

"""
    EvenOddLayout(inner=StandardLayout(); parity_ndims=nothing)

Place global even sites first. Apply the inner layout independently to each
half. A block must fit evenly into a half. Use parity_ndims=4 for 5D fields
whose parity excludes the fifth dimension.
"""
struct EvenOddLayout{P,L<:_InnerLayout} <: AbstractLatticeLayout end
EvenOddLayout(inner::_InnerLayout=StandardLayout(); parity_ndims=nothing) =
    EvenOddLayout{parity_ndims,typeof(inner)}()
EvenOddLayout{P}() where P = EvenOddLayout(; parity_ndims=P)
const _PackedLayout = Union{EvenOddLayout,SiteFirstLayout,BlockedLayout,SplitComplexLayout}
@inline _inner_layout(::EvenOddLayout{P,L}) where {P,L} = L()
@inline _inner_layout(l) = l

@inline function _site_number(x, dims)
    i = 0
    @inbounds for d in length(dims):-1:1
        i = i * dims[d] + x[d] - 1
    end
    return i
end

@inline _block_width(::StandardLayout, volume) = 1
@inline _block_width(::SiteFirstLayout, volume) = volume
@inline _block_width(::Union{BlockedLayout{B},SplitComplexLayout{B}}, volume) where B = B

# Site is zero-based. Each block groups B consecutive sites per component.
@inline function _block_offset(site, nc, b)
    block, lane = divrem(site, b)
    return block*nc*b + lane
end
@inline function _component_slot(site, c, nc, b)
    return _block_offset(site,nc,b) + (c-1)*b + 1
end

"""
    layout_index(layout, component, x, dims, coords, ncomponents)

Return the one-based component slot of a core element. Split-complex
storage maps each slot to two scalar addresses. The component
and local coordinates are one-based, MPI Cartesian coordinates are zero-based.
Custom isbits layouts must implement a bijection onto 1:prod(dims)*ncomponents.
The halo is separate from this range and managed by LatticeMatrices.
"""
@inline layout_index(::SiteFirstLayout,c,x,dims,coords,nc) =
    _site_number(x,dims) + 1 + (c-1)*prod(dims)
@inline function layout_index(l::_InnerLayout, c, x, dims, coords, nc)
    return _component_slot(_site_number(x,dims), c, nc, _block_width(l,prod(dims)))
end

@inline _parity_dims(::EvenOddLayout{nothing}, dims) = length(dims)
@inline _parity_dims(::EvenOddLayout{P}, dims) where P = P

@inline function layout_index(layout::EvenOddLayout, c, x, dims, coords, nc)
    p = _parity_dims(layout, dims)
    parity = 0
    site = 0
    stride = 1
    compressed = false
    @inbounds for d in 1:length(dims)
        d <= p && (parity += coords[d]*dims[d] + x[d])
        halve = !compressed && d <= p && iseven(dims[d])
        site += stride * (halve ? (x[d]-1) ÷ 2 : x[d]-1)
        stride *= halve ? dims[d] ÷ 2 : dims[d]
        compressed |= halve
    end
    b = _block_width(_inner_layout(layout),stride)
    return (parity & 1)*stride*nc + _component_slot(site,c,nc,b)
end

_validate_layout(::AbstractLatticeLayout, dims) = nothing
function _validate_layout(layout::EvenOddLayout, dims)
    p = _parity_dims(layout, dims)
    p isa Int && 1 <= p <= length(dims) ||
        throw(ArgumentError("invalid number of checkerboard dimensions"))
    any(iseven, dims[1:p]) || throw(ArgumentError(
        "at least one local checkerboard dimension must be even"))
    _validate_block(_inner_layout(layout),prod(dims)÷2)
end
_validate_layout(l::_InnerLayout, dims) = _validate_block(l,prod(dims))
function _validate_block(l, volume)
    b = _block_width(l,volume)
    b isa Int && b > 0 && volume % b == 0 ||
        throw(ArgumentError("block size must be positive and divide the local site count per group ($volume)"))
end

# Use a scalar view of the native allocation. Real and imaginary writes
# hit disjoint scalars even when adjacent lanes run on different threads.
# Beyond the core, ghosts retain their original interleaved representation.
struct _SplitBuffer{B,R,N,A<:AbstractArray{R,N}} <: AbstractArray{Complex{R},N}
    values::A
    core::Int
end
_split_buffer(::Val{B}, a::AbstractArray{R,N}, core) where {B,R,N} =
    _SplitBuffer{B,R,N,typeof(a)}(a,core)
_component_buffer(a, layout, core) = a
function _component_buffer(a, ::SplitComplexLayout{B}, core) where B
    T = eltype(a)
    T <: Complex && isbitstype(T) ||
        throw(ArgumentError("SplitComplexLayout requires an isbits Complex element type"))
    return _split_buffer(Val(B), reinterpret(real(T),a),core)
end
@inline _with_values(a::_SplitBuffer{B}, values) where B = _split_buffer(Val(B),values,a.core)
Adapt.adapt_structure(to, a::_SplitBuffer) = _with_values(a,Adapt.adapt(to,a.values))
Base.IndexStyle(::Type{<:_SplitBuffer}) = IndexLinear()
Base.size(a::_SplitBuffer) = Base.setindex(size(a.values),size(a.values,1)÷2,1)
Base.dataids(a::_SplitBuffer) = Base.dataids(a.values)
Base.similar(a::_SplitBuffer) = _with_values(a,similar(a.values))
Base.copy(a::_SplitBuffer) = _with_values(a,copy(a.values))
Base.zero(a::_SplitBuffer) = _with_values(a,zero(a.values))
@inline function _split_indices(a::_SplitBuffer{B}, j) where B
    if j > a.core
        return 2j-1, 2j
    end
    r = 2j-1 - (j-1)%B
    return r, r+B
end
@inline function Base.getindex(a::_SplitBuffer, j::Int)
    @boundscheck checkbounds(a,j)
    r,i = _split_indices(a,j)
    @inbounds return complex(a.values[r],a.values[i])
end
@inline function Base.setindex!(a::_SplitBuffer, v, j::Int)
    @boundscheck checkbounds(a,j)
    r,i = _split_indices(a,j)
    @inbounds a.values[r] = real(v)
    @inbounds a.values[i] = imag(v)
    return a
end
function Base.fill!(a::_SplitBuffer{B}, v) where B
    raw = vec(a.values)
    core = reshape(view(raw,1:2*a.core),B,2,:)
    fill!(view(core,:,1,:),real(v))
    fill!(view(core,:,2,:),imag(v))
    fill!(view(raw,2*a.core+1:2:length(raw)),real(v))
    fill!(view(raw,2*a.core+2:2:length(raw)),imag(v))
    return a
end
_host_components(a) = Array(a)
_host_components(a::_SplitBuffer) = _with_values(a,Array(a.values))


# Keep the logical axes (including the halo) for existing coordinate kernels.
# Physical storage consists of the packed core followed by the halo in the
# original traversal order. No second lattice or site lookup table is needed.
struct _LayoutArray{T,N,PN,W,L,C,A} <: AbstractArray{T,N}
    data::A
    layout::L
    coords::C
end

@inline function _layout_array(data::AbstractArray{T,N}, layout, coords,
                               ::Val{PN}, ::Val{W}) where {T,N,PN,W}
    return _LayoutArray{T,N,PN,W,typeof(layout),typeof(coords),typeof(data)}(
        data, layout, coords)
end
@inline Base.size(a::_LayoutArray) = size(a.data)
@inline Base.parent(a::_LayoutArray) = a.data
@inline _rewrap(a::_LayoutArray{T,N,PN,W}, data) where {T,N,PN,W} =
    _layout_array(data, a.layout, a.coords, Val(PN), Val(W))
Adapt.adapt_structure(to, a::_LayoutArray) = _rewrap(a, Adapt.adapt(to, a.data))
Base.similar(a::_LayoutArray) = _rewrap(a, similar(a.data))
Base.zero(a::_LayoutArray) = _rewrap(a, zero(a.data))
Base.copy(a::_LayoutArray) = _rewrap(a, copy(a.data))
Base.dataids(a::_LayoutArray) = Base.dataids(a.data)
Base.fill!(a::_LayoutArray, v) = (fill!(a.data, v); a)
Base.Array(a::_LayoutArray) = copyto!(Array{eltype(a)}(undef, size(a)), _rewrap(a, _host_components(a.data)))

# Built-in packed layouts have a constant component stride within
# a site. Custom layouts can permute individual elements, so retain their
# logical getindex/setindex! path.
const _StridedPacked4D = _LayoutArray{T,6,PN,W,L} where
    {T,PN,W,L<:_PackedLayout}

struct _SiteAddress
    offset::Int
    stride::Int
end

@inline _component_stride(l::EvenOddLayout, dims) = _block_width(_inner_layout(l),prod(dims)÷2)
@inline _component_stride(l::_InnerLayout, dims) = _block_width(l,prod(dims))

@inline function _core_address(a::_LayoutArray{T,N,PN}, x, nc) where {T,N,PN}
    first = layout_index(a.layout, 1, x, PN, a.coords, nc)
    return _SiteAddress(first - 1, _component_stride(a.layout, PN))
end

# Number of interior sites preceding a ghost in column-major order. For
# an exterior coordinate all lower axes are either complete or absent.
@inline function _halo_site(x, dims, w)
    preceding = 0
    core_stride = 1
    padded = 0
    padded_stride = 1
    @inbounds for d in 1:length(dims)
        n = dims[d]
        preceding = clamp(x[d]-1, 0, n)*core_stride +
            (1 <= x[d] <= n ? preceding : 0)
        padded += (x[d]+w-1)*padded_stride
        core_stride *= n
        padded_stride *= n + 2w
    end
    return core_stride + padded - preceding
end

# Clover staples and fifth-slice shifts can cross two halo faces at once.
# Only built-in packed layouts have a fixed component stride per site.
@inline function _packed_site_address(A::_LayoutArray{T,N,PN,W,L}, x, count) where {T,N,PN,W,L<:_PackedLayout}
    site = ntuple(d -> x[d] - W, Val(N-2))
    @inbounds for d in 1:(N-2)
        if !(1 <= site[d] <= PN[d])
            return _SiteAddress(count * _halo_site(site, PN, W), 1)
        end
    end
    return _core_address(A, site, count)
end

# Keep the halo and parity mapping out of the repeated component accesses
# in the Wilson and 5D stencils. The standard path never calls this helper.
Base.@noinline function _storage_index(a::_LayoutArray{T,N,PN,W,L}, I) where {T,N,PN,W,L<:_PackedLayout}
    x = ntuple(d -> I[d+2]-W, Val(N-2))
    c = I[1] + size(a,1)*(I[2]-1)
    nc = size(a,1)*size(a,2)
    if W != 0
        @inbounds for d in 1:N-2
            if !(1 <= x[d] <= PN[d])
                return c + nc*_halo_site(x, PN, W)
            end
        end
    end
    return layout_index(a.layout, c, x, PN, a.coords, nc)
end

# Custom layouts can permute individual components. Inlining the entire
# mapping duplicates the halo calculation hundreds of times in a paired
# pullback. Only pass scalar coordinates across this call boundary, keeping
# array descriptors out of the per-thread stack.
Base.@noinline function _custom_ghost_offset(::Val{PN}, ::Val{W}, x::Vararg{Int,D}) where {PN,W,D}
    @inbounds for d in 1:D
        if !(1 <= x[d] <= PN[d])
            return _halo_site(x,PN,W)
        end
    end
    return 0
end
@inline function _storage_index(a::_LayoutArray{T,N,PN,W}, I) where {T,N,PN,W}
    x = ntuple(d -> I[d+2]-W, Val(N-2))
    c = I[1] + size(a,1)*(I[2]-1)
    nc = size(a,1)*size(a,2)
    if W != 0
        offset = _custom_ghost_offset(Val(PN),Val(W),x...)
        offset != 0 && return c + nc*offset
    end
    return layout_index(a.layout,c,x,PN,a.coords,nc)
end

Base.@propagate_inbounds function Base.getindex(a::_LayoutArray{T,N}, I::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(a, I...)
    return a.data[_storage_index(a,I)]
end
Base.@propagate_inbounds function Base.setindex!(a::_LayoutArray{T,N}, v, I::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(a, I...)
    a.data[_storage_index(a,I)] = v
    return a
end

"""
    LatticeMatrix_general(args...; layout=StandardLayout(), kwargs...)

A lattice with a concrete storage policy. The native allocation owns scratch,
communicator and halo state. Only the logical array accessor changes.
"""
struct LatticeMatrix_general{D,T,AT,M,N,W,DI,L,S} <: LatticeMatrix{D,T,AT,M,N,W,DI}
    storage::S
    layout::L
    A::AT
end

@inline function Base.getproperty(f::LatticeMatrix_general, name::Symbol)
    if name === :A || name === :layout || name === :storage
        return getfield(f, name)
    end
    return getproperty(getfield(f,:storage), name)
end
Base.propertynames(f::LatticeMatrix_general, private::Bool=false) =
    (propertynames(f.storage, private)..., :layout, :storage)

@inline function _with_layout(s::LatticeMatrix_standard{D,T,AT,M,N,W,DI},
                              layout::L) where {D,T,AT,M,N,W,DI,L}
    a = layout isa StandardLayout ? s.A :
        _layout_array(_component_buffer(s.A,_inner_layout(layout),M*N*prod(s.PN)),
                      layout, s.coords, Val(s.PN), Val(W))
    return LatticeMatrix_general{D,T,typeof(a),M,N,W,DI,L,typeof(s)}(s, layout, a)
end

function LatticeMatrix_general(m,n,d,gsize,PEs;
                               layout::AbstractLatticeLayout=StandardLayout(), kwargs...)
    isbits(layout) || throw(ArgumentError("layout must be an isbits value"))
    s = LatticeMatrix_standard(m,n,d,gsize,PEs; kwargs...)
    _validate_layout(layout, s.PN)
    return _with_layout(s, layout)
end
function LatticeMatrix_general(input::AbstractArray, d, PEs;
                               layout::AbstractLatticeLayout=StandardLayout(), kwargs...)
    if layout isa StandardLayout
        return _with_layout(LatticeMatrix_standard(input, d, PEs; kwargs...), layout)
    end
    ndims(input) == d+2 || throw(DimensionMismatch("wrong number of lattice axes"))
    m,n,dims... = size(input)
    result = LatticeMatrix_general(m,n,d,Tuple(dims),PEs;
        layout, elementtype=eltype(input), kwargs...)
    _broadcast!(input, 0, result.cart)
    ranges = ntuple(i -> get_globalrange(result, i), d)
    substitute!(result, input[:,:,ranges...])
    set_halo!(result)
    return result
end

@inline lattice_layout(::LatticeMatrix_standard) = StandardLayout()
@inline lattice_layout(f::LatticeMatrix_general) = f.layout
"""Native allocation in physical order. For split storage inspect
`reinterpret(real(eltype(f.A)), vec(layout_storage(f)))`. Call
`mark_halo_dirty!` after writing."""
@inline layout_storage(f::LatticeMatrix) = f.A
@inline layout_storage(f::LatticeMatrix_general) = f.storage.A
Base.similar(f::LatticeMatrix_general) = _with_layout(similar(f.storage), f.layout)
@inline _lattice_alias_with_array(f::LatticeMatrix_general, a; kwargs...) =
    _with_layout(_lattice_alias_with_array(f.storage, a; kwargs...), f.layout)
Base.any(::typeof(isnan), f::LatticeMatrix_general{4,ComplexF64,A,3,4,1}) where A =
    any(isnan, f.storage)

"""Copy logical core values between layouts on the same process grid."""
function reorder!(dest::LatticeMatrix, src::LatticeMatrix)
    (dest.gsize, dest.dims, dest.coords, dest.NC1, dest.NC2, dest.nw) ==
        (src.gsize, src.dims, src.coords, src.NC1, src.NC2, src.nw) ||
        throw(DimensionMismatch("incompatible lattice geometry or matrix shape"))
    dest === src || substitute!(dest, src)
    return dest
end

# The projected Wilson scratch path assumes a physically contiguous time
# slice. Packed fields exchange entire face buffers with the portable path.
_uses_full_halo_buffers(::_LayoutArray) = true

@inline function _layout_face!(i, a, minus, plus, indexer, ::Val{d},
                               ::Val{mode}, n, w, left, right) where {d,mode}
    x = delinearize(indexer, i)
    lo = Base.setindex(x, x[d]+w, d)
    hi = Base.setindex(x, x[d]+n, d)
    ghost = Base.setindex(x, x[d]+n+w, d)
    @inbounds for col in 1:size(a,2), row in 1:size(a,1)
        if mode === :local
            a[row,col,x...] = left * a[row,col,hi...]
            a[row,col,ghost...] = right * a[row,col,lo...]
        elseif mode === :pack
            minus[row,col,x...] = a[row,col,lo...]
            plus[row,col,x...] = a[row,col,hi...]
        else
            a[row,col,x...] = left * minus[row,col,x...]
            a[row,col,ghost...] = right * plus[row,col,x...]
        end
    end
    return nothing
end

# On a single rank each ghost has a unique core source. Update faces,
# edges and corners together, without a synchronization between directions.
@inline function _packed_local_halo!(i, a::_LayoutArray{T,6,PN,W}, phases,
                                     indexer, ::Val{NC}) where {T,PN,W,NC}
    x = delinearize(indexer, i, -W)
    inside = true
    factor = one(real(T))
    @inbounds for d in 1:4
        outside = !(1 <= x[d] <= PN[d])
        inside &= !outside
        factor *= ifelse(outside, real(phases[d]), one(factor))
    end
    inside && return nothing
    source = ntuple(Val(4)) do d
        j, n = x[d], PN[d]
        ifelse(j < 1, j+n, ifelse(j > n, j-n, j))
    end
    src = _core_address(a, source, NC)
    dst = NC * _halo_site(x, PN, W)
    @inbounds for c in 0:NC-1
        a.data[dst+c+1] = factor * a.data[src.offset+1+c*src.stride]
    end
    return nothing
end

function _layout_halo!(f::LatticeMatrix_general{D,T,A,M,N,W}) where {D,T,A,M,N,W}
    if A <: _StridedPacked4D && all(isone, f.dims) && all(p -> p in (-1,0,1), f.phases)
        padded = ntuple(d -> f.PN[d]+2W, Val(4))
        # Bind the runtime DIndexer type before entering the CPU site loop.
        kernel = _BoundMutatingKernel(_packed_local_halo!, (f.A, f.phases, DIndexer(padded), Val(M*N)))
        JACC.parallel_for(JACC.launch_spec(sync=false), prod(padded), kernel)
        return nothing
    end
    # Successive full slabs also propagate edges and corners. Apply the
    # phase only at a global wrap, including zero (absorbing) boundaries.
    for d in 1:D
        shape = ntuple(j -> j == d ? f.nw : f.PN[j]+2*f.nw, Val(D))
        idx = DIndexer(shape)
        left = iszero(f.coords[d]) ? _inverse_boundary_phase(f.phases[d]) : one(T)
        right = f.coords[d] == f.dims[d]-1 ? f.phases[d] : one(T)
        if f.dims[d] == 1
            JACC.parallel_for(prod(shape), _layout_face!, f.A, nothing, nothing,
                idx, Val(d), Val(:local), f.PN[d], f.nw, left, right)
        else
            sm, rm, sp, rp = ntuple(j -> f.buf[4d-4+j], Val(4))
            JACC.parallel_for(prod(shape), _layout_face!, f.A, sm, sp,
                idx, Val(d), Val(:pack), f.PN[d], f.nw, left, right)
            _exchange_packed_halo_buffers!(f,d,sm,rm,sp,rp;
                send_minus_tag=d, recv_minus_tag=d+D,
                send_plus_tag=d+D, recv_plus_tag=d)
            JACC.parallel_for(prod(shape), _layout_face!, f.A, rm, rp,
                idx, Val(d), Val(:unpack), f.PN[d], f.nw, left, right)
        end
    end
    return nothing
end

@inline _host_block(a, indices) = Array(view(a, indices...))
_host_block(a::_LayoutArray, indices) = Array(a)[indices...]

const _EOField = LatticeMatrix_general{D,T,A,M,N,W,I,L} where
    {D,T,A,M,N,W,I,L<:EvenOddLayout}

"""Contiguous range of packed sites belonging to one global parity."""
function evenodd_site_range(f::_EOField, even::Bool)
    half = prod(f.PN) ÷ 2
    return even ? (1:half) : (half+1:2half)
end

struct EvenOddParityView{E,F<:_EOField}
    field::F
end
"""A non-owning half-field. The parent tracks halo invalidation."""
function evenodd_view(f::_EOField, ::Val{E}) where E
    E isa Bool || throw(ArgumentError("target parity must be a Bool"))
    return EvenOddParityView{E,typeof(f)}(f)
end
evenodd_view(f::_EOField, even::Bool) = evenodd_view(f, Val(even))
Base.parent(v::EvenOddParityView) = v.field
Base.similar(v::EvenOddParityView{E}) where E = evenodd_view(similar(v.field), Val(E))
Base.eltype(v::EvenOddParityView) = eltype(v.field.A)

function _parity_span(v::EvenOddParityView{E}) where E
    f = v.field
    count = f.NC1*f.NC2*(prod(f.PN) ÷ 2)
    return count, E ? 0 : count
end

function _check_parity(a::EvenOddParityView{E}, b::EvenOddParityView{F}) where {E,F}
    x,y = a.field, b.field
    E === F && x.PN == y.PN && x.coords == y.coords && x.dims == y.dims &&
        x.NC1 == y.NC1 && x.NC2 == y.NC2 &&
        _parity_dims(x.layout,x.PN) == _parity_dims(y.layout,y.PN) ||
        throw(DimensionMismatch("incompatible checkerboards"))
end

# Mixed layouts need an identical traversal of the logical checkerboard.
# Matching layouts can instead iterate the packed component slots directly.
struct _ParitySlots{B,NC,A}
    data::A
end
@inline _parity_slots(a::_LayoutArray{T,N,PN}, ::Val{NC}) where {T,N,PN,NC} =
    _ParitySlots{_component_stride(a.layout,PN),NC,typeof(a.data)}(a.data)
@inline _slot_index(::_ParitySlots{B,NC}, j) where {B,NC} =
    _component_slot((j-1)÷NC, (j-1)%NC+1, NC, B)
@inline Base.eltype(a::_ParitySlots) = eltype(a.data)
@inline Base.getindex(a::_ParitySlots, j) = @inbounds a.data[_slot_index(a,j)]
@inline function Base.setindex!(a::_ParitySlots, v, j)
    @inbounds a.data[_slot_index(a,j)] = v
    return a
end
function Adapt.adapt_structure(to, a::_ParitySlots{B,NC}) where {B,NC}
    data = Adapt.adapt(to,a.data)
    return _ParitySlots{B,NC,typeof(data)}(data)
end
@inline function _parity_operands(x,y)
    x.layout == y.layout && return (x.A.data, y.A.data)
    nc = Val(x.NC1*x.NC2)
    return _parity_slots(x.A,nc), _parity_slots(y.A,nc)
end

@inline function _packed_axpby!(i, a, x, b, y, offset)
    j = offset+i
    @inbounds y[j] = a*x[j] + b*y[j]
    return nothing
end
function LinearAlgebra.axpby!(a::Number, x::EvenOddParityView, b::Number, y::EvenOddParityView)
    _check_parity(x,y)
    n,offset = _parity_span(y)
    src,dst = _parity_operands(x.field,y.field)
    _parallel_for_mutating!(y.field,n,_packed_axpby!,a,src,b,dst,offset)
    return y
end
@inline _packed_dot(i,x,y,offset) = @inbounds conj(x[offset+i])*y[offset+i]
function LinearAlgebra.dot(x::EvenOddParityView, y::EvenOddParityView)
    _check_parity(x,y)
    n,offset = _parity_span(y)
    src,dst = _parity_operands(x.field,y.field)
    s = JACC.parallel_reduce(n,_packed_dot,src,dst,
        offset; init=zero(promote_type(eltype(x),eltype(y))),op=+)
    return _allreduce_sum(s,x.field.comm)
end

@inline function _packed_clear!(i,y,offset)
    @inbounds y[offset+i] = zero(eltype(y))
    return nothing
end
function clear_matrix!(v::EvenOddParityView)
    n,offset = _parity_span(v)
    _parallel_for_mutating!(v.field,n,_packed_clear!,v.field.A.data,offset)
    return nothing
end


# A full pointwise update needs no coordinate reconstruction when both
# operands use the same permutation. Each work item owns one packed value.
function LinearAlgebra.axpby!(
    a::Number, x::LatticeMatrix_general{D,T,A,M,N,W,I,L},
    b::Number, y::LatticeMatrix_general{D,T,B,M,N,W,I,L},
) where {D,T,A,B,M,N,W,I,L<:_PackedLayout}
    _packed_update!(a, x, b, y)
end

@inline function _packed_update!(a, x, b,
        y::LatticeMatrix_general{D,T,A,M,N}, spec...) where {D,T,A,M,N}
    x.coords == y.coords && x.dims == y.dims ||
        throw(DimensionMismatch("incompatible process grids"))
    _parallel_for_mutating!(y, spec..., M*N*prod(y.PN), _packed_axpby!,
        a, x.A.data, b, y.A.data, 0)
end


@inline _packed_sum(data,n) = sum(view(vec(data),1:n))
@inline _packed_value(i,data) = @inbounds data[i]
_packed_sum(data::_SplitBuffer,n) =
    JACC.parallel_reduce(n,_packed_value,data; init=zero(eltype(data)),op=+)
