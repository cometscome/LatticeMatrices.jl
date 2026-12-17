# Split-complex SU(3) Wilson stencil. Specialize the two inner kernels so
# D, D† and Donly share the existing projection, reconstruction and halo logic.
# A checkerboard contains a whole number of split blocks, so the second
# parity starts on a block boundary. _wilson_address supplies the global
# parity offset and the same scalar mapping works for either site order.
const _SplitWilsonLayout = Union{SplitComplexLayout,EvenOddLayout{P,<:SplitComplexLayout} where P}
const _SplitWilson4D = _LayoutArray{ComplexF64,6,PN,W,L,C,A} where
    {PN,W,L<:_SplitWilsonLayout,C,A<:_SplitBuffer}

# A scalar address points at the real part. In a core block the imaginary
# part is B scalars away, in an interleaved ghost it is one scalar away.
# The next component is always twice that distance from the current one.
struct _WilsonPlanes{A}
    values::A
    distance::Int
end
@inline function Base.getindex(p::_WilsonPlanes, j)
    @inbounds return complex(p.values[j], p.values[j+p.distance])
end
@inline function Base.setindex!(p::_WilsonPlanes, z, j)
    @inbounds p.values[j] = real(z)
    @inbounds p.values[j+p.distance] = imag(z)
    return p
end

@inline function _wilson_planes(data::_SplitBuffer, addr::_SiteAddress)
    r, _ = _split_indices(data, addr.offset + 1)
    return _WilsonPlanes(data.values, addr.stride), _SiteAddress(r-1, 2 * addr.stride)
end
@inline _wilson_planes(data, addr) = (data, addr)

# Apply each link entry to both projected spins while the real and imaginary
# accumulators are live. Keep the contraction order of _wilson_pair_muladd.
@inline function _split_pair_fma(u, h, acc)
    a, b = real(u), imag(u)
    x, y = h
    return (
        fma(b, -imag(x), muladd(a, real(x), acc[1])),
        fma(b, -imag(y), muladd(a, real(y), acc[2])),
        fma(b,  real(x), muladd(a, imag(x), acc[3])),
        fma(b,  real(y), muladd(a, imag(y), acc[4])),
    )
end

@inline function _split_pair_dot(row, h1, h2, h3)
    acc = _split_pair_fma(row[1], h1, (0.0, 0.0, 0.0, 0.0))
    acc = _split_pair_fma(row[2], h2, acc)
    r1, r2, i1, i2 = _split_pair_fma(row[3], h3, acc)
    return complex(r1, i1), complex(r2, i2)
end

# On the Threads backend reinterpretation wraps the dense host allocation.
# Use constant strides in the two CPU projection paths. On devices keep a
# single instruction stream even for warps that straddle a face.
@inline _split_on_host(data) =
    data.values isa Base.ReinterpretArray{Float64,6,ComplexF64,Array{ComplexF64,6}}

@inline function _split_project(data::_SplitBuffer{B}, addr, pm, mu) where B
    if _split_on_host(data)
        if addr.stride == 1  # interleaved ghost, or B == 1
            return _split_project_at(data.values, 2 * addr.offset, 1, pm, mu)
        end
        offset = 2 * addr.offset - addr.offset % B
        return _split_project_at(data.values, offset, B, pm, mu)
    end
    p, s = _wilson_planes(data, addr)
    return _split_project_at(p.values, s.offset, p.distance, pm, mu)
end

@inline function _split_project_at(values, offset, b, pm, mu)
    site = _WilsonSpinorSite(_WilsonPlanes(values, b), _SiteAddress(offset, 2b))
    return (_wilson_half_project3(site, 1, (), pm, mu),
            _wilson_half_project3(site, 2, (), pm, mu),
            _wilson_half_project3(site, 3, (), pm, mu))
end

@inline function _wilson_half_matvec3(U::AbstractArray{ComplexF64,6}, psi::_SplitWilson4D,
                                      link, source, pm, mu, adj)
    addr = _wilson_address(psi, source, Val(12), mu)
    h1, h2, h3 = _split_project(psi.data, addr, pm, mu)
    data, pos = _wilson_planes(_wilson_link(U, link, mu)...)
    # Pack both spins into CPU vector registers. On the GPU, each thread
    # keeps four independent scalar accumulators for a row.
    if _split_on_host(psi.data)
        a, b, c = _wilson_pair_matvec3(data, pos, adj,
            _wilson_spin_pair(h1...), _wilson_spin_pair(h2...), _wilson_spin_pair(h3...))
        return (_wilson_unpack_pair(a)..., _wilson_unpack_pair(b)..., _wilson_unpack_pair(c)...)
    end
    return (
        _split_pair_dot(_wilson_link_row3(data, pos, 1, adj), h1, h2, h3)...,
        _split_pair_dot(_wilson_link_row3(data, pos, 2, adj), h1, h2, h3)...,
        _split_pair_dot(_wilson_link_row3(data, pos, 3, adj), h1, h2, h3)...,
    )
end

@inline function _write_wilson_result3!(
    C::A, psi::A, indices, hopping, coefficient, copy_input::Val,
) where {A<:_SplitWilson4D}
    addr = _wilson_address(psi, indices, Val(12), Val(0))
    src, pos = _wilson_planes(psi.data, addr)
    dst = _WilsonPlanes(C.data.values, src.distance)
    _write_wilson_result3!(_WilsonSpinorSite(dst, pos), _WilsonSpinorSite(src, pos),
                           (), hopping, coefficient, copy_input)
end
