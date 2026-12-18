using StaticArrays: SMatrix

# Reuse the clover cache's temporary pools for the six field-strength
# cotangents.  Only one scratch field communicates at a time, so the primal
# communication buffers can be shared safely.
@inline function _clover_pullback_scratch_lattice(
    array, primal::T,
) where {T<:LatticeMatrix}
    return _lattice_alias_with_array(primal, array)
end

function _reserve_clover_pullback_scratch(
    operator::WilsonDiracCloverOperator4D,
)
    F = operator.clover.components
    blocks = ntuple(Val(6)) do plane
        get_block(F[plane].temps)
    end
    scratch = ntuple(Val(6)) do plane
        _clover_pullback_scratch_lattice(blocks[plane][1], F[plane])
    end
    indices = ntuple(plane -> blocks[plane][2], Val(6))
    return scratch, indices
end

function _release_clover_pullback_scratch!(
    operator::WilsonDiracCloverOperator4D, indices,
)
    for plane in 1:6
        unused!(operator.clover[plane].temps, indices[plane])
    end
    return nothing
end

@inline function _kernel_wilson_clover_link_pullback_direction!(
    dU, dresult, psi, indices, indices_plus, coefficient,
    ::Val{NC}, op_plus, op_minus,
) where NC
    @inbounds for row in 1:NC
        minus_psi = mul_op(op_minus, psi, row, indices)
        for col in 1:NC
            plus_psi = mul_op(op_plus, psi, col, indices_plus)
            value = zero(eltype(dU))
            for spin in 1:4
                value += dresult[row, spin, indices...] * conj(plus_psi[spin])
                value += minus_psi[spin] *
                         conj(dresult[col, spin, indices_plus...])
            end
            dU[row, col, indices...] += coefficient * value
        end
    end
    return nothing
end

@inline function _kernel_wilson_clover_link_pullback_pair_direction!(
    dU, dresult1, psi1, dresult2, psi2, indices, indices_plus,
    coefficient1, coefficient2, colors, op_plus, op_minus,
)
    _kernel_wilson_clover_link_pullback_direction!(
        dU, dresult1, psi1, indices, indices_plus, coefficient1,
        colors, op_plus, op_minus)
    _kernel_wilson_clover_link_pullback_direction!(
        dU, dresult2, psi2, indices, indices_plus, coefficient2,
        colors, op_plus, op_minus)
    return nothing
end

@inline function _kernel_wilson_clover_link_pullback_direction!(
    dU, dresult, psi, indices, indices_plus, coefficient,
    ::Val{3}, ::Oneγ{-1,MU}, ::Oneγ{1,MU},
) where MU
    return _wilson_halfspin_link_pullback_direction3!(
        dU, dresult, psi, indices, indices_plus, coefficient, Val(MU))
end

@inline function _kernel_wilson_clover_link_pullback!(
    site, dU1, dU2, dU3, dU4, dresult, psi, coefficient,
    ::Val{NC}, ::Val{nw}, indexer,
) where {NC,nw}
    indices = delinearize(indexer, site, nw)
    indices_1p = shiftindices(indices, shift_1p)
    indices_2p = shiftindices(indices, shift_2p)
    indices_3p = shiftindices(indices, shift_3p)
    indices_4p = shiftindices(indices, shift_4p)

    _kernel_wilson_clover_link_pullback_direction!(
        dU1, dresult, psi, indices, indices_1p, coefficient,
        Val(NC), oneminusγ1, oneplusγ1,
    )
    _kernel_wilson_clover_link_pullback_direction!(
        dU2, dresult, psi, indices, indices_2p, coefficient,
        Val(NC), oneminusγ2, oneplusγ2,
    )
    _kernel_wilson_clover_link_pullback_direction!(
        dU3, dresult, psi, indices, indices_3p, coefficient,
        Val(NC), oneminusγ3, oneplusγ3,
    )
    _kernel_wilson_clover_link_pullback_direction!(
        dU4, dresult, psi, indices, indices_4p, coefficient,
        Val(NC), oneminusγ4, oneplusγ4,
    )
    return nothing
end

@inline function _kernel_wilson_clover_link_pullback_pair!(
    site, dU1, dU2, dU3, dU4,
    dresult1, psi1, dresult2, psi2, coefficient1, coefficient2,
    ::Val{NC}, ::Val{nw}, indexer,
) where {NC,nw}
    indices = delinearize(indexer, site, nw)
    indices_1p = shiftindices(indices, shift_1p)
    indices_2p = shiftindices(indices, shift_2p)
    indices_3p = shiftindices(indices, shift_3p)
    indices_4p = shiftindices(indices, shift_4p)

    _kernel_wilson_clover_link_pullback_pair_direction!(
        dU1, dresult1, psi1, dresult2, psi2, indices, indices_1p,
        coefficient1, coefficient2, Val(NC), oneminusγ1, oneplusγ1)
    _kernel_wilson_clover_link_pullback_pair_direction!(
        dU2, dresult1, psi1, dresult2, psi2, indices, indices_2p,
        coefficient1, coefficient2, Val(NC), oneminusγ2, oneplusγ2)
    _kernel_wilson_clover_link_pullback_pair_direction!(
        dU3, dresult1, psi1, dresult2, psi2, indices, indices_3p,
        coefficient1, coefficient2, Val(NC), oneminusγ3, oneplusγ3)
    _kernel_wilson_clover_link_pullback_pair_direction!(
        dU4, dresult1, psi1, dresult2, psi2, indices, indices_4p,
        coefficient1, coefficient2, Val(NC), oneminusγ4, oneplusγ4)
    return nothing
end

@inline function _kernel_clover_field_cotangent_plane!(
    dF, dresult, psi, coefficient, gamma, x, ::Val{NC},
) where NC
    if NC == 3
        source, pos = _wilson_source(psi, x, Val(0))
        result, _ = _wilson_source(dresult, x, Val(0))
        field, dest = _wilson_link_site3(dF, x, Val(0))
    else
        source, result, field, pos, dest = psi, dresult, dF, x, x
    end
    @inbounds for input_color in 1:NC
        for color in 1:NC
            value = zero(eltype(dF))
            for output_spin in 1:4
                transformed_psi = zero(eltype(dF))
                for input_spin in 1:4
                    transformed_psi += gamma[output_spin, input_spin] *
                                       source[input_color, input_spin, pos...]
                end
                value += result[color, output_spin, pos...] *
                         conj(transformed_psi)
            end
            field[color, input_color, dest...] += conj(coefficient) * value
        end
    end
    return nothing
end

@inline function _kernel_clover_field_cotangent!(
    site, dF12, dF13, dF14, dF23, dF24, dF34,
    dresult, psi, coefficient, ::Val{NC}, ::Val{nw}, indexer,
) where {NC,nw}
    x = delinearize(indexer, site, nw)
    _kernel_clover_field_cotangent_plane!(
        dF12, dresult, psi, coefficient, clover_gamma_products[1], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF13, dresult, psi, coefficient, clover_gamma_products[2], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF14, dresult, psi, coefficient, clover_gamma_products[3], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF23, dresult, psi, coefficient, clover_gamma_products[4], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF24, dresult, psi, coefficient, clover_gamma_products[5], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF34, dresult, psi, coefficient, clover_gamma_products[6], x, Val(NC))
    return nothing
end

@inline function _kernel_clover_field_cotangent_pair!(
    site, dF12, dF13, dF14, dF23, dF24, dF34,
    dresult1, psi1, dresult2, psi2, coefficient1, coefficient2,
    ::Val{NC}, ::Val{nw}, indexer,
) where {NC,nw}
    x = delinearize(indexer, site, nw)
    _kernel_clover_field_cotangent_plane!(
        dF12, dresult1, psi1, coefficient1,
        clover_gamma_products[1], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF12, dresult2, psi2, coefficient2,
        clover_gamma_products[1], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF13, dresult1, psi1, coefficient1,
        clover_gamma_products[2], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF13, dresult2, psi2, coefficient2,
        clover_gamma_products[2], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF14, dresult1, psi1, coefficient1,
        clover_gamma_products[3], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF14, dresult2, psi2, coefficient2,
        clover_gamma_products[3], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF23, dresult1, psi1, coefficient1,
        clover_gamma_products[4], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF23, dresult2, psi2, coefficient2,
        clover_gamma_products[4], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF24, dresult1, psi1, coefficient1,
        clover_gamma_products[5], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF24, dresult2, psi2, coefficient2,
        clover_gamma_products[5], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF34, dresult1, psi1, coefficient1,
        clover_gamma_products[6], x, Val(NC))
    _kernel_clover_field_cotangent_plane!(
        dF34, dresult2, psi2, coefficient2,
        clover_gamma_products[6], x, Val(NC))
    return nothing
end

@inline function _clover_pullback_matrix(A, x, ::Val{NC}) where NC
    # Inline each load so small matrices stay in registers.
    entries = ntuple(@inline(k -> begin
        row = mod(k - 1, NC) + 1
        col = div(k - 1, NC) + 1
        @inbounds A[row, col, x...]
    end), Val(NC * NC))
    return SMatrix{NC,NC}(entries)
end

@inline function _clover_pullback_matrix(A::_StridedPacked4D, x, ::Val{NC}) where NC
    addr = _packed_site_address(A, x, NC * NC)
    entries = ntuple(@inline(k -> @inbounds(A.data[addr.offset + 1 + (k - 1) * addr.stride])),
                     Val(NC * NC))
    return SMatrix{NC,NC}(entries)
end

@inline function _clover_accumulate!(out, x, delta)
    @inbounds for col in axes(delta, 2), row in axes(delta, 1)
        out[row, col, x...] += delta[row, col]
    end
    return nothing
end

@inline function _clover_accumulate!(out::_StridedPacked4D, x, delta)
    addr = _packed_site_address(out, x, length(delta))
    @inbounds for k in eachindex(delta)
        out.data[addr.offset + 1 + (k - 1) * addr.stride] += delta[k]
    end
    return nothing
end

@inline function _clover_projected_q_cotangent(dF, x, nc)
    H = _clover_pullback_matrix(dF, x, nc)
    return (H - adjoint(H)) * (one(real(eltype(H))) / 8)
end

# The three links L, P, R form the staple from x to y = x + mu.
# Insert the projected cotangent at each of its four corners, in order
# x, a, b, y. Factoring the common products avoids constructing a separate
# four-link path and its adjoints for each possible clover anchor.
@inline function _clover_staple_pullback(L, P, R, Hx, Ha, Hb, Hy)
    LP = L * P
    partial = (Hx * L + L * Ha) * P + LP * Hb
    return partial * R + (LP * R) * Hy
end

@inline function _kernel_clover_links_pullback!(
    i, n, dUmu, dUnu, Umu, Unu, dF, shift_mu, shift_nu, nc, nw, indexer,
)
    # Each worker owns one output link. Interchanging mu and nu reverses
    # the plaquette orientation, hence the sign of its anti-Hermitian part.
    is_mu = i <= n
    site = is_mu ? i : i - n
    out, U, V = is_mu ? (dUmu, Umu, Unu) : (dUnu, Unu, Umu)
    along, across = is_mu ? (shift_mu, shift_nu) : (shift_nu, shift_mu)
    x = delinearize(indexer, site, nw)
    y = shiftindices(x, along)
    xp, yp = shiftindices(x, across), shiftindices(y, across)
    xm, ym = x .- across, y .- across
    Hx = _clover_projected_q_cotangent(dF, x, nc)
    Hy = _clover_projected_q_cotangent(dF, y, nc)
    upper = _clover_staple_pullback(
        _clover_pullback_matrix(V, x, nc), _clover_pullback_matrix(U, xp, nc),
        adjoint(_clover_pullback_matrix(V, y, nc)),
        Hx, _clover_projected_q_cotangent(dF, xp, nc),
        _clover_projected_q_cotangent(dF, yp, nc), Hy)
    lower = _clover_staple_pullback(
        adjoint(_clover_pullback_matrix(V, xm, nc)), _clover_pullback_matrix(U, xm, nc),
        _clover_pullback_matrix(V, ym, nc),
        Hx, _clover_projected_q_cotangent(dF, xm, nc),
        _clover_projected_q_cotangent(dF, ym, nc), Hy)
    delta = is_mu ? upper - lower : lower - upper
    return _clover_accumulate!(out, x, delta)
end

function _clover_links_pullback!(dU, U, dF, reference)
    n = prod(reference.PN)
    for (plane, (mu, nu)) in enumerate(clover_plane_pairs)
        JACC.parallel_for(
            2n, _kernel_clover_links_pullback!, n,
            dU[mu].A, dU[nu].A, U[mu].A, U[nu].A, dF[plane].A,
            _clover_shift(mu, 1), _clover_shift(nu, 1),
            Val(reference.NC1), reference.nw, reference.indexer,
        )
    end
    return nothing
end

function _validate_wilson_clover_link_pullback(
    dlinks, cache, links, result_cotangent, psi,
)
    length(dlinks) == 4 || throw(ArgumentError(
        "Wilson--clover link pullback requires four destination links"))
    length(links) == 4 || throw(ArgumentError(
        "Wilson--clover link pullback requires four primal links"))
    result_cotangent.nw >= 1 || throw(ArgumentError(
        "Wilson--clover link pullback requires nw >= 1"))
    all(link -> link isa LatticeMatrix{4}, dlinks) || throw(ArgumentError(
        "Wilson--clover destination links must be four-dimensional LatticeMatrix objects"))
    all(link -> link isa LatticeMatrix{4}, links) || throw(ArgumentError(
        "Wilson--clover primal links must be four-dimensional LatticeMatrix objects"))
    all(link -> link.NC1 == result_cotangent.NC1 &&
                link.NC2 == result_cotangent.NC1 &&
                link.nw == result_cotangent.nw, dlinks) || throw(ArgumentError(
        "Wilson--clover destination links must match the fermion lattice"))
    all(link -> link.NC1 == result_cotangent.NC1 &&
                link.NC2 == result_cotangent.NC1 &&
                link.nw == result_cotangent.nw, links) || throw(ArgumentError(
        "Wilson--clover primal links must match the fermion lattice"))
    result_cotangent.NC2 == 4 && psi.NC2 == 4 || throw(ArgumentError(
        "Wilson--clover pullback requires four-spinor fields"))
    for mu in 1:4, nu in 1:4
        (dlinks[mu] === links[nu] || dlinks[mu].A === links[nu].A) &&
            throw(ArgumentError(
                "Wilson--clover link cotangents must not alias primal links"))
    end
    length(cache.wilson.U) == 4 || throw(ArgumentError(
        "Wilson--clover cache must contain four links"))
    return nothing
end

"""
    wilson_clover_link_pullback!(
        dlinks, cache, links, result_cotangent, psi; coefficient=1)

Accumulate the analytic link pullback of
`coefficient * real(dot(result_cotangent,
mul_cached_clover!(..., cache, links..., psi)))` into `dlinks`.

Both the Wilson hopping term and the four-leaf clover term are included. The
four destination fields are not cleared, so repeated calls accumulate. The
implementation is independent of automatic-differentiation packages and uses
the same cached field strength as [`mul_cached_clover!`](@ref). It requires a
halo width of at least one.
"""
function wilson_clover_link_pullback!(
    dlinks::Union{AbstractVector,Tuple},
    cache::WilsonDiracCloverOperator4D,
    links::Union{AbstractVector,Tuple},
    result_cotangent::F,
    psi::F;
    coefficient=1,
) where {F<:LatticeMatrix{4}}
    coefficient isa Real || throw(ArgumentError(
        "Wilson--clover pullback coefficient must be real"))
    _validate_wilson_clover_link_pullback(
        dlinks, cache, links, result_cotangent, psi)
    U = (links[1], links[2], links[3], links[4])
    _ensure_clover_cache_current!(cache, U...)
    ensure_halo!.(U)
    ensure_halo!(result_cotangent)
    ensure_halo!(psi)

    scale = convert(typeof(cache.wilson.κ), coefficient)
    JACC.parallel_for(
        prod(result_cotangent.PN), _kernel_wilson_clover_link_pullback!,
        dlinks[1].A, dlinks[2].A, dlinks[3].A, dlinks[4].A,
        result_cotangent.A, psi.A, -cache.wilson.κ * scale,
        Val(result_cotangent.NC1), Val(result_cotangent.nw),
        result_cotangent.indexer,
    )

    dF, scratch_indices = _reserve_clover_pullback_scratch(cache)
    try
        clear_matrix!.(dF)
        clover_coefficient = -cache.wilson.κ * cache.cSW * scale
        JACC.parallel_for(
            prod(result_cotangent.PN), _kernel_clover_field_cotangent!,
            dF[1].A, dF[2].A, dF[3].A,
            dF[4].A, dF[5].A, dF[6].A,
            result_cotangent.A, psi.A, clover_coefficient,
            Val(result_cotangent.NC1), Val(result_cotangent.nw),
            result_cotangent.indexer,
        )
        mark_halo_dirty!.(dF)
        ensure_halo!.(dF)
        _clover_links_pullback!(dlinks, U, dF, result_cotangent)
    finally
        _release_clover_pullback_scratch!(cache, scratch_indices)
    end
    mark_halo_dirty!.(dlinks)
    return dlinks
end

function wilson_clover_link_pullback!(
    dU1::LatticeMatrix{4}, dU2::LatticeMatrix{4},
    dU3::LatticeMatrix{4}, dU4::LatticeMatrix{4},
    cache::WilsonDiracCloverOperator4D,
    U1::LatticeMatrix{4}, U2::LatticeMatrix{4},
    U3::LatticeMatrix{4}, U4::LatticeMatrix{4},
    result_cotangent::F, psi::F;
    coefficient=1,
) where {F<:LatticeMatrix{4}}
    return wilson_clover_link_pullback!(
        (dU1, dU2, dU3, dU4), cache, (U1, U2, U3, U4),
        result_cotangent, psi; coefficient)
end

export wilson_clover_link_pullback!

"""
    wilson_clover_link_pullback_pair!(
        dlinks, cache, links, result_cotangent1, psi1,
        result_cotangent2, psi2; coefficient1=1, coefficient2=1)

Accumulate two Wilson--clover link pullbacks in one pass. The two clover
field-strength cotangents are summed before the projection and six path
scatters, reducing kernel launches and link traffic. The destination is not
cleared.
"""
function wilson_clover_link_pullback_pair!(
    dlinks::Union{AbstractVector,Tuple},
    cache::WilsonDiracCloverOperator4D,
    links::Union{AbstractVector,Tuple},
    result_cotangent1::F,
    psi1::F,
    result_cotangent2::F,
    psi2::F;
    coefficient1=1,
    coefficient2=1,
) where {F<:LatticeMatrix{4}}
    coefficient1 isa Real || throw(ArgumentError(
        "Wilson--clover pullback coefficient1 must be real"))
    coefficient2 isa Real || throw(ArgumentError(
        "Wilson--clover pullback coefficient2 must be real"))
    _validate_wilson_clover_link_pullback(
        dlinks, cache, links, result_cotangent1, psi1)
    _validate_wilson_clover_link_pullback(
        dlinks, cache, links, result_cotangent2, psi2)
    U = (links[1], links[2], links[3], links[4])
    _ensure_clover_cache_current!(cache, U...)
    ensure_halo!.(U)
    ensure_halo!(result_cotangent1)
    ensure_halo!(psi1)
    ensure_halo!(result_cotangent2)
    ensure_halo!(psi2)

    scale1 = convert(typeof(cache.wilson.κ), coefficient1)
    scale2 = convert(typeof(cache.wilson.κ), coefficient2)
    JACC.parallel_for(
        prod(result_cotangent1.PN),
        _kernel_wilson_clover_link_pullback_pair!,
        dlinks[1].A, dlinks[2].A, dlinks[3].A, dlinks[4].A,
        result_cotangent1.A, psi1.A, result_cotangent2.A, psi2.A,
        -cache.wilson.κ * scale1, -cache.wilson.κ * scale2,
        Val(result_cotangent1.NC1), Val(result_cotangent1.nw),
        result_cotangent1.indexer,
    )

    dF, scratch_indices = _reserve_clover_pullback_scratch(cache)
    try
        clear_matrix!.(dF)
        clover_scale = -cache.wilson.κ * cache.cSW
        JACC.parallel_for(
            prod(result_cotangent1.PN),
            _kernel_clover_field_cotangent_pair!,
            dF[1].A, dF[2].A, dF[3].A,
            dF[4].A, dF[5].A, dF[6].A,
            result_cotangent1.A, psi1.A,
            result_cotangent2.A, psi2.A,
            clover_scale * scale1, clover_scale * scale2,
            Val(result_cotangent1.NC1), Val(result_cotangent1.nw),
            result_cotangent1.indexer,
        )
        mark_halo_dirty!.(dF)
        ensure_halo!.(dF)
        _clover_links_pullback!(dlinks, U, dF, result_cotangent1)
    finally
        _release_clover_pullback_scratch!(cache, scratch_indices)
    end
    mark_halo_dirty!.(dlinks)
    return dlinks
end

export wilson_clover_link_pullback_pair!
