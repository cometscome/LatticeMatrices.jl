using LatticeMatrices
using Test

const LATTICEMATRICES_TEST_MPI = lowercase(get(
    ENV, "LATTICEMATRICES_TEST_MPI", "true")) in
    ("1", "true", "yes", "on")

if LATTICEMATRICES_TEST_MPI
    @eval using MPI
    MPI.Initialized() || MPI.Init()
else
    @assert Base.find_package("MPI") === nothing
    @assert Base.get_extension(LatticeMatrices, :LatticeMatricesMPIExt) === nothing
end

import JACC
using LinearAlgebra
using InteractiveUtils
JACC.@init_backend
using JACC, StaticArrays

include("communication_helpers.jl")
include("layouts.jl")
include("composed_layouts.jl")
include("zero_boundary_phase.jl")
include("zero_boundary_clover.jl")

const LATTICEMATRICES_EXTENDED_TESTS = lowercase(get(
    ENV, "LATTICEMATRICES_EXTENDED_TESTS", "false")) in
    ("1", "true", "yes", "on")

include("nw0.jl")
include("site_rng.jl")
include("random_fill.jl")
include("halo_epoch.jl")
include("wilson_projected.jl")
include("halo_buffer_fallback.jl")
include("device_selection.jl")
LATTICEMATRICES_TEST_MPI && include("mpi_transport.jl")
include("serial_communicator.jl")
include("transport_defaults.jl")
include("regressions.jl")
include("product_projection.jl")
include("scaled_identity.jl")
include("projected_bilinear_slices.jl")
include("domainwall_physical.jl")
include("matrixexp_su3.jl")
include("float32_precision.jl")
include("matrixexp_ta_pullback.jl")
include("cg.jl")
include("wilson_clover.jl")
include("wilson_halfspin.jl")
include("staggered_dirac.jl")
include("hisq_dirac.jl")
include("domainwall.jl")
include("ci_hisq_smoke.jl")
include("nhyp_smearing.jl")
include("uv_smearing.jl")

if LATTICEMATRICES_EXTENDED_TESTS
    include("hisq_smearing.jl")
    include("hisq_full_smearing.jl")
    include("enzyme.jl")
    include("enzyme_gradient.jl")
    include("zero_boundary_ad.jl")
    include("wilson_dirac_ad.jl")
    include("wilson_clover_ad.jl")
    include("staggered_dirac_ad.jl")
    include("hisq_dirac_ad.jl")
    include("hisq_smearing_ad.jl")
    include("hisq_full_smearing_ad.jl")
    include("hisq_end_to_end_ad.jl")
    include("domainwall_ad.jl")
end

@testset "boundary phase multiplication" begin
    buf = ComplexF64[1 + 2im, 3 + 4im]
    original = copy(buf)

    @test LatticeMatrices._mul_phase!(buf, 1.0) === nothing
    @test buf == original

    @test LatticeMatrices._mul_phase!(buf, -1.0) === nothing
    @test buf == -original
end

function dotproduct(i, A, B, ::Val{NC1}, ::Val{NC2}, ::Val{nw}, ::Val{NC1}, ::Val{NC2}, ::Val{nw}, dindexer) where {NC1,NC2,nw}
    indices = delinearize(dindexer, i, nw)
    s = zero(eltype(A))
    for jc = 1:NC2
        for ic = 1:NC1
            s += A[ic, jc, indices...]' * B[ic, jc, indices...]
        end
    end
    return s
end

function diracoperatortest(NC, dim)
    NX = 16
    nprocs = test_comm_size()
    myrank = test_comm_rank()
    gsize = ntuple(_ -> NX, dim)
    #gsize = (NX, NY)
    nw = 1
    NG = 4

    nprocs = test_comm_size()
    if length(ARGS) == 0
        n1 = nprocs ÷ 2
        if n1 == 0
            n1 = 1
        end
        PEs = ntuple(i -> ifelse(i == 1, n1, ifelse(i == 2, nprocs ÷ n1, 1)), dim)
        #PEs = (n1, nprocs ÷ n1, 1, 1)
    else
        PEs = Tuple(parse.(Int64, ARGS))
    end
    PEs = PEs[1:dim]
    M1 = LatticeMatrix(NC, NG, dim, gsize, PEs; nw)
    comm = M1.cart

    A1 = rand(ComplexF64, NC, NG, gsize...)

    A2 = rand(ComplexF64, NC, NG, gsize...)
    M2 = LatticeMatrix(A2, dim, PEs; nw)


    A3 = rand(ComplexF64, NC, NG, gsize...)
    M3 = LatticeMatrix(A3, dim, PEs; nw)

    U = rand(ComplexF64, NC, NC, gsize...)
    MU = LatticeMatrix(U, dim, PEs; nw)

    U2 = rand(ComplexF64, NC, NC, gsize...)
    MU2 = LatticeMatrix(U2, dim, PEs; nw)

    L = 1
    indexer = DIndexer(gsize)
    indices = delinearize(indexer, L, nw)

    #indices = (ix + nw, iy + nw, iz + nw, it + nw)[1:dim]
    indices_a = delinearize(indexer, L, 0)

    shift = ntuple(i -> ifelse(i == 1, -1, 0), dim)
    indices_p = shiftindices(indices, shift)
    indices_a_p = shiftindices(indices_a, shift)
    indices_a_p = ntuple(i -> ifelse(indices_a_p[i] < 1, indices_a_p[i] + gsize[i], indices_a_p[i]), dim)
    indices_a_p = ntuple(i -> ifelse(indices_a_p[i] > gsize[i], indices_a_p[i] - gsize[i], indices_a_p[i]), dim)

    M3_p = Shifted_Lattice(M3, shift)
    M2_p = Shifted_Lattice(M2, shift)
    MU_p = Shifted_Lattice(MU, shift)
    MU2_p = Shifted_Lattice(MU2, shift)
    a2_p = A2[:, :, indices_a_p...]
    a3_p = A3[:, :, indices_a_p...]
    u = U[:, :, indices_a...]
    u_p = U[:, :, indices_a_p...]
    u2_p = U2[:, :, indices_a_p...]
    u2 = U2[:, :, indices_a...]
    a1 = A1[:, :, indices_a...]
    a2 = A2[:, :, indices_a...]
    a3 = A3[:, :, indices_a...]

    clear_matrix!(M1)
    mul_and_sum!(M1, MU, oneplusγ1, M2, MU2, oneplusγ2, M3)
    m1 = M1.A[:, :, indices...]

    gamma1 = zeros(ComplexF64, 4, 4)
    gamma1 .= γ1
    for i = 1:4
        gamma1[i, i] += 1
    end
    gamma2 = zeros(ComplexF64, 4, 4)
    gamma2 .= γ2
    for i = 1:4
        gamma2[i, i] += 1
    end
    a1 = u * a2 * transpose(gamma1) + u2 * a3 * transpose(gamma2)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    gamma1 = zeros(ComplexF64, 4, 4)
    gamma1 .= γ1
    for i = 1:4
        gamma1[i, i] += 1
    end
    gamma2 = zeros(ComplexF64, 4, 4)
    gamma2 .= -γ1
    for i = 1:4
        gamma2[i, i] += 1
    end

    clear_matrix!(M1)
    mul_and_sum!(M1, MU, oneplusγ1, M2, MU2_p', oneminusγ1, M3_p)
    m1 = M1.A[:, :, indices...]
    a1 = u * a2 * transpose(gamma1) + u2_p' * a3_p * transpose(gamma2)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    clear_matrix!(M1)
    mul_and_sum!(M1, MU, oneplusγ1, M2_p, MU2_p', oneminusγ1, M3_p)
    m1 = M1.A[:, :, indices...]
    a1 = u * a2_p * transpose(gamma1) + u2_p' * a3_p * transpose(gamma2)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end



    for i = 1:10
        println("i = $i")
        clear_matrix!(M1)
        @time mul_and_sum!(M1, MU, oneplusγ1, M2, MU2, oneplusγ2, M3)
        clear_matrix!(M1)
        @time mul_and_sum!(M1, MU, oneplusγ1, M2, MU2_p', oneminusγ1, M3_p)
        clear_matrix!(M1)
        @time mul_and_sum!(M1, MU, oneplusγ1, M2_p, MU2_p', oneminusγ1, M3_p)
    end



end

function operatortest(NC, dim)
    NX = 16
    nprocs = test_comm_size()
    myrank = test_comm_rank()
    gsize = ntuple(_ -> NX, dim)
    #gsize = (NX, NY)
    nw = 1
    NG = 4

    nprocs = test_comm_size()
    if length(ARGS) == 0
        n1 = nprocs ÷ 2
        if n1 == 0
            n1 = 1
        end
        PEs = ntuple(i -> ifelse(i == 1, n1, ifelse(i == 2, nprocs ÷ n1, 1)), dim)
        #PEs = (n1, nprocs ÷ n1, 1, 1)
    else
        PEs = Tuple(parse.(Int64, ARGS))
    end
    PEs = PEs[1:dim]
    M1 = LatticeMatrix(NC, NG, dim, gsize, PEs; nw)
    comm = M1.cart

    A1 = rand(ComplexF64, NC, NG, gsize...)

    A2 = rand(ComplexF64, NC, NG, gsize...)
    M2 = LatticeMatrix(A2, dim, PEs; nw)


    A3 = rand(ComplexF64, NC, NG, gsize...)
    M3 = LatticeMatrix(A3, dim, PEs; nw)

    L = 1
    indexer = DIndexer(gsize)
    indices = delinearize(indexer, L, nw)

    #indices = (ix + nw, iy + nw, iz + nw, it + nw)[1:dim]
    indices_a = delinearize(indexer, L, 0)

    shift = ntuple(i -> ifelse(i == 1, -1, 0), dim)
    indices_p = shiftindices(indices, shift)
    indices_a_p = shiftindices(indices_a, shift)
    indices_a_p = ntuple(i -> ifelse(indices_a_p[i] < 1, indices_a_p[i] + gsize[i], indices_a_p[i]), dim)
    indices_a_p = ntuple(i -> ifelse(indices_a_p[i] > gsize[i], indices_a_p[i] - gsize[i], indices_a_p[i]), dim)

    M3_p = Shifted_Lattice(M3, shift)
    M2_p = Shifted_Lattice(M2, shift)
    a2_p = A2[:, :, indices_a_p...]
    a3_p = A3[:, :, indices_a_p...]


    a1 = A1[:, :, indices_a...]
    a2 = A2[:, :, indices_a...]
    a3 = A3[:, :, indices_a...]

    mul!(M1, oneplusγ1, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= γ1
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    a1 = a2_p * transpose(gamma)
    mul!(M1, oneplusγ1, M2_p)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end




    mul!(M1, oneplusγ2, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= γ2
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(M1, oneplusγ3, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= γ3
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end


    mul!(M1, oneplusγ4, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= γ4
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(M1, oneminusγ1, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= -γ1
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(M1, oneminusγ2, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= -γ2
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(M1, oneminusγ3, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= -γ3
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end


    mul!(M1, oneminusγ4, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= -γ4
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end









end


function operatortest2(NC, dim)
    NX = 16
    nprocs = test_comm_size()
    myrank = test_comm_rank()
    gsize = ntuple(_ -> NX, dim)
    #gsize = (NX, NY)
    nw = 1
    NG = 4

    nprocs = test_comm_size()
    if length(ARGS) == 0
        n1 = nprocs ÷ 2
        if n1 == 0
            n1 = 1
        end
        PEs = ntuple(i -> ifelse(i == 1, n1, ifelse(i == 2, nprocs ÷ n1, 1)), dim)
        #PEs = (n1, nprocs ÷ n1, 1, 1)
    else
        PEs = Tuple(parse.(Int64, ARGS))
    end
    PEs = PEs[1:dim]
    M1 = LatticeMatrix(NC, NG, dim, gsize, PEs; nw)
    comm = M1.cart

    A1 = rand(ComplexF64, NC, NG, gsize...)

    A2 = rand(ComplexF64, NC, NG, gsize...)
    M2 = LatticeMatrix(A2, dim, PEs; nw)


    A3 = rand(ComplexF64, NC, NG, gsize...)
    M3 = LatticeMatrix(A3, dim, PEs; nw)

    U = rand(ComplexF64, NC, NC, gsize...)
    MU = LatticeMatrix(U, dim, PEs; nw)

    L = 1
    indexer = DIndexer(gsize)
    indices = delinearize(indexer, L, nw)

    #indices = (ix + nw, iy + nw, iz + nw, it + nw)[1:dim]
    indices_a = delinearize(indexer, L, 0)

    shift = ntuple(i -> ifelse(i == 1, -1, 0), dim)
    indices_p = shiftindices(indices, shift)
    indices_a_p = shiftindices(indices_a, shift)
    indices_a_p = ntuple(i -> ifelse(indices_a_p[i] < 1, indices_a_p[i] + gsize[i], indices_a_p[i]), dim)
    indices_a_p = ntuple(i -> ifelse(indices_a_p[i] > gsize[i], indices_a_p[i] - gsize[i], indices_a_p[i]), dim)

    M3_p = Shifted_Lattice(M3, shift)
    M2_p = Shifted_Lattice(M2, shift)
    MU_p = Shifted_Lattice(MU, shift)
    a2_p = A2[:, :, indices_a_p...]
    a3_p = A3[:, :, indices_a_p...]


    a1 = A1[:, :, indices_a...]
    a2 = A2[:, :, indices_a...]
    a3 = A3[:, :, indices_a...]
    u = U[:, :, indices_a...]
    u_p = U[:, :, indices_a_p...]

    mul!(M1, MU, oneplusγ1, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= γ1
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = u * a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(M1, MU', oneplusγ1, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= γ1
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = u' * a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(M1, MU_p', oneplusγ1, M2)
    m1 = M1.A[:, :, indices...]

    gamma = zeros(ComplexF64, 4, 4)
    gamma .= γ1
    for i = 1:4
        gamma[i, i] += 1
    end
    a1 = u_p' * a2 * transpose(gamma)

    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end


    a1 = u * a2_p * transpose(gamma)
    mul!(M1, MU, oneplusγ1, M2_p)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    a1 = u_p' * a2_p * transpose(gamma)
    mul!(M1, MU_p', oneplusγ1, M2_p)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    for i = 1:10
        println("i = $i")
        @time mul!(M1, MU, oneplusγ1, M2)
        @time mul!(M1, MU', oneplusγ1, M2)
        @time mul!(M1, MU_p', oneplusγ1, M2)
        @time mul!(M1, MU_p', oneplusγ1, M2_p)
    end
end

function multtest(NC, dim; NX=16)
    nprocs = test_comm_size()
    myrank = test_comm_rank()
    #=
    if dim == 1
        gsize = (NX,)
    elseif dim == 2
        gsize = (NX, NY)
    elseif dim == 3
        gsize = (NX, NY, NZ)
    elseif dim == 4
        gsize = (NX, NY, NZ, NT)
    else
        error("dim should be smaller than 5.")
    end
    =#
    gsize = ntuple(_ -> NX, dim)
    #gsize = (NX, NY)
    nw = 1

    nprocs = test_comm_size()
    if length(ARGS) == 0
        n1 = nprocs ÷ 2
        if n1 == 0
            n1 = 1
        end
        PEs = ntuple(i -> ifelse(i == 1, n1, ifelse(i == 2, nprocs ÷ n1, 1)), dim)
        #PEs = (n1, nprocs ÷ n1, 1, 1)
    else
        PEs = Tuple(parse.(Int64, ARGS))
    end
    PEs = PEs[1:dim]
    M1 = LatticeMatrix(NC, NC, dim, gsize, PEs; nw)
    comm = M1.cart

    A1 = rand(ComplexF64, NC, NC, gsize...)

    A2 = rand(ComplexF64, NC, NC, gsize...)
    M2 = LatticeMatrix(A2, dim, PEs; nw)


    A3 = rand(ComplexF64, NC, NC, gsize...)
    M3 = LatticeMatrix(A3, dim, PEs; nw)

    L = 1
    indexer = DIndexer(gsize)
    indices = delinearize(indexer, L, nw)

    #indices = (ix + nw, iy + nw, iz + nw, it + nw)[1:dim]
    indices_a = delinearize(indexer, L, 0)

    a1 = A1[:, :, indices_a...]
    a2 = A2[:, :, indices_a...]
    a3 = A3[:, :, indices_a...]



    expt!(M1, M2, 1)
    m1 = M1.A[:, :, indices...]
    a1 = exp(a2)
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    a = 1.2
    b = 3.9
    axpby!(
        a,
        M2,
        b,
        M1
    )
    m1 = M1.A[:, :, indices...]
    axpby!(a, a2, b, a1)
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    #NG = 4
    for NG = 3:4
        A1g = rand(ComplexF64, NC, NG, gsize...)
        A2g = rand(ComplexF64, NC, NG, gsize...)
        M1g = LatticeMatrix(A1g, dim, PEs; nw)
        M2g = LatticeMatrix(A2g, dim, PEs; nw)
        a1g = A1g[:, :, indices_a...]
        a2g = A2g[:, :, indices_a...]

        c = rand(NG, NG)
        mul!(M1g, c)
        m1 = M1g.A[:, :, indices...]
        atemp = similar(a2g)
        mul!(atemp, a1g, c)
        a1g .= atemp
        #mul!(a1, c)
        if myrank == 0
            #display(a1g)
            #display(Array(m1))
            @test a1g ≈ Array(m1) atol = 1e-6
        end

        mul!(M2g, transpose(c))
        m2 = M2g.A[:, :, indices...]
        atemp = similar(a2g)
        mul!(atemp, a2g, transpose(c))
        a2g .= atemp
        #mul!(a1, c)
        if myrank == 0
            #display(a1g)
            #display(Array(m1))
            @test a2g ≈ Array(m2) atol = 1e-6
        end

        A1g = rand(ComplexF64, NC, NG, gsize...)
        A2g = rand(ComplexF64, NC, NG, gsize...)
        M1g = LatticeMatrix(A1g, dim, PEs; nw)
        M2g = LatticeMatrix(A2g, dim, PEs; nw)
        a1g = A1g[:, :, indices_a...]
        a2g = A2g[:, :, indices_a...]


        c = rand(NG, NG)
        JACC.parallel_for(LatticeMatrices.kernel_Dmatrix_mulA!, M1g, JACC.array(c))
        m1 = M1g.A[:, :, indices...]
        atemp = similar(a2g)
        mul!(atemp, a1g, c)
        a1g .= atemp
        #mul!(a1, c)
        if myrank == 0
            #display(a1g)
            #display(Array(m1))
            @test a1g ≈ Array(m1) atol = 1e-6
        end


        A1g = rand(ComplexF64, NC, NG, gsize...)
        A2g = rand(ComplexF64, NC, NG, gsize...)
        M1g = LatticeMatrix(A1g, dim, PEs; nw)
        M2g = LatticeMatrix(A2g, dim, PEs; nw)

        s = JACC.parallel_reduce(dotproduct, M1g, M2g)
        #mul!(a1, c)
        if myrank == 0
            #display(a1g)
            #display(Array(m1))
            #println(s)
        end



    end



    mul!(a1, a2, a3)
    mul!(M1, M2, M3)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end


    mul!(a1, a2', a3)
    mul!(M1, M2', M3)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2, a3')
    mul!(M1, M2, M3')
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2', a3')
    mul!(M1, M2', M3')
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    #shift = (1, 0, 0, 0)
    shift = ntuple(i -> ifelse(i == 1, -1, 0), dim)
    indices_p = shiftindices(indices, shift)
    indices_a_p = shiftindices(indices_a, shift)
    indices_a_p = ntuple(i -> ifelse(indices_a_p[i] < 1, indices_a_p[i] + gsize[i], indices_a_p[i]), dim)
    indices_a_p = ntuple(i -> ifelse(indices_a_p[i] > gsize[i], indices_a_p[i] - gsize[i], indices_a_p[i]), dim)
    #=
    ixp = ix + shift[1]
    iyp = iy + shift[2]
    izp = iz + shift[3]
    itp = it + shift[4]
    ixp = ifelse(ixp < 1, ixp + NX, ixp)
    iyp = ifelse(iyp < 1, iyp + NY, iyp)
    izp = ifelse(izp < 1, izp + NZ, izp)
    itp = ifelse(itp < 1, itp + NT, itp)
    ixp = ifelse(ixp > NX, ixp - NX, ixp)
    iyp = ifelse(iyp > NY, iyp - NY, iyp)
    izp = ifelse(izp > NZ, izp - NZ, izp)
    itp = ifelse(itp > NT, itp - NT, itp)
    shift = shift[1:dim]
    indices_p = (ixp + nw, iyp + nw, izp + nw, itp + nw)[1:dim]
    indices_a_p = (ixp, iyp, izp, itp)[1:dim]
    =#

    M3_p = Shifted_Lattice(M3, shift)
    M2_p = Shifted_Lattice(M2, shift)
    a2_p = A2[:, :, indices_a_p...]
    a3_p = A3[:, :, indices_a_p...]

    mul!(a1, a2, a3_p)
    mul!(M1, M2, M3_p)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2_p, a3)
    mul!(M1, M2_p, M3)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2_p, a3_p)
    mul!(M1, M2_p, M3_p)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2', a3_p)
    mul!(M1, M2', M3_p)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2_p', a3)
    mul!(M1, M2_p', M3)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2_p', a3_p)
    mul!(M1, M2_p', M3_p)
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2, a3_p')
    mul!(M1, M2, M3_p')
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2_p, a3')
    mul!(M1, M2_p, M3')
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2_p, a3_p')
    mul!(M1, M2_p, M3_p')
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2', a3_p')
    mul!(M1, M2', M3_p')
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2_p', a3')
    mul!(M1, M2_p', M3')
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end

    mul!(a1, a2_p', a3_p')
    mul!(M1, M2_p', M3_p')
    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test a1 ≈ Array(m1) atol = 1e-6
    end





end

function indextest(dim)
    NX = 4
    gsize = ntuple(_ -> NX, dim)

    #=
    if dim == 1
        gsize = (NX,)
    elseif dim == 2
        gsize = (NX, NY)
    elseif dim == 3
        gsize = (NX, NY, NZ)
    elseif dim == 4
        gsize = (NX, NY, NZ, NT)
    else
        error("dim should be smaller than 5.")
    end
    =#

    d = DIndexer(gsize)
    println(d)
    N = prod(gsize)
    for i = 1:N
        indices = delinearize(d, i)
        println(indices)
        L = linearize(d, indices)
        println(L)
    end
end

function wilsondiractest(NC; NX=32, repetitions=10)
    dim = 4
    nprocs = test_comm_size()
    myrank = test_comm_rank()
    gsize = ntuple(_ -> NX, dim)
    #gsize = (NX, NY)
    nw = 1
    NG = 4

    nprocs = test_comm_size()
    if length(ARGS) == 0
        n1 = nprocs ÷ 2
        if n1 == 0
            n1 = 1
        end
        PEs = ntuple(i -> ifelse(i == 1, n1, ifelse(i == 2, nprocs ÷ n1, 1)), dim)
        #PEs = (n1, nprocs ÷ n1, 1, 1)
    else
        PEs = Tuple(parse.(Int64, ARGS))
    end
    PEs = PEs[1:dim]
    M1 = LatticeMatrix(NC, NG, dim, gsize, PEs; nw)
    comm = M1.cart

    A1 = rand(ComplexF64, NC, NG, gsize...)

    A2 = rand(ComplexF64, NC, NG, gsize...)
    M2 = LatticeMatrix(A2, dim, PEs; nw)


    A3 = rand(ComplexF64, NC, NG, gsize...)
    M3 = LatticeMatrix(A3, dim, PEs; nw)

    U1 = rand(ComplexF64, NC, NC, gsize...)
    MU1 = LatticeMatrix(U1, dim, PEs; nw)
    U2 = rand(ComplexF64, NC, NC, gsize...)
    MU2 = LatticeMatrix(U2, dim, PEs; nw)
    U3 = rand(ComplexF64, NC, NC, gsize...)
    MU3 = LatticeMatrix(U3, dim, PEs; nw)
    U4 = rand(ComplexF64, NC, NC, gsize...)
    MU4 = LatticeMatrix(U4, dim, PEs; nw)
    U = (U1, U2, U3, U4)

    #ψ_n - κ sum_ν U_n[ν](1 - γν)*ψ_{n+ν} + U_{n-ν}[-ν]^+ (1 + γν)*ψ_{n-ν}
    κ = 1.0
    D = WilsonDiracOperator4D([MU1, MU2, MU3, MU4], κ)
    ψ = rand(ComplexF64, NC, NG, gsize...)
    Mψ = LatticeMatrix(ψ, dim, PEs; nw, phases=(1, 1, 1, -1))
    Mψ = LatticeMatrix(ψ, dim, PEs; nw, phases=(1, 1, 1, 1))
    mul!(M1, D, Mψ)


    onepgamma = zeros(ComplexF64, 4, 4)
    onemgamma = zeros(ComplexF64, 4, 4)

    site_coordinate = min(4, NX)
    L = (site_coordinate - 1) * NX * NX * NX +
        (site_coordinate - 1) * NX * NX +
        (site_coordinate - 1) * NX + site_coordinate
    indexer = DIndexer(gsize)
    indices = delinearize(indexer, L, nw)
    indices_a = delinearize(indexer, L, 0)
    println("indices = $indices")
    println("indices_a = $indices_a")

    aψ = ψ[:, :, indices_a...]
    aψ1 = similar(aψ)

    #ψ_n - κ sum_ν U_n[ν](1 - γν)*ψ_{n+ν} + U_{n-ν}[-ν]^+ (1 + γν)*ψ_{n-ν}
    aψ1 .= aψ

    shifts_p = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    shifts_m = ((-1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, -1))

    for ν = 1:4
        shift_p = shifts_p[ν]
        indices_p = shiftindices(indices, shift_p)
        indices_a_p = shiftindices(indices_a, shift_p)
        indices_a_p = ntuple(i -> ifelse(indices_a_p[i] < 1, indices_a_p[i] + gsize[i], indices_a_p[i]), dim)
        indices_a_p = ntuple(i -> ifelse(indices_a_p[i] > gsize[i], indices_a_p[i] - gsize[i], indices_a_p[i]), dim)

        aψ_p = ψ[:, :, indices_a_p...]

        onemgamma .= -γs[ν]
        for i = 1:4
            onemgamma[i, i] += 1
        end

        uν = U[ν][:, :, indices_a...]

        #- κ sum_ν U_n[ν](1 - γν)*ψ_{n+ν}
        aψ1 += -κ * uν * aψ_p * transpose(onemgamma)

        shift_m = shifts_m[ν]
        indices_m = shiftindices(indices, shift_m)
        indices_a_m = shiftindices(indices_a, shift_m)
        indices_a_m = ntuple(i -> ifelse(indices_a_m[i] < 1, indices_a_m[i] + gsize[i], indices_a_m[i]), dim)
        indices_a_m = ntuple(i -> ifelse(indices_a_m[i] > gsize[i], indices_a_m[i] - gsize[i], indices_a_m[i]), dim)

        aψ_m = ψ[:, :, indices_a_m...]

        onepgamma .= γs[ν]
        for i = 1:4
            onepgamma[i, i] += 1
        end

        #U_{n-ν}[-ν]^+ (1 + γν)*ψ_{n-ν}
        uν_m = U[ν][:, :, indices_a_m...]
        #if ν == 4
        aψ1 += -κ * uν_m' * aψ_m * transpose(onepgamma)
        #end
    end

    m1 = M1.A[:, :, indices...]
    if myrank == 0
        @test aψ1 ≈ Array(m1) atol = 1e-6
    end


    for i = 1:repetitions
        println("i = $i")
        @time mul!(M1, D, Mψ)
    end

end

function main()
    if LATTICEMATRICES_TEST_MPI
        MPI.Initialized() || MPI.Init()
    end
    site_rng_tests()
    random_fill_tests()
    nw0test()
    halo_epoch_tests()
    wilson_projected_tests()
    halo_buffer_fallback_tests()
    device_selection_tests()
    LATTICEMATRICES_TEST_MPI && mpi_transport_tests()
    regressiontests()
    matrixexp_su3_tests()
    matrixexp_ta_pullback_tests()
    cg_tests()
    wilson_clover_tests()
    wilson_halfspin_tests()
    staggered_dirac_tests()
    hisq_dirac_tests()
    domainwall_tests()
    ci_hisq_smoke_tests()
    nhyp_smearing_tests()
    uv_smearing_tests()
    #=
    for dim = 1:5
        indextest(dim)
    end

    =#

    if LATTICEMATRICES_EXTENDED_TESTS
        hisq_smearing_tests()
        hisq_full_smearing_tests()
        enzymetests()
        enzyme_gradient_tests()
        wilson_dirac_ad_tests()
        wilson_clover_ad_tests()
        staggered_dirac_ad_tests()
        hisq_dirac_ad_tests()
        hisq_smearing_ad_tests()
        hisq_full_smearing_ad_tests()
        hisq_end_to_end_ad_tests()
        domainwall_ad_tests(2)
        domainwall_ad_tests(3)

        for dim = 2:4, NC = 2:4
            @testset "NC = $NC, dim = $dim" begin
                println("NC = $NC, dim = $dim")
                multtest(NC, dim)
                @time multtest(NC, dim)
            end
        end

        for NC = 2:4
            @testset "extended Wilson NC = $NC" begin
                println("NC = $NC")
                @time wilsondiractest(NC)
            end
        end
    else
        # CI exercises representative generic and QCD shapes on small lattices.
        # The full NC/dimension matrix and production-size Wilson run above are
        # intentionally opt-in because they are performance/integration tests.
        for (NC, dim) in ((2, 2), (3, 4))
            @testset "CI matrix algebra NC = $NC, dim = $dim" begin
                multtest(NC, dim; NX=2)
            end
        end
        @testset "CI Wilson smoke" begin
            wilsondiractest(3; NX=2, repetitions=0)
        end
    end


    return

    for dim = 2:4
        for NC = 2:4
            @testset "NC = $NC, dim = $dim" begin
                println("NC = $NC, dim = $dim")
                #operatortest(NC, dim)
                @time diracoperatortest(NC, dim)
            end
        end
    end

    for dim = 2:4
        for NC = 2:4
            @testset "NC = $NC, dim = $dim" begin
                println("NC = $NC, dim = $dim")
                operatortest(NC, dim)
                @time operatortest2(NC, dim)
            end
        end
    end

    return


    for dim = 2:4
        for NC = 2:4
            @testset "NC = $NC, dim = $dim" begin
                println("NC = $NC, dim = $dim")
                operatortest(NC, dim)
                @time operatortest(NC, dim)
            end
        end
    end



end

@testset "LatticeMatrices.jl" begin

    # Write your tests here.
    #latticetest4D()
    #normalizetest()
    main()

end
