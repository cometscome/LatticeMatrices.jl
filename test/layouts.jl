using LatticeMatrices, LinearAlgebra, Test

struct ReverseSiteLayout <: AbstractLatticeLayout end
@inline function LatticeMatrices.layout_index(::ReverseSiteLayout,c,x,dims,coords,nc)
    site = (x[2]-1)*dims[1] + x[1]
    return (prod(dims)-site)*nc+c
end

@testset "layout constructors, communication and kernels" begin
    n = test_comm_size()
    grid = (n,1)
    dims = (3n,4)
    input = reshape(ComplexF64.(1:prod(dims)*4),2,2,dims...)
    phases = (0, -1)
    ref = LatticeMatrix(input,2,grid; phases)
    @test ref isa LatticeMatrices.LatticeMatrix_standard
    @test lattice_layout(ref) == StandardLayout()
    for layout in (StandardLayout(), EvenOddLayout(), SiteFirstLayout(),
                   BlockedLayout{4}(), ReverseSiteLayout())
        f = LatticeMatrix(input,2,grid; phases,layout)
        @test f isa LatticeMatrix_general
        @test lattice_layout(f) == layout
        @test Array(f.A) == Array(ref.A)
        @test gather_and_bcast_matrix(f) == input
        @test allsum(f) == allsum(ref)
        @test lattice_memory_report(ref).data_bytes == lattice_memory_report(f).data_bytes
        g = similar(f)
        @test typeof(g) === typeof(f)
        @test layout_storage(g) !== layout_storage(f)
        reorder!(g,ref)
        @test halo_is_dirty(g)
        axpby!(2.0,f,3.0,g)
        @test dot(g,f) ≈ 5dot(ref,ref)
        @test gather_and_bcast_matrix(g) == 5input
        add_matrix!(g,f,-1.0)
        h = similar(ref)
        reorder!(h,g)
        @test gather_and_bcast_matrix(h) == 4input
        mul!(g,f,f)
        mul!(h,ref,ref)
        @test gather_and_bcast_matrix(g) == gather_and_bcast_matrix(h)
        for delta in ((1,-1), (4,0))
            a,b = shift_L(f,delta), shift_L(ref,delta)
            try
                @test typeof(a.data) === typeof(f)
                substitute!(g,a)
                substitute!(h,b)
                @test gather_and_bcast_matrix(g) == gather_and_bcast_matrix(h)
            finally
                release!(a)
                release!(b)
            end
        end
        @test lattice_memory_report(f).scratch_inuse == 0
        raw = vec(Array(layout_storage(f)))
        if layout isa EvenOddLayout
            # The odd local x extent flips the origin on odd MPI ranks.
            sites = [input[:,:,f.coords[1]*3+i,j] for j=1:4 for i=1:3]
            expected = [3*(j-1)+i for p=0:1 for pair=0:1 for i=1:3
                        for j in (2pair+1,2pair+2) if (3*f.coords[1]+i+j)%2 == p]
            # The order within each parity follows the compressed y axis.
            @test raw[1:48] == vcat(vec.(sites[expected])...)
            @test evenodd_site_range(f,true) == 1:6
            even,odd = evenodd_view(f,true),evenodd_view(f,false)
            @test dot(even,even)+dot(odd,odd) ≈ dot(f,f)
            @test_throws DimensionMismatch dot(even,odd)
            reorder!(g,f)
            axpby!(2.0,even,1.0,evenodd_view(g,true))
            clear_matrix!(evenodd_view(g,false))
            @test halo_is_dirty(g)
            @test vec(Array(layout_storage(g)))[1:48] == vcat(3raw[1:24], zeros(24))
        elseif layout isa SiteFirstLayout
            @test raw[1:12] == vec(input[1,1,3*f.coords[1]+1:3*f.coords[1]+3,:])
        elseif layout isa ReverseSiteLayout
            @test raw[1:4] == vec(input[:,:,3*f.coords[1]+3,4])
        end
    end
    @test_throws ArgumentError LatticeMatrix(1,1,2,(3n,3),grid; layout=EvenOddLayout())
    @test_throws ArgumentError LatticeMatrix(1,1,2,dims,grid; layout=BlockedLayout{5}())
    @test_throws DimensionMismatch reorder!(ref,LatticeMatrix(1,1,2,dims,grid))
end

@testset "checkerboard dimensions and halo widths" begin
    grid = (1,1,1,1,1)
    for w in (0,2)
        input = reshape(ComplexF32.(1:48),1,1,2,2,2,2,3)
        kw = (; nw=w, comm0=SerialCommunicator(), device_mapping=:current)
        f = LatticeMatrix(input,5,grid; kw...,layout=EvenOddLayout(parity_ndims=4))
        @test Array(f.A) == Array(LatticeMatrix(input,5,grid; kw...).A)
        @test vec(Array(layout_storage(f)))[1:24] ==
            [input[1,1,i] for i in CartesianIndices((2,2,2,2,3)) if iseven(sum(Tuple(i)[1:4]))][:]
    end
end

@testset "packed four-dimensional halos" begin
    dims = (3,4,2,4)
    grid = (1,1,1,1)
    input = reshape(ComplexF32.(1:12prod(dims)),3,4,dims...)
    kw = (; nw=2, phases=(-1,0,1,-1), comm0=SerialCommunicator(), device_mapping=:current)
    ref = LatticeMatrix(input,4,grid; kw...)
    for layout in (EvenOddLayout(parity_ndims=3),SiteFirstLayout(),BlockedLayout{32}())
        f = LatticeMatrix(input,4,grid; kw...,layout)
        @test Array(f.A) == Array(ref.A)
    end
end

@testset "Wilson in general layouts" begin
    n = test_comm_size()
    grid = (1,1,1,n)
    dims = (4,2,2,3n)
    data(m) = reshape(complex.(sin.(1:3m*prod(dims)),cos.(1:3m*prod(dims))),3,m,dims...)
    function apply(layout, link_layout=layout)
        f = LatticeMatrix(data(4),4,grid; layout,phases=(1,1,1,-1))
        links = [LatticeMatrix(d .* data(3),4,grid; layout=link_layout) for d in 1:4]
        D = WilsonDiracOperator4D(links,0.08)
        H = WilsonDiracOperator4D_Donly(links)
        if layout isa SplitComplexLayout || layout isa (EvenOddLayout{P,<:SplitComplexLayout} where P)
            @test f.A isa LatticeMatrices._SplitWilson4D
            # All five fields have split cores and interleaved ghosts.
            for a in (f, links...)
                first_ghost = a.NC1 * a.NC2 * prod(a.PN) + 1
                fill!(view(vec(layout_storage(a)), first_ghost:length(a.A)), ComplexF64(NaN))
                mark_halo_dirty!(a)
            end
        end
        g = similar(f)
        return map((D,D',H,H')) do op
            mul!(g,op,f)
            @test !any(isnan,g)
            gather_and_bcast_matrix(g)
        end
    end
    ref = apply(nothing)
    for layout in (StandardLayout(),EvenOddLayout(),SiteFirstLayout(),BlockedLayout{8}())
        @test all(isapprox.(apply(layout),ref))
    end
    # Different plane distances for links and spinors, including a block
    # that is not a power of two and the degenerate interleaved case.
    @test all(isapprox.(apply(SplitComplexLayout{6}(),SplitComplexLayout{8}()),ref))
    @test all(isapprox.(apply(SplitComplexLayout{1}()),ref))
    split = EvenOddLayout(SplitComplexLayout{6}())
    links = EvenOddLayout(SplitComplexLayout{8}())
    @test all(isapprox.(apply(split,links),ref))
    @test all(isapprox.(apply(nothing,EvenOddLayout()),ref))
    @test all(isapprox.(apply(SiteFirstLayout(),nothing),ref))
end

@testset "Wilson hopping between parity views" begin
    n = test_comm_size()
    # With two ranks the second local time origin has odd global parity.
    grid = (1,1,1,n)
    dims = (6,4,2,iseven(n) ? 3n : 4n)
    values(m) = reshape(cis.(1:3m*prod(dims)),3,m,dims...)
    mask = reshape([iseven(sum(Tuple(i))) for i in CartesianIndices(dims)],1,1,dims...)
    for (links,phases) in ((EvenOddLayout(),(1,1,1,-1)), (nothing,(-1,0,1,1)),
                           (SiteFirstLayout(),(1,1,1,-1)))
        x = LatticeMatrix(values(4),4,grid; layout=EvenOddLayout(),phases)
        y = similar(x)
        U = [LatticeMatrix(d .* values(3),4,grid; layout=links) for d in 1:4]
        D = WilsonDiracOperator4D(U,0.08)
        mul!(y,WilsonDiracOperator4D_Donly(U),x)
        expected = (2 * D.κ) .* gather_and_bcast_matrix(y)
        # A valid face left over from the reference call could mask a bad read.
        core = 12prod(x.PN)
        fill!(view(vec(layout_storage(x)),core+1:length(x.A)),ComplexF64(NaN))
        mark_halo_dirty!(x)
        fill!(layout_storage(y),3)
        mark_halo_dirty!(y)
        @test_throws ArgumentError wilson_hop!(evenodd_view(y,true),D,evenodd_view(x,true))
        out = evenodd_view(y,false)
        @test wilson_hop!(out,D,evenodd_view(x,true)) === out
        @test halo_is_dirty(y)
        direct = n == 1 && !(links isa SiteFirstLayout)
        compact = !LatticeMatrices._uses_full_halo_buffers(layout_storage(x))
        @test halo_is_dirty(x) == (direct || compact)
        if compact
            raw = vec(Array(layout_storage(x)))
            written = count(isfinite, @view(raw[core+1:end]))
            faces = sum(prod(x.PN) ÷ extent for extent in x.PN)
            @test written == (direct ? 0 : 12faces)
        end
        @test gather_and_bcast_matrix(y) ≈ ifelse.(mask,3,expected)
        wilson_hop!(evenodd_view(y,true),D,evenodd_view(x,false))
        @test gather_and_bcast_matrix(y) ≈ expected
        ensure_halo!(x)
        @test !halo_is_dirty(x)
        @test all(isfinite, Array(x.A))
    end
    bad = LatticeMatrix(3,4,4,(4,3,2,2n),grid;layout=EvenOddLayout())
    u = LatticeMatrix(3,3,4,(4,3,2,2n),grid)
    @test_throws ArgumentError wilson_hop!(evenodd_view(bad,true),
        WilsonDiracOperator4D(fill(u,4),0.08),evenodd_view(bad,false))
end

@testset "staggered and domain-wall operators" begin
    n = test_comm_size()
    dims = (2n,2,2,2)
    grid = (n,1,1,1)
    function evaluate_layout(layout, native_spinor=nothing)
        values(m,d) = reshape(complex.(sin.(1:3m*prod(d))),3,m,d...)
        U = LatticeMatrix(values(3,dims),4,grid; layout)
        links = [U,U,U,U]
        stag = StaggeredDiracOperator4D(links,0.12)
        x = LatticeMatrix(values(1,dims),4,grid; layout)
        y = similar(x)
        mul!(y,stag,x)
        dw = D5DW_MobiusDomainwallOperator5D(links,3,0.13,-1.0,2.0,1.0)
        z = LatticeMatrix(values(4,(dims...,3)),5,(grid...,1); layout)
        out = similar(z)
        mul!(out,dw,z)
        primal = gather_and_bcast_matrix(out)
        mul!(out,dw',z)
        @test lattice_memory_report(z).scratch_inuse == 0
        if native_spinor !== nothing
            # Check packed links with the same spinor as the baseline.
            mixed = similar(native_spinor)
            mul!(mixed, dw, native_spinor)
            @test gather_and_bcast_matrix(mixed) ≈ primal
            @test lattice_layout(StoutSmearingCache4D(links).staples[1]) == layout
            @test lattice_layout(HISQFat7Workspace(U).first_stage[1]) == layout
        end
        return (gather_and_bcast_matrix(y),primal,gather_and_bcast_matrix(out)), z
    end
    baseline, native = evaluate_layout(nothing)
    packed, _ = evaluate_layout(EvenOddLayout(parity_ndims=4), native)
    for (a,b) in zip(baseline,packed)
        @test a ≈ b
    end
end
