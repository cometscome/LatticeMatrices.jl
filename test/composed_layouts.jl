using LatticeMatrices, LinearAlgebra, Test

@testset "component order within a checkerboard" begin
    n = test_comm_size()
    dims, grid = (4n,4), (n,1)
    v = collect(1.0:4prod(dims))
    input = reshape(complex.(v,2v .+ 1),2,2,dims...)
    make(layout) = LatticeMatrix(input,2,grid;layout,phases=(-1,1))
    base = make(EvenOddLayout())
    @test lattice_layout(base) == EvenOddLayout(StandardLayout())
    @test EvenOddLayout{2}() == EvenOddLayout(parity_ndims=2)
    raw = vec(Array(layout_storage(base)))[1:64]
    mask = reshape([iseven(i+j) for i in 1:dims[1], j in 1:dims[2]],1,1,dims...)
    for inner in (BlockedLayout{4}(),SplitComplexLayout{4}(),SiteFirstLayout())
        layout = EvenOddLayout(inner)
        f = make(layout)
        @test lattice_layout(f) == layout
        @test Array(f.A) == Array(base.A)
        @test lattice_memory_report(f).data_bytes == lattice_memory_report(base).data_bytes
        @test allsum(f) == allsum(base)
        @test dot(f,f) ≈ dot(base,base)
        b = inner isa SiteFirstLayout ? 8 : 4
        # Independent permutation of the known component-first checkerboard.
        blocked = vec(permutedims(reshape(raw,4,b,:), (2,1,3)))
        storage = vec(Array(layout_storage(f)))
        if inner isa SplitComplexLayout
            reim = permutedims(reshape(reinterpret(Float64,blocked),2,b,:), (2,1,3))
            @test reinterpret(Float64,storage[1:64]) == vec(reim)
        else
            @test storage[1:64] == blocked
        end
        @test storage[65:end] == vec(Array(layout_storage(base)))[65:end]
        @test Array(copy(f.A)) == Array(base.A)
        @test iszero(Array(zero(f.A)))
        g = similar(f)
        fill!(g.A,3+5im)
        @test all(==(3+5im),Array(g.A))
        reorder!(g,base)
        axpby!(im,f,1,g)
        @test gather_and_bcast_matrix(g) == (1+im)*input
        e,o = evenodd_view(g,true),evenodd_view(g,false)
        be = evenodd_view(base,true)
        @test dot(be,e) ≈ (1+im)*dot(be,be)
        @test dot(e,e) ≈ 2dot(be,be)
        axpby!(2im,be,1,e)
        clear_matrix!(o)
        @test gather_and_bcast_matrix(g) == ifelse.(mask,(1+3im)*input,0)
        shifted, reference = shift_L(f,(3,-1)), shift_L(base,(3,-1))
        try
            substitute!(g,shifted)
            h = similar(base)
            substitute!(h,reference)
            @test gather_and_bcast_matrix(g) == gather_and_bcast_matrix(h)
        finally
            release!(shifted)
            release!(reference)
        end
    end
    # Standalone split blocks run across the entire lexicographic core.
    standalone = make(SplitComplexLayout{16}())
    @test Array(standalone.A) == Array(base.A)
    @test_throws ArgumentError make(EvenOddLayout(BlockedLayout{16}()))
    @test_throws ArgumentError make(EvenOddLayout(SplitComplexLayout{16}()))
    @test_throws ArgumentError make(SplitComplexLayout{0}())
    @test_throws ArgumentError LatticeMatrix(1,1,2,dims,grid;layout=SplitComplexLayout{4}(),elementtype=Float64)
end

@testset "blocked Wilson fields and links" begin
    n = test_comm_size()
    dims,grid = (4,4,4,iseven(n) ? 3n : 4n),(1,1,1,n)
    values(m) = reshape(cis.(1:3m*prod(dims)),3,m,dims...)
    function check_wilson(layout,links)
        x = LatticeMatrix(values(4),4,grid;layout,phases=(1,1,1,-1))
        U = [LatticeMatrix(d .* values(3),4,grid;layout=links) for d in 1:4]
        y = similar(x)
        D = WilsonDiracOperator4D(U,0.08)
        if LatticeMatrices._inner_layout(layout) isa SplitComplexLayout
            # A stale spinor must refresh the interleaved ghosts of a split core.
            fill!(view(vec(layout_storage(x)),12prod(x.PN)+1:length(x.A)),ComplexF64(NaN))
            mark_halo_dirty!(x)
        end
        mul!(y,D,x)
        @test !halo_is_dirty(x)
        full = gather_and_bcast_matrix(y)
        mul!(y,D',x)
        adj = gather_and_bcast_matrix(y)
        if !(layout isa EvenOddLayout)
            mul!(y,WilsonDiracOperator4D_Donly(U),x)
            return full, adj, (2 * D.κ) .* gather_and_bcast_matrix(y)
        end
        # Poison the ghosts so both parity exchanges have to fetch real data.
        fill!(view(vec(layout_storage(x)),12prod(x.PN)+1:length(x.A)),ComplexF64(NaN))
        mark_halo_dirty!(x)
        for p in (false,true)
            wilson_hop!(evenodd_view(y,p),D,evenodd_view(x,!p))
        end
        return full, adj, gather_and_bcast_matrix(y)
    end
    ref = check_wilson(nothing,nothing)
    blocked = EvenOddLayout(BlockedLayout{32}())
    split = EvenOddLayout(SplitComplexLayout{32}())
    lex = SplitComplexLayout{32}()
    for (x,u) in ((blocked,blocked),(split,split),(split,nothing),(blocked,split),
                  (lex,lex),(lex,nothing))
        @test all(isapprox.(check_wilson(x,u),ref))
    end
end

@testset "split single precision with four-dimensional parity" begin
    kw = (;comm0=SerialCommunicator(),device_mapping=:current)
    data = reshape(ComplexF32.(cis.(1:96)),1,2,2,2,2,2,3)
    grid = (1,1,1,1,1)
    for nw in (0,2)
        x = LatticeMatrix(data,5,grid;kw...,nw,
            layout=EvenOddLayout(SplitComplexLayout{8}();parity_ndims=4))
        @test Array(x.A) == Array(LatticeMatrix(data,5,grid;kw...,nw).A)
    end
end
