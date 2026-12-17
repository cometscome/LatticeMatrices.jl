function wilson_projected_tests()
    nr = test_comm_size()
    nr > 1 || return
    grids = [Base.setindex((1,1,1,1), nr, d) for d in 1:4]
    if iseven(nr) && nr > 2
        push!(grids, (1,1,2,nr÷2))
    end
    @testset "Projected Wilson faces and interior overlap" begin
        for grid in grids
            # Test a one-site slab and a nonempty interior. The mixed
            # decomposition also exercises edges shared by two split axes.
            local_size = grid[2] > 1 ? (4,1,3,5) : (4,3,3,5)
            dims = local_size .* grid
            data(n) = reshape([sin(0.11i) + im*cos(0.23i) for i in 1:3*n*prod(dims)],
                              3, n, dims...)
            links = [LatticeMatrix(data(3), 4, grid; nw=1) for _ in 1:4]
            D = WilsonDiracOperator4D(links, 0.08)
            for phases in ((-1,-1,-1,-1), (0,0,0,0), (1,1,1,1))
                x = LatticeMatrix(data(4), 4, grid; nw=1, phases)
                tmp, ref, out = similar(x), similar(x), similar(x)
                if LatticeMatrices._uses_full_halo_buffers(x.A)
                    @test !LatticeMatrices.try_wilson_normal!(out, D, x, tmp)
                    continue
                end
                mul!(tmp, D, x)
                mul!(ref, D', tmp)
                ensure_halo!(ref)
                input = Array(x.A)
                # Poison the recycled workspace, including unused corners.
                fill!(tmp.A, ComplexF64(NaN))
                @test LatticeMatrices.try_wilson_normal!(out, D, x, tmp)
                @test !halo_is_dirty(out)
                @test Array(x.A) == input
                @test Array(out.A) ≈ Array(ref.A) rtol=1e-13
                LatticeMatrices.wilson_normal_scratch!(out, D, x, tmp)
                @test halo_is_dirty(x)
                @test halo_is_dirty(tmp)
                ensure_halo!(out)
                ensure_halo!(x)
                @test Array(x.A) == input
                @test Array(out.A) ≈ Array(ref.A) rtol=1e-13
            end
        end
    end
    @testset "Intermediate Wilson NaNs fail collectively" begin
        grid = (1,1,1,nr)
        dims = (2,2,2,3nr)
        links = [LatticeMatrix(ones(ComplexF64, 3,3,dims...),4,grid; nw=1) for _ in 1:4]
        D = WilsonDiracOperator4D(links, 0.08)
        a = ones(ComplexF64, 3,4,dims...)
        a[1,1,1,1,1,2] = NaN
        x = LatticeMatrix(a,4,grid; nw=1)
        if !LatticeMatrices._uses_full_halo_buffers(x.A)
            @test_throws ErrorException LatticeMatrices.try_wilson_normal!(similar(x), D, x, similar(x))
        end
    end
end
