# Run this driver with either release's JACC Threads or CUDA project.
# See wilson_cg_versions.md for the measured configuration.
import JACC
JACC.@init_backend
using LatticeMatrices, LinearAlgebra, Random

const GPU = string(JACC.backend) == "cuda"
if GPU
    @eval import CUDA
    CUDA.allowscalar(false)
end

# Orthonormalize two complex Gaussian columns. The conjugated cross
# product completes an SU(3) matrix with determinant +1 at each site.
function hot_links(rng, dims)
    u = Array{ComplexF64}(undef, 3, 3, dims...)
    for i in CartesianIndices(dims)
        a = ntuple(_ -> randn(rng, ComplexF64), 3)
        b = ntuple(_ -> randn(rng, ComplexF64), 3)
        a = a ./ sqrt(sum(abs2, a))
        b = b .- a .* sum(conj.(a) .* b)
        b = b ./ sqrt(sum(abs2, b))
        c = conj.((a[2]*b[3]-a[3]*b[2], a[3]*b[1]-a[1]*b[3], a[1]*b[2]-a[2]*b[1]))
        for j in 1:3
            u[j,1,i], u[j,2,i], u[j,3,i] = a[j], b[j], c[j]
        end
    end
    return u
end

function problem(n, kappa)
    dims = (n,n,n,n)
    grid = (1,1,1,1)
    rng = Xoshiro(163)
    b = LatticeMatrix(randn(rng, ComplexF64, 3, 4, dims...), 4, grid;
                      nw=1, phases=(1,1,1,-1))
    U = [LatticeMatrix(hot_links(rng, dims), 4, grid; nw=1) for _ in 1:4]
    foreach(ensure_halo!, U)
    D = WilsonDiracOperator4D(U, kappa)
    A = DdagDOp(D, similar(b))
    x, r, p, Ap = ntuple(_ -> similar(b), 4)
    return (; A, b, x, r, p, Ap)
end

function solve_once(f, rtol)
    (; A, b, x, r, p, Ap) = f
    clear_matrix!(x)
    JACC.synchronize()
    start = time_ns()
    result = cg!(x, A, b, r, p, Ap; rtol, atol=0.0, maxiter=5000)
    JACC.synchronize()
    ms = (time_ns() - start) * 1e-6
    result.converged || error("CG stopped with $(result.reason)")

    # Recompute the residual from x independently of CG's recurrence.
    mul!(p, A.D, x)
    mul!(Ap, adjoint(A.D), p)
    axpby!(-1, b, 1, Ap)
    residual = sqrt(real(dot(Ap, Ap)) / real(dot(b, b)))
    residual <= rtol || error("Recomputed relative residual $residual exceeds $rtol")
    return (; ms, result, residual)
end

function benchmark(n, kappa, trials)
    f = problem(n, kappa)
    rtol = 1e-10
    warmup = solve_once(f, rtol)
    println(stderr, "L=$n κ=$kappa warmup=$warmup")
    flush(stderr)
    GC.gc()
    for trial in 1:trials
        (; ms, result, residual) = solve_once(f, rtol)
        println(join((JACC.backend, pkgversion(LatticeMatrices), Threads.nthreads(), n,
                      kappa, rtol, trial, ms, result.iterations, result.relative_residual,
                      residual), ','))
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(stderr, "Julia ", VERSION, " JACC ", pkgversion(JACC), " ",
            GPU ? CUDA.name(CUDA.device()) : Sys.CPU_NAME, " ", pathof(LatticeMatrices))
    println("backend,version,threads,L,kappa,rtol,trial,ms,iterations,cg_residual,true_residual")
    trials = parse(Int, get(ENV, "CG_TRIALS", GPU ? "20" : "3"))
    for n in (12, 24)
        benchmark(n, 0.12, trials)
        GC.gc()
        GPU && CUDA.reclaim()
    end
end
