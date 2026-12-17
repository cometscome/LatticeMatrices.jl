# Run with a CUDA project, first on one host CPU and then on two.
# The outer blocking waits isolate the work submitted by each operation.
include("wilson_cg_versions.jl")
using Statistics

function elapsed_us(f, x)
    mark_halo_dirty!(x)
    CUDA.synchronize(blocking=true)
    start = time_ns()
    f()
    CUDA.synchronize(blocking=true)
    return (time_ns() - start) / 1e3
end

function probe_waits(n, trials)
    fields = problem(n, 0.12)
    solve_once(fields, 1e-10)
    (; A, b, Ap) = fields
    operations = (
        DdagD = () -> mul!(Ap, A, b),
        axpby = () -> axpby!(1.0, b, 0.0, Ap),
        dot = () -> dot(b, b),
        DdagD_dot = () -> begin
            mul!(Ap, A, b)
            dot(Ap, b)
        end,
        DdagD_blocking_dot = () -> begin
            mul!(Ap, A, b)
            CUDA.synchronize(blocking=true)
            dot(Ap, b)
        end,
        DdagD_default_wait = () -> begin
            mul!(Ap, A, b)
            CUDA.synchronize()
        end,
    )
    for (name, f) in pairs(operations)
        elapsed_us(f, b)
        times = [elapsed_us(f, b) for _ in 1:trials]
        println(join((n, name, trials, median(times)), ','))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GPU || error("Use the JACC CUDA backend")
    println("L,operation,trials,median_us")
    for n in (12, 24)
        probe_waits(n, 50)
    end
end
