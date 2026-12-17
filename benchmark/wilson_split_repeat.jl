# Run with a CUDA project containing this checkout. See split_complex.md.
# Add --eo-split to measure even-odd split spinors with both link choices.
# julia --project=PATH_TO_ENV benchmark/wilson_split_repeat.jl --with-halo > repeat.csv
include("wilson_layouts.jl")

function compare_split(n, trials)
    GPU && !SPINOR_ONLY && "--with-halo" in ARGS ||
        error("Use a CUDA project with --with-halo and omit --spinor-only")
    events = (CUDA.CuEvent(), CUDA.CuEvent())
    ref = fields(n, nothing, nothing)
    sample(Val(:wilson), ref, events)
    expected = gather_matrix(ref.y)
    layout = SplitComplexLayout{32}()
    split = fields(n, EO_SPLIT ? EvenOddLayout(layout) : layout, ref)
    cases = Any[ref, split, merge(split, (D=ref.D,))]
    for f in cases
        validate(f, expected, ref, events)
    end
    GC.gc()
    JACC.synchronize()
    rng = Xoshiro(31)
    println("operation,trial,native,split,split_native")
    for op in (:wilson_spinor_halo, :wilson_all_halos)
        times = zeros(3, trials)
        order = collect(1:3)
        for trial in 1:trials
            mod1(trial, 3) == 1 && shuffle!(rng, order)
            for j in 1:3
                k = order[mod1(j + trial - 1, 3)]
                times[k, trial] = sample(Val(op), cases[k], events)
            end
        end
        for trial in 1:trials
            println(join((op, trial, times[:, trial]...), ','))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    compare_split(24, 600)
end
