# julia benchmark/plot_wilson_cg.jl
using Printf, Statistics

function solve_times(file)
    header, lines = Iterators.peel(eachline(file))
    columns = Symbol.(split(header, ','))
    samples = Dict{Tuple{String,Int,Int,String},Vector{Float64}}()
    for line in lines
        row = Dict(zip(columns, split(line, ',')))
        backend = row[:backend] == "cuda" ? get(row, :affinity, "cuda") : row[:backend]
        key = (backend, parse(Int, row[:threads]), parse(Int, row[:L]), get(row, :revision, row[:version]))
        push!(get!(samples, key, Float64[]), parse(Float64, row[:ms]))
    end
    return samples
end

function cg_chart(io, samples; mode=:versions)
    pinning = mode == :pinning
    devices = if pinning
        (("15",1,"CPU 15"), ("14-15",1,"CPUs 14–15"), ("normal",1,"Unrestricted"))
    elseif mode == :retest
        (("threads",1,"CPU · 1 thread"), ("threads",8,"CPU · 8 threads"),
         ("normal",1,"GPU · unrestricted"), ("15",1,"GPU · 1 host CPU"))
    else
        (("threads",1,"CPU · 1 thread"), ("threads",8,"CPU · 8 threads"), ("cuda",1,"GPU · CUDA"))
    end
    gridheight = 62 * length(devices)
    height = 189 + gridheight
    title = pinning ? "CUDA Wilson CG before and after the wait fix" : "Wilson CG time to convergence by version"
    baseline = pinning ? "before" : "1.2.11"
    current = pinning ? "after" : "1.3.0"
    subtitle = pinning ? "CUDA   ·   Host CPU affinity   ·   1.3.0 dev" : "Time to convergence   ·   Native storage"
    if mode == :retest
        subtitle = "Native storage   ·   1.3.0 dev with CUDA wait fix"
    end
    reference = pinning ? "the pre-fix median" : "the 1.2.11 median"
    comparison = pinning ? "the pre-fix median for each row" : "1.2.11 for each backend"
    text(x,y,s; size=16, weight=400, color="#172B43") =
        println(io, """<text x="$x" y="$y" font-size="$size" font-weight="$weight" fill="$color">$s</text>""")
    rect(x,y,w,h,color) =
        println(io, """<rect x="$x" y="$y" width="$w" height="$h" fill="$color"/>""")
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="$height" viewBox="0 0 1100 $height" role="img" aria-labelledby="title desc">
    <title id="title">$title</title>
    <desc id="desc">Each pair uses $reference as its baseline. Labels show absolute median solve times in milliseconds.</desc>
    <g font-family="DejaVu Sans, sans-serif">""")
    rect(0,0,1100,height,"#FFFFFF")
    text(24,36,"Wilson CG   /   D†D", size=23, weight=700)
    text(24,64,subtitle, size=18)
    versions = ((baseline,"#62748C",pinning ? "Before fix" : baseline),
                (current,"#00786E",pinning ? "After fix" : "1.3.0 dev"))
    for (j, (_,color,name)) in enumerate(versions)
        x = 711 + (j-1)*193
        rect(x,32,23,13,color)
        text(x+32,45,name,weight=700)
    end
    rect(20,84,1060,1,"#CBD5E1")
    text(24,114,pinning ? "Allowed CPUs" : "Backend",weight=700)
    for (i, (_,_,label)) in enumerate(devices)
        text(24,164+62*(i-1),label,weight=700)
    end
    for (n,x) in ((12,220),(24,668))
        text(x,114,"$(n)⁴   ·   ms per solve",weight=700)
        for (offset,label) in ((0,"0%"),(152,"50%"),(304,"100%"))
            rect(x+offset,128,1,gridheight,"#DBE3EB")
            text(x+offset,146+gridheight,label,size=14,color="#475D72")
        end
        for (i,(backend,threads,_)) in enumerate(devices)
            base = median(samples[(backend,threads,n,baseline)])
            for (j,(version,color,_)) in enumerate(versions)
                ms = median(samples[(backend,threads,n,version)])
                y = 138 + 62*(i-1) + 22*(j-1)
                width = round(304*ms/base, digits=2)
                rect(x,y,width,16,color)
                text(x+width+6,y+13,@sprintf("%.2f",ms),size=15)
            end
        end
    end
    text(24,height-14,"Bar length is relative to $comparison and size. Shorter is faster.",size=15,color="#475D72")
    println(io,"</g></svg>")
end

for mode in (:versions, :pinning, :retest)
    stem = joinpath(@__DIR__, "wilson_cg_$mode")
    samples = solve_times(stem * ".csv")
    open(stem * ".svg", "w") do io
        cg_chart(io, samples; mode)
    end
end
