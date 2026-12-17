# Regenerate the layout guide charts using only Julia's standard library.
# julia benchmark/plot_wilson_layouts.jl
using Printf

const ROWS = (
    ("default", "Native"), ("standard", "Standard"),
    ("site_first", "Site-first"), ("blocked_32", "Blocked 32"),
    ("split_32", "Split 32"), ("even_odd", "Even-odd"),
    ("eo_site_first", "EO + Site-first"), ("eo_blocked_32", "EO + Blocked 32"),
    ("eo_split_32", "EO + Split 32"),
)
const SERIES = (("matched", "#14649C", "Matched links"),
                ("default", "#C35B13", "Native links"))

const HALOS = (("wilson", "Already valid"), ("wilson_spinor_halo", "Spinor only"),
               ("wilson_all_halos", "Spinor + 4 links"))
const VERSIONS = (("1.2.11", "#62748C", "1.2.11"),
                  ("1.3.0", "#00786E", "1.3.0 dev"))

function read_medians(file)
    # The summary CSV has only unquoted identifiers and numbers.
    header, rows = Iterators.peel(eachline(file))
    columns = Symbol.(split(header, ','))
    medians = Dict{NTuple{4,String},Float64}()
    for line in rows
        r = Dict(zip(columns, split(line, ',')))
        r[:L] == "24" || continue
        key = haskey(r, :version) ? (r[:backend], r[:operation], r[:version], "") :
                                   (r[:backend], r[:operation], r[:links], r[:layout])
        medians[key] = parse(Float64, r[:median_ms])
    end
    return medians
end

function chart(io, times, op, title)
    versions = op === :versions
    rows, series = versions ? (HALOS, VERSIONS) : (ROWS, SERIES)
    height = versions ? 347 : 680
    description = versions ? "native Wilson kernels in two versions" :
        "nine spinor layouts with matching or native links"
    label(x, y, str; size=16, weight=400, color="#172B43", anchor="start") =
        println(io, """<text x="$x" y="$y" font-size="$size" font-weight="$weight" fill="$color" text-anchor="$anchor">$str</text>""")
    rect(x, y, w, h, color) =
        println(io, """<rect x="$x" y="$y" width="$w" height="$h" fill="$color"/>""")
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="$height" viewBox="0 0 1100 $height" role="img" aria-labelledby="title desc">
    <title id="title">Wilson D on 24⁴ — $title</title>
    <desc id="desc">Median milliseconds for $description. Each panel starts at zero. Shorter bars mean less time.</desc>
    <g font-family="DejaVu Sans, sans-serif">""")
    rect(0, 0, 1100, height, "#FFFFFF")
    label(24, 36, "Wilson D   /   24⁴", size=23, weight=700)
    label(24, 64, title, size=18)
    for (j, (_, color, name)) in enumerate(series)
        x = 711 + (j-1)*193
        rect(x, 32, 23, 13, color)
        label(x+32, 45, name, weight=700)
    end
    rect(20, 84, 1060, 1, "#CBD5E1")
    label(24, 114, versions ? "Halo update" : "Spinor layout", weight=700)
    yrow(i) = 155 + 54*(i-1) + (i > 5 ? 9 : 0)
    for (i, (id, name)) in enumerate(rows)
        y = yrow(i)
        id == "eo_split_32" && rect(16, y-26, 1068, 52, "#EAF3F8")
        label(24, y+5, name, weight=(id == "eo_split_32" ? 700 : 400))
    end
    versions || rect(20, 402, 1060, 1, "#CBD5E1")
    for (backend, title, x) in (("threads","CPU  ·  ms",220), ("cuda","GPU  ·  ms",668))
        label(x, 114, title, weight=700)
        values = [times[versions ? (backend, id, mode, "") : (backend, op, mode, id)]
                  for (id, _) in rows, (mode, _, _) in series]
        unit = backend == "threads" ? 5.0 : 0.05
        step = ceil(maximum(values) / (4unit)) * unit
        for tick in 0:4
            left = x + 82tick
            rect(left, 128, 1, height-186, tick == 0 ? "#8395A9" : "#DBE3EB")
            value = backend == "threads" ? string(Int(tick*step)) : @sprintf("%.2f", tick*step)
            label(left, height-36, value, anchor="middle", color="#475D72", size=14)
        end
        for i in axes(values, 1), j in axes(values, 2)
            y = yrow(i) + (j == 1 ? -17 : 3)
            v = values[i,j]
            width = round(82v / step, digits=2)
            rect(x, y, width, 14, series[j][2])
            s = backend == "threads" ? @sprintf("%.2f", v) : @sprintf("%.3f", v)
            label(x+width+6, y+12, s, size=14)
        end
    end
    note = versions ? "Native spinors and gauge links" : "EO = even-odd   ·   Block width 32"
    label(24, height-14, "Median time per call   ·   Shorter is faster   ·   $note", color="#475D72", size=14)
    println(io, "</g></svg>")
end

times = read_medians(joinpath(@__DIR__, "wilson_all_layouts.csv"))
for (name, op, title) in (("spinor", "wilson_spinor_halo", "Input spinor halo update"),
                          ("all", "wilson_all_halos", "Input spinor and four link halo updates"))
    open(joinpath(@__DIR__, "wilson_layouts_$name.svg"), "w") do io
        chart(io, times, op, title)
    end
end

versions = read_medians(joinpath(@__DIR__, "wilson_versions.csv"))
open(joinpath(@__DIR__, "wilson_versions.svg"), "w") do io
    chart(io, versions, :versions, "Native layout   /   Release comparison")
end
