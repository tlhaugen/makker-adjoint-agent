using DelimitedFiles
using DelimitedFiles
nx, ny = 20, 20
d, h = readdlm(joinpath(@__DIR__, "..", "reference_output", "gradient_logK.csv"), ',', header = true)
g = d[:, findfirst(==("dJ_dlogK_full"), vec(h))]

out = joinpath(@__DIR__, "..", "..", "Fordypningsprosjekt_latex", "figs", "sensitivity_map.dat")
open(out, "w") do io
    println(io, "x y g")
    for y in 1:ny, x in 1:nx
        println(io, x, " ", y, " ", g[x + (y - 1) * nx])
    end
end
println("Wrote ", abspath(out))