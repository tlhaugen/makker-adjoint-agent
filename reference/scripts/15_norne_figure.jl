# Figures for Section 1: permeability and wells of the Norne field model, seen from
# two opposite sides. Both are written directly to the figs folder of the report.
# Uses a temporary environment, so the pinned project versions are not touched.
figs = normpath(joinpath(@__DIR__, "..", "..", "Fordypningsprosjekt_latex", "figs"))
isdir(figs) || error("Could not find the figs folder: ", figs)

using Pkg
Pkg.activate(; temp = true)
Pkg.add(["Jutul", "JutulDarcy", "GeoEnergyIO", "GLMakie"])

using Jutul, JutulDarcy, GeoEnergyIO, GLMakie

norne_dir = GeoEnergyIO.test_input_file_path("NORNE_NOHYST")
data = parse_data_file(joinpath(norne_dir, "NORNE_NOHYST.DATA"))
case = setup_case_from_data_file(data)

domain = reservoir_domain(case.model)
mesh = physical_representation(domain)
K = domain[:permeability]
kx = K isa AbstractMatrix ? K[1, :] : K
kx_md = 1000 .* kx ./ si_unit(:darcy)
println("Active cells: ", length(kx_md))
println("Horizontal permeability: ", extrema(kx_md), " mD")
println("Cells below 10 mD: ", count(<(10), kx_md))
logk = log10.(max.(kx_md, 1.0))

# True horizontal proportions, with the vertical direction exaggerated.
xyz = domain[:cell_centroids]
dx, dy = (maximum(xyz[i, :]) - minimum(xyz[i, :]) for i in 1:2)
aspect = (dx, dy, 0.25 * max(dx, dy))

# Removes the white margin and shortens the gap between the model and the color bar.
function tidy(img; margin = 15, gap = 70)
    used = img .!= img[1, 1]
    cols = findall(vec(any(used, dims = 1)))
    rows = findall(vec(any(used, dims = 2)))
    keep = Int[]
    for r in first(rows):last(rows)
        previous = rows[searchsortedlast(rows, r)]
        r - previous <= gap && push!(keep, r)
    end
    body = img[keep, first(cols):last(cols)]
    framed = fill(img[1, 1], size(body) .+ 2 * margin)
    framed[margin .+ axes(body, 1), margin .+ axes(body, 2)] = body
    return framed
end

fig = Figure(size = (1200, 850), fontsize = 16)
ax = Axis3(fig[1, 1]; zreversed = true, aspect = aspect,
    elevation = 0.2pi, viewmode = :fit, protrusions = 0)
hidedecorations!(ax)
hidespines!(ax)
plt = plot_cell_data!(ax, mesh, logk; colormap = :viridis, colorrange = (1, 4))
for (_, w) in JutulDarcy.get_model_wells(case.model)
    plot_well!(ax, mesh, w; color = :black, linewidth = 3, fontsize = 0,
        markersize = 0, top_factor = 0.15)
end
Colorbar(fig[2, 1], plt; vertical = false, flipaxis = false, size = 8,
    width = Relative(0.3), label = "Horizontal permeability [mD]",
    ticks = (1:4, ["≤ 10", "100", "1000", "10000"]))
for (name, azimuth) in (("reservoir.png", 0.75pi), ("reservoir_opposite_side.png", 1.75pi))
    ax.azimuth[] = azimuth
    save(joinpath(figs, name), tidy(GLMakie.Makie.colorbuffer(fig; px_per_unit = 3)))
    println("Saved ", joinpath(figs, name))
end
