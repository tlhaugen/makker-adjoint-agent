using Jutul
using JutulDarcy
using LinearAlgebra
using Random
using DelimitedFiles
using Printf
using CairoMakie

darcy, kg, meter, day, bar =
    si_units(:darcy, :kilogram, :meter, :day, :bar)

nx, ny, nz = 20, 20, 1
grid = CartesianMesh((nx, ny, nz), (1000.0, 1000.0, 100.0) .* meter)
nc = number_of_cells(grid)

K0 = 0.1 * darcy
K_base = fill(K0, nc)

dt = fill(30.0 * day, 24)
total_time = sum(dt)

rho_water = 1000.0 * kg / meter^3
rho_gas = 700.0 * kg / meter^3
system = ImmiscibleSystem(
    (AqueousPhase(), VaporPhase()),
    reference_densities = (rho_water, rho_gas)
)
densities = ConstantCompressibilityDensities(
    p_ref = 1.0 * bar, density_ref = [rho_water, rho_gas], compressibility = [1e-6, 1e-4] ./ bar
)

cell_ij(i, j) = i + (j - 1) * nx
const WELL_CELLS = Dict(:Injector => [cell_ij(1, 1)], :Producer => [cell_ij(nx, ny)])
const IS_WELL = [any(c in cells for cells in values(WELL_CELLS)) for c in 1:nc]

function build_case(K)
    reservoir = reservoir_domain(grid, permeability = K, porosity = 0.2)
    injector = setup_vertical_well(reservoir, 1, 1, name = :Injector)
    producer = setup_vertical_well(reservoir, nx, ny, name = :Producer)
    model, parameters = setup_reservoir_model(
        reservoir, system,
        wells = [injector, producer],
        extra_out = true
    )
    replace_variables!(model, PhaseMassDensities = densities)
    state0 = setup_reservoir_state(
        model, Pressure = 150.0 * bar, Saturations = [1.0, 0.0]
    )
    inj_rate = sum(pore_volume(model, parameters)) / total_time
    controls = Dict(
        :Injector => InjectorControl(
            TotalRateTarget(inj_rate), [0.0, 1.0], density = rho_gas
        ),
        :Producer => ProducerControl(BottomHolePressureTarget(50.0 * bar))
    )
    forces = setup_reservoir_forces(model, control = controls)
    case = JutulCase(model, dt, forces, parameters = parameters, state0 = state0)
    return case, inj_rate
end

case_base, inj_rate = build_case(K_base)
const WI_BASE = Dict(w => copy(case_base.parameters[w][:WellIndices]) for w in keys(WELL_CELLS))

function objective_function(model, state, Δt, step_i, forces)
    gas_rate = JutulDarcy.compute_well_qoi(
        model, state, forces, :Producer, SurfaceGasRateTarget
    )
    return -Δt * gas_rate / (inj_rate * total_time)
end

objective_value(case, result) = Jutul.evaluate_objective(objective_function, case, result.result)

const CASE_TOL = NamedTuple()   # JutulDarcy's default nonlinear tolerances
const TIGHT_TOL = (tol_cnv = 1e-8, tol_mb = 1e-11, rtol = 1e-12)

run_forward(case; tol = CASE_TOL) = simulate_reservoir(
    case; output_substates = true, info_level = -1,
    timesteps = :none, max_nonlinear_iterations = 50, tol...
)

function n_ministeps(result)
    try
        return sum(length(r[:ministeps]) for r in result.result.reports)
    catch
        return -1
    end
end

# g_wi_fixed: JutulDarcy's permeability gradient (well indices held fixed).
# g_full: adds WI * dJ/dWI in perforated cells (isotropic Peaceman: dWI/dlogK = WI).
function log_gradients(case, result, K)
    grads = JutulDarcy.reservoir_sensitivities(
        case, result, objective_function, include_parameters = true
    )
    g_wi_fixed = K .* vec(grads[:permeability])
    sens = Jutul.solve_adjoint_sensitivities(case, result.result, objective_function)
    g_full = copy(g_wi_fixed)
    for (w, cells) in WELL_CELLS
        WI = case.parameters[w][:WellIndices]
        dJ_dWI = sens[w][:WellIndices]
        length(WI) == length(cells) || error("Perforation count mismatch for $w")
        g_full[cells] .+= WI .* dJ_dWI
    end
    return g_full, g_wi_fixed
end

function J_of_K(K; tol = CASE_TOL, fixed_wi = false)
    case, _ = build_case(K)
    if fixed_wi
        for (w, wi) in WI_BASE
            case.parameters[w][:WellIndices] .= wi
        end
    end
    result = run_forward(case; tol = tol)
    return objective_value(case, result), n_ministeps(result)
end

function fd_direction(v, h; kw...)
    Jp, np = J_of_K(K_base .* exp.(h .* v); kw...)
    Jm, nm = J_of_K(K_base .* exp.(-h .* v); kw...)
    return (Jp - Jm) / (2h), Jp, Jm, np, nm
end

unit_vector(i) = (e = zeros(nc); e[i] = 1.0; e)

outdir = joinpath(@__DIR__, "..", "reference_output")
mkpath(outdir)

fd_header = ["label" "definition" "h" "J_plus" "J_minus" "g_fd" "g_adj" "abs_err" "rel_err" "scaled_err" "ministeps_plus" "ministeps_minus"]
const REL = 9

function fd_rows(label, v, g_adj, hs; tol = CASE_TOL, fixed_wi = false)
    definition = fixed_wi ? "wi_fixed" : "full"
    rows = Vector{Any}[]
    for h in hs
        g_fd, Jp, Jm, np, nm = fd_direction(v, h; tol = tol, fixed_wi = fixed_wi)
        abs_err = abs(g_fd - g_adj)
        rel_err = abs_err / abs(g_adj)
        scaled_err = abs_err / G_SCALE
        @printf("  %-18s %-8s h=%.0e  g_fd=% .10e  g_adj=% .10e  rel=%.2e  scaled=%.2e  ministeps=(%d,%d)\n",
                label, definition, h, g_fd, g_adj, rel_err, scaled_err, np, nm)
        push!(rows, Any[label, definition, h, Jp, Jm, g_fd, g_adj, abs_err, rel_err, scaled_err, np, nm])
    end
    return rows
end

write_table(name, rows) = writedlm(
    joinpath(outdir, name),
    vcat(fd_header, permutedims(reduce(hcat, rows))),
    ','
)

log_io = IOBuffer()
note(s...) = (println(s...); println(log_io, s...))

# A. Base run and adjoint
println("\n=== A. Base run and adjoint ===")
result_base = run_forward(case_base)
J_base = objective_value(case_base, result_base)
g, g_wi = log_gradients(case_base, result_base, K_base)

J_base > 0 || error("J_base = $J_base is not positive: check the sign convention")

const G_SCALE = maximum(abs, g)
ranking = sortperm(abs.(g), rev = true)
i_star = ranking[1]

note("J_base                 = ", J_base)
note("stored states / dt     = ", length(result_base.result.states), " / ", length(case_base.dt))
note("ministeps (base)       = ", n_ministeps(result_base))
note("max |dJ/dlogK|         = ", G_SCALE)
note("i*                     = ", i_star, "   dJ/dlogK = ", g[i_star])
note("ranks 2, 3             = ", ranking[2], ", ", ranking[3])
for (w, cells) in WELL_CELLS, c in cells
    note(rpad(string(w, " cell ", c), 23), "= full ", g[c], ",  WI fixed ", g_wi[c],
         ",  WI term ", g[c] - g_wi[c])
end

centroids = reservoir_domain(grid, permeability = K0, porosity = 0.2)[:cell_centroids]
writedlm(
    joinpath(outdir, "gradient_logK.csv"),
    vcat(["cell" "x_m" "y_m" "dJ_dlogK_full" "dJ_dlogK_wi_fixed" "well_cell" "rank_full"],
         hcat(1:nc, centroids[1, :] ./ meter, centroids[2, :] ./ meter,
              g, g_wi, Int.(IS_WELL), invperm(ranking))),
    ','
)

# B. Determinism
println("\n=== B. Determinism ===")
result_rep = run_forward(case_base)
J_rep = objective_value(case_base, result_rep)
g_rep, _ = log_gradients(case_base, result_rep, K_base)
det_J = abs(J_rep - J_base) / abs(J_base)
det_g = norm(g_rep - g) / norm(g)
note("rerun: rel. change J = ", det_J, ",  g = ", det_g)

# C. h-sweep for i*
println("\n=== C. h-sweep, cell $i_star ===")
hs_sweep = 10.0 .^ (-1:-1:-7)
rows_sweep = fd_rows("cell_$(i_star)", unit_vector(i_star), g[i_star], hs_sweep)
write_table("fd_hsweep.csv", rows_sweep)

# D. Additional components and well cells
println("\n=== D. Additional components and well cells ===")
i_small = argmin(i -> IS_WELL[i] ? Inf : abs(g[i]), 1:nc)
note("near-zero non-well cell = ", i_small, "   dJ/dlogK = ", g[i_small],
     "   (|g|/max|g| = ", abs(g[i_small]) / G_SCALE, ")")
hs_extra = [1e-2, 1e-3, 1e-4]
rows_extra = Vector{Any}[]
for i in (ranking[2], ranking[3], i_small)
    append!(rows_extra, fd_rows("cell_$(i)", unit_vector(i), g[i], hs_extra))
end
for (w, cells) in WELL_CELLS, c in cells
    append!(rows_extra, fd_rows("$(w)_cell_$(c)", unit_vector(c), g[c], hs_extra))
    append!(rows_extra, fd_rows("$(w)_cell_$(c)", unit_vector(c), g_wi[c], hs_extra; fixed_wi = true))
end
write_table("fd_components.csv", rows_extra)

# E. Directional derivative
println("\n=== E. Directional derivative ===")
v = randn(MersenneTwister(4500), nc)
v ./= norm(v)
writedlm(joinpath(outdir, "direction_v.csv"), v, ',')
note("D_v J full             = ", dot(g, v))
note("D_v J WI fixed         = ", dot(g_wi, v))
rows_dir = vcat(
    fd_rows("random_v", v, dot(g, v), [1e-1, 1e-2, 1e-3]),
    fd_rows("random_v", v, dot(g_wi, v), [1e-2, 1e-3]; fixed_wi = true)
)
write_table("fd_directional.csv", rows_dir)

# F. Tight tolerances
println("\n=== F. Tight tolerances ===")
result_tight = run_forward(case_base; tol = TIGHT_TOL)
J_tight = objective_value(case_base, result_tight)
g_tight, _ = log_gradients(case_base, result_tight, K_base)

tol_J = abs(J_tight - J_base) / abs(J_base)
tol_g = norm(g_tight - g) / norm(g)
tol_scaled = maximum(abs, g_tight - g) / G_SCALE
eps_ref = max(det_J, det_g, tol_J, tol_g)

note("ministeps (tight)      = ", n_ministeps(result_tight))
note("tight vs case: rel. change J = ", tol_J, ",  g (2-norm) = ", tol_g,
     ",  max |Δg|/max|g| = ", tol_scaled)
note("i* unchanged           = ", argmax(abs.(g_tight)) == i_star)
note("epsilon_ref            = ", eps_ref)

hs_tight = [1e-2, 1e-3, 1e-4, 1e-5]
rows_tight = fd_rows("cell_$(i_star)_tight", unit_vector(i_star), g_tight[i_star], hs_tight; tol = TIGHT_TOL)
write_table("fd_tight.csv", rows_tight)

# G. Independent check: gradient through a setup function that rebuilds the whole case,
# wells included, so that the well indices follow the permeability.
println("\n=== G. Gradient through the case setup function ===")
try
    setup_from_logK(D, step_info = missing) = build_case(exp.(D[:logK]))[1]
    dopt = Jutul.DictParameters(Dict(:logK => log.(K_base)), setup_from_logK, strict = false, verbose = false)
    Jutul.free_optimization_parameter!(dopt, :logK, abs_min = -40.0, abs_max = -20.0)
    sim_arg = (output_substates = true, timesteps = :none, max_nonlinear_iterations = 50, CASE_TOL...)
    out = JutulDarcy.parameters_gradient_reservoir(dopt, objective_function; simulator_arg = sim_arg)
    g_setup = vec((out isa Tuple ? out[end] : out)[:logK])
    note("setup function: dJ/dlogK cell $(i_star) = ", g_setup[i_star])
    note("setup function vs full: rel. 2-norm = ", norm(g_setup - g) / norm(g),
         ",  max |diff|/max|g| = ", maximum(abs, g_setup - g) / G_SCALE)
    note("setup function vs WI fixed: rel. 2-norm = ", norm(g_setup - g_wi) / norm(g_wi))
catch err
    note("setup-function gradient failed: ", sprint(showerror, err)[1:min(end, 500)])
end

# h-sweep figure
rel_default = [r[REL] for r in rows_sweep]
rel_tight = [r[REL] for r in rows_tight]

fig = Figure(size = (600, 420))
ax = Axis(
    fig[1, 1],
    xscale = log10, yscale = log10,
    xlabel = "Perturbation size h",
    ylabel = "Relative error",
)
keep(h, e) = (h[e .> 0], e[e .> 0])
scatterlines!(ax, keep(hs_sweep, rel_default)..., label = "Default tolerances")
scatterlines!(ax, keep(hs_tight, rel_tight)..., label = "Tightened tolerances", marker = :utriangle)
lines!(ax, hs_sweep, rel_default[1] .* (hs_sweep ./ hs_sweep[1]) .^ 2,
       linestyle = :dash, color = :gray, label = "O(h²)")
ylims!(ax, max(1e-12, 0.1 * minimum(filter(>(0), vcat(rel_default, rel_tight)))), nothing)
axislegend(ax, position = :lt)
save(joinpath(outdir, "fd_hsweep.pdf"), fig)
save(joinpath(outdir, "fd_hsweep.png"), fig)

write(joinpath(outdir, "summary.txt"), String(take!(log_io)))
println("\nResults written to ", abspath(outdir))