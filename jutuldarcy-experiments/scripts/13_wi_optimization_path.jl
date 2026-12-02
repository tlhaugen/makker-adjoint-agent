# Run from jutuldarcy-experiments:  julia --project=. scripts/13_wi_optimization_path.jl
# Does the DictParameters optimization path (which re-runs setup_parameters on the full
# model) give the full dJ/dlogK, including the dependence of the well index on permeability?

using Jutul
using JutulDarcy
using LinearAlgebra
using Random
using DelimitedFiles
using Printf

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

const SIM_ARG = (output_substates = true, timesteps = :none, max_nonlinear_iterations = 50,
                 tol_cnv = 1e-6, tol_mb = 1e-10)
rel(a, b) = norm(a - b) / norm(b)

function show_source(path, from, to)
    lines = readlines(path)
    println("--- ", relpath(path, pkgdir(JutulDarcy)), ":", from, "-", min(to, length(lines)))
    for k in from:min(to, length(lines))
        println(lpad(k, 5), "  ", lines[k])
    end
end

println("=== 1. How the well index is computed in setup_parameters")
src = joinpath(pkgdir(JutulDarcy), "src")
show_source(joinpath(src, "facility", "types.jl"), 220, 275)
show_source(joinpath(src, "facility", "wells", "wells.jl"), 60, 175)

println("\n=== 2. Docstrings")
for f in (:parameters_gradient, :free_optimization_parameter!)
    if !isdefined(Jutul, f)
        println("Jutul.$f not defined")
        continue
    end
    println("--- Jutul.", f)
    println(string(Base.Docs.doc(getfield(Jutul, f))))
end

println("\n=== 3. Standard gradients")
res0 = simulate_reservoir(case_base; info_level = -1, SIM_ARG...)
grads0 = JutulDarcy.reservoir_sensitivities(case_base, res0, objective_function, include_parameters = true)
g_wi_fixed = K_base .* vec(grads0[:permeability])
sens0 = Jutul.solve_adjoint_sensitivities(case_base, res0.result, objective_function)
g_full = copy(g_wi_fixed)
wi_term = zeros(nc)
for (w, cells) in WELL_CELLS
    wi_term[cells] .= case_base.parameters[w][:WellIndices] .* sens0[w][:WellIndices]
end
g_full .+= wi_term
@printf("  cell 400: full %.6e, WI fixed %.6e, WI term %.6e\n", g_full[400], g_wi_fixed[400], wi_term[400])

function show_keys(d, indent = "  ")
    for (k, v) in pairs(d)
        if v isa AbstractDict
            println(indent, k, ":")
            show_keys(v, indent * "  ")
        else
            println(indent, k, "  ", summary(v))
        end
    end
end

for use_multipliers in (true, false)
    println("\n=== 4. DictParameters, use_multipliers = ", use_multipliers)
    try
        dopt = JutulDarcy.setup_reservoir_dict_optimization(case_base; use_multipliers = use_multipliers, verbose = false)
        if use_multipliers
            Jutul.free_optimization_parameter!(dopt, [:parameters, :multiplier_permeability]; rel_min = 0.1, rel_max = 10.0)
            Jutul.free_optimization_parameter!(dopt, [:wells, :Producer, :multiplier_wellindices]; rel_min = 0.1, rel_max = 10.0)
            Jutul.free_optimization_parameter!(dopt, [:wells, :Injector, :multiplier_wellindices]; rel_min = 0.1, rel_max = 10.0)
        else
            Jutul.free_optimization_parameter!(dopt, [:model, :permeability]; rel_min = 0.1, rel_max = 10.0)
            Jutul.free_optimization_parameter!(dopt, [:wells, :Producer, :WellIndices]; rel_min = 0.1, rel_max = 10.0)
            Jutul.free_optimization_parameter!(dopt, [:wells, :Injector, :WellIndices]; rel_min = 0.1, rel_max = 10.0)
        end
        grad = JutulDarcy.parameters_gradient_reservoir(dopt, objective_function; simulator_arg = SIM_ARG)
        println("  gradient structure:")
        show_keys(grad)
        if use_multipliers
            g = vec(grad[:parameters][:multiplier_permeability])   # d/dm (K m) at m = 1 is dJ/dlogK
            gw = Dict(w => grad[:wells][w][:multiplier_wellindices] for w in keys(WELL_CELLS))
            @printf("  multiplier_permeability, cell 400: %.6e   cell 1: %.6e\n", g[400], g[1])
            @printf("  multiplier_wellindices: Producer %s   Injector %s\n", gw[:Producer], gw[:Injector])
        else
            g = K_base .* vec(grad[:model][:permeability])
            gw = Dict(w => grad[:wells][w][:WellIndices] .* case_base.parameters[w][:WellIndices] for w in keys(WELL_CELLS))
            @printf("  K * dJ/dK, cell 400: %.6e   cell 1: %.6e\n", g[400], g[1])
            @printf("  WI * dJ/dWI: Producer %s (WI term from adjoint: %.6e)\n", gw[:Producer], wi_term[400])
        end
        @printf("  rel. 2-norm difference to full gradient: %.2e,  to WI-fixed gradient: %.2e\n",
                rel(g, g_full), rel(g, g_wi_fixed))
    catch err
        println("  failed: ", sprint(showerror, err)[1:min(end, 1500)])
    end
end
