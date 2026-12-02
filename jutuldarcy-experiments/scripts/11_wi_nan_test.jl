# Run from jutuldarcy-experiments:  julia --project=. scripts/11_wi_nan_test.jl
# Tests whether a NaN well index makes the adjoint return the full (total) permeability
# derivative, including the dependence of the Peaceman well index on permeability.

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

const CASE_TOL = (tol_cnv = 1e-6, tol_mb = 1e-10)
run_forward(case) = simulate_reservoir(
    case; output_substates = true, info_level = -1,
    timesteps = :none, max_nonlinear_iterations = 50, CASE_TOL...
)
rel(a, b) = norm(a - b) / norm(b)

# 1. Where does the source mention NaN together with well indices?
println("=== 1. Source lines mentioning NaN near well indices")
for pkg in (JutulDarcy, Jutul)
    root = joinpath(pkgdir(pkg), "src")
    for (dir, _, files) in walkdir(root), f in files
        endswith(f, ".jl") || continue
        path = joinpath(dir, f)
        lines = readlines(path)
        for (k, l) in enumerate(lines)
            occursin(r"NaN|isnan", l) || continue
            ctx = join(lines[max(1, k - 3):min(end, k + 3)], "\n")
            occursin(r"WI\b|WellIndices|well_index|WellIndex", ctx) || continue
            println("--- ", relpath(path, pkgdir(pkg)), ":", k)
            println(ctx)
        end
    end
end

println("\n=== 2. Docstring lines about WI in setup_well")
for l in split(string(@doc JutulDarcy.setup_well), "\n")
    occursin(r"WI|well index|NaN", l) && println("  ", l)
end

# 3. Standard gradients for comparison
println("\n=== 3. Standard run")
res0 = run_forward(case_base)
J0 = objective_value(case_base, res0)
grads0 = JutulDarcy.reservoir_sensitivities(case_base, res0, objective_function, include_parameters = true)
g_wi_fixed = K_base .* vec(grads0[:permeability])
sens0 = Jutul.solve_adjoint_sensitivities(case_base, res0.result, objective_function)
g_full = copy(g_wi_fixed)
for (w, cells) in WELL_CELLS
    g_full[cells] .+= case_base.parameters[w][:WellIndices] .* sens0[w][:WellIndices]
end
@printf("  J = %.12e\n  cell 400: full %.6e, WI fixed %.6e\n  cell 1:   full %.6e, WI fixed %.6e\n",
        J0, g_full[400], g_wi_fixed[400], g_full[1], g_wi_fixed[1])
println("  WellIndices: Injector ", case_base.parameters[:Injector][:WellIndices],
        ", Producer ", case_base.parameters[:Producer][:WellIndices])

# 4. Variants with NaN well indices
function build_nan_case(K; at_setup::Bool)
    reservoir = reservoir_domain(grid, permeability = K, porosity = 0.2)
    kw = at_setup ? (WI = NaN,) : (;)
    injector = setup_vertical_well(reservoir, 1, 1; name = :Injector, kw...)
    producer = setup_vertical_well(reservoir, nx, ny; name = :Producer, kw...)
    model, parameters = setup_reservoir_model(reservoir, system, wells = [injector, producer], extra_out = true)
    replace_variables!(model, PhaseMassDensities = densities)
    if !at_setup
        for w in (:Injector, :Producer)
            parameters[w][:WellIndices] .= NaN
        end
    end
    state0 = setup_reservoir_state(model, Pressure = 150.0 * bar, Saturations = [1.0, 0.0])
    controls = Dict(
        :Injector => InjectorControl(TotalRateTarget(inj_rate), [0.0, 1.0], density = rho_gas),
        :Producer => ProducerControl(BottomHolePressureTarget(50.0 * bar)),
    )
    forces = setup_reservoir_forces(model, control = controls)
    return JutulCase(model, dt, forces, parameters = parameters, state0 = state0)
end

for (label, at_setup) in (("WI = NaN in setup_vertical_well", true), ("WellIndices set to NaN after setup", false))
    println("\n=== 4. ", label)
    try
        case = build_nan_case(K_base; at_setup = at_setup)
        println("  WellIndices in parameters: Injector ", case.parameters[:Injector][:WellIndices],
                ", Producer ", case.parameters[:Producer][:WellIndices])
        res = run_forward(case)
        J = objective_value(case, res)
        @printf("  J = %.12e   (relative difference to standard run: %.2e)\n", J, abs(J - J0) / abs(J0))
        if !isfinite(J)
            println("  J is not finite, skipping the gradient")
            continue
        end
        grads = JutulDarcy.reservoir_sensitivities(case, res, objective_function, include_parameters = true)
        g = K_base .* vec(grads[:permeability])
        @printf("  cell 400: %.6e   cell 1: %.6e\n", g[400], g[1])
        @printf("  rel. 2-norm difference to full gradient: %.2e,  to WI-fixed gradient: %.2e\n",
                rel(g, g_full), rel(g, g_wi_fixed))
        @printf("  max difference to full gradient / max|g|: %.2e\n", maximum(abs, g - g_full) / maximum(abs, g_full))
    catch err
        println("  failed: ", sprint(showerror, err)[1:min(end, 600)])
    end
end
