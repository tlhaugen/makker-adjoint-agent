# Run from jutuldarcy-experiments:  julia --project=. scripts/14_wi_setup_function.jl
# Gradient through a setup function that rebuilds the whole case from log-permeability.
# With a defaulted (NaN) well index, setup_parameters computes WI from the permeability,
# so the derivative should include the well-index term.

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

# Standard gradients for comparison
res0 = simulate_reservoir(case_base; info_level = -1, SIM_ARG...)
grads0 = JutulDarcy.reservoir_sensitivities(case_base, res0, objective_function, include_parameters = true)
g_wi_fixed = K_base .* vec(grads0[:permeability])
sens0 = Jutul.solve_adjoint_sensitivities(case_base, res0.result, objective_function)
g_full = copy(g_wi_fixed)
for (w, cells) in WELL_CELLS
    g_full[cells] .+= case_base.parameters[w][:WellIndices] .* sens0[w][:WellIndices]
end
@printf("standard: cell 400 full %.10e, WI fixed %.10e;  cell 1 full %.10e\n", g_full[400], g_wi_fixed[400], g_full[1])

# The well domain keeps WI as NaN (defaulted) and its own copy of the perforation permeability
try
    wd = case_base.model.models[:Producer].data_domain
    println("Producer well domain: well_index = ", wd[:well_index], ", permeability = ", wd[:permeability])
catch err
    println("could not read the well domain: ", sprint(showerror, err)[1:min(end, 300)])
end

setup_from_logK(D, step_info = missing) = build_case(exp.(D[:logK]))[1]

for deps in (:parameters_and_state0, :case)
    println("\n=== DictParameters with own setup function, deps = ", deps)
    try
        dopt = Jutul.DictParameters(Dict(:logK => log.(K_base)), setup_from_logK, strict = false, verbose = false)
        Jutul.free_optimization_parameter!(dopt, :logK, abs_min = -40.0, abs_max = -20.0)
        out = JutulDarcy.parameters_gradient_reservoir(dopt, objective_function; simulator_arg = SIM_ARG, deps = deps)
        grad = out isa Tuple ? out[end] : out
        g = vec(grad[:logK])
        @printf("  cell 400: %.10e   cell 1: %.10e\n", g[400], g[1])
        @printf("  rel. 2-norm difference to full gradient: %.2e,  to WI-fixed gradient: %.2e\n",
                rel(g, g_full), rel(g, g_wi_fixed))
        @printf("  max |difference to full| / max|g|: %.2e\n", maximum(abs, g - g_full) / maximum(abs, g_full))
    catch err
        println("  failed: ", sprint(showerror, err)[1:min(end, 1500)])
    end
end
