# Run from jutuldarcy-experiments:  julia --project=. scripts/12_defaults_and_wi_source.jl
# (1) JutulDarcy default solver settings and whether they keep the discrete problem fixed,
# (2) where the permeability gradient is mapped back, to see how well indices are handled.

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

const TIGHT = (timesteps = :none, max_nonlinear_iterations = 50, tol_cnv = 1e-8, tol_mb = 1e-11, rtol = 1e-12)

println("=== 1. Default solver settings")
try
    sim, cfg = setup_reservoir_simulator(case_base; info_level = -1)
    for key in (:max_nonlinear_iterations, :timestep_selectors, :tolerances)
        println("  ", key, " => ", get(cfg, key, "(not in config)"))
    end
catch err
    println("  could not read the config: ", sprint(showerror, err)[1:min(end, 300)])
end

simulate(case, kw) = simulate_reservoir(case; output_substates = true, info_level = -1, kw...)
n_ministeps(res) = try sum(length(r[:ministeps]) for r in res.result.reports) catch; -1 end
function g_full(case, res, K)
    grads = JutulDarcy.reservoir_sensitivities(case, res, objective_function, include_parameters = true)
    g = K .* vec(grads[:permeability])
    sens = Jutul.solve_adjoint_sensitivities(case, res.result, objective_function)
    for (w, cells) in WELL_CELLS
        g[cells] .+= case.parameters[w][:WellIndices] .* sens[w][:WellIndices]
    end
    return g
end
J_of(K, kw) = (c = build_case(K)[1]; r = simulate(c, kw); (objective_value(c, r), n_ministeps(r)))

res_t = simulate(case_base, TIGHT)
J_t = objective_value(case_base, res_t)
g_t = g_full(case_base, res_t, K_base)
G = maximum(abs, g_t)
@printf("\n  tight reference (:none, 50 its): J = %.12e, ministeps = %d\n", J_t, n_ministeps(res_t))

SETTINGS = [
    ("default tol, :none, 50 its",       (timesteps = :none, max_nonlinear_iterations = 50)),
    ("default tol, :none, default its",  (timesteps = :none,)),
    ("all defaults",                     (;)),
]
e400 = zeros(nc); e400[400] = 1.0
for (name, kw) in SETTINGS
    println("\n=== ", name)
    res = simulate(case_base, kw)
    J = objective_value(case_base, res)
    g = g_full(case_base, res, K_base)
    @printf("  J = %.12e  rel. diff to tight :none = %.2e,  ministeps = %d\n", J, abs(J - J_t) / J_t, n_ministeps(res))
    @printf("  gradient rel. 2-norm diff to tight :none = %.2e, top cell = %d\n", norm(g - g_t) / norm(g_t), argmax(abs.(g)))
    for h in (1e-2, 1e-3, 1e-4, 1e-5)
        (Jp, np), (Jm, nm) = J_of(K_base .* exp.(h .* e400), kw), J_of(K_base .* exp.(-h .* e400), kw)
        gfd = (Jp - Jm) / (2h)
        @printf("    h=%.0e  g_fd=% .10e  e(own adjoint)=%.2e  ministeps=(%d,%d)\n", h, gfd, abs(gfd - g[400]) / G, np, nm)
    end
end

println("\n=== 2. reservoir_sensitivities: docstring")
println(string(@doc JutulDarcy.reservoir_sensitivities))

println("\n=== 3. Source lines about wells / well indices near the permeability mapping")
root = joinpath(pkgdir(JutulDarcy), "src")
for (dir, _, files) in walkdir(root), f in files
    endswith(f, ".jl") || continue
    path = joinpath(dir, f)
    txt = read(path, String)
    occursin(r"reservoir_sensitivities|include_parameters|parameters_to_domain|domain_from_parameters", txt) || continue
    lines = split(txt, "\n")
    for (k, l) in enumerate(lines)
        if occursin(r"WellIndices|well_index|compute_peaceman|WI\b|function reservoir_sensitivities|include_parameters", l)
            println(relpath(path, pkgdir(JutulDarcy)), ":", k, ":  ", strip(l))
        end
    end
end
