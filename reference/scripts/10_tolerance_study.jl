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

const TIGHT_TOL = (tol_cnv = 1e-8, tol_mb = 1e-11, rtol = 1e-12)

# Settings to compare. `nothing` means JutulDarcy's default for that tolerance.
const SETTINGS = [
    ("default",    (;)),                                  # JutulDarcy default tolerances
    ("1e-4/1e-8",  (tol_cnv = 1e-4, tol_mb = 1e-8)),
    ("1e-5/1e-9",  (tol_cnv = 1e-5, tol_mb = 1e-9)),
    ("1e-6/1e-10", (tol_cnv = 1e-6, tol_mb = 1e-10)),   # current case
    ("T5 loose",   (tol_cnv = 0.3,  tol_mb = 0.01)),
]

run_forward(case, tol) = simulate_reservoir(
    case; output_substates = true, info_level = -1,
    timesteps = :none, max_nonlinear_iterations = 50, tol...
)

n_ministeps(result) = try
    sum(length(r[:ministeps]) for r in result.result.reports)
catch
    -1
end

n_newton(result) = try
    sum(sum(length(m[:steps]) for m in r[:ministeps]) for r in result.result.reports)
catch
    -1
end

function log_gradient_full(case, result, K)
    grads = JutulDarcy.reservoir_sensitivities(case, result, objective_function, include_parameters = true)
    g = K .* vec(grads[:permeability])
    sens = Jutul.solve_adjoint_sensitivities(case, result.result, objective_function)
    for (w, cells) in WELL_CELLS
        g[cells] .+= case.parameters[w][:WellIndices] .* sens[w][:WellIndices]
    end
    return g
end

function J_of_K(K, tol)
    case, _ = build_case(K)
    result = run_forward(case, tol)
    return objective_value(case, result), n_ministeps(result)
end

unit_vector(i) = (e = zeros(nc); e[i] = 1.0; e)
const I_STAR = cell_ij(nx, ny)
const HS = 10.0 .^ (-1:-1:-6)

# Tightly converged reference
println("Tight reference run...")
res_t = run_forward(case_base, TIGHT_TOL)
J_t = objective_value(case_base, res_t)
g_t = log_gradient_full(case_base, res_t, K_base)
G = maximum(abs, g_t)
@printf("  J_tight = %.12e   ministeps = %d   max|g| = %.6e\n\n", J_t, n_ministeps(res_t), G)

rows = Vector{Any}[]
for (name, tol) in SETTINGS
    println("=== ", name, " ", tol)
    t0 = time()
    res = run_forward(case_base, tol)
    t_fwd = time() - t0
    J = objective_value(case_base, res)
    g = log_gradient_full(case_base, res, K_base)
    errJ = abs(J - J_t) / abs(J_t)
    errg = norm(g - g_t) / norm(g_t)
    errg_max = maximum(abs, g - g_t) / G
    top = argmax(abs.(g))
    @printf("  J = %.12e   rel. error vs tight = %.2e\n", J, errJ)
    @printf("  gradient: rel. 2-norm error = %.2e, max error / max|g| = %.2e, top cell = %d\n", errg, errg_max, top)
    @printf("  ministeps = %d, Newton iterations = %d, forward time = %.2f s\n", n_ministeps(res), n_newton(res), t_fwd)

    # h-sweep in the producer cell: FD with this setting vs this setting's adjoint and vs the tight adjoint
    v = unit_vector(I_STAR)
    msteps = Int[]
    fd_err_own = Float64[]
    fd_err_tight = Float64[]
    for h in HS
        Jp, np = J_of_K(K_base .* exp.(h .* v), tol)
        Jm, nm = J_of_K(K_base .* exp.(-h .* v), tol)
        gfd = (Jp - Jm) / (2h)
        push!(msteps, np, nm)
        push!(fd_err_own, abs(gfd - g[I_STAR]) / G)
        push!(fd_err_tight, abs(gfd - g_t[I_STAR]) / G)
        @printf("    h=%.0e  g_fd=% .10e  e(own adjoint)=%.2e  e(tight adjoint)=%.2e  ministeps=(%d,%d)\n",
                h, gfd, fd_err_own[end], fd_err_tight[end], np, nm)
    end
    same_steps = all(==(n_ministeps(res)), msteps)
    @printf("  ministeps identical in all perturbed runs: %s (range %d-%d)\n\n", same_steps, minimum(msteps), maximum(msteps))
    push!(rows, Any[name, errJ, errg, errg_max, top, n_ministeps(res), n_newton(res), same_steps,
                    minimum(fd_err_own), fd_err_own[3], t_fwd])
end

println("=== Summary (errors relative to the tight run; FD errors scaled by max|g|, cell $I_STAR)")
@printf("%-11s %9s %9s %9s %4s %5s %6s %6s %10s %10s\n",
        "setting", "err J", "err g", "max err", "top", "msteps", "Newton", "steps=", "min FD e", "FD e h=1e-3")
for r in rows
    @printf("%-11s %9.2e %9.2e %9.2e %4d %5d %6d %6s %10.2e %10.2e\n", r[1:10]...)
end
println("\nCriteria: steps= true, err J and err g at most 1e-4 (so tau stays 1e-3), and FD errors that level off smoothly.")
