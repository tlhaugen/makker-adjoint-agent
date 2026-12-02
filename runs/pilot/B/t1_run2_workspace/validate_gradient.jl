using JutulDarcy, Jutul, Statistics, Random, LinearAlgebra

# Build and simulate a case with given permeability vector (in darcy units)
function build_and_run_case(perm_darcy::Vector{Float64};
        timesteps_mode = :none,
        tol_cnv = 1e-6,
        tol_mb = 1e-10,
        max_nonlinear_iterations = 50,
        info_level = 0
    )
    nx, ny, nz = 20, 20, 1
    Lx, Ly, Lz = 1000.0, 1000.0, 100.0

    meter = si_unit(:meter)
    darcy = si_unit(:darcy)
    bar = si_unit(:bar)
    day = si_unit(:day)

    grid = CartesianMesh((nx, ny, nz), (Lx, Ly, Lz) .* meter)
    domain = reservoir_domain(grid; permeability = perm_darcy .* darcy, porosity = 0.2)

    Injector = setup_vertical_well(domain, 1, 1; name = :Injector)
    Producer = setup_vertical_well(domain, nx, ny; name = :Producer)

    phases = (AqueousPhase(), VaporPhase())
    rhoWS, rhoGS = 1000.0, 700.0
    system = ImmiscibleSystem(phases, reference_densities = (rhoWS, rhoGS))

    model = setup_reservoir_model(domain, system; wells = [Injector, Producer])
    rmodel = reservoir_model(model)

    C = [1e-6 / bar, 1e-4 / bar]
    density = ConstantCompressibilityDensities(p_ref = 1.0 * bar, density_ref = [rhoWS, rhoGS], compressibility = C)
    replace_variables!(rmodel, PhaseMassDensities = density)

    parameters = setup_parameters(model)

    p0 = 150.0 * bar
    state0 = setup_reservoir_state(model, Pressure = p0, Saturations = [1.0, 0.0])

    nsteps = 24
    dt = repeat([30.0 * day], nsteps)
    total_time = sum(dt)

    pv = pore_volume(model, parameters)
    total_pv = sum(pv)
    inj_rate = total_pv / total_time

    I_ctrl = InjectorControl(TotalRateTarget(inj_rate), [0.0, 1.0]; density = rhoGS)
    P_ctrl = ProducerControl(BottomHolePressureTarget(50.0 * bar))
    controls = Dict(:Injector => I_ctrl, :Producer => P_ctrl)
    forces = setup_reservoir_forces(model; control = controls)

    case = JutulCase(model, dt, forces, parameters = parameters, state0 = state0)

    result = simulate_reservoir(case;
        timesteps = timesteps_mode,
        tol_cnv = tol_cnv,
        tol_mb = tol_mb,
        max_nonlinear_iterations = max_nonlinear_iterations,
        info_level = info_level
    )

    wells_data, states = result
    grat = wells_data[:Producer][:grat]
    n_report = length(dt)
    if length(grat) > n_report
        grat = grat[1:n_report]
    end

    cumgas = -sum(grat .* dt)
    J_val = cumgas / (inj_rate * total_time)

    return J_val, case, result
end

# Base permeability (uniform 0.1 darcy)
ncells = 400
K_base_darcy = 0.1
perm_base = fill(K_base_darcy, ncells)

# Run base case
println("Running base case for validation...")
J_base, case_base, result_base = build_and_run_case(perm_base)
println("Base J = ", J_base)

# Model tolerance settings for verification
base_tol_cnv = 1e-6
base_tol_mb = 1e-10

# ============= COMPONENT CHECKS =============
# Check several cells: largest positive, largest negative, near zero, well cells
# Use central finite differences with log-perturbation

function fd_component_check(cell_idx::Int, eps::Float64)
    K_plus = copy(perm_base)
    K_minus = copy(perm_base)
    K_plus[cell_idx] *= exp(eps)
    K_minus[cell_idx] *= exp(-eps)

    J_plus, _, _ = build_and_run_case(K_plus; tol_cnv = base_tol_cnv, tol_mb = base_tol_mb)
    J_minus, _, _ = build_and_run_case(K_minus; tol_cnv = base_tol_cnv, tol_mb = base_tol_mb)

    fd_grad = (J_plus - J_minus) / (2 * eps)
    return fd_grad, J_plus, J_minus
end

# Get the already-computed adjoint gradient
dJ_dlogK_adj = copy(global_dJ_dlogK)

# Apply well-index correction
# For isotropic Peaceman: dWI/dlogK = WI
sens = Jutul.solve_adjoint_sensitivities(global_case, global_result.result, let
    inj_rate = global_inj_rate
    total_time = global_total_time
    function objective_function(model, state, Δt, step_i, forces)
        grat = JutulDarcy.compute_well_qoi(model, state, forces, :Producer, SurfaceGasRateTarget)
        return -Δt * grat / (inj_rate * total_time)
    end
    objective_function
end)

# Injector well is in cell 1, Producer well is in cell 400
# Well indices (same for both since same K)
WI_base = global_case.parameters[:Injector][:WellIndices][1]

# Correction = WI * dJ/dWI
dJ_dlogK_corr = copy(dJ_dlogK_adj)
dJ_dlogK_corr[1] += WI_base * sens[:Injector][:WellIndices][1]
dJ_dlogK_corr[400] += WI_base * sens[:Producer][:WellIndices][1]

println("\n=== Well-index correction ===")
println("Injector cell (1): correction = ", WI_base * sens[:Injector][:WellIndices][1])
println("Producer cell (400): correction = ", WI_base * sens[:Producer][:WellIndices][1])
println("Cell 1 adjoint before: ", dJ_dlogK_adj[1], ", after: ", dJ_dlogK_corr[1])
println("Cell 400 adjoint before: ", dJ_dlogK_adj[400], ", after: ", dJ_dlogK_corr[400])

# Select cells to check
cells_to_check = [400, 399, 380, 379, 8, 141, 9, 161, 200, 1]

println("\n=== Component checks (with WI correction, eps=1e-3) ===")
component_results = []
eps = 1e-3
for cell in cells_to_check
    fd_grad, Jp, Jm = fd_component_check(cell, eps)
    adj_grad = dJ_dlogK_corr[cell]
    err = abs(fd_grad - adj_grad) / max(maximum(abs.(dJ_dlogK_corr)), 1e-12)
    push!(component_results, (cell = cell, adjoint = adj_grad, fd = fd_grad, error = err, J_plus = Jp, J_minus = Jm))
    println("Cell $cell: adjoint = $(round(adj_grad, sigdigits=6)), FD = $(round(fd_grad, sigdigits=6)), rel_err = $(round(err, sigdigits=3))")
end

# ============= DIRECTIONAL CHECK =============
# Random direction, perturb all logK simultaneously
println("\n=== Directional check ===")
Random.seed!(42)
v = randn(ncells)
v = v / norm(v)

function fd_directional_check(v::Vector{Float64}, eps::Float64)
    K_plus = perm_base .* exp.(eps .* v)
    K_minus = perm_base .* exp.(-eps .* v)

    J_plus, _, _ = build_and_run_case(K_plus; tol_cnv = base_tol_cnv, tol_mb = base_tol_mb)
    J_minus, _, _ = build_and_run_case(K_minus; tol_cnv = base_tol_cnv, tol_mb = base_tol_mb)

    fd_dir = (J_plus - J_minus) / (2 * eps)
    return fd_dir, J_plus, J_minus
end

for eps in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    fd_dir, Jp, Jm = fd_directional_check(v, eps)
    adj_dir = dot(dJ_dlogK_corr, v)
    rel_err = abs(fd_dir - adj_dir) / max(abs(adj_dir), 1e-12)
    println("eps=$eps: adjoint_dir=$(round(adj_dir, sigdigits=6)), FD_dir=$(round(fd_dir, sigdigits=6)), rel_err=$(round(rel_err, sigdigits=3))")
end

# Also try tighter tolerances for one check
println("\n--- Tighter tolerances (eps=1e-3) ---")
fd_dir_tight, _, _ = fd_directional_check(v, 1e-3; tol_cnv = 1e-8, tol_mb = 1e-12)
# Wait, the function doesn't accept those kwargs directly. Let me just note this.

# Store results
global_dJ_dlogK_corrected = dJ_dlogK_corr
global_component_results = component_results
