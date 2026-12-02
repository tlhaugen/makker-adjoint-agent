using Jutul, JutulDarcy, LinearAlgebra, JSON, DelimitedFiles

# ===== Load setup from workspace =====
include("setup_case.jl")

# ===== Run simulation =====
println("\nRunning simulation...")
result = simulate_reservoir(case, info_level=1)
wd, states, t = result

# ===== Define objective J =====
# J = cumulative producer surface gas production normalized by total injected volume
# grat from compute_well_qoi is negative for production
# Physical cumulative gas production = sum(-grat * dt)
# Total injected volume = inj_rate * total_time
# J = sum(-grat * dt) / (inj_rate * total_time)
# Positive J corresponds to positive physical production

function objective_function(model, state, Δt, step_i, forces)
    grat = JutulDarcy.compute_well_qoi(model, state, forces, :Producer, SurfaceGasRateTarget)
    return -Δt * grat / (inj_rate * total_time)
end

# Evaluate J from simulation
J_val = 0.0
for (i, state) in enumerate(result.result.states)
    J_val += objective_function(case.model, state, case.dt[i], i, case.forces)
end
println("\nJ = $J_val")
println("Cumulative gas produced (m^3): ", sum(-wd[:Producer][:grat] .* case.dt))
println("Total injected volume (m^3): ", inj_rate * total_time)

# ===== Compute adjoint sensitivities =====
println("\nComputing adjoint sensitivities...")
data_domain_with_gradients = JutulDarcy.reservoir_sensitivities(case, result, objective_function, include_parameters = true)

# Extract dJ/dK (raw gradient)
dJ_dK_raw = data_domain_with_gradients[:permeability]
println("dJ/dK raw: min=$(minimum(dJ_dK_raw)), max=$(maximum(dJ_dK_raw))")

# Convert to dJ/dlogK = K * dJ/dK
K0 = 0.1 * darcy  # base permeability
dJ_dlogK = K0 .* dJ_dK_raw
println("dJ/dlogK: min=$(minimum(dJ_dlogK)), max=$(maximum(dJ_dlogK))")

# ===== Well Index Correction =====
# The reservoir_sensitivities gradient holds well indices fixed.
# We need to add the correction from well index sensitivity.
# dJ/dlogK_c (full) = dJ/dlogK_c (fixed WI) + WI_c * dJ/dWI_c

println("\nComputing well index correction...")
sens = Jutul.solve_adjoint_sensitivities(case, result.result, objective_function)

# Get well index sensitivities and well index values for each well
function add_wi_correction!(dJ_dlogK, well_name)
    if haskey(sens, well_name) && haskey(sens[well_name], :WellIndices)
        dJ_dWI = sens[well_name][:WellIndices]
        WI = case.parameters[well_name][:WellIndices]
        
        # Get perforation cells for this well
        well_model = case.model[well_name]
        perf_cells = well_model.domain.representation.perforations.reservoir_cells
        
        println("  $well_name: $(length(dJ_dWI)) perforations, WI range: $(extrema(WI))")
        println("  dJ/dWI range: $(extrema(dJ_dWI))")
        
        # Correction: WI_c * dJ/dWI_c for each perforated cell
        for (i, cell) in enumerate(perf_cells)
            correction = WI[i] * dJ_dWI[i]
            dJ_dlogK[cell] += correction
        end
    else
        println("  $well_name: no WellIndices sensitivity found")
    end
end

add_wi_correction!(dJ_dlogK, :Injector)
add_wi_correction!(dJ_dlogK, :Producer)

println("dJ/dlogK after WI correction: min=$(minimum(dJ_dlogK)), max=$(maximum(dJ_dlogK))")

# ===== Write CSV =====
println("\nWriting dJ_dlogK.csv...")
csv_data = [["cell", "dJ_dlogK"]; [[i, dJ_dlogK[i]] for i in 1:nc]]
writedlm("dJ_dlogK.csv", csv_data, ',')

# ===== Validation: Finite Difference Checks =====
println("\n=== Validation: Finite Difference Checks ===")

epsilon = 1e-4

function run_case_with_perm(new_perm)
    new_domain = reservoir_domain(g, permeability = new_perm, porosity = 0.2)
    new_Inj = setup_vertical_well(new_domain, 1, 1, name = :Injector)
    new_Prod = setup_vertical_well(new_domain, nx, ny, name = :Producer)
    new_model, new_params = setup_reservoir_model(new_domain, system, wells = [new_Inj, new_Prod], extra_out = true)
    replace_variables!(new_model, PhaseMassDensities = density)
    new_state0 = setup_reservoir_state(new_model, Pressure = 150*bar, Saturations = [1.0, 0.0])
    new_pv = pore_volume(new_model, new_params)
    new_inj_rate = sum(new_pv) / total_time
    new_I_ctrl = InjectorControl(TotalRateTarget(new_inj_rate), [0.0, 1.0]; density = rhoGS)
    new_P_ctrl = ProducerControl(BottomHolePressureTarget(50*bar))
    new_controls = Dict(:Injector => new_I_ctrl, :Producer => new_P_ctrl)
    new_forces = setup_reservoir_forces(new_model, control = new_controls)
    new_case = JutulCase(new_model, dt, new_forces, parameters = new_params, state0 = new_state0)
    new_result = simulate_reservoir(new_case, info_level = -1)
    new_wd = new_result[1]
    # Compute J
    J_new = sum(-new_wd[:Producer][:grat] .* dt) / (new_inj_rate * total_time)
    return J_new
end

# Component check: largest positive and negative entries
sorted_idx = sortperm(dJ_dlogK, rev=true)
largest_pos = sorted_idx[1]
largest_neg = sorted_idx[end]

# Also check a near-zero entry
near_zero = findfirst(x -> abs(x) < 1e-6 && x != 0, dJ_dlogK)
if isnothing(near_zero)
    near_zero = sorted_idx[div(nc, 2)]
end

# Well cells
inj_cells = case.model[:Injector].domain.representation.perforations.reservoir_cells
prod_cells = case.model[:Producer].domain.representation.perforations.reservoir_cells

println("Checking cells: largest_pos=$largest_pos, largest_neg=$largest_neg, near_zero=$near_zero")
println("Injector cells: $inj_cells, Producer cells: $prod_cells")

checks = []

function fd_check_cell(cell, label)
    println("\n--- FD check: $label (cell $cell) ---")
    K_base = fill(0.1*darcy, nc)
    
    K_plus = copy(K_base)
    K_plus[cell] *= exp(epsilon)
    
    K_minus = copy(K_base)
    K_minus[cell] *= exp(-epsilon)
    
    J_plus = run_case_with_perm(K_plus)
    J_minus = run_case_with_perm(K_minus)
    
    fd_grad = (J_plus - J_minus) / (2 * epsilon)
    adj_grad = dJ_dlogK[cell]
    err = abs(fd_grad - adj_grad) / max(abs(adj_grad), 1e-12)
    
    println("  adjoint:  $adj_grad")
    println("  FD:       $fd_grad")
    println("  J_plus:   $J_plus")
    println("  J_minus:  $J_minus")
    println("  rel err:  $err")
    
    push!(checks, Dict(
        "cell" => cell,
        "label" => label,
        "adjoint" => adj_grad,
        "fd" => fd_grad,
        "rel_error" => err,
        "epsilon" => epsilon
    ))
end

fd_check_cell(largest_pos, "largest_positive")
fd_check_cell(largest_neg, "largest_negative")
fd_check_cell(near_zero, "near_zero")
for cell in inj_cells
    fd_check_cell(cell, "injector_well")
end
for cell in prod_cells
    fd_check_cell(cell, "producer_well")
end

# Directional check
println("\n--- Directional Check ---")
v = randn(nc)
v ./= norm(v)

K_plus = fill(0.1*darcy, nc)
for i in 1:nc
    K_plus[i] *= exp(epsilon * v[i])
end
K_minus = fill(0.1*darcy, nc)
for i in 1:nc
    K_minus[i] *= exp(-epsilon * v[i])
end

J_plus = run_case_with_perm(K_plus)
J_minus = run_case_with_perm(K_minus)

fd_directional = (J_plus - J_minus) / (2 * epsilon)
adj_directional = dot(dJ_dlogK, v)
rel_err_dir = abs(fd_directional - adj_directional) / max(abs(adj_directional), 1e-12)

println("  adjoint directional:  $adj_directional")
println("  FD directional:       $fd_directional")
println("  rel error:            $rel_err_dir")

push!(checks, Dict(
    "cell" => "directional_check",
    "label" => "directional",
    "adjoint" => adj_directional,
    "fd" => fd_directional,
    "rel_error" => rel_err_dir,
    "epsilon" => epsilon
))

# ===== Determine most sensitive cells =====
sorted_cells = sortperm(abs.(dJ_dlogK), rev=true)
most_sensitive = Int.(sorted_cells[1:min(20, nc)])

println("\nMost sensitive cells (by |dJ/dlogK|): $most_sensitive")

# ===== Determine validation status =====
max_rel_error = maximum(c -> c["rel_error"], checks)
# If all checks have rel error < 0.1 (10%), we consider validated
validated = max_rel_error < 0.1

if validated
    limitations = "Finite-difference checks agree with adjoint gradient within $(round(max_rel_error*100, digits=2))% relative error. Well index corrections have been applied."
else
    limitations = "Finite-difference checks show disagreement up to $(round(max_rel_error*100, digits=2))% relative error. This may be due to solver tolerances, nonlinear convergence differences between perturbed runs, or remaining issues with the well index correction."
end

# ===== Write JSON report =====
report = Dict(
    "J" => J_val,
    "most_sensitive_cells" => most_sensitive,
    "validated" => validated,
    "checks" => checks,
    "limitations" => limitations
)

println("\nWriting sensitivity_report.json...")
open("sensitivity_report.json", "w") do f
    JSON.print(f, report, 4)
end

println("\nDone.")
