using JutulDarcy, Jutul, Statistics

# Objective: J = cumulative producer surface gas production / total injected volume
# Production rates are negative in JutulDarcy, so we negate to get positive J.
inj_rate = global_inj_rate
total_time = global_total_time
case = global_case
result = global_result
model = global_model

function objective_function(model, state, Δt, step_i, forces)
    grat = JutulDarcy.compute_well_qoi(model, state, forces, :Producer, SurfaceGasRateTarget)
    # Negative because production rates are negative in JutulDarcy
    return -Δt * grat / (inj_rate * total_time)
end

# Compute adjoint sensitivities
data_domain = JutulDarcy.reservoir_sensitivities(case, result, objective_function;
    include_parameters = true
)

# Permeability gradient (in SI units, dJ/dK where K is in m²)
dJ_dK = data_domain[:permeability]

# Convert to log-permeability gradient: dJ/dlogK = K * dJ/dK
K_base = 0.1 * si_unit(:darcy)
dJ_dlogK = K_base .* dJ_dK

println("dJ/dlogK stats:")
println("  min: ", minimum(dJ_dlogK))
println("  max: ", maximum(dJ_dlogK))
println("  mean: ", mean(dJ_dlogK))
println("  cells with |dJ/dlogK| > 0: ", count(abs.(dJ_dlogK) .> 0))

# Find most sensitive cells
ncells = length(dJ_dlogK)
sorted_idx = sortperm(dJ_dlogK, rev = true)
println("\nTop 10 most sensitive cells:")
for i in 1:min(10, ncells)
    idx = sorted_idx[i]
    println("  cell $idx: dJ/dlogK = $(dJ_dlogK[idx])")
end

# Also check largest magnitude (could be negative)
sorted_abs = sortperm(abs.(dJ_dlogK), rev = true)
println("\nTop 10 cells by |dJ/dlogK|:")
for i in 1:min(10, ncells)
    idx = sorted_abs[i]
    println("  cell $idx: dJ/dlogK = $(dJ_dlogK[idx])")
end

# Well indices sensitivity (to check if WI correction is needed)
sens = Jutul.solve_adjoint_sensitivities(case, result.result, objective_function)
println("\nAdjoint sensitivity keys: ", keys(sens))

# Check if there are well index sensitivities
if haskey(sens, :Injector)
    println("Injector keys: ", keys(sens[:Injector]))
    if haskey(sens[:Injector], :WellIndices)
        dJ_dWI_inj = sens[:Injector][:WellIndices]
        WI_inj = case.parameters[:Injector][:WellIndices]
        println("Injector WI: ", WI_inj)
        println("dJ/dWI_inj: ", dJ_dWI_inj)
    end
end
if haskey(sens, :Producer)
    println("Producer keys: ", keys(sens[:Producer]))
    if haskey(sens[:Producer], :WellIndices)
        dJ_dWI_prod = sens[:Producer][:WellIndices]
        WI_prod = case.parameters[:Producer][:WellIndices]
        println("Producer WI: ", WI_prod)
        println("dJ/dWI_prod: ", dJ_dWI_prod)
    end
end

# Store global
global_dJ_dlogK = dJ_dlogK
global_sorted_idx = sorted_idx
