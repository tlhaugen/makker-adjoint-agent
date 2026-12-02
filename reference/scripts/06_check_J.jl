using Jutul, JutulDarcy, Printf
darcy, kg, meter, day, bar = si_units(:darcy, :kilogram, :meter, :day, :bar)
nx, ny = 20, 20
grid = CartesianMesh((nx, ny, 1), (1000.0, 1000.0, 100.0) .* meter)
dt = fill(30.0 * day, 24); total_time = sum(dt)
rho_gas = 700.0 * kg / meter^3
system = ImmiscibleSystem((AqueousPhase(), VaporPhase()), reference_densities = (1000.0 * kg / meter^3, rho_gas))
reservoir = reservoir_domain(grid, permeability = 0.1 * darcy, porosity = 0.2)
inj = setup_vertical_well(reservoir, 1, 1, name = :Injector)
prod = setup_vertical_well(reservoir, nx, ny, name = :Producer)
model, parameters = setup_reservoir_model(reservoir, system, wells = [inj, prod], extra_out = true)
state0 = setup_reservoir_state(model, Pressure = 150.0 * bar, Saturations = [1.0, 0.0])
inj_rate = sum(pore_volume(model, parameters)) / total_time
controls = Dict(:Injector => InjectorControl(TotalRateTarget(inj_rate), [0.0, 1.0], density = rho_gas),
                :Producer => ProducerControl(BottomHolePressureTarget(50.0 * bar)))
forces = setup_reservoir_forces(model, control = controls)
case = JutulCase(model, dt, forces, parameters = parameters, state0 = state0)
obj = (model, state, dt_step, step_info, forces) ->
    -dt_step * JutulDarcy.compute_well_qoi(model, state, forces, :Producer, SurfaceGasRateTarget) / (inj_rate * total_time)

r_sub = simulate_reservoir(case; output_substates = true, info_level = -1)
r_rep = simulate_reservoir(case; info_level = -1)
@printf("states with substates: %d, without: %d, report steps: %d\n",
        length(r_sub.result.states), length(r_rep.result.states), length(dt))
@printf("J, reference method (substates, case.dt): %.6e\n",
        Jutul.evaluate_objective(obj, model, r_sub.result.states, dt, forces))
@printf("J, report states only (case.dt):          %.6e\n",
        Jutul.evaluate_objective(obj, model, r_rep.result.states, dt, forces))
w = r_rep.wells[:Producer]
println("well output keys: ", collect(keys(w)))
if haskey(w, :grat)
    @printf("J from well output (-sum(grat*dt)/V_inj): %.6e\n", -sum(w[:grat] .* dt) / (inj_rate * total_time))
end

println("Default density model: ", model[:Reservoir].secondary_variables[:PhaseMassDensities])
c = [1e-6/bar, 1e-4/bar]
rho = ConstantCompressibilityDensities(p_ref = 1*bar, density_ref = [1000.0*kg/meter^3, rho_gas], compressibility = c)
model2, parameters2 = setup_reservoir_model(reservoir, system, wells = [inj, prod], extra_out = true)
replace_variables!(model2, PhaseMassDensities = rho)
state02 = setup_reservoir_state(model2, Pressure = 150.0*bar, Saturations = [1.0, 0.0])
case2 = JutulCase(model2, dt, setup_reservoir_forces(model2, control = controls), parameters = parameters2, state0 = state02)
r2 = simulate_reservoir(case2; info_level = -1)
@printf("J with the example's compressible densities: %.6e\n", -sum(r2.wells[:Producer][:grat] .* dt) / (inj_rate * total_time))