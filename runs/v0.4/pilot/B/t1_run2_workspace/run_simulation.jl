using JutulDarcy, Jutul, Statistics

# === Domain ===
nx, ny, nz = 20, 20, 1
Lx, Ly, Lz = 1000.0, 1000.0, 100.0

meter = si_unit(:meter)
darcy = si_unit(:darcy)
bar = si_unit(:bar)
day = si_unit(:day)

grid = CartesianMesh((nx, ny, nz), (Lx, Ly, Lz) .* meter)
domain = reservoir_domain(grid; permeability = 0.1 * darcy, porosity = 0.2)

# === Wells ===
Injector = setup_vertical_well(domain, 1, 1; name = :Injector)
Producer = setup_vertical_well(domain, nx, ny; name = :Producer)

# === Fluid system ===
phases = (AqueousPhase(), VaporPhase())
rhoWS, rhoGS = 1000.0, 700.0  # kg/m^3
system = ImmiscibleSystem(phases, reference_densities = (rhoWS, rhoGS))

model = setup_reservoir_model(domain, system; wells = [Injector, Producer])
rmodel = reservoir_model(model)

# Replace density with constant compressibility
C = [1e-6 / bar, 1e-4 / bar]
density = ConstantCompressibilityDensities(p_ref = 1.0 * bar, density_ref = [rhoWS, rhoGS], compressibility = C)
replace_variables!(rmodel, PhaseMassDensities = density)

# === Parameters and initial state ===
parameters = setup_parameters(model)

p0 = 150.0 * bar
state0 = setup_reservoir_state(model, Pressure = p0, Saturations = [1.0, 0.0])

# === Schedule ===
nsteps = 24
dt = repeat([30.0 * day], nsteps)
total_time = sum(dt)

# Pore volume
pv = pore_volume(model, parameters)
total_pv = sum(pv)

# Injection rate: one pore volume over total schedule
inj_rate = total_pv / total_time
TOTAL_INJECTED_VOL = inj_rate * total_time

# === Controls ===
I_ctrl = InjectorControl(TotalRateTarget(inj_rate), [0.0, 1.0]; density = rhoGS)
P_ctrl = ProducerControl(BottomHolePressureTarget(50.0 * bar))
controls = Dict(:Injector => I_ctrl, :Producer => P_ctrl)
forces = setup_reservoir_forces(model; control = controls)

# === Case ===
case = JutulCase(model, dt, forces, parameters = parameters, state0 = state0)

# === Validate and run ===
ok, messages = JutulDarcy.CaseValidation.validate(case)
println("Validation: ", ok ? "OK" : "Issues found")

# Run with specified tolerances and no adaptive substepping
result = simulate_reservoir(case;
    timesteps = :none,
    tol_cnv = 1e-6,
    tol_mb = 1e-10,
    max_nonlinear_iterations = 50,
    info_level = 1,
    output_substates = true
)

wells_data, states = result

# === Compute J ===
# J = cumulative producer surface gas production / total injected volume
# Production rates are negative in JutulDarcy, so we negate.
# Use actual ministep durations from the result for consistency with adjoint.
times = result.time  # ministep end times
n_ministeps = length(times)
ministep_durations = diff([0.0; times])

grat_all = wells_data[:Producer][:grat]
# Ensure we have matching lengths
n_grat = length(grat_all)
if n_grat != n_ministeps
    println("WARNING: number of grat entries ($n_grat) differs from ministeps ($n_ministeps)")
end
n_use = min(n_grat, n_ministeps)

cumgas = -sum(grat_all[1:n_use] .* ministep_durations[1:n_use])
J_value = cumgas / TOTAL_INJECTED_VOL

println("\n=== Simulation Results ===")
println("Number of ministeps: ", n_ministeps)
println("Number of well data entries: ", n_grat)
println("Final time (days): ", times[end] / day)
println("Cumulative gas produced (m^3): ", cumgas)
println("Total injected volume (m^3): ", TOTAL_INJECTED_VOL)
println("J (normalized cumulative gas production): ", J_value)

# Make key variables available in Main
global_case = case
global_result = result
global_model = model
global_inj_rate = inj_rate
global_total_time = total_time
global_total_injected_vol = TOTAL_INJECTED_VOL
global_J_value = J_value
global_parameters = parameters
global_dt = dt
global_forces = forces
