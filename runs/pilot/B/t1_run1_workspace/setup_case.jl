using Jutul, JutulDarcy

darcy, kg, meter, day, bar = si_units(:darcy, :kilogram, :meter, :day, :bar)

# Grid: 20 x 20 x 1 cells over 1000 x 1000 x 100 m domain
gx, gy, gz = 1000.0, 1000.0, 100.0
nx, ny, nz = 20, 20, 1

g = reservoir_mesh((nx, ny, nz), (gx, gy, gz))
nc = number_of_cells(g)

# Rock: uniform porosity 0.2 and uniform permeability 0.1 darcy
domain = reservoir_domain(g, permeability = 0.1*darcy, porosity = 0.2)

# Wells: vertical injector at (1, 1) and vertical producer at (20, 20)
Injector = setup_vertical_well(domain, 1, 1, name = :Injector)
Producer = setup_vertical_well(domain, nx, ny, name = :Producer)

# Fluids: immiscible aqueous and vapor phases
phases = (AqueousPhase(), VaporPhase())
rhoWS, rhoGS = 1000.0*kg/meter^3, 700.0*kg/meter^3
system = ImmiscibleSystem(phases, reference_densities = (rhoWS, rhoGS))

# Model
model, parameters = setup_reservoir_model(domain, system, wells = [Injector, Producer], extra_out = true)

# Compressible density (like in examples)
c = [1e-6/bar, 1e-4/bar]
density = ConstantCompressibilityDensities(p_ref = 1*bar, density_ref = [rhoWS, rhoGS], compressibility = c)
replace_variables!(model, PhaseMassDensities = density)

# Initial state: 150 bar, fully aqueous-saturated
state0 = setup_reservoir_state(model, Pressure = 150*bar, Saturations = [1.0, 0.0])

# Schedule: 24 steps of 30 days
dt = repeat([30.0]*day, 24)
total_time = sum(dt)

# Injector: vapor injection on total-rate control, one pore volume over full schedule
pv = pore_volume(model, parameters)
inj_rate = sum(pv) / total_time

I_ctrl = InjectorControl(TotalRateTarget(inj_rate), [0.0, 1.0]; density = rhoGS)
P_ctrl = ProducerControl(BottomHolePressureTarget(50*bar))
controls = Dict(:Injector => I_ctrl, :Producer => P_ctrl)
forces = setup_reservoir_forces(model, control = controls)

case = JutulCase(model, dt, forces, parameters = parameters, state0 = state0)

println("Setup complete.")
println("Grid: $nx x $ny x $nz, $nc cells")
println("Pore volume: $(sum(pv)) m^3")
println("Inj rate: $inj_rate m^3/s = $(inj_rate*day) m^3/day")
