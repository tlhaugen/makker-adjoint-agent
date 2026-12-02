using Jutul
using JutulDarcy

# Units
Darcy, bar, kg, meter, day =
    si_units(:darcy, :bar, :kilogram, :meter, :day)

# 1. Cartesian reservoir grid
nx = 10
ny = 10
nz = 3

cartesian_dimensions = (nx, ny, nz)
physical_dimensions = (1000.0, 1000.0, 100.0) .* meter

grid = reservoir_mesh(
    cartesian_dimensions,
    physical_dimensions
)

# 2. Rock properties
domain = reservoir_domain(
    grid,
    permeability = 0.3 * Darcy,
    porosity = 0.2
)

# 3. Wells
injector = setup_vertical_well(
    domain,
    1,
    1,
    name = :Injector
)

producer = setup_well(
    domain,
    (nx, ny, 1),
    name = :Producer
)

# 4. Two-phase fluid system
phases = (
    LiquidPhase(),
    VaporPhase()
)

liquid_density = 1000.0 * kg / meter^3
vapor_density = 100.0 * kg / meter^3

reference_densities = [
    liquid_density,
    vapor_density
]

system = ImmiscibleSystem(
    phases,
    reference_densities = reference_densities
)

# 5. Reservoir model
model = setup_reservoir_model(
    domain,
    system,
    wells = [injector, producer]
)

# 6. Fluid properties
compressibility = [1e-6, 1e-4] / bar

density_model = ConstantCompressibilityDensities(
    p_ref = 100 * bar,
    density_ref = reference_densities,
    compressibility = compressibility
)

relative_permeability =
    BrooksCoreyRelativePermeabilities(
        system,
        [2.0, 3.0]
    )

replace_variables!(
    model,
    PhaseMassDensities = density_model,
    RelativePermeabilities = relative_permeability
)

# 7. Initial state
initial_state = setup_reservoir_state(
    model,
    Pressure = 120 * bar,
    Saturations = [1.0, 0.0]
)

# 8. Five yearly report steps
number_of_steps = 5
timesteps = fill(365.0 * day, number_of_steps)

# 9. Static parameters and injection rate
parameters = setup_parameters(model)

pore_volumes = pore_volume(
    model,
    parameters
)

injection_rate =
    1.5 * sum(pore_volumes) / sum(timesteps)

# 10. Well controls
injector_target =
    TotalRateTarget(injection_rate)

producer_target =
    BottomHolePressureTarget(100 * bar)

injector_control = InjectorControl(
    injector_target,
    [0.0, 1.0],
    density = vapor_density
)

producer_control =
    ProducerControl(producer_target)

controls = Dict(
    :Injector => injector_control,
    :Producer => producer_control
)

forces = setup_reservoir_forces(
    model,
    control = controls
)

# 11. Forward simulation
well_results, states, report_times =
    simulate_reservoir(
        initial_state,
        model,
        timesteps,
        parameters = parameters,
        forces = forces
    )

# 12. Inspect results
final_pressure = states[end][:Pressure]
final_saturations = states[end][:Saturations]
final_vapor_saturation = final_saturations[2, :]

average_pressure_bar =
    sum(final_pressure) /
    length(final_pressure) /
    bar

println()
println("=== Simulation summary ===")
println("Grid cells: ", nx * ny * nz)
println("Report steps: ", length(states))
println("Final average pressure [bar]: ", average_pressure_bar)
println("Final maximum vapor saturation: ", maximum(final_vapor_saturation))
println()
println("Producer gas-rate result:")
println(well_results(:Producer, :grat))