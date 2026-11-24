using Jutul
using JutulDarcy
using LinearAlgebra

darcy, kg, meter, day, bar =
    si_units(:darcy, :kilogram, :meter, :day, :bar)

nx = 20
ny = 20
nz = 1

Lx = 1000.0 * meter
Ly = 1000.0 * meter
Lz = 100.0 * meter

grid = CartesianMesh(
    (nx, ny, nz),
    (Lx, Ly, Lz)
)

nc = number_of_cells(grid)

K0 = 0.1 * darcy

reservoir = reservoir_domain(
    grid,
    permeability = K0,
    porosity = 0.2
)

println("Number of cells: ", nc)

injector = setup_vertical_well(
    reservoir,
    1,
    1,
    name = :Injector
)

producer = setup_vertical_well(
    reservoir,
    nx,
    ny,
    name = :Producer
)

phases = (
    AqueousPhase(),
    VaporPhase()
)

rho_water = 1000.0 * kg / meter^3
rho_gas   = 700.0 * kg / meter^3

system = ImmiscibleSystem(
    phases,
    reference_densities = (rho_water, rho_gas)
)

densities = ConstantCompressibilityDensities(
    p_ref = 1.0 * bar,
    density_ref = [rho_water, rho_gas],
    compressibility = [1e-6, 1e-4] ./ bar
)

model, parameters = setup_reservoir_model(
    reservoir,
    system,
    wells = [injector, producer],
    extra_out = true
)

replace_variables!(model, PhaseMassDensities = densities)

state0 = setup_reservoir_state(
    model,
    Pressure = 150.0 * bar,
    Saturations = [1.0, 0.0]
)

dt = fill(30.0 * day, 24)

total_time = sum(dt)

pv = pore_volume(model, parameters)

inj_rate = sum(pv) / total_time

injector_control = InjectorControl(
    TotalRateTarget(inj_rate),
    [0.0, 1.0],
    density = rho_gas
)

producer_control = ProducerControl(
    BottomHolePressureTarget(50.0 * bar)
)

controls = Dict(
    :Injector => injector_control,
    :Producer => producer_control
)

forces = setup_reservoir_forces(
    model,
    control = controls
)

case = JutulCase(
    model,
    dt,
    forces,
    parameters = parameters,
    state0 = state0
)

println("\nRunning forward simulation...")

result = simulate_reservoir(
    case,
    output_substates = true,
    info_level = 1,
    timesteps = :none,
    max_nonlinear_iterations = 50,
    tol_cnv = 1e-6,
    tol_mb = 1e-10
)

well_results, states = result

println("\nForward simulation finished.")
println("Number of stored states: ", length(states))

gas_rate = well_results(:Producer, :grat)

println("\nProducer gas rate:")
println(gas_rate)

function objective_function(model, state, Δt, step_i, forces)

    gas_rate = JutulDarcy.compute_well_qoi(
        model,
        state,
        forces,
        :Producer,
        SurfaceGasRateTarget
    )

    return -Δt * gas_rate / (inj_rate * total_time)
end

println("\nRunning adjoint sensitivity calculation...")

gradients = JutulDarcy.reservoir_sensitivities(
    case,
    result,
    objective_function,
    include_parameters = true
)

println("Adjoint calculation finished.")

dJ_dK = gradients[:permeability]

println("\nPERMEABILITY SENSITIVITY")


println("Gradient type: ", typeof(dJ_dK))
println("Gradient size: ", size(dJ_dK))

println("Minimum dJ/dK: ", minimum(dJ_dK))
println("Maximum dJ/dK: ", maximum(dJ_dK))
println("||dJ/dK||₂:    ", norm(dJ_dK))

i_max = argmax(abs.(dJ_dK))

centroids = reservoir[:cell_centroids]

println("\nLargest absolute sensitivity:")
println("Cell index: ", i_max)
println("dJ/dK:      ", dJ_dK[i_max])
println(
    "Cell center: ",
    centroids[:, i_max] ./ meter,
    " m"
)

println("\nFirst 10 permeability sensitivities:")

for i in 1:min(10, length(dJ_dK))
    println(
        "cell ",
        lpad(i, 3),
        ": dJ/dK = ",
        dJ_dK[i]
    )
end
