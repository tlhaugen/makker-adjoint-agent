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
K_base = fill(K0, nc)

dt = fill(30.0 * day, 24)
total_time = sum(dt)

phases = (
    AqueousPhase(),
    VaporPhase()
)

rho_water = 1000.0 * kg / meter^3
rho_gas = 700.0 * kg / meter^3

system = ImmiscibleSystem(
    phases,
    reference_densities = (rho_water, rho_gas)
)

densities = ConstantCompressibilityDensities(
    p_ref = 1.0 * bar,
    density_ref = [rho_water, rho_gas],
    compressibility = [1e-6, 1e-4] ./ bar
)

function build_case(K)

    reservoir = reservoir_domain(
        grid,
        permeability = K,
        porosity = 0.2
    )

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

    return case, inj_rate
end

case_base, inj_rate = build_case(K_base)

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

function objective_value(case, result)

    return Jutul.evaluate_objective(
        objective_function,
        case,
        result.result
    )
end

println("Running base simulation...")

result_base = simulate_reservoir(
    case_base,
    output_substates = true,
    info_level = 0,
    timesteps = :none,
    max_nonlinear_iterations = 50,
    tol_cnv = 1e-6,
    tol_mb = 1e-10
)

J_base = objective_value(
    case_base,
    result_base
)

println("Base objective J = ", J_base)

println("Running adjoint...")

gradients = JutulDarcy.reservoir_sensitivities(
    case_base,
    result_base,
    objective_function,
    include_parameters = true
)

dJ_dK = gradients[:permeability]

cell = argmax(abs.(dJ_dK))

g_adj = K_base[cell] * dJ_dK[cell]

println()
println("Cell being tested: ", cell)
println("dJ/dK           = ", dJ_dK[cell])
println("Adjoint dJ/dlogK = ", g_adj)

eps_values = [
    1e-1,
    3e-2,
    1e-2,
    3e-3,
    1e-3
]

println()
println("Finite-difference check")

for ε in eps_values

    K_plus = copy(K_base)
    K_minus = copy(K_base)

    K_plus[cell] *= exp(ε)
    K_minus[cell] *= exp(-ε)

    case_plus, _ = build_case(K_plus)
    case_minus, _ = build_case(K_minus)

    result_plus = simulate_reservoir(
        case_plus,
        output_substates = true,
        info_level = 0,
        timesteps = :none,
        max_nonlinear_iterations = 50,
        tol_cnv = 1e-6,
        tol_mb = 1e-10
    )

    result_minus = simulate_reservoir(
        case_minus,
        output_substates = true,
        info_level = 0,
        timesteps = :none,
        max_nonlinear_iterations = 50,
        tol_cnv = 1e-6,
        tol_mb = 1e-10
    )

    J_plus = objective_value(
        case_plus,
        result_plus
    )

    J_minus = objective_value(
        case_minus,
        result_minus
    )

    g_fd = (J_plus - J_minus) / (2 * ε)

    relative_error =
        abs(g_fd - g_adj) /
        max(abs(g_fd), abs(g_adj), eps(Float64))

    println()
    println("ε = ", ε)
    println("J+              = ", J_plus)
    println("J-              = ", J_minus)
    println("FD dJ/dlogK     = ", g_fd)
    println("Adjoint dJ/dlogK = ", g_adj)
    println("Relative error  = ", relative_error)
end