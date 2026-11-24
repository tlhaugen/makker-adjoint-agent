using Jutul, JutulDarcy, Printf
darcy, kg, meter, day, bar = si_units(:darcy, :kilogram, :meter, :day, :bar)
nx, ny = 20, 20
grid = CartesianMesh((nx, ny, 1), (1000.0, 1000.0, 100.0) .* meter)
nc = number_of_cells(grid)
dt = fill(30.0 * day, 24); total_time = sum(dt)
rho_water, rho_gas = 1000.0 * kg / meter^3, 700.0 * kg / meter^3
system = ImmiscibleSystem((AqueousPhase(), VaporPhase()), reference_densities = (rho_water, rho_gas))
densities = ConstantCompressibilityDensities(p_ref = 1.0 * bar, density_ref = [rho_water, rho_gas],
                                             compressibility = [1e-6, 1e-4] ./ bar)
K0 = fill(0.1 * darcy, nc)
function build_case(K)
    reservoir = reservoir_domain(grid, permeability = K, porosity = 0.2)
    inj = setup_vertical_well(reservoir, 1, 1, name = :Injector)
    prod = setup_vertical_well(reservoir, nx, ny, name = :Producer)
    model, parameters = setup_reservoir_model(reservoir, system, wells = [inj, prod], extra_out = true)
    replace_variables!(model, PhaseMassDensities = densities)
    state0 = setup_reservoir_state(model, Pressure = 150.0 * bar, Saturations = [1.0, 0.0])
    q = sum(pore_volume(model, parameters)) / total_time
    controls = Dict(:Injector => InjectorControl(TotalRateTarget(q), [0.0, 1.0], density = rho_gas),
                    :Producer => ProducerControl(BottomHolePressureTarget(50.0 * bar)))
    return JutulCase(model, dt, setup_reservoir_forces(model, control = controls),
                     parameters = parameters, state0 = state0), q
end
make_obj(q) = (model, state, dt_step, step_info, forces) ->
    -dt_step * JutulDarcy.compute_well_qoi(model, state, forces, :Producer, SurfaceGasRateTarget) / (q * total_time)
function J(K, opts)
    case, q = build_case(K)
    r = simulate_reservoir(case; output_substates = true, info_level = -1, timesteps = :none, opts...)
    nsteps = length(Jutul.expand_to_ministeps(r.result)[1])
    return Jutul.evaluate_objective(make_obj(q), case, r.result), nsteps, case, r, q
end
region = [i for i in 1:nc if (i - 1) % nx + 1 <= 6 && (i - 1) ÷ nx + 1 <= 6]

for (name, opts) in (("A: tol_cnv 1e-6, tol_mb 1e-10", (tol_cnv = 1e-6, tol_mb = 1e-10)),
                     ("B: as A, max 50 Newton iterations", (tol_cnv = 1e-6, tol_mb = 1e-10, max_nonlinear_iterations = 50)),
                     ("C: tol_cnv 1e-5, tol_mb 1e-8", (tol_cnv = 1e-5, tol_mb = 1e-8)))
    println("\n=== $name ===")
    J0, n0, case, r, q = J(K0, opts)
    g = K0 .* vec(JutulDarcy.reservoir_sensitivities(case, r, make_obj(q), include_parameters = true)[:permeability])
    slope0 = sum(g[region])
    @printf("  base: J = %.10e, %d time steps (24 report steps); first-order slope %.5e\n", J0, n0, slope0)
    for f in (1.05, 1.1, 1.2, 1.5, 2.0)
        K = copy(K0); K[region] .*= f
        Jf, nf, = J(K, opts)
        @printf("  x%.2f: %2d time steps  dJ = % .5e  dJ/log(f) = % .5e\n", f, nf, Jf - J0, (Jf - J0) / log(f))
    end
end