using Jutul, JutulDarcy, LinearAlgebra, Printf
darcy, kg, meter, day, bar = si_units(:darcy, :kilogram, :meter, :day, :bar)
nx, ny = 20, 20
grid = CartesianMesh((nx, ny, 1), (1000.0, 1000.0, 100.0) .* meter)
nc = number_of_cells(grid)
dt = fill(30.0 * day, 24); total_time = sum(dt)
rho_water, rho_gas = 1000.0 * kg / meter^3, 700.0 * kg / meter^3
system = ImmiscibleSystem((AqueousPhase(), VaporPhase()), reference_densities = (rho_water, rho_gas))
densities = ConstantCompressibilityDensities(p_ref = 1.0 * bar, density_ref = [rho_water, rho_gas],
                                             compressibility = [1e-6, 1e-4] ./ bar)
cell_ij(i, j) = i + (j - 1) * nx
K0 = fill(0.1 * darcy, nc)

function build_case(K)
    reservoir = reservoir_domain(grid, permeability = K, porosity = 0.2)
    inj = setup_vertical_well(reservoir, 1, 1, name = :Injector)
    prod = setup_vertical_well(reservoir, nx, ny, name = :Producer)
    model, parameters = setup_reservoir_model(reservoir, system, wells = [inj, prod], extra_out = true)
    replace_variables!(model, PhaseMassDensities = densities)
    state0 = setup_reservoir_state(model, Pressure = 150.0 * bar, Saturations = [1.0, 0.0])
    inj_rate = sum(pore_volume(model, parameters)) / total_time
    controls = Dict(:Injector => InjectorControl(TotalRateTarget(inj_rate), [0.0, 1.0], density = rho_gas),
                    :Producer => ProducerControl(BottomHolePressureTarget(50.0 * bar)))
    forces = setup_reservoir_forces(model, control = controls)
    return JutulCase(model, dt, forces, parameters = parameters, state0 = state0), inj_rate
end
make_obj(inj_rate) = (model, state, dt_step, step_info, forces) ->
    -dt_step * JutulDarcy.compute_well_qoi(model, state, forces, :Producer, SurfaceGasRateTarget) / (inj_rate * total_time)

const TIGHT = (tol_cnv = 1e-6, tol_mb = 1e-10, rtol = 1e-10)
run(case, mode; tol = NamedTuple()) =
    simulate_reservoir(case; output_substates = true, info_level = -1, timesteps = mode, tol...)
function J(K, mode; tol = NamedTuple())
    case, q = build_case(K)
    r = run(case, mode; tol = tol)
    return Jutul.evaluate_objective(make_obj(q), case, r.result), length(r.result.states)
end
perturbed(i, f) = (K = copy(K0); K[i] *= f; K)

for mode in (:auto, :none)
    println("\n=== timesteps = :$mode ===")
    case, q = build_case(K0)
    obj = make_obj(q)
    r = run(case, mode)
    J0 = Jutul.evaluate_objective(obj, case, r.result)
    Jt, nt = J(K0, mode; tol = TIGHT)
    @printf("  J = %.10e with %d states (24 report steps); tight tolerances: rel. diff %.2e (%d states)\n",
            J0, length(r.result.states), abs(Jt - J0) / J0, nt)
    g = K0 .* vec(JutulDarcy.reservoir_sensitivities(case, r, obj, include_parameters = true)[:permeability])
    for i in (cell_ij(nx, ny), cell_ij(10, 11), cell_ij(5, 3))
        print(@sprintf("  cell %3d  adjoint (WI fixed) % .5e  FD:", i, g[i]))
        for h in (1e-1, 1e-2, 1e-3, 1e-4)
            Jp, np = J(perturbed(i, exp(h)), mode); Jm, nm = J(perturbed(i, exp(-h)), mode)
            print(@sprintf("  h=%.0e % .5e (%d/%d)", h, (Jp - Jm) / (2h), np, nm))
        end
        println()
    end
    region = [i for i in 1:nc if (i - 1) % nx + 1 <= 6 && (i - 1) ÷ nx + 1 <= 6]
    for f in (1.1, 1.5, 2.0)
        K = copy(K0); K[region] .*= f
        Jf, nf = J(K, mode)
        pred = log(f) * sum(g[region])
        @printf("  region x,y<=6 x%.1f: first order (WI-fixed g) % .4e  simulated % .4e  (%d states)\n",
                f, pred, Jf - J0, nf)
    end
end