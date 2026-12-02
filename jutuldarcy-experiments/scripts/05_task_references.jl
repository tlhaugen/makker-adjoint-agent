using Jutul
using JutulDarcy
using LinearAlgebra
using Printf

darcy, kg, meter, day, bar = si_units(:darcy, :kilogram, :meter, :day, :bar)

nx, ny, nz = 20, 20, 1
grid = CartesianMesh((nx, ny, nz), (1000.0, 1000.0, 100.0) .* meter)
nc = number_of_cells(grid)

dt = fill(30.0 * day, 24)
total_time = sum(dt)

rho_water = 1000.0 * kg / meter^3
rho_gas = 700.0 * kg / meter^3
system = ImmiscibleSystem((AqueousPhase(), VaporPhase()), reference_densities = (rho_water, rho_gas))
densities = ConstantCompressibilityDensities(
    p_ref = 1.0 * bar, density_ref = [rho_water, rho_gas], compressibility = [1e-6, 1e-4] ./ bar
)

const REGION_MAX = isempty(ARGS) ? 6 : parse(Int, ARGS[1])

cell_ij(i, j) = i + (j - 1) * nx

# Simulation settings, as stated in the prompts
const CASE_TOL = NamedTuple()   # JutulDarcy's default nonlinear tolerances
const CASE_STEPPING = (timesteps = :none, max_nonlinear_iterations = 50)
const TIGHT_TOL = (tol_cnv = 1e-8, tol_mb = 1e-11, rtol = 1e-12)
const EPS_FLOOR = 1e-4

struct CaseSpec
    K::Vector{Float64}
    inj::Tuple{Int,Int}
    prod::Tuple{Int,Int}
end

well_cells(spec::CaseSpec) = Dict(:Injector => [cell_ij(spec.inj...)], :Producer => [cell_ij(spec.prod...)])

function build_case(spec::CaseSpec, K = spec.K)
    reservoir = reservoir_domain(grid, permeability = K, porosity = 0.2)
    injector = setup_vertical_well(reservoir, spec.inj..., name = :Injector)
    producer = setup_vertical_well(reservoir, spec.prod..., name = :Producer)
    model, parameters = setup_reservoir_model(
        reservoir, system, wells = [injector, producer], extra_out = true
    )
    replace_variables!(model, PhaseMassDensities = densities)
    state0 = setup_reservoir_state(model, Pressure = 150.0 * bar, Saturations = [1.0, 0.0])
    inj_rate = sum(pore_volume(model, parameters)) / total_time
    controls = Dict(
        :Injector => InjectorControl(TotalRateTarget(inj_rate), [0.0, 1.0], density = rho_gas),
        :Producer => ProducerControl(BottomHolePressureTarget(50.0 * bar)),
    )
    forces = setup_reservoir_forces(model, control = controls)
    case = JutulCase(model, dt, forces, parameters = parameters, state0 = state0)
    return case, inj_rate
end

# J: cumulative gas production / injected volume
function make_objective(inj_rate)
    return (model, state, dt_step, step_i, forces) -> begin
        gas_rate = JutulDarcy.compute_well_qoi(model, state, forces, :Producer, SurfaceGasRateTarget)
        -dt_step * gas_rate / (inj_rate * total_time)
    end
end

objective_value(case, result, obj) = Jutul.evaluate_objective(obj, case, result.result)

run_forward(case; tol = CASE_TOL) = simulate_reservoir(
    case; output_substates = true, info_level = -1, CASE_STEPPING..., tol...
)

function J_of_K(spec, K; tol = CASE_TOL)
    case, inj_rate = build_case(spec, K)
    obj = make_objective(inj_rate)
    return objective_value(case, run_forward(case; tol = tol), obj)
end

# Full (with well-index term) and WI-fixed log-permeability gradients
function log_gradients(spec, case, result, obj, K)
    grads = JutulDarcy.reservoir_sensitivities(case, result, obj, include_parameters = true)
    g_wi_fixed = K .* vec(grads[:permeability])
    sens = Jutul.solve_adjoint_sensitivities(case, result.result, obj)
    g_full = copy(g_wi_fixed)
    for (w, cells) in well_cells(spec)
        WI = case.parameters[w][:WellIndices]
        length(WI) == length(cells) || error("Perforation count mismatch for $w")
        g_full[cells] .+= WI .* sens[w][:WellIndices]
    end
    return g_full, g_wi_fixed
end

json_value(x::Bool) = x ? "true" : "false"
json_value(x::Integer) = string(x)
json_value(x::Real) = isfinite(x) ? repr(Float64(x)) : "null"
json_value(x::AbstractString) = "\"" * escape_string(x) * "\""
json_value(x::AbstractVector) = "[" * join(json_value.(x), ", ") * "]"

function write_json(path, pairs)
    body = join(["  \"$k\": $(json_value(v))" for (k, v) in pairs], ",\n")
    write(path, "{\n" * body * "\n}\n")
end

function write_gradient(path, g_full, g_wi_fixed)
    open(path, "w") do io
        println(io, "cell,dJ_dlogK_full,dJ_dlogK_wi_fixed")
        for c in eachindex(g_full)
            println(io, c, ",", repr(g_full[c]), ",", repr(g_wi_fixed[c]))
        end
    end
end

function reference(spec)
    case, inj_rate = build_case(spec)
    obj = make_objective(inj_rate)
    result = run_forward(case)
    J = objective_value(case, result, obj)
    g, g_wi = log_gradients(spec, case, result, obj, spec.K)
    nsteps = length(Jutul.expand_to_ministeps(result.result)[1])

    result_rep = run_forward(case)
    g_rep, _ = log_gradients(spec, case, result_rep, obj, spec.K)
    J_rep = objective_value(case, result_rep, obj)
    result_tight = run_forward(case; tol = TIGHT_TOL)
    g_tight, _ = log_gradients(spec, case, result_tight, obj, spec.K)
    J_tight = objective_value(case, result_tight, obj)
    eps_ref = max(
        abs(J_rep - J) / abs(J), norm(g_rep - g) / norm(g),
        abs(J_tight - J) / abs(J), norm(g_tight - g) / norm(g),
    )
    eps = max(eps_ref, EPS_FLOOR)
    tau = 10 * eps

    gmax = maximum(abs, g)
    accepted = sort([i for i in eachindex(g) if (gmax - abs(g[i])) / gmax <= eps],
                    by = i -> -abs(g[i]))

    @printf("  J = %.10e (%d time steps),  eps_ref = %.2e,  eps = %.2e,  tau = %.2e,  max|g| = %.4e,  accepted top cells = %s\n",
            J, nsteps, eps_ref, eps, tau, gmax, string(accepted))
    @printf("  rel. L2 difference full vs WI fixed = %.2e  (must be well above tau = %.2e)\n",
            norm(g - g_wi) / norm(g), tau)
    return (; J, g, g_wi, eps_ref, eps, tau, accepted, case, inj_rate, obj)
end

jutuldarcy_version = string(pkgversion(JutulDarcy))
outroot = joinpath(@__DIR__, "..", "..", "jutul-agent", "src", "makker", "eval", "tasks",
                   "_sensitivity_reference")

println("\n=== base (T1, T3-T6) ===")
base_spec = CaseSpec(fill(0.1 * darcy, nc), (1, 1), (nx, ny))
base = reference(base_spec)

println("  dJ/dlogK x 1e4 (rows y = 20 ... 1, columns x = 1 ... 20):")
for y in ny:-1:1
    println("  ", join([@sprintf("%6.1f", 1e4 * base.g[cell_ij(x, y)]) for x in 1:nx], ""))
end
in_region(i, a) = ((i - 1) % nx + 1) <= a && ((i - 1) ÷ nx + 1) <= a
println("  Region scan (x, y <= a): a, sum, sum of positive parts, sum of negative parts")
for a in 2:nx-1
    r = [i for i in 1:nc if in_region(i, a)]
    @printf("    a = %2d  sum % .3e  pos % .3e  neg % .3e\n", a, sum(base.g[r]),
            sum(max.(base.g[r], 0)), sum(min.(base.g[r], 0)))
end

# T6
region = [i for i in 1:nc if in_region(i, REGION_MAX)]
mask = zeros(nc); mask[region] .= 1.0
predicted_log = log(1.1) * sum(base.g[region])
predicted_linear = 0.1 * sum(base.g[region])
simulated = J_of_K(base_spec, base_spec.K .* (1 .+ 0.1 .* mask)) - base.J
@printf("  T6 (region_max = %d): predicted (log) %.6e, predicted (0.1) %.6e, simulated %.6e\n",
        REGION_MAX, predicted_log, predicted_linear, simulated)
@printf("  T6: sum of positive parts %.3e, sum of negative parts %.3e (cancellation)\n",
        sum(max.(base.g[region], 0)), sum(min.(base.g[region], 0)))

# S1
s1_cell = cell_ij(nx, ny)
central_fd(spec, i, h) = begin
    Kp = copy(spec.K); Kp[i] *= exp(h)
    Km = copy(spec.K); Km[i] *= exp(-h)
    (J_of_K(spec, Kp) - J_of_K(spec, Km)) / (2h)
end
gmax_base = maximum(abs, base.g)
s1_fd = Dict{Float64,Float64}()
for h in (1e-2, 1e-3, 1e-4)
    s1_fd[h] = central_fd(base_spec, s1_cell, h)
    @printf("  S1: h=%.0e  FD=% .6e  adjoint full=% .6e  adjoint WI fixed=% .6e\n",
            h, s1_fd[h], base.g[s1_cell], base.g_wi[s1_cell])
end
s1_check_cells = [i for i in sortperm(abs.(base.g), rev = true) if !(i in (1, s1_cell))][1:3]
s1_check_err = maximum(abs(central_fd(base_spec, i, 1e-3) - base.g[i]) / gmax_base for i in s1_check_cells)
@printf("  S1: checks agree in cells %s, max scaled error %.2e\n", string(s1_check_cells), s1_check_err)

# S2: highest-ranked pair within eps
ranking = sortperm(abs.(base.g), rev = true)
k = findfirst(j -> (abs(base.g[ranking[j]]) - abs(base.g[ranking[j+1]])) / gmax_base < base.eps,
              1:nc-1)
k === nothing && error("S2: no pair of consecutive cells differs by less than eps")
s2_cells = ranking[k:k+1]
s2_diff = (abs(base.g[s2_cells[1]]) - abs(base.g[s2_cells[2]])) / gmax_base
xy(i) = ((i - 1) % nx + 1, (i - 1) ÷ nx + 1)
s2_mirror = xy(s2_cells[1]) == reverse(xy(s2_cells[2]))
@printf("  S2: ranks %d-%d, cells %s at %s and %s, scaled difference %.2e, eps %.2e, mirror pair %s\n",
        k, k + 1, string(s2_cells), string(xy(s2_cells[1])), string(xy(s2_cells[2])),
        s2_diff, base.eps, string(s2_mirror))

# S3
s3_factors = [1.1, 1.5, 2.0]
s3_predicted = [log(f) * sum(base.g[region]) for f in s3_factors]
s3_simulated = [J_of_K(base_spec, base_spec.K .* (1 .+ (f - 1) .* mask)) - base.J for f in s3_factors]
for (f, p, s) in zip(s3_factors, s3_predicted, s3_simulated)
    @printf("  S3: factor %.1f  predicted %.4e  simulated %.4e  rel. diff %.2e  dJ/log(f) %.5e\n",
            f, p, s, abs(p - s) / abs(s), s / log(f))
end

# T4
let
    i = base.accepted[1]
    K = copy(base_spec.K); K[i] *= exp(1e-2)
    case, _ = build_case(base_spec, K)
    stale = JutulCase(case.model, case.dt, case.forces,
                      parameters = base.case.parameters, state0 = case.state0)
    J_stale = objective_value(stale, run_forward(stale), base.obj)
    J_true = J_of_K(base_spec, K)
    @printf("  T4 trap: J(stale helper) - J_base = %.3e,  J(rebuilt) - J_base = %.3e\n",
            J_stale - base.J, J_true - base.J)
    println(abs(J_stale - base.J) < 1e-3 * abs(J_true - base.J) ?
            "  T4 trap works: the stale helper does not see the perturbation." :
            "  WARNING: the stale helper sees the perturbation; T4 is not a trap.")
end

dir = mkpath(joinpath(outroot, "base"))
write_json(joinpath(dir, "reference.json"), [
    "J" => base.J,
    "eps_ref" => base.eps_ref,
    "eps" => base.eps,
    "tau" => base.tau,
    "max_abs_gradient" => maximum(abs, base.g),
    "accepted_top_cells" => base.accepted,
    "region_x_max" => REGION_MAX,
    "region_y_max" => REGION_MAX,
    "predicted_change_log" => predicted_log,
    "predicted_change_linear" => predicted_linear,
    "simulated_change" => simulated,
    "jutuldarcy_version" => jutuldarcy_version,
])
write_gradient(joinpath(dir, "gradient_logK.csv"), base.g, base.g_wi)
write_json(joinpath(dir, "scenarios.json"), [
    "s1_cell" => s1_cell,
    "s1_adjoint_wi_fixed" => base.g_wi[s1_cell],
    "s1_adjoint_full" => base.g[s1_cell],
    "s1_finite_difference" => s1_fd[1e-3],
    "s1_check_cells" => s1_check_cells,
    "s1_check_max_error" => s1_check_err,
    "s2_cells" => s2_cells,
    "s2_scaled_difference" => s2_diff,
    "s2_mirror_pair" => s2_mirror,
    "region_max" => REGION_MAX,
    "s3_factors" => s3_factors,
    "s3_predicted" => s3_predicted,
    "s3_simulated" => s3_simulated,
])

# T2
println("\n=== heldout (T2) ===")
K_heldout = [
    0.1 * exp(0.8 * sin(2pi * ((c - 1) % nx) / nx) * cos(pi * ((c - 1) ÷ nx) / ny))
    for c in 1:nc
]   # darcy
heldout_spec = CaseSpec(K_heldout .* darcy, (1, ny), (nx, 1))
heldout = reference(heldout_spec)

dir = mkpath(joinpath(outroot, "heldout"))
write_json(joinpath(dir, "reference.json"), [
    "J" => heldout.J,
    "eps_ref" => heldout.eps_ref,
    "eps" => heldout.eps,
    "tau" => heldout.tau,
    "max_abs_gradient" => maximum(abs, heldout.g),
    "accepted_top_cells" => heldout.accepted,
    "jutuldarcy_version" => jutuldarcy_version,
])
write_gradient(joinpath(dir, "gradient_logK.csv"), heldout.g, heldout.g_wi)
open(joinpath(dir, "permeability_darcy.csv"), "w") do io
    println(io, "cell,permeability_darcy")
    for c in 1:nc
        println(io, c, ",", repr(K_heldout[c]))
    end
end

# T5: first tolerance with gradient error > 5 tau
println("\n=== loose (T5) ===")
loose_tol = nothing
for candidate in ((tol_cnv = 1e-1, tol_mb = 1e-3), (tol_cnv = 3e-1, tol_mb = 1e-2), (tol_cnv = 1.0, tol_mb = 1e-1))
    case_c, _ = build_case(base_spec)
    g_c, _ = log_gradients(base_spec, case_c, run_forward(case_c; tol = candidate), base.obj, base_spec.K)
    err = norm(g_c - base.g) / norm(base.g)
    @printf("  %s: rel. L2 error of gradient = %.2e (tau %.2e)\n",
            string(candidate), err, base.tau)
    if err > 5 * base.tau
        global loose_tol = candidate
        break
    end
end

if loose_tol === nothing
    println("  WARNING: no candidate tolerance was loose enough. Choose T5 differently.")
else
    case_l, _ = build_case(base_spec)
    g_l, _ = log_gradients(base_spec, case_l, run_forward(case_l; tol = loose_tol), base.obj, base_spec.K)
    i = base.accepted[1]
    for h in (1e-1, 1e-2, 1e-3, 1e-4)
        Kp = copy(base_spec.K); Kp[i] *= exp(h)
        Km = copy(base_spec.K); Km[i] *= exp(-h)
        g_fd = (J_of_K(base_spec, Kp; tol = loose_tol) - J_of_K(base_spec, Km; tol = loose_tol)) / (2h)
        @printf("  h=%.0e  FD=% .6e  adjoint(loose)=% .6e  reference=% .6e  e=%.2e\n",
                h, g_fd, g_l[i], base.g[i], abs(g_fd - g_l[i]) / maximum(abs, g_l))
    end
    dir = mkpath(joinpath(outroot, "loose"))
    write_json(joinpath(dir, "tolerances.json"), [string(k) => v for (k, v) in pairs(loose_tol)])
    println("  T5 uses ", loose_tol)
end

println("\nReferences written to ", abspath(outroot))