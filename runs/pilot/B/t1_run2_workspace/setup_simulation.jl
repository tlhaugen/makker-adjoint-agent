using JutulDarcy, Jutul

# Domain
nx, ny, nz = 20, 20, 1
Lx, Ly, Lz = 1000.0, 1000.0, 100.0

# Convert to SI
meter = si_unit(:meter)
darcy = si_unit(:darcy)
bar = si_unit(:bar)
day = si_unit(:day)

# Grid and domain
grid = CartesianMesh((nx, ny, nz), (Lx, Ly, Lz) .* meter)
domain = reservoir_domain(grid; permeability = 0.1 * darcy, porosity = 0.2)

# Wells
Injector = setup_vertical_well(domain, 1, 1; name = :Injector)
Producer = setup_vertical_well(domain, nx, ny; name = :Producer)

# Fluid system: immiscible aqueous + vapor
# Phase order: (AqueousPhase(), VaporPhase())
rhoS = [1000.0, 700.0]  # kg/m^3, same as reservoir densities
system = ImmiscibleSystem((AqueousPhase(), VaporPhase()), reference_densities = rhoS)

# Build model
model, parameters = setup_reservoir_model(domain, system; wells = [Injector, Producer], extra_out = true)

# Check available parameters
println("Reservoir parameter keys: ", keys(parameters[:Reservoir]))
println("Injector parameter keys: ", keys(parameters[:Injector]))
println("Producer parameter keys: ", keys(parameters[:Producer]))

# Inspect the model to understand density/compressibility setup
println("Model equations keys: ", keys(model.models[:Reservoir].equations))
