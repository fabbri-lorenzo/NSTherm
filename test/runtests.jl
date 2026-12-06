using Test
using NSTherm
using NSTherm.Printf: @sprintf, @printf
const ForwardDiff = NSTherm.ForwardDiff

include("synthetic_eos.jl")

# Shared fixtures (built once)
const EOS = synthetic_eos()
const STAR = tov_for_mass(EOS, 1.0)
const GRID = make_grid(STAR; ncell = 120)

# Placeholder physics with realistic orders of magnitude
toy_physics(; Q0 = 1e21, envelope = IronEnvelopeGPE83()) = Physics(
    heat_capacity = Tuple(DegenerateFermionHeatCapacity(sp) for sp in (:e, :n, :p)),
    conductivity = PowerLawConductivity(K0 = 1e21, alpha = -1.0, beta = 0.5),
    emissivity = Restricted(PowerLawEmissivity(Q0 = Q0, alpha = 8.0), CORE),
    envelope = envelope)

@testset "NSTherm" begin
    include("test_interpolation.jl")
    include("test_eos.jl")
    include("test_tov.jl")
    include("test_grid.jl")
    include("test_physics.jl")
    include("test_physics_m2.jl")
    include("test_crust_physics.jl")
    include("test_ion_heat_capacity.jl")
    include("test_superfluidity.jl")
    include("test_axion.jl")
    include("test_axion_electron.jl")
    include("test_compose_bsk.jl")
    include("test_inference.jl")
    include("test_solver.jl")
    include("test_ad.jl")
    include("test_output.jl")
    include("test_regressions.jl")
    if haskey(ENV, "NSTHERM_APR_EOS")
        include("test_apr.jl")
        # the NSCool benchmark scripts and reference curves are local (benchmarks/ is not distributed)
        haskey(ENV, "NSTHERM_APR_PROFILE") &&
            isfile(joinpath(@__DIR__, "..", "benchmarks", "nscool_minimal_pairing", "run_benchmark.jl")) &&
            include("test_nscool_benchmark.jl")
    else
        @info "Skipping APR tests: set NSTHERM_APR_EOS to the path of NSCool's APR_EOS_Cat.dat"
    end
end
