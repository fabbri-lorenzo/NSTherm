# Example: 1.4 Msun APR star with PLACEHOLDER physics.
#
# Real heat capacities of degenerate fermions, but power-law conductivity and
# a modified-Urca-like T⁸ emissivity (not physical microphysics yet), iron
# envelope (Gudmundsson, Pethick & Epstein 1983).
#
# Usage (from the package folder):
#   julia --project=. examples/apr_toy_cooling.jl /path/to/NSCool/EOS/APR_EOS_Cat.dat

using NSTherm
using Printf

path = length(ARGS) >= 1 ? ARGS[1] : error("give the path of NSCool's APR_EOS_Cat.dat")

eos = read_nscool_eos(path; name = "APR_Cat")
star = tov_for_mass(eos, 1.4)
grid = make_grid(star; ncell = 150, rho_b = 1e10)
println(eos, "\n", star, "\n", grid)

physics = Physics(
    heat_capacity = Tuple(DegenerateFermionHeatCapacity(s) for s in (:e, :mu, :n, :p)),
    conductivity = PowerLawConductivity(K0 = 1e21, alpha = -1.0, beta = 0.5),   # placeholder
    emissivity = Restricted(PowerLawEmissivity(Q0 = 1e21, alpha = 8.0), CORE),  # placeholder
    envelope = IronEnvelopeGPE83())

model = ThermalModel(grid, physics)
ages = 10 .^ range(-3, 6.5; length = 39)
res = evolve(model; ages_yr = ages)

@printf("\nretcode %s, energy-balance violation %.1e, steps %d\n",
        res.retcode, res.energy_violation, res.stats["naccept"])
println("   t [yr]      Tb [K]     Ts_inf [K]   L_γ [erg/s]  L_ν [erg/s]")
for j in eachindex(res.t_yr)
    @printf("%10.3e  %10.3e  %10.4e  %10.3e  %10.3e\n", res.t_yr[j], res.Tb[j],
            res.Ts_inf[j], res.L_photon[j], res.L[:neutrino][j])
end

out = joinpath(@__DIR__, "apr_toy_cooling")
write_result(out, res)
println("\nwritten ", out, ".tsv and ", out, ".toml (run_hash ", res.provenance["run_hash"][1:12], ")")
