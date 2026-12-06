# Example: minimal cooling of a 1.4 Msun APR star without pairing.
#
# Physics: standard_physics() — modified Urca (n and p branches),
# nucleon bremsstrahlung (also of the unbound crust neutrons), direct Urca if
# allowed, plasmon decay and electron-ion bremsstrahlung in the crust,
# degenerate-fermion and ion heat capacities, core lepton conductivity, crust
# electron conductivity (Gnedin et al. 2001 + electron-electron), PCY97 iron
# envelope. No pairing: pass `superfluidity = Superfluidity(...)` to
# standard_physics for superfluid cooling (see the README).
#
# Usage (from the package folder):
#   julia --project=. examples/apr_minimal_cooling.jl /path/to/NSCool/EOS/APR_EOS_Cat.dat

using NSTherm
using NSTherm.Printf: @printf

path = length(ARGS) >= 1 ? ARGS[1] : error("give the path of NSCool's APR_EOS_Cat.dat")

eos = read_nscool_eos(path; name = "APR_Cat")
star = tov_for_mass(eos, 1.4)
grid = make_grid(star; ncell = 150, rho_b = 1e10)
println(star, "\n", grid)

physics = standard_physics(prescription = :yakovlev2001, envelope = PCY97Envelope(eta = 0.0))
model = ThermalModel(grid, physics)
res = evolve(model; ages_yr = 10 .^ range(0, 6.5; length = 27))

@printf("\nretcode %s, energy-balance violation %.1e\n", res.retcode, res.energy_violation)
println("   t [yr]     Ts_inf [K]   L_γ [erg/s]  L_ν [erg/s]")
for j in eachindex(res.t_yr)
    @printf("%10.3e  %10.4e  %10.3e  %10.3e\n", res.t_yr[j], res.Ts_inf[j], res.L_photon[j], res.L[:neutrino][j])
end
write_result(joinpath(@__DIR__, "apr_minimal_cooling"), res)
