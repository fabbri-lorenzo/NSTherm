# Optional regression test against NSCool (no pairing; crust neutrino emission
# by plasmon decay, electron-ion and nn bremsstrahlung on). Needs
# NSTHERM_APR_EOS and NSTHERM_APR_PROFILE (path of NSCool's
# TOV/Profile/Prof_APR_Cat_1.4.dat). Tolerances reflect the differences found
# in benchmarks/nscool_minimal_nopairing/README.md.

include(joinpath(@__DIR__, "..", "benchmarks", "nscool_minimal_nopairing", "run_benchmark.jl"))

@testset "NSCool benchmark, no pairing" begin
    eos = read_nscool_eos(ENV["NSTHERM_APR_EOS"])
    s = read_nscool_profile(ENV["NSTHERM_APR_PROFILE"], eos)
    grid = make_grid(s; ncell = 150)
    T0 = nscool_initial_profile(grid)
    ages = [0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]
    tol = [0.03, 0.01, 0.01, 0.06, 0.01, 0.01, 0.01, 0.01]
    bdir = joinpath(@__DIR__, "..", "benchmarks", "nscool_minimal_nopairing", "reference")
    for crust in (true, false)
        model = ThermalModel(grid, benchmark_physics(:nscool; crust_neutrinos = crust))
        res = evolve(model; ages_yr = ages, T0 = T0, t0_yr = 1e-12, energy_check = false)
        ref = read_nscool_teff(joinpath(bdir, crust ? "Teff_np_crust_vfine.dat" : "Teff_np_nocrust_vfine.dat"))
        for (j, t) in enumerate(ages)
            (crust || t >= 1e3) || continue       # without crust neutrinos: late times only
            @test isapprox(res.Ts_inf[j], loginterp(ref.t, ref.Ts_inf, t); rtol = tol[j])
        end
    end
end

# B0 with pairing (benchmarks/nscool_minimal_pairing/README.md): NSCool's choices
# against NSCool's `fine` run.
include(joinpath(@__DIR__, "..", "benchmarks", "nscool_minimal_pairing", "run_benchmark.jl"))

@testset "NSCool benchmark B0, pairing" begin
    eos = read_nscool_eos(ENV["NSTHERM_APR_EOS"])
    s = read_nscool_profile(ENV["NSTHERM_APR_PROFILE"], eos)
    grid = make_grid(s; ncell = 150)
    ages = [0.1, 1.0, 10.0, 42.0, 300.0, 1e3, 1e4, 1e5, 3e5]
    tol = [0.02, 0.01, 0.01, 0.07, 0.025, 0.015, 0.015, 0.015, 0.015]
    ref = read_nscool_teff(joinpath(@__DIR__, "..", "benchmarks", "nscool_minimal_pairing", "reference",
                                    "Teff_sf_fine.dat"))
    res = evolve(ThermalModel(grid, pairing_physics(:nscool)); ages_yr = ages,
                 T0 = nscool_initial_profile(grid), t0_yr = 1e-12, energy_check = false)
    for (j, t) in enumerate(ages)
        @test isapprox(res.Ts_inf[j], loginterp(ref.t, ref.Ts_inf, t); rtol = tol[j])
    end
end
