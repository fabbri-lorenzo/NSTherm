# Optional tests on NSCool's APR table (set NSTHERM_APR_EOS to its path).

@testset "APR (NSCool table)" begin
    eos = read_nscool_eos(ENV["NSTHERM_APR_EOS"]; name = "APR_Cat")
    @test length(eos) == 241
    @test count(==(CORE), eos.region) == 179
    s = tov_for_mass(eos, 1.4)
    @test 11.0 < radius_km(s) < 12.0
    g = make_grid(s)
    model = ThermalModel(g, toy_physics())
    res = evolve(model; ages_yr = 10 .^ range(-2, 6; length = 17))
    @test res.retcode == "Success"
    @test res.energy_violation < 1e-4
end
