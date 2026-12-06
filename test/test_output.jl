@testset "provenance and output files" begin
    ages = [1.0, 1e3, 1e5]
    r1 = evolve(ThermalModel(GRID, toy_physics()); ages_yr = ages)
    r2 = evolve(ThermalModel(GRID, toy_physics()); ages_yr = ages)
    r3 = evolve(ThermalModel(GRID, toy_physics(Q0 = 2e21)); ages_yr = ages)
    @test r1.provenance["run_hash"] == r2.provenance["run_hash"]
    @test r1.provenance["run_hash"] != r3.provenance["run_hash"]

    prefix = joinpath(mktempdir(), "run")
    write_result(prefix, r1)
    @test isfile(prefix * ".tsv") && isfile(prefix * ".toml")
    meta = NSTherm.TOML.parsefile(prefix * ".toml")
    @test meta["run_hash"] == r1.provenance["run_hash"]
    @test meta["structure"]["M_msun"] ≈ 1.0
    @test meta["physics"]["envelope"]["module"] == "IronEnvelopeGPE83"
    @test meta["result"]["energy_violation"] < 1e-4
    lines = filter(l -> !startswith(l, "#"), readlines(prefix * ".tsv"))
    @test split(lines[1], '\t')[1:4] == ["t_yr", "Tb", "Ts", "Ts_inf"]
    @test length(lines) == 1 + length(ages)
    @test parse(Float64, split(lines[2], '\t')[4]) ≈ r1.Ts_inf[1] rtol = 1e-7
end
