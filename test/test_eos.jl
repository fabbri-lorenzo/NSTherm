@testset "legacy NSCool EOS reader" begin
    path = tempname()
    open(path, "w") do io
        println(io, "  3  6  3     Itext Imax Icore")
        println(io, "")
        println(io, "   test table")
        println(io, "   Rho  Press  nbar ...")
        for (rho, P, nb) in ((1.0e15, 1.0e35, 0.6), (5.0e14, 2.0e34, 0.3), (2.0e14, 2.0e33, 0.12))
            vals = (rho, P, nb, 0.05, 0.01, 0.94, 0.06, 0, 0, 0, 0, 0.8, 0.7, 0, 0, 0, 0)
            println(io, join((@sprintf("%.4E", v) for v in vals), " "))
        end
        println(io, " 1.0E+14  6.0D+32  6.0E-02  \t 800  200  40")
        println(io, " 5.4E+11  7.0E+29  3.2E-04    180  116  40   \\ phase transition comment")
        println(io, " 1.0E+04  1.0E+20  6.0E-12     56   56  26")
        println(io, "")
        println(io, " 9.9E+20  9.9E+20  9.9E+20  1 1 1   notes after the table are ignored")
    end
    eos = read_nscool_eos(path; name = "test")
    @test length(eos) == 6
    @test eos.rho[1] == 1e4 && eos.rho[end] == 1e15        # sorted by pressure
    @test count(==(CORE), eos.region) == 3
    @test eos.region[1] == OUTER_CRUST
    @test eos.region[2] == INNER_CRUST && eos.region[3] == INNER_CRUST
    @test eos.P[3] == 6.0e32                               # Fortran D exponent
    c = eos.comp[3]
    @test c.Ye ≈ 40 / 800 && c.Yn ≈ 600 / 800 && c.Z == 40 && c.A_ion == 200
    @test eos.comp[end].mstp == 0.8 && eos.comp[end].mstn == 0.7 && eos.comp[end].Ymu == 0.01
    @test eos.nb[end] ≈ 0.6e39
    @test crust_core_pressure(eos) ≈ sqrt(6.0e32 * 2.0e33)
    @test eos.h[1] == 0 && issorted(eos.h)
    @test c.mstn == 1.0                                    # crust m*_n = 1 by default
    e2 = read_nscool_eos(path; name = "test", crust_mstn = nscool_crust_mstn)
    kfn = cbrt(3π^2 * (600 / 800) * 6.0e-2)                # dripped neutrons, fm⁻¹
    @test e2.comp[3].mstn ≈ min(1, 1.09 - 0.11kfn)
    @test e2.comp[1].mstn == 1.0 && e2.comp[end].mstn == 0.7   # outer crust, core unchanged
    @test nscool_crust_mstn(1.5) ≈ 0.925 && nscool_crust_mstn(0.5) == 1.0
end

@testset "pseudo-enthalpy" begin
    # nearly constant density: h = ln[(ρc² + P)/(ρc² + P₁)]
    ρ0 = 1e15
    P = 10 .^ range(20, 35; length = 200)
    rho = ρ0 .* (1 .+ 1e-12 .* (1:200))
    eos = EOSTable(rho, P, rho ./ Const.mu)
    c2 = Const.c^2
    @test maximum(abs.(eos.h .- log.((ρ0 * c2 .+ P) ./ (ρ0 * c2 + P[1])))) < 1e-9
end
