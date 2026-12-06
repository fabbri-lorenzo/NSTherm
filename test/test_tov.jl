@testset "TOV: constant-density star (Schwarzschild interior solution)" begin
    ρ0 = 1e15
    c2 = Const.c^2
    Pc = 0.2 * ρ0 * c2                                     # strongly relativistic
    P = Pc .* 10 .^ range(-14, 0.05; length = 400)
    rho = ρ0 .* (1 .+ 1e-13 .* (1:400))
    eos = EOSTable(rho, P, rho ./ Const.mu; name = "incompressible")
    s = solve_tov(eos, Pc)

    p = Pc / (ρ0 * c2)
    y = (1 + p) / (1 + 3p)                                 # sqrt(1 − 2GM/Rc²)
    u = (1 - y^2) / 2
    R = sqrt(u * 3c2 / (4π * Const.G * ρ0))
    M = 4π / 3 * ρ0 * R^3
    k = 8π * Const.G * ρ0 / (3c2)
    V = 4π * (asin(sqrt(k) * R) - sqrt(k) * R * sqrt(1 - k * R^2)) / (2k^1.5)

    @test isapprox(s.R, R; rtol = 3e-7)
    @test isapprox(s.M, M; rtol = 3e-7)
    @test isapprox(s.V[end], V; rtol = 1e-6)
    @test isapprox(s.A, ρ0 / Const.mu * V; rtol = 1e-6)
    @test isapprox(exp(s.phi[1]), 1.5y - 0.5; rtol = 1e-6)  # e^{Φ} at the centre
    @test isapprox(exp(2s.phi[end]), 1 - 2u; rtol = 3e-7)

    # interior profile r(P) (well conditioned also near the surface)
    ran(P) = sqrt((1 - (y * (ρ0 * c2 + 3P) / (ρ0 * c2 + P))^2) / k)
    idx = 2:5:length(s.r)
    @test maximum(abs.(s.r[idx] ./ ran.(s.P[idx]) .- 1)) < 1e-6
end

@testset "TOV: mass targeting and ordering" begin
    s = STAR
    @test isapprox(mass_msun(s), 1.0; rtol = 1e-9)
    M, R = mass_radius(EOS, s.Pc)
    @test isapprox(M, s.M; rtol = 1e-12) && isapprox(R, s.R; rtol = 1e-12)
    @test s.r[1] == 0 && issorted(s.r) && issorted(s.a) && issorted(s.V)
    @test issorted(s.P; rev = true)
    @test all(s.m .<= s.M * (1 + 1e-12))
    @test_throws ErrorException tov_for_mass(EOS, 5.0)     # above the maximum mass
end
