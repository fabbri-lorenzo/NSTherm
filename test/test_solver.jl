@testset "solver: analytic isothermal cooling" begin
    # C = C0, e^{2Φ} Q = Q0 (T̃/10⁹)^α in every cell, insulating surface:
    # the star stays isothermal and C0 dT̃/dt = −Q0 (T̃/10⁹)^α.
    g = make_grid(STAR; ncell = 60)
    C0, Q0, α = 1e19, 1e21, 8.0
    phys = Physics(heat_capacity = PowerLawHeatCapacity(C0 = C0, alpha = 0.0),
                   conductivity = PowerLawConductivity(K0 = 1e20, alpha = 0.0),
                   emissivity = RedshiftedPowerLawEmissivity(Q0 = Q0, alpha = α),
                   envelope = Insulating())
    model = ThermalModel(g, phys)
    t0 = 1e-6
    ages = [1e-3, 1.0, 1e3, 1e5]
    res = evolve(model; ages_yr = ages, T0 = 1e10, t0_yr = t0, reltol = 1e-9, abstol = 1e-9)
    k = Q0 / (C0 * 1e9)
    Tan(t) = 1e9 * (10.0^(1 - α) + (α - 1) * k * (yr_to_s(t) - yr_to_s(t0)))^(1 / (1 - α))
    for j in eachindex(ages)
        @test maximum(abs.(res.Ttilde[:, j] ./ Tan(ages[j]) .- 1)) < 1e-6
    end
    @test res.energy_violation < 1e-6
    @test res.retcode == "Success"
end

@testset "solver: conservative diffusion" begin
    # constant C and K, no sources, insulating surface: Σ ΔV C T̃ is conserved
    # and the profile relaxes to its volume-weighted mean.
    g = make_grid(STAR; ncell = 60)
    phys = Physics(heat_capacity = PowerLawHeatCapacity(C0 = 1e19, alpha = 0.0),
                   conductivity = PowerLawConductivity(K0 = 1e21, alpha = 0.0),
                   envelope = Insulating())
    model = ThermalModel(g, phys)
    T0 = [1e9 * (1 + 0.5 * z.r / g.R) for z in g.zones]
    res = evolve(model; ages_yr = [1e-2, 1e2, 1e6], T0 = T0, t0_yr = 1e-6,
                 reltol = 1e-9, abstol = 1e-9)
    E0 = sum(g.dV .* T0)
    for j in 1:3
        @test isapprox(sum(g.dV .* res.Ttilde[:, j]), E0; rtol = 1e-7)
    end
    @test maximum(abs.(res.Ttilde[:, end] ./ (E0 / sum(g.dV)) .- 1)) < 1e-6
end

@testset "solver: energy balance, reduced model, convergence" begin
    model = ThermalModel(GRID, toy_physics())
    ages = 10 .^ range(-2, 6; length = 33)
    res = evolve(model; ages_yr = ages)
    @test res.retcode == "Success"
    @test res.energy_violation < 1e-4
    @test issorted(res.Ts_inf; rev = true)
    @test all(res.Tb .> 0) && all(res.L_photon .> 0) && all(res.L[:neutrino] .>= 0)
    @test res.Ts_inf ≈ res.Ts .* GRID.ephi_R

    # after thermal relaxation the isothermal reduced model agrees
    iso = evolve_isothermal(model; ages_yr = ages)
    late = findall(>=(1e4), ages)
    @test maximum(abs.(res.Ts_inf[late] ./ iso.Ts_inf[late] .- 1)) < 2e-2

    # spatial convergence: tight away from thermal relaxation (t ≈ 10³ yr here),
    # second order during the relaxation drop
    agesc = [1.0, 100.0, 1e3, 1e4, 1e5]
    v(n) = Ts_inf_at(ThermalModel(make_grid(STAR; ncell = n), toy_physics()), agesc;
                     reltol = 1e-9, abstol = 1e-9)
    v80, v160, v640 = v(80), v(160), v(640)
    e80, e160 = abs.(v80 ./ v640 .- 1), abs.(v160 ./ v640 .- 1)
    @test maximum(e80[[1, 2, 4, 5]]) < 1e-3
    @test e80[3] / e160[3] > 3

    # temporal convergence of the default tolerance
    a = evolve(model; ages_yr = agesc, energy_check = false).Ts_inf
    b = Ts_inf_at(model, agesc; reltol = 1e-10, abstol = 1e-10)
    @test maximum(abs.(a ./ b .- 1)) < 1e-3

    # heating raises the temperature
    hot = Physics(heat_capacity = toy_physics().heat_capacity,
                  conductivity = toy_physics().conductivity,
                  emissivity = toy_physics().emissivity,
                  heating = ConstantHeating(H0 = 1e17),
                  envelope = IronEnvelopeGPE83())
    rh = evolve(ThermalModel(GRID, hot); ages_yr = agesc)
    @test all(rh.Ts_inf[3:end] .> b[3:end])
    @test rh.energy_violation < 1e-4
end
