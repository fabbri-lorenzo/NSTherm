@testset "physics modules" begin
    zcore = ZoneProps(5e14, 1e34, 3e38, 5e5, 0.6, CORE, synthetic_comp(5e14))
    zcrust = ZoneProps(1e12, 1e30, 6e35, 1.1e6, 0.8, INNER_CRUST, synthetic_comp(1e12))
    T = 1e9

    # degenerate fermion heat capacity
    n = zcore.comp.Ye * zcore.nb
    pF = Const.hbar * cbrt(3π^2 * n)
    me_eff = sqrt(Const.me^2 + (pF / Const.c)^2)
    @test heat_capacity(DegenerateFermionHeatCapacity(:e), T, zcore) ≈
          me_eff * pF * Const.kB^2 * T / (3Const.hbar^3)
    # equivalent form π² n k_B² T m*/p_F² for nucleons
    nn = zcore.comp.Yn * zcore.nb
    pFn = Const.hbar * cbrt(3π^2 * nn)
    @test heat_capacity(DegenerateFermionHeatCapacity(:n), T, zcore) ≈
          π^2 * nn * Const.kB^2 * T * zcore.comp.mstn * Const.mn / pFn^2
    @test heat_capacity(DegenerateFermionHeatCapacity(:p), T, zcrust) == 0
    @test heat_capacity(DegenerateFermionHeatCapacity(:n), T, zcrust) > 0   # dripped neutrons
    @test_throws ArgumentError DegenerateFermionHeatCapacity(:x)

    # region restriction
    q = Restricted(PowerLawEmissivity(Q0 = 1e21), CORE)
    @test emissivity(q, 1e9, zcore) ≈ 1e21 * (zcore.nb / Const.n0)^0
    @test emissivity(q, 1e9, zcrust) == 0
    @test channel(Restricted(PowerLawEmissivity(Q0 = 1.0, channel = :axion), CORE)) == :axion

    # envelope: GPE83 inversion
    env = IronEnvelopeGPE83()
    for Tb in (1e7, 1e8, 1e9), gs in (1e14, 2.4e14)
        Ts = surface_temperature(env, Tb, gs)
        @test 1.288e8 * ((Ts / 1e6)^4 / (gs / 1e14))^0.455 ≈ Tb
    end
    @test envelope_density(env) == 1e10
    @test surface_luminosity(Insulating(), 1e8, GRID) == 0

    # physics bundle validation
    @test_throws ArgumentError Physics(heat_capacity = PowerLawEmissivity(Q0 = 1.0),
                                       conductivity = PowerLawConductivity(K0 = 1.0),
                                       envelope = Blackbody())
    @test_throws ArgumentError Physics(heat_capacity = (), conductivity = PowerLawConductivity(K0 = 1.0),
                                       envelope = Blackbody())

    # registry
    m = build_module(:emissivity, "power_law"; Q0 = 2.0, alpha = 6.0)
    @test m isa PowerLawEmissivity && m.alpha == 6.0
    @test_throws ArgumentError build_module(:emissivity, "does_not_exist")
    @test "iron_gpe83" in registered(:envelope)
    @test build_module(:heat_capacity, "degenerate_fermion"; species = :mu) isa DegenerateFermionHeatCapacity

    # envelope reference density must match the grid boundary
    g9 = make_grid(STAR; ncell = 40, rho_b = 1e9)
    @test_throws ArgumentError ThermalModel(g9, toy_physics())
    @test ThermalModel(g9, toy_physics(envelope = Blackbody())) isa ThermalModel

    d = describe(toy_physics())
    @test d["envelope"]["module"] == "IronEnvelopeGPE83"
    @test length(d["heat_capacity"]) == 3
end
