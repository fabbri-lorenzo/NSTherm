# Ion heat capacity: harmonic bcc Coulomb crystal (tools/coulomb_crystal_phonons.jl)
# and classical OCP liquid (tools/ocp_liquid_mc.jl, tools/fit_ocp_liquid.jl).

@testset "harmonic Coulomb crystal heat capacity" begin
    cv = NSTherm.coulomb_crystal_cv
    # Brillouin-zone quadrature (128³ grid) printed by the generator
    for (t, ref) in ((0.02, 2.2137337e-02), (0.05, 2.7846210e-01), (0.1, 9.1291877e-01),
                     (0.2, 1.8233784e+00), (0.5, 2.7030127e+00), (1.0, 2.9191330e+00),
                     (3.0, 2.9907720e+00), (10.0, 2.9991669e+00))
        @test cv(t) ≈ ref rtol = 2e-5
    end
    # moments of the phonon spectrum: Kohn sum rule and the known u₁
    @test NSTherm.BCC_U2 ≈ 1 / 3 rtol = 1e-8
    @test NSTherm.BCC_U1 ≈ 0.5113875 rtol = 1e-6         # Potekhin & Chabrier 2000, Table II
    @test NSTherm.BCC_UM1 ≈ 2.79855 rtol = 1e-4           # (grid value, converges as Nk⁻²)
    @test NSTherm.BCC_UM2 ≈ 12.973 rtol = 0.015           # (grid value, converges as Nk⁻¹)
    # Debye-equivalent temperature of the T³ law: Θ_D ≈ 0.45 T_p (review Sect. 2.3)
    @test cbrt(12π^4 / 5 / NSTherm.BCC_CV_LOW_A) ≈ 0.4532 atol = 5e-4
    @test cv(1e-4) / 1e-12 ≈ NSTherm.BCC_CV_LOW_A rtol = 1e-5
    @test cv(1e3) ≈ 3 rtol = 1e-6
    # continuity of value and slope at the joins
    for t in (NSTherm.BCC_CV_TLO, NSTherm.BCC_CV_THI)
        @test cv(t * (1 - 1e-10)) ≈ cv(t * (1 + 1e-10)) rtol = 1e-6
        dl(x) = ForwardDiff.derivative(cv, x) * x / cv(x)
        @test dl(t * 0.999) ≈ dl(t * 1.001) rtol = 2e-2
    end
    # monotone
    ts = 10 .^ range(-3, 2; length = 400)
    @test issorted(cv.(ts))
    # Baiko, Potekhin & Yakovlev (2001) harmonic-lattice curve, digitized from
    # Fig. 2 of Potekhin & Chabrier (2010): (η = T_p/T, C/Nk)
    for (η, ref) in ((1.02, 2.92), (2.25, 2.65), (4.30, 2.04), (30.1, 0.1014),
                     (57.6, 0.01435), (97.4, 0.00277))
        @test cv(1 / η) ≈ ref rtol = 0.03
    end
end

@testset "anharmonic Coulomb crystal correction" begin
    ca = NSTherm.coulomb_crystal_cv_anharmonic
    a1, a2, a3 = NSTherm.ANH_A
    for G in (175.0, 1000.0)
        @test ca(G, 1e-3) ≈ 2a1 / G + 3a2 / G^2 + 4a3 / G^3 rtol = 1e-5    # classical limit
    end
    @test ca(175.0, 1e-3) ≈ 0.2805 atol = 1e-3
    # Potekhin & Chabrier (2010) Fig. 2, solid lines, digitized: (Γ, η, C/Nk)
    for (G, η, ref) in ((175.0, 5.0, 0.284), (175.0, 10.0, 0.313), (175.0, 20.0, 0.0874),
                        (1000.0, 10.0, 0.034), (1000.0, 20.0, 0.0116))
        @test ca(G, η) ≈ ref rtol = 0.05
    end
    # C = -(f' + f'') in ln T for f_ah (zero-point term gives no heat capacity)
    f(y; G0 = 300.0, η0 = 4.0) = (G = G0 * exp(-y); η = η0 * exp(-y);
        -(a1 / G + a2 / (2G^2) + a3 / (3G^3)) * exp(-NSTherm.ANH_C1 * η^2) - NSTherm.ANH_B1 * η^2 / G)
    d1 = ForwardDiff.derivative(f, 0.0)
    d2 = ForwardDiff.derivative(y -> ForwardDiff.derivative(f, y), 0.0)
    @test ca(300.0, 4.0) ≈ -(d1 + d2) rtol = 1e-10
end

@testset "OCP liquid excess energy and heat capacity" begin
    u, c = NSTherm.ocp_liquid_u_excess, NSTherm.ocp_liquid_cv_excess
    umc, cmc = NSTherm.ocp_liquid_u_excess_mc, NSTherm.ocp_liquid_cv_excess_mc
    # own Monte Carlo (N = 250) against Potekhin & Chabrier (2000)
    for G in (5.0, 10.0, 20.0, 50.0, 100.0, 140.0, 175.0)
        @test cmc(G) ≈ c(G) rtol = 0.012
        @test umc(G) ≈ u(G) atol = 0.004
    end
    # Debye-Hückel limit
    for G in (1e-6, 1e-4)
        @test u(G) / (-sqrt(3) / 2 * G^1.5) ≈ 1 rtol = 0.02
        @test c(G) / (sqrt(3) / 4 * G^1.5) ≈ 1 rtol = 0.02
    end
    # strongly coupled liquid: u ≈ -0.9 Γ, c rises towards ≈ 2 near melting
    @test -0.92 < u(175.0) / 175 < -0.86
    @test 1.5 < c(175.0) < 2.2
    Gs = 10 .^ range(-2, log10(200); length = 200)
    @test all(c.(Gs) .> 0) && issorted(c.(Gs))
    # c = u - Γ du/dΓ (analytic derivative in the code)
    for G in (0.7, 7.0, 70.0), (uu, cc) in ((u, c), (umc, cmc))
        @test cc(G) ≈ uu(G) - G * ForwardDiff.derivative(uu, G) rtol = 1e-10
    end
    @test umc(1e-4) / (-sqrt(3) / 2 * 1e-6) ≈ 1 rtol = 0.02
end

@testset "electron polarization (Potekhin & Chabrier 2000)" begin
    fs, fl = NSTherm.polarization_f_solid, NSTherm.polarization_f_liquid
    # Fig. 6: log10(-f_ie/Γ) of the classical bcc crystal at Γ = 1000
    @test log10(-fs(1000.0, 0.0, 100.0, 26.0) / 1000) ≈ -1.79 atol = 0.05
    @test log10(-fs(1000.0, 0.0, 10.0, 6.0) / 1000) ≈ -2.42 atol = 0.05
    # Fig. 3: log10(-u_ie/Γ), u_ie = ∂f_ie/∂ln Γ in the liquid
    uie(G, xr, Z) = (Ge = G / Z^(5 / 3); ForwardDiff.derivative(l -> fl(exp(l), 0.014005 / xr, xr, Z), log(Ge)) / G)
    @test log10(-uie(150.0, 10.0, 26.0)) ≈ -1.8 atol = 0.05
    @test log10(-uie(150.0, 0.1, 6.0)) ≈ -1.2 atol = 0.05
    @test log10(-uie(0.01, 0.014, 6.0)) ≈ -1.78 atol = 0.06
    @test log10(-uie(100.0, 0.014, 6.0)) ≈ -0.38 atol = 0.05
    # heat capacity: C = -Γ_e² f'' for the liquid; Q(η) → classical value at η → 0
    Ge, rs, xr, Z = 0.05, 2.8e-4, 50.0, 40.0
    f2 = ForwardDiff.derivative(g -> ForwardDiff.derivative(h -> fl(h, rs, xr, Z), g), Ge)
    @test NSTherm.polarization_cv_liquid(Ge, rs, xr, Z) ≈ -Ge^2 * f2 rtol = 1e-10
    s = 1 / (1 + 0.01 * log(Z)^1.5 + 0.097 / Z^2)
    cls = NSTherm.polarization_cv_solid(300.0, 1e-4, xr, Z)
    # classical crystal: f = -f∞Γ - K, K = f∞AΓ^{1-s} → C = -K s(1-s) (small, negative)
    finf = -fs(1e30, 0.0, xr, Z) / 1e30
    K = -fs(300.0, 0.0, xr, Z) - finf * 300
    @test cls ≈ -K * s * (1 - s) rtol = 1e-6
    @test -0.05 < cls < 0
    @test abs(NSTherm.polarization_cv_solid(1e5, 200.0, xr, Z)) < 1e-6  # quantum limit (PC2010 Q)
end

@testset "IonHeatCapacity module" begin
    comp = (Ye = 26 / 56, Ymu = 0.0, Yn = 0.0, Yp = 0.0, mstn = 1.0, mstp = 1.0,
            A_cell = 56.0, A_ion = 56.0, Z = 26.0)
    z = ZoneProps(1e10, 1e28, 1e10 / Const.mu, 1.1e6, 0.8, OUTER_CRUST, comp)
    ni = z.nb / 56
    ai = cbrt(3 / (4π * ni))
    Gam(T) = 26^2 * Const.e^2 / (ai * Const.kB * T)
    Tp = Const.hbar * sqrt(4π * 26^2 * Const.e^2 * ni / (56 * Const.mu)) / Const.kB
    ic = IonHeatCapacity()
    Tliq = 2 * 26^2 * Const.e^2 / (ai * Const.kB * 175)          # Γ = 87.5
    @test heat_capacity(IonHeatCapacity(liquid = :classical_ocp, polarization = false), Tliq, z) ≈
          ni * Const.kB * (1.5 + NSTherm.ocp_liquid_cv_excess(Gam(Tliq)))
    @test heat_capacity(IonHeatCapacity(liquid = :ocp_mc, polarization = false), Tliq, z) ≈
          ni * Const.kB * (1.5 + NSTherm.ocp_liquid_cv_excess_mc(Gam(Tliq)) - (Tp / Tliq)^2 / 12)
    ne = 26ni; ae = cbrt(3 / (4π * ne)); xr = Const.hbar * cbrt(3π^2 * ne) / (Const.me * Const.c)
    cie = NSTherm.polarization_cv_liquid(Const.e^2 / (ae * Const.kB * Tliq), ae / NSTherm.BOHR_RADIUS, xr, 26.0)
    @test -0.2 < cie < 0
    @test heat_capacity(ic, Tliq, z) ≈
          ni * Const.kB * (1.5 + NSTherm.ocp_liquid_cv_excess(Gam(Tliq)) - (Tp / Tliq)^2 / 12 + cie)
    @test heat_capacity(IonHeatCapacity(liquid = :ideal), Tliq, z) ≈ 1.5 * ni * Const.kB
    Tsol = 0.2Tp
    @test Gam(Tsol) > 175
    @test heat_capacity(IonHeatCapacity(crystal = :harmonic, polarization = false), Tsol, z) ≈
          ni * Const.kB * NSTherm.coulomb_crystal_cv(0.2)
    @test heat_capacity(IonHeatCapacity(polarization = false), Tsol, z) ≈
          ni * Const.kB * (NSTherm.coulomb_crystal_cv(0.2) + NSTherm.coulomb_crystal_cv_anharmonic(Gam(Tsol), 5.0))
    @test heat_capacity(ic, Tsol, z) ≈ ni * Const.kB * (NSTherm.coulomb_crystal_cv(0.2) +
          NSTherm.coulomb_crystal_cv_anharmonic(Gam(Tsol), 5.0) +
          NSTherm.polarization_cv_solid(Gam(Tsol), 5.0, xr, 26.0))
    @test heat_capacity(IonHeatCapacity(crystal = :debye), Tsol, z) ≈
          3 * ni * Const.kB * NSTherm.debye_cv(0.45 / 0.2)
    @test_throws ArgumentError IonHeatCapacity(crystal = :einstein)
    @test_throws ArgumentError IonHeatCapacity(liquid = :quantum)
    # dual numbers through both phases
    for T in (Tliq, Tsol)
        d = ForwardDiff.derivative(t -> heat_capacity(ic, t, z), T)
        h = 1e-6T
        @test d ≈ (heat_capacity(ic, T + h, z) - heat_capacity(ic, T - h, z)) / 2h rtol = 1e-5
    end
    zc = ZoneProps(5e14, 1e35, 3e38, 5e5, 0.7, CORE, comp)
    @test heat_capacity(ic, 1e9, zc) == 0
end
