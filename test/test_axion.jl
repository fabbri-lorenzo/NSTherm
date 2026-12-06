# Milestone 4: axion emission (thesis and Buschmann et al. 2022 prescriptions)
# and the Buschmann et al. nucleon neutrino rates.
const NX = NSTherm

# npeμ core cell (n_b in fm⁻³)
function ax_zone(; nb = 0.4, Yp = 0.08, Ymu = 0.02, mstn = 0.8, mstp = 0.7, region = CORE)
    comp = (Ye = Yp - Ymu, Ymu = Ymu, Yn = 1 - Yp, Yp = Yp, mstn = mstn, mstp = mstp,
            A_cell = 0.0, A_ion = 0.0, Z = 0.0)
    return ZoneProps(5e14, 1e35, nb * 1e39, 5e5, 0.7, region, comp)
end
# independent trapezoid quadrature of y² ∫₀^∞ dx z²/(e^z + 1)², z = √(x² + y²)
function ax_IA_trap(y; n = 200_000, xmax = 60.0)
    h = xmax / n
    s = 0.0
    for i in 0:n
        x = i * h; z = sqrt(x^2 + y^2)
        s += (i == 0 || i == n ? 0.5 : 1.0) * z^2 / (exp(z) + 1)^2
    end
    return y^2 * s * h
end

@testset "axion couplings" begin
    k = ksvz_couplings(1e9)
    @test (k.Cp, k.Cn, k.Ce, k.fa) == (-0.47, -0.02, 0.0, 1e9)
    d = dfsz_couplings(1e9; tanβ = 10.0)
    s2 = 100 / 101
    @test d.Cp ≈ -0.182 - 0.435s2 && d.Cn ≈ -0.160 + 0.414s2 && d.Ce ≈ s2 / 3
    @test isapprox(d.Cp, -0.6127; atol = 1e-4) && isapprox(d.Cn, 0.2499; atol = 1e-4)
    @test axion_fa(16.0) ≈ 3.5625e8
    @test axion_mass_meV(axion_fa(7.3)) ≈ 7.3
    @test NX._gaNN(AxionCouplings(Cn = 1.0, Cp = 0.0, fa = 1e10), :n) ≈ 939.56542052e-13
    @test NX.numtype(AxionCouplings(Cn = 0.0, Cp = ForwardDiff.Dual(1.0, 1.0), fa = 1e9)) <: ForwardDiff.Dual
end

@testset "PBF phase-space integrals" begin
    j0 = (9 * 1.2020569031595942 - π^2) / 6           # ∫ dx x²/(e^x+1)²
    @test j0 ≈ 0.158151 rtol = 1e-5
    @test axion_pbf_integral(1e-3, :A) / 1e-6 ≈ j0 rtol = 1e-4
    @test axion_pbf_integral(1e-3, :B) / 1e-6 ≈ 2j0 rtol = 1e-4      # ⟨1 + 3cos²θ⟩ = 2
    @test axion_pbf_integral(1e-3, :C) / 1e-6 ≈ 2j0 / 3 rtol = 1e-4  # ⟨sin²θ⟩ = 2/3
    for y in (0.3, 1.0, 2.5, 7.0, 18.0, 30.0)
        @test axion_pbf_integral(y, :A) ≈ ax_IA_trap(y) rtol = 1e-5
    end
    # type B is the angular average of A at y√(1 + 3cos²θ) (Gauss-Legendre in cos θ)
    let y = 2.0, (μ, w) = NX.gauss_legendre(64)
        IB = sum(w[i] / 2 * axion_pbf_integral(y * sqrt(1 + 3 * ((μ[i] + 1) / 2)^2), :A) for i in eachindex(μ))
        @test axion_pbf_integral(y, :B) ≈ IB rtol = 1e-4
    end
    @test axion_pbf_integral(0.0, :A) == 0 && axion_pbf_integral(60.0, :A) ≥ 0
    @test axion_pbf_integral(10.0, :A) < axion_pbf_integral(5.0, :A)
    # Sedrakian (2016) fits within 10 % of the exact integrals where they apply
    for y in (0.2, 0.5, 1.0, 2.0, 4.0, 8.0)
        @test axion_pbf_integral_fit(y, :A) ≈ axion_pbf_integral(y, :A) rtol = 0.1
        @test axion_pbf_integral_fit(y, :B) ≈ axion_pbf_integral(y, :B) rtol = 0.1
    end
    @test ForwardDiff.derivative(y -> axion_pbf_integral(y, :A), 2.0) ≈
          (axion_pbf_integral(2.001, :A) - axion_pbf_integral(1.999, :A)) / 0.002 rtol = 1e-4
end

@testset "axion PBF emissivity" begin
    z = ax_zone()
    T = 1e9
    sf = Superfluidity(n1S0 = TabulatedGap([0.0, 3.0], [3e9, 3e9]), p1S0 = TabulatedGap([0.0, 3.0], [4e9, 4e9]))
    sf3 = Superfluidity(n3P2 = TabulatedGap([0.0, 3.0], [3e9, 3e9]), n3P2_type = :B)
    c = AxionCouplings(Cn = 0.7, Cp = 1.0, fa = 1e10)
    # thesis prescription = Eq. 24 of Hamaguchi, Nagata & Zheng (2025) (coefficient given to 3 digits)
    st = pairing_state(sf, T, z)
    kp = NX.kF_fm(z, :p)
    vF = NX.AX_HBARC * kp / (z.comp.mstp * NX.AX_MP)
    hnz = 1.14e21 * (1.0 / 2)^2 * z.comp.mstp^2 * vF^3 * (T / 1e9)^5 * axion_pbf_integral(st.vp, :A)
    pp = AxionPBF(:p1S0, c, sf)
    @test emissivity(pp, T, z) ≈ hnz rtol = 3e-3
    # Buschmann et al. S7-S10 = 1.5 × thesis × γ² (singlet n and p, triplet n)
    for (pair, s, N) in ((:p1S0, sf, :p), (:n1S0, sf, :n), (:n3P2, sf3, :n))
        th = emissivity(AxionPBF(pair, c, s), T, z)
        @test th > 0
        for gm in (:neutron, :species)
            γ = b22_gamma(z, gm === :species ? N : :n)
            b = emissivity(AxionPBF(pair, c, s; prescription = :b22, gamma = gm), T, z)
            @test b / (th * γ^2) ≈ 1.5 rtol = 2e-3
        end
    end
    # channel selection, Tc and normal matter
    @test emissivity(AxionPBF(:n3P2, c, sf), T, z) == 0          # neutrons are ¹S₀ here
    @test emissivity(AxionPBF(:n1S0, c, sf3), T, z) == 0
    @test emissivity(pp, 5e9, z) == 0                            # T > Tc
    @test emissivity(AxionPBF(:p1S0, c, sf), T, ax_zone(region = INNER_CRUST)) == 0
    # scaling with the couplings: C_N²/f_a²
    c2 = AxionCouplings(Cn = 0.7, Cp = 2.0, fa = 2e10)
    @test emissivity(AxionPBF(:p1S0, c2, sf), T, z) ≈ emissivity(pp, T, z)
    @test emissivity(AxionPBF(:n1S0, c2, sf), T, z) ≈ emissivity(AxionPBF(:n1S0, c, sf), T, z) / 4
    # NSCool's ³P₂ gap option changes only the m_J = 0 triplet rate
    @test emissivity(AxionPBF(:n3P2, c, sf3; gap3P2 = :nscool), T, z) < emissivity(AxionPBF(:n3P2, c, sf3), T, z)
    # keyword and registry constructors
    @test emissivity(AxionPBF(:p1S0, c; superfluidity = sf), T, z) == emissivity(pp, T, z)
    m = build_module(:emissivity, "axion_pbf"; pairing = :p1S0, couplings = c, superfluidity = sf)
    @test m isa AxionPBF && emissivity(m, T, z) == emissivity(pp, T, z)
    @test channel(pp) === :axion && NX.label(pp) == "AxionPBF(p1S0)"
    @test_throws ArgumentError AxionPBF(:p3P2, c, sf)
    # derivative in T and in f_a
    dT = ForwardDiff.derivative(t -> emissivity(pp, t, z), T)
    @test dT ≈ (emissivity(pp, 1.001T, z) - emissivity(pp, 0.999T, z)) / 0.002T rtol = 1e-4
    dfa = ForwardDiff.derivative(f -> emissivity(AxionPBF(:p1S0, AxionCouplings(Cn = 0.7, Cp = 1.0, fa = f), sf), T, z), 1e10)
    @test dfa ≈ -2 * emissivity(pp, T, z) / 1e10 rtol = 1e-10
end

@testset "axion bremsstrahlung" begin
    z = ax_zone()
    T = 1e8
    Tm = NX.AX_KB * T
    kn, kp = NX.kF_fm(z, :n), NX.kF_fm(z, :p)
    @test ope_F(1e-6) ≈ 1 atol = 1e-5
    @test ope_G(1e-6) ≈ 1 atol = 1e-5
    @test 0 < ope_F(0.4) < 1 && 0 < ope_G(0.4) < 1
    # Buschmann et al. S1-S2 as printed (normalisations 0.601566 and 0.601556 of F), and
    # the same rates as Iwamoto's OPE formula with m_π±, vacuum masses, β and 0.838
    g = 1e-10
    cn = AxionCouplings(Cn = g * 1e13 / NX.AX_MN, Cp = 0.0, fa = 1e10)     # g_ann = 1e-10
    cp = AxionCouplings(Cn = 0.0, Cp = g * 1e13 / NX.AX_MP, fa = 1e10)
    γ = b22_gamma(z, :n)
    xn, xp = NX.AX_MPIC / (2NX.AX_HBARC * kn), NX.AX_MPIC / (2NX.AX_HBARC * kp)
    @test emissivity(AxionBremsstrahlung(:nn, cn; prescription = :b22), T, z) ≈
          7.373e11 * (kn / 1.68) * ope_F(xn) / 0.601566 * γ^6 rtol = 1e-12
    iw(m, k, x) = 31 / (3780π) * g^2 / NX.AX_MPIC^4 * m^2 * NX.AX_HBARC * k * Tm^6 * ope_F(x) * NX.AX_NAT_TO_CGS
    @test emissivity(AxionBremsstrahlung(:nn, cn; prescription = :b22), T, z) ≈
          iw(NX.AX_MN, kn, xn) * 0.56 * 0.838 * γ^6 rtol = 2e-4
    @test emissivity(AxionBremsstrahlung(:pp, cp; prescription = :b22), T, z) ≈
          9.191e11 * (kp / 1.68) * ope_F(xp) / 0.601556 * γ^6 rtol = 1e-12
    @test emissivity(AxionBremsstrahlung(:pp, cp; prescription = :b22), T, z) ≈
          iw(NX.AX_MP, kp, xp) * 0.7 * 0.838 * γ^6 rtol = 2e-4
    # thesis nn: Iwamoto's OPE formula with m_π⁰ and m*_n
    th = 31 / (3780π) * (g)^2 / NX.AX_MPI0^4 * (z.comp.mstn * NX.AX_MN)^2 * NX.AX_HBARC * kn * Tm^6 *
         ope_F(NX.AX_MPI0 / (2NX.AX_HBARC * kn)) * NX.AX_NAT_TO_CGS
    @test emissivity(AxionBremsstrahlung(:nn, cn), T, z) ≈ th rtol = 1e-10
    # np: only the relative sign of C_n and C_p matters, g² ↔ h² swap
    cpp = AxionCouplings(Cn = 0.3, Cp = 0.5, fa = 1e9)
    cpm = AxionCouplings(Cn = -0.3, Cp = 0.5, fa = 1e9)
    cmm = AxionCouplings(Cn = -0.3, Cp = -0.5, fa = 1e9)
    e(c) = emissivity(AxionBremsstrahlung(:np, c), T, z)
    @test e(cpp) ≈ e(cmm) && !(e(cpp) ≈ e(cpm))
    Cg, Ch = NX.ope_CgCh(xn, xp)
    @test Cg > Ch > 0
    # T⁶ scaling, core only, couplings
    nn = AxionBremsstrahlung(:nn, ksvz_couplings(1e9))
    @test emissivity(nn, 2T, z) ≈ 64 * emissivity(nn, T, z)
    @test emissivity(nn, T, ax_zone(region = INNER_CRUST)) == 0
    # superfluid suppression: the neutrino bremsstrahlung factors
    sf = Superfluidity(n1S0 = TabulatedGap([0.0, 3.0], [2e9, 2e9]))
    nns = AxionBremsstrahlung(:nn, ksvz_couplings(1e9); superfluidity = sf)
    @test emissivity(nns, 1e9, z) ≈ emissivity(nn, 1e9, z) * brems_superfluid_factor(sf, :nn, 1e9, z, true)
    @test emissivity(nns, 3e9, z) ≈ emissivity(nn, 3e9, z)
    @test emissivity(nns, 2e8, z) < 1e-3 * emissivity(nn, 2e8, z)
    @test emissivity(AxionBremsstrahlung(:pp, ksvz_couplings(1e9); superfluidity = sf), 1e9, z) ≈
          emissivity(AxionBremsstrahlung(:pp, ksvz_couplings(1e9)), 1e9, z)
    # registry, labels, argument checks
    m = build_module(:emissivity, "axion_bremsstrahlung"; pair = :np, couplings = cpp)
    @test m isa AxionBremsstrahlung && emissivity(m, T, z) == e(cpp)
    @test channel(nn) === :axion && NX.label(nn) == "AxionBremsstrahlung(nn)"
    @test_throws ArgumentError AxionBremsstrahlung(:ne, cpp)
    @test_throws ArgumentError AxionBremsstrahlung(:nn, cpp; prescription = :other)
    @test ForwardDiff.derivative(t -> emissivity(nns, t, z), 1e9) ≈
          (emissivity(nns, 1.001e9, z) - emissivity(nns, 0.999e9, z)) / 2e6 rtol = 1e-4
end

@testset "Buschmann et al. nucleon neutrino rates and medium factor" begin
    z = ax_zone()
    γ = b22_gamma(z, :n)
    @test γ ≈ 1 / (1 + z.comp.mstn * NX.kF_fm(z, :n) / (3 * 1.68))
    @test b22_gamma(z, :p) ≈ 1 / (1 + z.comp.mstp * NX.kF_fm(z, :p) / (3 * 1.68))
    for p in (:murca_n, :murca_p, :nn, :np, :pp)
        m = B22NeutrinoRate(p)
        q = emissivity(m, 1e8, z)
        @test q > 0
        @test emissivity(m, 2e8, z) ≈ q * 2^8
        @test channel(m) === :neutrino
        @test emissivity(m, 1e8, ax_zone(region = INNER_CRUST)) == 0
    end
    @test_throws ArgumentError B22NeutrinoRate(:durca)
    inner = PowerLawEmissivity(Q0 = 1e20, alpha = 8.0)
    mf = B22MediumFactor(inner; power = 2)
    @test emissivity(mf, 1e9, z) ≈ γ^2 * emissivity(inner, 1e9, z)
    @test channel(B22MediumFactor(AxionPBF(:p1S0, ksvz_couplings(1e9), Superfluidity()); power = 2)) === :axion
end

@testset "axions in standard_physics and luminosities" begin
    sf = Superfluidity(n1S0 = ho15_gap(:ns, :SFB), n3P2 = :a, p1S0 = :CCDK)
    c = ksvz_couplings(3e8)
    mods = axion_emissivities(c; superfluidity = sf)
    @test length(mods) == 6 && all(m -> channel(m) === :axion, mods)
    @test length(axion_emissivities(c)) == 3                    # no PBF without superfluidity
    @test length(axion_emissivities(c; pairs = (:np,))) == 1
    p0 = standard_physics(; superfluidity = sf)
    p1 = standard_physics(; superfluidity = sf, axion = c)
    @test length(p1.emissivity) == length(p0.emissivity) + 6
    pb = standard_physics(; superfluidity = sf, axion = c, axion_prescription = :b22, nucleon_rates = :b22)
    @test any(m -> m isa B22NeutrinoRate, pb.emissivity)
    @test count(m -> channel(m) === :axion, pb.emissivity) == 6
    # luminosities: the axion channel is tallied separately; L_a ∝ 1/f_a² at a fixed temperature
    model = ThermalModel(GRID, standard_physics(; superfluidity = sf, axion = c, envelope = Blackbody()))
    model2 = ThermalModel(GRID, standard_physics(; superfluidity = sf, axion = ksvz_couplings(6e8), envelope = Blackbody()))
    Tt = fill(3e8, ncells(model))
    L = luminosities(model, Tt, 0.0).channels
    L2 = luminosities(model2, Tt, 0.0).channels
    @test L[:axion] > 0 && L[:neutrino] > 0
    @test L2[:axion] ≈ L[:axion] / 4 rtol = 1e-10
    @test L2[:neutrino] ≈ L[:neutrino]
    ml = module_luminosities(model, (; t_yr = [1.0], Ttilde = reshape(Tt, :, 1)))
    @test sum(v[1] for (k, v) in ml if startswith(k, "Axion")) ≈ L[:axion] rtol = 1e-10
    @test any(k -> k == "AxionPBF(p1S0)", first.(ml))
end
