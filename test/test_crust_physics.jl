# Crust microphysics (milestone 2): Gnedin et al. (2001) electron-ion
# conductivity, Shternin & Yakovlev (2006) electron-electron collisions,
# plasmon decay and electron-ion bremsstrahlung (Yakovlev et al. 2001).

# Λ₀(s, w) by direct quadrature of its defining integral (composite Gauss-Legendre
# in ln y), independent of the closed form A13-A15.
function _quad_lambda0(s, w, b)
    f(y) = 0.5 * y * (-expm1(-w * y)) * (1 - b^2 * y) / (y + s)^2
    xg = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526)
    wg = (0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538)
    a, n = -60.0, 4000
    h = -a / n
    S = 0.0
    for i in 0:n-1, k in 1:4
        u = a + (i + 0.5) * h + xg[k] * h / 2
        y = exp(u)
        S += wg[k] * h / 2 * f(y) * y
    end
    return S
end

# Negele-Vautherin cells from NSCool's crust table (ρ, n_b [fm⁻³], A_cell, A_ion, Z)
const NV_1E12 = (rho = 1.004e12, nb = 6.0e-4, Acell = 250, A = 116, Z = 40)
const NV_1E13 = (rho = 9.685e12, nb = 5.77e-3, Acell = 1100, A = 161, Z = 50)

function nv_lgkappa(cell, T; umklapp_freezing = false)
    ne = cell.Z / cell.Acell * cell.nb * 1e39
    p = crust_plasma_parameters(ne, cell.Z, cell.A, T)
    xnuc = 1.6e-13 * cbrt(cell.Z) / p.ai
    _, Lk = gnedin_coulomb_logarithms(ne, cell.Z, cell.A, T, xnuc; umklapp_freezing)
    nu = 4 * NSTherm.ALPHA_F^2 * p.meff * Const.c^2 / (3π * Const.hbar) * cell.Z * Lk
    return log10(π^2 * Const.kB^2 * T * ne / (3 * p.meff * nu))
end

function nv_zone(cell; region = INNER_CRUST)
    comp = (Ye = cell.Z / cell.Acell, Ymu = 0.0, Yn = 1 - cell.A / cell.Acell, Yp = 0.0,
            mstn = 1.0, mstp = 1.0, A_cell = Float64(cell.Acell), A_ion = Float64(cell.A),
            Z = Float64(cell.Z))
    return ZoneProps(cell.rho, 1e30, cell.nb * 1e39, 1.1e6, 0.8, region, comp)
end

@testset "special functions" begin
    # E₁ reference values (Abramowitz & Stegun Table 5.1 / high-precision)
    for (x, ref) in ((0.1, 1.8229239584193906), (1.0, 0.21938393439552029),
                     (5.0, 0.0011482955912753257), (20.0, 9.8355252906498812e-11))
        @test exp(-x) * expint_e1_scaled(x) ≈ ref rtol = 1e-13
    end
    # continuity across the series / continued-fraction switch
    @test expint_e1_scaled(prevfloat(1.0)) ≈ expint_e1_scaled(nextfloat(1.0)) rtol = 1e-13
end

@testset "Gnedin et al. (2001) Coulomb logarithm" begin
    # closed form A13-A15 against quadrature of the defining integral
    for s in (1e-4, 2e-3, 0.05, 0.5), w in (1e-5, 1e-2, 0.3, 3.0, 30.0, 1e3), b in (0.3, 0.99)
        @test coulomb_lambda0(s, w, b) ≈ _quad_lambda0(s, w, b) rtol = 1e-7
    end
    @test coulomb_lambda0(2e-3, 0.0, 0.99) == 0
    @test coulomb_lambda0(2e-3, 1e8, 0.99) ≈ coulomb_lambda0_inf(2e-3, 0.99) rtol = 1e-8

    # quantum crystal (t_p ≪ 0.05, point nuclei): w ∝ T and G_σ ∝ t_p, so Λ ∝ T²
    ne = NV_1E12.Z / NV_1E12.Acell * NV_1E12.nb * 1e39
    L1 = gnedin_coulomb_logarithms(ne, 40, 116, 2e6, 0.0)
    L2 = gnedin_coulomb_logarithms(ne, 40, 116, 4e6, 0.0)
    @test L2[1] / L1[1] ≈ 4 rtol = 0.05
    @test all(L1 .> 0) && L1[2] > L1[1]           # extra inelastic term for κ

    # Gnedin et al. Fig. A1 (Negele-Vautherin, pure crystal), digitized by eye:
    # lg κ ≈ 19.0 (T = 10⁸, 10⁹ K) at ρ ≈ 10¹²; 19.25 at ρ ≈ 10¹³;
    # T = 10⁷ K with umklapp freezing: 20.35 and 21.25.
    for (cell, lg89, lg7) in ((NV_1E12, 19.0, 20.35), (NV_1E13, 19.25, 21.25))
        @test abs(nv_lgkappa(cell, 1e9) - lg89) < 0.15
        @test abs(nv_lgkappa(cell, 1e8) - lg89) < 0.2
        @test abs(nv_lgkappa(cell, 1e7; umklapp_freezing = true) - lg7) < 0.15
    end
    # umklapp freezing only matters well below T_p
    @test nv_lgkappa(NV_1E12, 1e9; umklapp_freezing = true) ≈ nv_lgkappa(NV_1E12, 1e9) atol = 0.01
end

@testset "Shternin & Yakovlev (2006) ee collisions" begin
    # regime III (u = 1, θ ≪ 1): I = (1/3) ln(1/θ) + 0.3884 (Eq. 16)
    for th in (1e-3, 1e-2)
        @test shternin_yakovlev_I(1.0, th) ≈ log(1 / th) / 3 + 0.3884 rtol = 0.01
    end
    # regime I (u ≪ 1, θ ≪ 1): I ≈ I_l = (1/u)((2/15) ln(1/θ) + 0.1657) (Eq. 14)
    @test shternin_yakovlev_I(0.01, 1e-3) * 0.01 ≈ (2 / 15) * log(1e3) + 0.1657 rtol = 0.02
    # regime IV (ultra-relativistic, T ≪ T_pe): κ_ee → π³ k_B c q₀² / (216 ζ(3) α²) (Eq. 20)
    ne = 1e36
    kF = cbrt(3π^2 * ne)
    xr = Const.hbar * kF / (Const.me * Const.c)
    meff = Const.me * sqrt(1 + xr^2)
    ve = Const.hbar * kF / meff
    q02 = 4 * Const.e^2 * (Const.hbar * kF)^2 / (π * Const.hbar * ve) / Const.hbar^2
    kee(T) = π^2 * Const.kB^2 * T * ne / (3 * meff * ee_collision_frequency(ne, T))
    α = NSTherm.ALPHA_F
    @test kee(1e5) ≈ π^3 * Const.kB * Const.c * q02 / (216 * NSTherm.ZETA3 * α^2) rtol = 0.05
    @test kee(1e5) ≈ kee(2e5) rtol = 0.05            # temperature independent
end

@testset "crust electron conductivity module" begin
    z = nv_zone(NV_1E12)
    K = CrustElectronConductivity()
    @test log10(conductivity(CrustElectronConductivity(electron_electron = false), 1e9, z)) ≈
          nv_lgkappa(NV_1E12, 1e9) atol = 1e-10
    # electron-electron and impurity scattering lower κ
    @test conductivity(K, 1e8, z) < conductivity(CrustElectronConductivity(electron_electron = false), 1e8, z)
    @test conductivity(CrustElectronConductivity(Qimp = 10.0), 1e8, z) < conductivity(K, 1e8, z)
    # finite nuclear size raises κ (smaller ei scattering)
    zd = nv_zone(NV_1E13)
    @test conductivity(K, 1e8, zd) > conductivity(CrustElectronConductivity(finite_size = false), 1e8, zd)
    # zero in the core and for an empty composition
    zc = ZoneProps(5e14, 1e35, 3e38, 5e5, 0.7, CORE, merge(z.comp, (Z = 0.0, A_ion = 0.0)))
    @test conductivity(K, 1e8, zc) == 0
    # dual numbers: dκ/dT against a centred difference, liquid to quantum crystal
    for T in (3e6, 3e7, 3e8, 3e9), Km in (K, CrustElectronConductivity(umklapp_freezing = true, Qimp = 1.0))
        d = ForwardDiff.derivative(t -> conductivity(Km, t, z), T)
        h = 1e-5 * T
        @test d ≈ (conductivity(Km, T + h, z) - conductivity(Km, T - h, z)) / 2h rtol = 1e-6
    end
end

@testset "crust neutrino emission" begin
    z = nv_zone(NV_1E12)
    zc = ZoneProps(5e14, 1e35, 3e38, 5e5, 0.7, CORE, z.comp)

    # plasmon decay, Yakovlev et al. (2001) Eqs. 38, 42
    P = PlasmonDecay(fit = :yakovlev2001)
    ne = number_density(z, :e)
    xr = Const.hbar * cbrt(3π^2 * ne) / (Const.me * Const.c)
    T = 1e9
    tr = Const.kB * T / (Const.me * Const.c^2)
    fp = sqrt(4 * NSTherm.ALPHA_F * xr^3 / (3π * sqrt(1 + xr^2))) / tr
    Qc = 1.023e23 / (96π^4 * NSTherm.ALPHA_F) * 0.9248
    @test emissivity(P, T, z) ≈ Qc * tr^9 * (16.23fp^6 + 4.604fp^7.5) * exp(-fp) rtol = 1e-12
    @test emissivity(P, T, zc) == 0
    @test emissivity(PlasmonDecay(core = true), T, zc) >= 0
    # hot limit f_p ≪ 1: Q ∝ t_r³ (16.23 (t_r f_p)⁶ t_r³ with t_r f_p fixed)
    @test emissivity(P, 2e12, z) / emissivity(P, 1e12, z) ≈ 8 rtol = 0.05
    # exponential suppression at T ≪ T_pe
    @test emissivity(P, 1e8, z) < 1e-10 * emissivity(P, 1e9, z)

    # electron-ion bremsstrahlung, Eq. 76
    B = ElectronIonBremsstrahlung(fit = :kaminker1999)
    eq76(T, rho) = (τ = log10(T / 1e8); r = log10(rho / 1e12);
                    exp10(11.204 + 7.304τ + 0.2976r - 0.370τ^2 + 0.188τ * r - 0.103r^2 +
                          0.0547τ^2 * r - 6.77 * log10(1 + 0.228 * rho / 2.8e14)))
    for T in (6e7, 3e8, 1.9e9)
        @test emissivity(B, T, z) ≈ eq76(T, z.rho) rtol = 1e-12
    end
    @test emissivity(B, 1e9, zc) == 0
    # outside the fitted box: continuous value and logarithmic slope
    Tlo = 5e7
    lq(t) = log(emissivity(B, t, z))
    @test lq(Tlo * (1 - 1e-9)) ≈ lq(Tlo * (1 + 1e-9)) atol = 1e-7
    sl(t) = ForwardDiff.derivative(x -> lq(exp(x)), log(t))
    @test sl(Tlo * 0.999) ≈ sl(Tlo * 1.001) rtol = 1e-3
    @test 6 < sl(1e7) < 9
end
