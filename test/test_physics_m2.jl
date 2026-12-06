# Milestone 2 physics: formulas checked against their source equations.

const _n0 = 0.16e39   # cm⁻³

# npeμ core cell with chosen fractions (n_b in fm⁻³)
function core_zone(; nb = 0.5, Ye = 0.06, Ymu = 0.04, mstn = 0.7, mstp = 0.6)
    Yp = Ye + Ymu
    comp = (Ye = Ye, Ymu = Ymu, Yn = 1 - Yp, Yp = Yp, mstn = mstn, mstp = mstp,
            A_cell = 0.0, A_ion = 0.0, Z = 0.0)
    return ZoneProps(5e14, 1e35, nb * 1e39, 5e5, 0.7, CORE, comp)
end
kfm(n) = cbrt(3π^2 * n) * 1e-13

@testset "core neutrino emissivities" begin
    z = core_zone()
    T = 3e8; T9 = 0.3
    nb = z.nb
    kn, kp = kfm((1 - 0.1) * nb), kfm(0.1 * nb)
    ke, kmu = kfm(0.06 * nb), kfm(0.04 * nb)
    @test kF_fm(z, :n) ≈ kn && kF_fm(z, :e) ≈ ke
    alpha = 1.76 - 0.63 * (1.68 / kn)^2
    # muon Fermi velocity
    mmu_fm = Const.mmu * Const.c / Const.hbar * 1e-13
    vmu = kmu / sqrt(kmu^2 + mmu_fm^2)
    ve = ke / sqrt(ke^2 + (Const.me * Const.c / Const.hbar * 1e-13)^2)

    # Yakovlev et al. 2001 / thesis Eqs. 2.75-2.76
    Qn = 8.05e21 * (ve + vmu) * 0.7^3 * 0.6 * (kp / 1.68) * T9^8 * alpha * 0.68
    @test emissivity(ModifiedUrca(:n), T, z) ≈ Qn
    Qp = sum(l -> begin
                 kl, v = l == :e ? (ke, ve) : (kmu, vmu)
                 x = kl + 3kp - kn
                 x > 0 ? 8.05e21 * v * 0.7^3 * 0.6 * (kp / 1.68) * T9^8 * alpha * 0.68 *
                         (0.6 / 0.7)^2 * x^2 / (8kl * kp) : 0.0
             end, (:e, :mu))
    @test emissivity(ModifiedUrca(:p; gusakov_correction = false), T, z) ≈ Qp
    # NSCool form (Friman & Maxwell 65b with k_Fe + k_Fμ)
    @test emissivity(ModifiedUrca(:n; prescription = :nscool), T, z) ≈
          8.55e21 * 0.7^3 * 0.6 * ((ke + kmu) / 1.68) * alpha * 0.68 * T9^8
    @test emissivity(ModifiedUrca(:p; prescription = :nscool), T, z) ≈
          8.55e21 * 0.7 * 0.6^3 * (ke / 1.68) * (ke + 3kp - kn)^2 / (8ke * kp) * alpha * 0.68 * T9^8
    # T⁸ scaling, proton-branch threshold closed for a small proton fraction
    @test emissivity(ModifiedUrca(:n), 2T, z) ≈ 256 * emissivity(ModifiedUrca(:n), T, z)
    zlow = core_zone(Ye = 0.005, Ymu = 0.0)
    @test emissivity(ModifiedUrca(:p), T, zlow) == 0
    @test emissivity(ModifiedUrca(:p; prescription = :nscool), T, zlow) == 0
    @test_throws ArgumentError ModifiedUrca(:x)
    @test_throws ArgumentError ModifiedUrca(:n; prescription = :other)

    # bremsstrahlung (Friman & Maxwell 65a,b)
    @test emissivity(NucleonBremsstrahlung(:nn; prescription = :nscool), T, z) ≈
          3 * 7.4e19 * 0.7^4 * (kn / 1.68) * 0.59 * 0.56 * T9^8
    @test emissivity(NucleonBremsstrahlung(:np), T, z) ≈
          3 * 1.5e20 * 0.7^2 * 0.6^2 * (kp / 1.68) * 1.06 * 0.66 * T9^8
    @test emissivity(NucleonBremsstrahlung(:pp), T, z) ≈
          3 * 7.5e19 * 0.6^4 * (kp / 1.68) * 0.11 * 0.7 * T9^8
    @test_throws ArgumentError NucleonBremsstrahlung(:np; crust = true)

    # direct Urca: closed at Yp = 0.1, open at Yp = 0.2 (electrons only)
    @test emissivity(DirectUrca(), T, z) == 0
    @test !durca_allowed(z)
    zd = core_zone(Ye = 0.2, Ymu = 0.0)
    @test durca_allowed(zd)
    knd, kpd, ked = kfm(0.8 * nb), kfm(0.2 * nb), kfm(0.2 * nb)
    mue = sqrt(ked^2 + (Const.me * Const.c / Const.hbar * 1e-13)^2)
    @test emissivity(DirectUrca(), T, zd) ≈ 4.001e27 * 0.7 * 0.6 * (mue / 1.68) * T9^6
    # smoothed threshold: between 0 and the sharp value, differentiable
    qs = emissivity(DirectUrca(width = 0.05), T, zd)
    @test 0 < qs < emissivity(DirectUrca(), T, zd)

    # zero outside the core (except nn bremsstrahlung of unbound neutrons)
    zc = ZoneProps(1e12, 1e30, 6e35, 1.1e6, 0.8, INNER_CRUST, synthetic_comp(1e12))
    zo = ZoneProps(1e10, 1e28, 6e33, 1.15e6, 0.8, OUTER_CRUST, synthetic_comp(1e10))
    for m in (ModifiedUrca(:n), ModifiedUrca(:p; prescription = :nscool), NucleonBremsstrahlung(:np),
              DirectUrca())
        @test emissivity(m, T, zc) == 0
    end
    @test emissivity(NucleonBremsstrahlung(:nn), T, zc) ≈
          3 * 7.5e19 * 1.0^4 * (kfm(zc.comp.Yn * zc.nb) / 1.68) * 0.59 * 0.56 * T9^8
    @test emissivity(NucleonBremsstrahlung(:nn; crust = false), T, zc) == 0
    @test emissivity(NucleonBremsstrahlung(:nn), T, zo) == 0
end

@testset "heat capacities (milestone 2)" begin
    zc = ZoneProps(1e12, 1e30, 6e35, 1.1e6, 0.8, INNER_CRUST, synthetic_comp(1e12))
    # Pastore interpolation: degenerate limit and ideal-gas limit
    cdeg = heat_capacity(DegenerateFermionHeatCapacity(:n), 1e7, zc)
    cpas = heat_capacity(DegenerateFermionHeatCapacity(:n; pastore = true), 1e7, zc)
    @test isapprox(cpas, cdeg; rtol = 1e-2)
    nn = zc.comp.Yn * zc.nb
    @test isapprox(heat_capacity(DegenerateFermionHeatCapacity(:n; pastore = true), 1e14, zc),
                   1.5 * nn * Const.kB; rtol = 1e-6)
    @test_throws ArgumentError DegenerateFermionHeatCapacity(:e; pastore = true)

    # Debye function
    D = NSTherm.debye_cv
    @test D(1e-4) ≈ 1
    # reference by brute-force trapezoid
    Dref(x) = (3 / x^3) * sum(t -> t^4 * exp(t) / expm1(t)^2, range(1e-8, x; length = 200001)) * (x / 200000)
    for x in (0.5, 1.0, 3.0, 10.0)
        @test isapprox(D(x), Dref(x); rtol = 1e-4)
    end
    @test isapprox(D(100.0), (4π^4 / 5) / 100^3; rtol = 1e-6)
    # ions: liquid ≥ 3/2, crystal T³ at low T
    ic = IonHeatCapacity()
    ni = zc.nb / zc.comp.A_cell
    @test heat_capacity(IonHeatCapacity(liquid = :ideal), 1e12, zc) ≈ 1.5 * ni * Const.kB   # Γ < 175: liquid
    @test heat_capacity(ic, 1e12, zc) > 1.5 * ni * Const.kB          # OCP excess (detailed: test_ion_heat_capacity.jl)
    c1, c2 = heat_capacity(ic, 1e6, zc), heat_capacity(ic, 2e6, zc)
    @test isapprox(c2 / c1, 8; rtol = 1e-2)                           # T ≪ T_p: T³ law
    @test heat_capacity(ic, 1e9, core_zone()) == 0
end

@testset "conductivities (milestone 2)" begin
    z = core_zone()
    ke, kmu = cbrt(3π^2 * 0.06 * z.nb), cbrt(3π^2 * 0.04 * z.nb)
    @test conductivity(CoreLeptonConductivity(full = false), 1e9, z) ≈ 20.8 * Const.kB * Const.c * (ke^2 + kmu^2)
    # full Shternin & Yakovlev (2007) frequencies: dominated by transverse plasmons (≤ 10 % from Eq. 40)
    @test conductivity(CoreLeptonConductivity(), 1e9, z) ≈ 20.8 * Const.kB * Const.c * (ke^2 + kmu^2) rtol = 0.1
    # nscool = true: NSCool's con_core_lep (practical frequencies, normal matter), transcribed
    let T8 = 1.0, kfe = ke * 1e-13, kfm = kmu * 1e-13, kfp = NSTherm.kF_cm(z, :p) * 1e-13, mp = z.comp.mstp
        r0, rm, rp = 1.68 / kfe, kfm / kfe, kfp / kfe
        ql3 = 1 / (0.00929 * (1 + rm + 2.83mp * r0 * rp))^1.5
        qt2 = 1 / (0.00929 * (1 + rm^2 + rp^2))
        epar, eppar = 1.43e11r0 * ql3 * T8^2, 1.15e12mp^2 * r0^2 * ql3 * T8^2
        eper = 6.49e14qt2 * T8
        epri = 4.38e12r0^(2 / 3) * qt2^(1 / 3) * ql3^(2 / 3) * T8^(5 / 3)
        nue = 2epar + eppar + eper * (1 + rm^2 + rp^2) + epri
        num = 2epar / rm + eppar / rm + eper * (rm^3 + rm + rm * rp^2) + epri * rm^3
        det = nue * num - epri^2 * rm
        te, tm = (num - epri * rm^2) / det, (nue - epri / rm) / det
        κns = 1.70e24T8 * 1e15 * (te * (kfe / 1.68)^2 + tm * (kfm / 1.68)^2)
        κ = conductivity(CoreLeptonConductivity(nscool = true), 1e8, z)
        @test isapprox(κ, κns; rtol = 5e-3)
        @test κ > conductivity(CoreLeptonConductivity(), 1e8, z)
    end
    zc = ZoneProps(1e12, 1e30, 6e35, 1.1e6, 0.8, INNER_CRUST, synthetic_comp(1e12))
    @test conductivity(CoreLeptonConductivity(), 1e9, zc) == 0
    @test conductivity(CoreNeutronConductivity(), 1e9, zc) == 0
    K = CrustElectronConductivity()
    @test conductivity(K, 1e9, z) == 0
    k8, k9 = conductivity(K, 1e8, zc), conductivity(K, 1e9, zc)
    @test 1e17 < k8 < 1e22 && 1e17 < k9 < 1e22
    # impurities lower the conductivity
    @test conductivity(CrustElectronConductivity(Qimp = 100.0), 1e8, zc) < k8
    # (detailed crust-conductivity tests: test_crust_physics.jl)
end

@testset "core neutron conductivity (Baiko, Haensel & Yakovlev 2001)" begin
    mk(nn, np; mst = 1.0) = ZoneProps(5e14, 1e35, (nn + np) * 1e39, 5e5, 0.7, CORE,
        (Ye = np / (nn + np), Ymu = 0.0, Yn = nn / (nn + np), Yp = np / (nn + np),
         mstn = mst, mstp = mst, A_cell = 0.0, A_ion = 0.0, Z = 0.0))
    # Sect. 2.8: n_n = 0.153, n_p = 0.006 fm⁻³, T = 10⁸ K, bare masses, in vacuum: ≈ 1.8e22
    @test conductivity(CoreNeutronConductivity(in_medium = false), 1e8, mk(0.153, 0.006)) ≈ 1.8e22 rtol = 0.03
    # Sect. 2.8: n_n = n₀, T = 2 MeV, m* = 0.9 m_N, nn collisions only: 2.9e20 (vacuum), ≈ 4.7e20 (medium)
    T = 2 / 8.617333262e-11
    z = mk(0.16, 1e-12; mst = 0.9)
    knn(im) = 1.2 * π^2 * Const.kB^2 * T * 0.16e39 / (3 * 0.9 * Const.mn * neutron_collision_frequencies(T, z; in_medium = im)[1])
    @test knn(false) ≈ 2.9e20 rtol = 0.02
    @test knn(true) ≈ 4.7e20 rtol = 0.03
    # practical forms Eqs. 52-53: ν_nn ≈ 3.48e15 (m*_n)³ T₈² S_nn, κ ≈ 7.2e23 T₈ (m_n/m*_n)(10¹⁵/ν)(n_n/n₀)
    z = mk(0.3, 0.02; mst = 0.8)
    kn, kp = kF_fm(z, :n), kF_fm(z, :p)
    νnn, νnp = neutron_collision_frequencies(1e8, z)
    Snn = NSTherm.nn_cross_section_n2(kn) * NSTherm.in_medium_factor(:n2, kn, kp, 0.8)
    @test νnn ≈ 3.48e15 * 0.8^3 * Snn rtol = 3e-3
    κ = conductivity(CoreNeutronConductivity(), 1e8, z)
    @test κ ≈ 7.2e23 / 0.8 * 1e15 / (νnn + νnp) * 0.3 / 0.16 rtol = 3e-3
    # κ ∝ 1/T; dual numbers
    @test conductivity(CoreNeutronConductivity(), 2e8, z) ≈ κ / 2 rtol = 1e-12
    @test ForwardDiff.derivative(t -> conductivity(CoreNeutronConductivity(), t, z), 1e8) ≈ -κ / 1e8 rtol = 1e-10
end

@testset "PCY97 envelope" begin
    e0 = PCY97Envelope()
    g = 1.6e14; g14 = 1.6
    for Tb in (1e7, 1e8, 1e9)
        Tb9 = Tb / 1e9
        zeta = Tb9 - sqrt(7Tb9 * sqrt(g14)) / 1e3
        @test surface_temperature(e0, Tb, g) ≈ 1e6 * (g14 * ((7zeta)^2.25 + (zeta / 3)^1.25))^0.25
        # light elements make the envelope more transparent
        @test surface_temperature(PCY97Envelope(eta = 1e-12), Tb, g) > surface_temperature(e0, Tb, g)
        @test surface_temperature(PCY97Envelope(eta = 1e-7), Tb, g) >
              surface_temperature(PCY97Envelope(eta = 1e-12), Tb, g)
        # iron fit close to Gudmundsson et al. (within 20 %)
        @test isapprox(surface_temperature(e0, Tb, g), surface_temperature(IronEnvelopeGPE83(), Tb, g); rtol = 0.2)
    end
    @test envelope_density(e0) == 1e10
end

@testset "NSCool profile reader" begin
    # write our own TOV structure in NSCool's profile format and read it back
    s = STAR
    path = tempname()
    open(path, "w") do io
        println(io, "       6     $(length(s.r))      51      67")
        for _ in 1:5; println(io, " "); end
        for i in eachindex(s.r)
            @printf(io, "%6d %14.6f %14.7E %14.7E %14.6E %17.10E %14.7E %17.10E\n",
                    i - 1, s.r[i] / 100, s.nb[i] * 1e-39, s.rho[i], s.P[i], s.m[i] / Const.Msun,
                    s.phi[i], 0.0)
        end
    end
    sp = read_nscool_profile(path, EOS)
    @test isapprox(sp.R, s.R; rtol = 1e-6)
    @test isapprox(sp.M, s.M; rtol = 1e-6)
    @test isapprox(sp.A, s.A; rtol = 1e-3)
    @test isapprox(sp.V[end], s.V[end]; rtol = 1e-3)
    g = make_grid(sp; ncell = 60)
    @test count(iscore, g.zones) > 0
    # composition_at picks the side of the crust-core transition
    Pcc = crust_core_pressure(EOS)
    @test composition_at(EOS, 1.01Pcc)[2] == CORE
    @test composition_at(EOS, 0.99Pcc)[2] != CORE
end

@testset "standard physics: evolution, energy balance, gradient" begin
    phys = standard_physics()
    @test length(phys.emissivity) == 8 && length(phys.heat_capacity) == 5
    @test length(standard_physics(crust_neutrinos = false).emissivity) == 6
    @test length(phys.conductivity) == 3
    @test !any(k -> k isa CoreNeutronConductivity, standard_physics(neutron_conductivity = false).conductivity)
    model = ThermalModel(GRID, phys)
    res = evolve(model; ages_yr = 10 .^ range(-1, 6; length = 15))
    @test res.retcode == "Success"
    @test res.energy_violation < 1e-4
    @test issorted(res.Ts_inf; rev = true)
    @test res.L[:neutrino][end÷2] > 0

    # derivative of T_s^∞(10⁴ yr) with respect to the Murca β parameter
    f(b) = Ts_inf_at(ThermalModel(GRID, Physics(heat_capacity = phys.heat_capacity,
                     conductivity = phys.conductivity, envelope = phys.envelope,
                     emissivity = (ModifiedUrca(:n; beta = b), ModifiedUrca(:p; beta = b),
                                   phys.emissivity[3:end]...))), [1e4])[1]
    d = ForwardDiff.derivative(f, 0.68)
    h = 1e-3        # balances truncation error and solver-tolerance noise in the difference quotient
    @test d < 0
    @test isapprox(d, (f(0.68 + h) - f(0.68 - h)) / 2h; rtol = 1e-5)
end
