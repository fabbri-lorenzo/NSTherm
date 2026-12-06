# Milestone 3: superfluidity, and the rate updates of Table 1 of the review.
const N3 = NSTherm

@testset "gap models and gap temperature dependence" begin
    a = GAP_PRESETS[:a]
    @test critical_temperature(a, 1.8) ≈ 1e9
    @test critical_temperature(a, 2.3) ≈ 1e9 * exp(-1)
    @test critical_temperature(GAP_PRESETS[:CCDK], 0.66) ≈ 6.6e9
    kg = KaminkerGap(1e9, 0.1, 1.0, 1.5, 1.0)
    @test critical_temperature(kg, 0.05) == 0 && critical_temperature(kg, 1.6) == 0
    @test critical_temperature(kg, 0.8) > 0
    # Ho et al. (2015), Table II: maxima of the gaps read from their Fig. 1 (Δ [MeV] at k_F [fm⁻¹])
    for (c, m, Δfig, kfig) in ((:ns, :SFB, 0.82, 0.85), (:ns, :WAP, 0.91, 0.77), (:ns, :SCLBL, 0.99, 1.28),
                               (:ps, :CCDK, 1.02, 0.70), (:ps, :T, 0.50, 0.68), (:ps, :AO, 0.37, 0.51),
                               (:nt, :AO, 0.595, 1.97), (:nt, :T, 0.64, 1.93), (:nt, :SYHHP, 0.645, 2.45))
        g = ho15_gap(c, m)
        ks = 0:0.002:4
        Tc = [critical_temperature(g, k) for k in ks]
        j = argmax(Tc)
        Δ = Tc[j] / ((c === :nt ? 0.1187 : 0.5669) * N3.MEV_PER_K_INV)
        @test isapprox(Δ, Δfig; rtol = 0.02)
        @test abs(ks[j] - kfig) < 0.03
    end
    @test_throws ArgumentError ho15_gap(:nt, :SFB)
    # against NSCool's own SFB (neutron) and CCDK (proton) tables: rms difference < 5 % of the maximum
    # (local benchmark data, not distributed: skipped when absent)
    gapfile = joinpath(@__DIR__, "..", "benchmarks", "nscool_matrix", "reference", "gaps_nscool_g55.tsv")
    isfile(gapfile) && let rows = [parse.(Float64, split(l)) for l in eachline(gapfile) if !startswith(l, "#")]
        for (col, g) in ((2, ho15_gap(:ns, :SFB)), (3, ho15_gap(:ps, :CCDK)))
            ref = [max(r[col], 0.0) for r in rows]
            ho = [critical_temperature(g, r[1]) for r in rows]
            @test sqrt(sum(abs2, ho .- ref) / length(ref)) < 0.05 * maximum(ref)
        end
    end
    tg = TabulatedGap([1.0, 2.0, 3.0], [0.0, 2e9, 1e9])
    @test critical_temperature(tg, 1.5) ≈ 1e9 && critical_temperature(tg, 3.5) == 0
    @test ForwardDiff.derivative(k -> critical_temperature(tg, k), 2.5) ≈ -1e9
    sf = Superfluidity(n1S0 = TabulatedGap([0.2, 1.0, 1.5], [1e9, 5e9, 0.0]), n3P2 = :a, p1S0 = :AO)
    @test neutron_pairing(sf, 0.8)[2] == :A
    @test neutron_pairing(sf, 1.8) == (1e9, :B)
    @test_throws ArgumentError Superfluidity(n3P2_type = :D)
    @test_throws ArgumentError Superfluidity(p1S0 = :XYZ)
    # Eq. 188: v → β√(1−τ) at τ → 1 (β_A = 3.063, β_B = 1.977, β_C = 3.425) and Δ₀/T at τ → 0
    for (t, β) in ((:A, 3.063), (:B, 1.977), (:C, 3.425))
        @test gap_v(1 - 1e-8, t) / sqrt(1e-8) ≈ β rtol = 2e-3
        @test gap_v(1.0, t) == 0 && gap_v(1.5, t) == 0
    end
    @test gap_v(1e-4, :A) * 1e-4 ≈ 1.764 rtol = 1e-3
    @test gap_v(1e-4, :B) * 1e-4 ≈ 1.188 rtol = 1e-3
end

@testset "heat-capacity control functions against the defining integral" begin
    g(t, c) = t === :A ? 1.0 : t === :B ? 1 + 3c^2 : 1 - c^2
    function Rint(τ, t)
        v = gap_v(τ, t); dv2 = ForwardDiff.derivative(x -> gap_v(x, t)^2, τ)
        s = 0.0
        for i in 1:100, j in 1:2000
            c = (i - 0.5) / 100; x = (j - 0.5) / 2000 * 50
            gg = g(t, c); z = sqrt(x^2 + gg * v^2); f = 1 / (exp(z) + 1)
            s += f * (1 - f) * (z^2 - gg * (v^2 + τ / 2 * dv2))
        end
        return 3 / π^2 * 2s * 50 / 2000 / 100
    end
    for t in (:A, :B, :C), τ in (0.95, 0.7, 0.4, 0.2)
        @test cv_reduction(gap_v(τ, t), t) ≈ Rint(τ, t) rtol = 0.05
    end
    @test cv_reduction(0.0, :A) ≈ 2.426 rtol = 1e-3
    @test cv_reduction(0.0, :B) ≈ 2.188 rtol = 1e-3
end

@testset "reduction factors of neutrino processes" begin
    for f in (N3.murca_Rn_pA, N3.murca_Rp_pA, N3.murca_Rp_nB, N3.brems_Rnp_pA, N3.brems_Rpp_pA,
              N3.brems_Rnn_nC, v -> N3.durca_reduction(v, :A), v -> N3.durca_reduction(v, :B),
              v -> N3.durca_reduction(v, :C), N3.baiko_RC)
        @test f(0.0) ≈ 1 rtol = 1e-3
        @test f(20.0) < f(5.0) < f(1.0) < 1
    end
    @test N3.sy07_Rpar_p(0.0) ≈ 1
    @test N3.sy07_Rpar_p(20.0) < N3.sy07_Rpar_p(5.0) < 1      # (slightly > 1 near y ≈ 1: coherence factors)
    # Cooper pairing near Tc (Yakovlev et al. Eq. 239)
    @test N3.pbf_F(0.01, :A) ≈ 0.602e-4 rtol = 1e-3
    @test N3.pbf_F(0.01, :B) ≈ 1.204e-4 rtol = 1e-3
    @test N3.pbf_F(0.01, :C) ≈ 0.4013e-4 rtol = 1e-3
    # Gusakov (2002): limits on the axes are the single-species factors of Yakovlev et al.
    R = murca_reduction_gusakov
    @test R(:n, :B, 0.0, 0.0) == 1
    for v in (0.5, 2.0, 4.0, 7.0, 10.0)
        @test R(:n, :A, 0.0, v) ≈ N3.murca_Rn_pA(v) rtol = 0.05
        @test R(:n, :A, v, 0.0) ≈ N3.murca_Rp_pA(v) rtol = 0.05
        @test R(:p, :A, v, 0.0) ≈ N3.murca_Rn_pA(v) rtol = 0.05      # symmetry, Eq. 25
        @test R(:n, :B, 0.0, v) ≈ N3.murca_Rn_pA(v) rtol = 0.05
        @test R(:p, :B, 0.0, v) ≈ N3.murca_Rp_pA(v) rtol = 0.05
        @test R(:p, :B, v, 0.0) ≈ N3.murca_Rp_nB(v) rtol = 0.05
        @test R(:n, :C, 0.0, v) ≈ N3.murca_Rn_pA(v) rtol = 0.05
        @test R(:p, :C, 0.0, v) ≈ N3.murca_Rp_pA(v) rtol = 0.05
    end
    # Gusakov Figs. 2 and 4 (lg R at v = 10)
    @test log10(R(:n, :A, 0.0, 10.0)) ≈ -1.7 atol = 0.15
    @test log10(R(:p, :B, 10.0, 0.0)) ≈ -2.1 atol = 0.15
    # continuity across the fit regions (within the fit errors)
    for (br, t) in ((:n, :A), (:n, :B), (:p, :B), (:n, :C), (:p, :C)), φ in (0.1, 0.6, 1.2)
        a = R(br, t, 4.999sin(φ), 4.999cos(φ)); b = R(br, t, 5.001sin(φ), 5.001cos(φ))
        @test b / a ≈ 1 atol = 0.08
    end
    for (br, t) in ((:n, :A), (:n, :B), (:p, :B), (:n, :C), (:p, :C)), φb in (N3.PHI3, π / 4)
        a = R(br, t, 8sin(φb - 1e-7), 8cos(φb - 1e-7)); b = R(br, t, 8sin(φb + 1e-7), 8cos(φb + 1e-7))
        @test b / a ≈ 1 atol = 0.2        # Gusakov Table 6: fit errors up to 20 %
    end
end

@testset "superfluid conduction factors" begin
    @test all(N3.baiko_Rn(0.0) .≈ 1)
    @test all(N3.baiko_Rp(0.0, 0.0) .≈ 1)
    @test all(isapprox.(N3.baiko_Rp(1e-9, 0.0), 1; rtol = 1e-6))
    # combined fits (Eqs. 47-48) near the one-sided fits (Eq. 46): within their errors
    for y in (1.0, 3.0, 6.0)
        @test all(isapprox.(N3.baiko_Rp(1e-6, y), N3.baiko_Rp(0.0, y); rtol = 0.15))
        @test all(isapprox.(N3.baiko_Rp(y, 1e-6), N3.baiko_Rp(y, 0.0); rtol = 0.15))
    end
    # Shternin & Yakovlev (2007): R(0) = 1 and the strong-superconductivity asymptotes
    r = 1.2
    @test N3.sy07_Rperp_tot(0.0, r) ≈ 1
    @test N3.sy07_Rmix(0.0, r) ≈ 1
    @test N3.sy07_Rperp_tot(1e4, r) ≈ 4π^2 * r / (45 * N3.ZETA3 * 1e4) rtol = 1e-3
    @test N3.sy07_Rpar_p(40.0) ≈ exp(-40.0) rtol = 0.02          # A∥ = 1.00, Eq. 91
end

@testset "superfluid modules" begin
    z = core_zone()                       # k_Fn ≈ 2.2, k_Fp ≈ 1.14 fm⁻¹ (test_physics_m2.jl)
    kn, kp = kF_fm(z, :n), kF_fm(z, :p)
    sf = Superfluidity(n3P2 = GaussianGap(5e8, kn, 1.0), p1S0 = GaussianGap(2e9, kp, 1.0))
    # heat capacity: jump at Tc, suppression below, ramp with smoothing
    c0 = DegenerateFermionHeatCapacity(:n)
    cs = DegenerateFermionHeatCapacity(:n; superfluidity = sf)
    @test heat_capacity(cs, 6e8, z) ≈ heat_capacity(c0, 6e8, z)
    @test heat_capacity(cs, 5e8 * (1 - 1e-9), z) / heat_capacity(c0, 5e8 * (1 - 1e-9), z) ≈ 2.188 rtol = 1e-3
    @test heat_capacity(cs, 5e7, z) < 1e-3 * heat_capacity(c0, 5e7, z)
    cr = DegenerateFermionHeatCapacity(:p; superfluidity = sf, smoothing = 0.1)
    cp0 = DegenerateFermionHeatCapacity(:p)
    @test heat_capacity(cr, 2.1e9, z) / heat_capacity(cp0, 2.1e9, z) ≈ (2.426 + 1) / 2 rtol = 1e-3
    @test heat_capacity(cr, 2.3e9, z) ≈ heat_capacity(cp0, 2.3e9, z)
    @test_throws ArgumentError DegenerateFermionHeatCapacity(:n; smoothing = -1)
    # modified Urca: Gusakov factors
    st = pairing_state(sf, 3e8, z)
    @test st.ntype === :B && st.vn > 0 && st.vp > 0
    for br in (:n, :p)
        Q0 = emissivity(ModifiedUrca(br), 3e8, z)
        @test emissivity(ModifiedUrca(br; superfluidity = sf), 3e8, z) ≈
              Q0 * murca_reduction_gusakov(br, :B, st.vn, st.vp)
        Qn = emissivity(ModifiedUrca(br; prescription = :nscool, superfluidity = sf), 3e8, z)
        @test 0 < Qn < emissivity(ModifiedUrca(br; prescription = :nscool), 3e8, z)
    end
    @test emissivity(ModifiedUrca(:n; superfluidity = sf), 3e9, z) ≈ emissivity(ModifiedUrca(:n), 3e9, z)
    # bremsstrahlung and direct Urca reduced, pp by protons only
    for p in (:nn, :np, :pp)
        @test emissivity(NucleonBremsstrahlung(p; superfluidity = sf), 3e8, z) <
              emissivity(NucleonBremsstrahlung(p), 3e8, z)
    end
    @test emissivity(NucleonBremsstrahlung(:pp; superfluidity = sf), 3e8, z) ≈
          emissivity(NucleonBremsstrahlung(:pp), 3e8, z) * N3.brems_Rpp_pA(st.vp)
    # Cooper pairs: zero above Tc; Leinson triplet coupling = 0.19 × Yakovlev et al.
    sfn = Superfluidity(n3P2 = GaussianGap(5e8, kn, 1.0))
    @test emissivity(CooperPairEmission(sfn), 6e8, z) == 0
    QL = emissivity(CooperPairEmission(sfn), 3e8, z)
    QY = emissivity(CooperPairEmission(sfn; prescription = :yakovlev2001), 3e8, z)
    @test QL / QY ≈ 1.26^2 / 2 / 4.17 rtol = 1e-6
    vn = pairing_state(sfn, 3e8, z).vn
    pFmc = Const.hbar * kn * 1e13 / (Const.mn * Const.c)
    @test QY ≈ 1.170e21 * z.comp.mstn * pFmc * 0.3^7 * 3 * 4.17 * N3.pbf_F(vn, :B)
    @test emissivity(SpinWaveDecay(sfn), 3e8, z) > 0
    @test emissivity(SpinWaveDecay(sfn), 6e8, z) == 0
    # conductivities: superfluidity raises the neutron and lepton conductivities here
    @test conductivity(CoreNeutronConductivity(superfluidity = sf), 3e8, z) >
          conductivity(CoreNeutronConductivity(), 3e8, z)
    @test conductivity(CoreLeptonConductivity(superfluidity = sf), 3e8, z) >
          conductivity(CoreLeptonConductivity(), 3e8, z)
    @test conductivity(CoreLeptonConductivity(superfluidity = sf), 3e9, z) ≈
          conductivity(CoreLeptonConductivity(), 3e9, z)
    # derivatives through the superfluid physics (Jacobian), near and below Tc
    ph = standard_physics(superfluidity = sf)
    for T in (4.9e8, 3e8, 1e8)
        for fam in (ph.heat_capacity, ph.conductivity, ph.emissivity), m in fam
            f = fam === ph.heat_capacity ? heat_capacity : fam === ph.conductivity ? conductivity : emissivity
            d = ForwardDiff.derivative(t -> f(m, t, z), T)
            @test isfinite(d)
            v1, v2 = f(m, T * (1 + 1e-6), z), f(m, T * (1 - 1e-6), z)
            v1 == v2 || @test d ≈ (v1 - v2) / (2e-6T) rtol = 1e-3
        end
    end
end

@testset "modified Urca proton branch (Gusakov 2002)" begin
    z = core_zone(; nb = 0.5, Ye = 0.12, Ymu = 0.0)       # 3k_Fp − k_Fn > k_Fe here
    kn, kp, ke = kF_fm(z, :n), kF_fm(z, :p), kF_fm(z, :e)
    @test 3kp - kn > ke
    x = ke + 3kp - kn
    @test emissivity(ModifiedUrca(:p), 1e9, z) / emissivity(ModifiedUrca(:p; gusakov_correction = false), 1e9, z) ≈
          4ke * (3kp - kn) / x^2
    z2 = core_zone(; nb = 0.3, Ye = 0.05, Ymu = 0.0)       # no correction where 3k_Fp − k_Fn < k_Fℓ
    @test 3kF_fm(z2, :p) - kF_fm(z2, :n) < kF_fm(z2, :e)
    @test emissivity(ModifiedUrca(:p), 1e9, z2) ≈ emissivity(ModifiedUrca(:p; gusakov_correction = false), 1e9, z2)
end

@testset "crust neutrino fits of the review's Table 1" begin
    # Kantor & Gusakov (2007): plasma-frequency limits and comparison with Yakovlev et al. (2001)
    t = 1e7 * Const.kB / (Const.me * Const.c^2)
    pF = Const.hbar / (Const.me * Const.c) * cbrt(3π^2 * 1e10 / Const.mu)
    _, f = N3.plasmon_kantor_gusakov(1e7, 1e10)
    @test f ≈ sqrt(4 * N3.ALPHA_F / (3π) * pF^3 / sqrt(1 + pF^2)) / t rtol = 1e-3
    @test N3.plasmon_kantor_gusakov(1e11, 1e3)[2] ≈ sqrt(4π * N3.ALPHA_F / 9) rtol = 0.01
    zc = ZoneProps(1e11, 1e29, 6e34, 1.1e6, 0.8, INNER_CRUST, synthetic_comp(1e11))
    for T in (3e8, 1e9, 3e9)
        r = emissivity(PlasmonDecay(), T, zc) / emissivity(PlasmonDecay(fit = :yakovlev2001), T, zc)
        @test 0.7 < r < 1.1
    end
    @test_throws ArgumentError PlasmonDecay(fit = :x)
    # Ofengeim et al. (2014) Fig. 1: lg L at τ = 1
    function lgL(Z, A, lgG, xi)
        G = exp10(lgG); n34 = (0.5748 * Z * sqrt(A) / G)^6
        T9 = Z / 0.9914 * sqrt(n34 / A)
        log10(ofengeim_coulomb_logarithm(Z, A, n34 * 1e34, T9 * 1e9, xi / (0.06665 * cbrt(Z * n34))))
    end
    @test lgL(6.0, 12.0, 1.5, 0.0) ≈ -0.45 atol = 0.1
    @test lgL(6.0, 12.0, 4.0, 0.0) ≈ -2.6 atol = 0.1
    @test lgL(26.0, 56.0, 1.5, 0.0) ≈ -0.1 atol = 0.1
    @test lgL(26.0, 56.0, 4.0, 0.0) ≈ -1.95 atol = 0.15
    @test lgL(50.0, 120.0, 1.5, 2.0) ≈ -0.2 atol = 0.1
    @test N3._ofengeim_f(1e-6) ≈ N3._ofengeim_f(2e-4) - (2e-4 - 1e-6) / 6 rtol = 1e-6
    B = ElectronIonBremsstrahlung()
    @test emissivity(B, 5e8, zc) > 0
    @test 0.2 < emissivity(B, 5e8, zc) / emissivity(ElectronIonBremsstrahlung(fit = :kaminker1999), 5e8, zc) < 5
end

@testset "BPY16 envelopes" begin
    g = 2.4271e14
    for (mix, rb) in ((:CFe, 1e10), (:HeC, 1e9), (:HHe, 1e8)), rs in (1e5, 1e8)
        e = BPY16Envelope(mixture = mix, rho_star = rs, rho_b = rb)
        for Tb in (3e7, 3e8)
            Ts = surface_temperature(e, Tb, g)
            @test N3.bpy16_Tb(e, Ts / 1e6) ≈ Tb rtol = 1e-8
            @test ForwardDiff.derivative(x -> surface_temperature(e, x, g), Tb) ≈
                  (surface_temperature(e, Tb * 1.0001, g) - surface_temperature(e, Tb * 0.9999, g)) / (2e-4Tb) rtol = 1e-4
        end
    end
    # almost no carbon: close to the iron envelope of PCY97
    @test surface_temperature(BPY16Envelope(rho_star = 1e4), 1e8, g) ≈
          surface_temperature(PCY97Envelope(), 1e8, g) rtol = 0.1
    # light elements make the envelope more transparent
    @test surface_temperature(BPY16Envelope(rho_star = 1e10), 1e8, g) >
          surface_temperature(BPY16Envelope(rho_star = 1e4), 1e8, g)
    @test envelope_density(BPY16Envelope(mixture = :HeC, rho_b = 1e9)) == 1e9
    @test_throws ArgumentError BPY16Envelope(mixture = :HHe, rho_b = 1e10)
end
