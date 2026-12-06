# Milestone 5: general compositions (species registry), CompOSE reader, BSk
# analytic equations of state, hyperon direct Urca.

const MEVFM3_GCM3 = NSTherm.Const.MeV / NSTherm.Const.fm^3 / NSTherm.Const.c^2
const MEVFM3_DYN = NSTherm.Const.MeV / NSTherm.Const.fm^3

gzone(c; nb = 0.5, region = CORE) = ZoneProps(5e14, 1e35, nb * 1e39, 5e5, 0.7, region, general_composition(c))

# a five-point CompOSE folder: outer crust, inner crust, three core points
# (npe; npeμΛ; npeμΛΣ⁻Δ⁻), effective masses in eos.micro for the core
function synthetic_compose(dir)
    write(joinpath(dir, "eos.t"), "1\n1\n0.0\n")
    write(joinpath(dir, "eos.yq"), "1\n1\n0.0\n")
    write(joinpath(dir, "eos.nb"), "1\n5\n1.0e-4\n1.0e-3\n0.1\n0.3\n0.5\n")
    Q1 = (1e-3, 1e-2, 0.5, 20.0, 80.0); Q7 = (-0.01, -0.005, -0.008, 0.02, 0.06)
    open(joinpath(dir, "eos.thermo"), "w") do io
        println(io, "939.565 938.272 1")
        for i in 1:5
            println(io, "1 $i 1 $(Q1[i]) 0 0 0 0 0 $(Q7[i]) 0")
        end
    end
    open(joinpath(dir, "eos.compo"), "w") do io
        println(io, "1 1 1 0 1 0 $(26 / 56) 1 999 56 26 $(1 / 56)")
        println(io, "1 2 1 0 2 0 0.18 10 0.4 1 999 100 30 0.006")
        println(io, "1 3 1 0 3 10 0.95 11 0.05 0 0.05 0")
        println(io, "1 4 1 0 5 10 0.85 11 0.12 0 0.08 1 0.04 100 0.03 0")
        println(io, "1 5 1 0 7 10 0.7 11 0.15 0 0.03 1 0.02 100 0.05 110 0.04 20 0.06 0")
    end
    open(joinpath(dir, "eos.micro"), "w") do io
        for i in 3:5
            println(io, "1 $i 1 5 10040 0.8 11040 0.7 100040 0.75 110041 0.6 20041 0.5")
        end
    end
    return dir
end

@testset "species registry" begin
    @test length(GENERAL_COMP_KEYS) == length(keys(SPECIES)) + length(BARYONS) + 3
    @test species_info(:dm).g == 4 && species_info(:qu).baryon ≈ 1 / 3
    @test sum(species_info(s).charge for s in DELTAS) == 2
    c = (Ye = 0.1, Yn = 0.8, Yp = 0.1, mstn = 0.7, mstp = 0.6)
    @test fraction(c, :lam) == 0 && mstar_ratio(c, :lam) == 1 && mstar_ratio(c, :e) == 1
    @test fraction(c, :n) == 0.8 && mstar_ratio(c, :p) == 0.6
    g = general_composition(c)
    @test keys(g) == GENERAL_COMP_KEYS && g.Yn == 0.8 && g.mstxim == 1.0 && g.Ydm == 0.0
    @test present_species([g]) == (:e, :n, :p)
    # degeneracy g = 4: k_F = (6π² n / g)^(1/3)
    z = gzone((Ydm = 0.06, mstdm = 0.5))
    @test kF_fm(z, :dm) ≈ cbrt(6π^2 * 0.06 * 0.5 / 4)
    # heat capacity of a g = 4 gas: C ∝ g m* p_F
    zl = gzone((Ylam = 0.06, mstlam = 0.5))
    Cd = heat_capacity(DegenerateFermionHeatCapacity(:dm), 1e9, z)
    Cl = heat_capacity(DegenerateFermionHeatCapacity(:lam), 1e9, zl)
    @test Cd / Cl ≈ (1232.0 / 1115.683) * 2 * 2^(-1 / 3) rtol = 1e-12
    @test_throws ArgumentError DegenerateFermionHeatCapacity(:qu)
end

@testset "CompOSE reader" begin
    dir = synthetic_compose(mktempdir())
    eos = read_compose(dir; name = "synthetic")
    @test length(eos) == 5
    @test eos.region == [OUTER_CRUST, INNER_CRUST, CORE, CORE, CORE]
    @test eos.rho[3] ≈ (1 - 0.008) * 0.1 * 939.565 * MEVFM3_GCM3 rtol = 1e-12
    @test eos.P[4] ≈ 20 * 0.3 * MEVFM3_DYN rtol = 1e-12
    @test eos.nb[5] ≈ 0.5e39 rtol = 1e-12
    c1, c2, c5 = eos.comp[1], eos.comp[2], eos.comp[5]
    @test c1.A_cell ≈ 56 && c1.A_ion == 56 && c1.Z == 26 && c1.Yn == 0
    @test c2.A_cell ≈ 1 / 0.006 && c2.A_ion == 100 && c2.Z == 30 && c2.Yn == 0.4 && c2.Ye == 0.18
    @test fraction(c5, :sigm) == 0.04 && fraction(c5, :dm) == 0.06 && fraction(c5, :mu) == 0.02
    # masses: Landau (J = 40) where given, else from the Dirac mass with k_F of
    # the species' degeneracy
    hc = 197.3269804
    kS = cbrt(3π^2 * 0.04 * 0.5) * hc; mS = species_info(:sigm).mass_MeV
    kD = cbrt(6π^2 * 0.06 * 0.5 / 4) * hc
    @test c5.mstn == 0.8 && c5.mstp == 0.7 && c5.mstlam == 0.75
    @test c5.mstsm ≈ sqrt(kS^2 + (0.6mS)^2) / mS rtol = 1e-12
    @test c5.mstdm ≈ sqrt(kD^2 + (0.5 * 1232.0)^2) / 1232.0 rtol = 1e-12
    @test mstar_ratio(eos.comp[3], :lam) == 0.75             # given even where Λ is absent
    d = read_compose(dir; mass = :dirac)
    @test d.comp[5].mstsm == 0.6 && d.comp[5].mstn == 1.0   # no Dirac ratio for n in the file
    kn = cbrt(3π^2 * 0.7 * 0.5) * hc; mn = species_info(:n).mass_MeV
    @test read_compose(dir; mass = :landau_from_dirac).comp[5].mstsm ≈ c5.mstsm
    @test read_compose(dir; mass = :landau_from_dirac).comp[5].mstn == 0.8   # no Dirac ratio: Landau kept
    @test_throws ArgumentError read_compose(dir; mass = :bogus)
    # free-neutron mass in the inner crust from a function of k_F,n
    e2 = read_compose(dir; crust_mstn = nscool_crust_mstn)
    @test e2.comp[2].mstn ≈ nscool_crust_mstn(cbrt(3π^2 * 0.4 * 1e-3)) && e2.comp[1].mstn == 1
    # splicing with a lower table
    hz = joinpath(@__DIR__, "..", "benchmarks", "compose_cmf", "reference", "coolaxions", "Crust_EOS_Cat_HZD-NV.dat")
    if isfile(hz)
        low = read_nscool_crust(hz)
        @test all(r -> r != CORE, low.region) && low.comp[1].Ye ≈ low.comp[1].Z / low.comp[1].A_cell
        sp = splice_eos(eos, low)
        @test issorted(sp.rho) && issorted(sp.P) && sp.rho[end] == eos.rho[end]
        @test minimum(sp.rho) < minimum(eos.rho) && count(==(CORE), sp.region) == 3
        @test maximum(sp.rho[sp.rho .< eos.rho[1]]) < eos.rho[1]
    end
end

@testset "BSk analytic EoS" begin
    @test_throws ArgumentError BSkEOS(23)
    m24 = BSkEOS(24)
    # Pearson et al. (2018): neutron drip and crust-core transition of BSk24
    @test bsk_neutron_drip(m24) > 2.5e-4 && 0.07 < bsk_crust_core(m24) < 0.09
    # ρ(n) and n(ρ) are inverse
    for n in (1e-6, 1e-3, 0.05, 0.3, 1.0)
        @test bsk_nb(m24, bsk_rho(m24, n)) ≈ n rtol = 1e-9
    end
    # against the Fortran routines bskfit18.f (reference values, also used by the B5 benchmark)
    ref = joinpath(@__DIR__, "data", "bskfit18_reference.txt")
    if isfile(ref)
        worst = Dict{Tuple{String,Int},Float64}()
        upd(k, d) = (worst[k] = max(get(worst, k, 0.0), abs(d)))
        for l in eachline(ref)
            occursin(r"^[PRCI] ", l) || continue
            t = split(l); tag, K = t[1], parse(Int, t[2]); v = parse.(Float64, t[3:end]); m = BSkEOS(K)
            if tag == "P"
                upd(("P", K), log10(bsk_pressure(m, 10^v[1])) - v[2])
            elseif tag == "R"
                upd(("rho", K), bsk_rho(m, v[1]) / v[2] - 1)
            elseif tag == "C"
                Ye, Ymu = bsk_core_fractions(m, v[1])
                upd(("Y", K), max(abs(Ye - v[2]), abs(Ymu - v[3])))
                mp, mn = bsk_effective_masses(m, v[1], v[2] + v[3])
                upd(("m*", K), max(abs(mp / v[4] - 1), abs(mn / v[5] - 1)))
            elseif tag == "I" && v[1] < bsk_crust_core(m)
                c = bsk_inner_crust(m, v[1])
                upd(("A_cell", K), c.A_cell / v[3] - 1); upd(("A", K), c.A_ion / v[2] - 1)
            end
        end
        for ((q, K), d) in worst
            tol = q == "P" ? 5e-6 : q == "rho" ? 1e-6 : q == "Y" ? 1e-7 : q == "m*" ? 1e-6 :
                  q == "A_cell" ? 1e-6 : (K in (20, 21) ? 2e-2 : 2e-3)
            @test d < tol
        end
        @test length(worst) >= 6 * 7
    end
    # composition: β equilibrium and charge neutrality of the core fit
    Ye, Ymu = bsk_core_fractions(m24, 0.5)
    @test 0 < Ymu < Ye < 0.2
    r, c = bsk_composition(m24, 0.5)
    @test r == CORE
    @test c.Yp ≈ Ye + Ymu && c.Yn ≈ 1 - c.Yp && 0.3 < c.mstn < 1 && 0.3 < c.mstp < 1
    ri, ci = bsk_composition(m24, 0.01)
    @test ri == INNER_CRUST && bsk_composition(m24, 1e-5)[1] == OUTER_CRUST
    @test ci.Yn > 0.5 && ci.A_cell > ci.A_ion > ci.Z > 0
    # BSk24 star: Pearson et al. (2018) Table 16, 17: R(1.4) = 12.57 km, M_max = 2.279
    eos = eos_table(m24)
    @test all(diff(eos.P) .> 0) && eos.region[1] == OUTER_CRUST && eos.region[end] == CORE
    @test radius_km(tov_for_mass(eos, 1.4)) ≈ 12.57 atol = 0.04
    # direct-Urca threshold of BSk24, n_DU = 0.453 fm⁻³ (Table 19)
    nDU = first(n for n in 0.3:0.0005:0.6 if (Y = bsk_core_fractions(m24, n);
                                             cbrt(Y[1] + Y[2]) + cbrt(Y[1]) >= cbrt(1 - Y[1] - Y[2])))
    @test nDU ≈ 0.453 atol = 0.002
end

@testset "hyperon direct Urca" begin
    # Yakovlev et al. (2001) Table 4 (and NSCool's nudurca_h)
    @test hyperon_durca_ratio(:lam_p) ≈ 0.0394 atol = 2e-4
    @test hyperon_durca_ratio(:sigm_n) ≈ 0.0125 atol = 2e-4
    @test hyperon_durca_ratio(:sigm_lam) ≈ 0.2055 atol = 5e-4
    @test hyperon_durca_ratio(:sigm_sig0) ≈ 0.6052 atol = 5e-4
    @test_throws ArgumentError hyperon_durca_ratio(:n_p)
    @test length(HYPERON_DURCA_PROCESSES) == 9
    T = 3e8; T9 = T / 1e9
    # Λ → p e ν̄ allowed (k_F,Λ < k_F,p + k_F,e), no muons
    c = (Ye = 0.12, Yp = 0.12, Yn = 0.78, Ylam = 0.10, mstp = 0.7, mstlam = 0.75, mstn = 0.8)
    z = gzone(c; nb = 0.6)
    kl, kp, ke = kF_fm(z, :lam), kF_fm(z, :p), kF_fm(z, :e)
    @test kl < kp + ke
    q = emissivity(HyperonDirectUrca(:lam_p), T, z)
    mue = sqrt(ke^2 + (0.51099895 / 197.3269804)^2)
    @test q ≈ 4.00e27 * hyperon_durca_ratio(:lam_p) * (0.75 * 1115.683) * (0.7 * 938.27208816) /
              939.56542052^2 * (mue / 1.68) * T9^6 rtol = 1e-3
    # NSCool's nudurca_h: 4.24e27, m*/m ratios, (n_e/n₀)^(1/3), tabulated r
    @test emissivity(HyperonDirectUrca(:lam_p; prescription = :nscool), T, z) ≈
          4.24e27 * 0.0394 * 0.75 * 0.7 * cbrt(0.12 * 0.6 / 0.16) * T9^6 rtol = 1e-12
    @test emissivity(HyperonDirectUrca(:xim_lam; prescription = :nscool), T, z) == 0
    @test_throws ArgumentError HyperonDirectUrca(:lam_p; prescription = :bogus)
    @test emissivity(HyperonDirectUrca(:sigm_n), T, z) == 0           # no Σ⁻
    @test emissivity(HyperonDirectUrca(:lam_p), T, gzone(c; nb = 0.6, region = INNER_CRUST)) == 0
    # closed when k_F,Λ > k_F,p + k_F,e
    z2 = gzone((Ye = 0.01, Yp = 0.01, Yn = 0.6, Ylam = 0.39, mstp = 0.7, mstlam = 0.75); nb = 0.6)
    @test emissivity(HyperonDirectUrca(:lam_p), T, z2) == 0
    @test 0 < emissivity(HyperonDirectUrca(:lam_p; width = 0.05), T, z2) < q
    # nucleon direct Urca, NSCool's form; muons only with the electron branch open
    zn = gzone((Ye = 0.12, Ymu = 0.08, Yp = 0.20, Yn = 0.80, mstn = 0.8, mstp = 0.7); nb = 0.6)
    fe, fm = cbrt(0.12 * 0.6 / 0.16), cbrt(0.08 * 0.6 / 0.16)
    @test emissivity(DirectUrca(prescription = :nscool), T, zn) ≈ 4.24e27 * 0.8 * 0.7 * (fe + fm) * T9^6 rtol = 1e-12
    zm = gzone((Ye = 0.001, Ymu = 0.149, Yp = 0.15, Yn = 0.85); nb = 0.6)    # only the muon triangle holds
    @test emissivity(DirectUrca(prescription = :nscool), T, zm) == 0 && emissivity(DirectUrca(), T, zm) > 0
    # NSCool's ion volume factor on the crust nn bremsstrahlung
    @test nscool_ion_volume_fraction(1e14) ≈ 0.33586 rtol = 1e-4
    zc = gzone((Ye = 0.03, Yn = 0.8, A_cell = 1000.0, A_ion = 200.0, Z = 30.0, mstn = 0.9);
               nb = 0.06, region = INNER_CRUST)
    zc = NSTherm.ZoneProps(1e14, zc.P, zc.nb, zc.r, zc.ephi, zc.region, zc.comp)
    @test emissivity(NucleonBremsstrahlung(:nn; ion_volume = true), T, zc) ≈
          (1 - 0.33586) * emissivity(NucleonBremsstrahlung(:nn), T, zc) rtol = 1e-4
    @test_throws ArgumentError NucleonBremsstrahlung(:np; ion_volume = true)
    # standard_physics: hyperon heat capacities and processes
    ph = standard_physics(hyperons = true)
    labs = NSTherm.label.(ph.emissivity)
    @test count(startswith("HyperonDirectUrca"), labs) == 9
    @test count(m -> m isa DegenerateFermionHeatCapacity, ph.heat_capacity) == 4 + length(HYPERONS) + length(DELTAS)
    pn = standard_physics(hyperons = true, durca_prescription = :nscool, crust_nn_ion_volume = true,
                          prescription = :nscool)
    @test count(startswith("HyperonDirectUrca"), NSTherm.label.(pn.emissivity)) == 4
    @test all(m -> !(m isa Union{DirectUrca,HyperonDirectUrca}) || m.prescription === :nscool, pn.emissivity)
    @test any(m -> m isa NucleonBremsstrahlung && m.ion_volume, pn.emissivity)
    @test count(startswith("HyperonDirectUrca"), NSTherm.label.(standard_physics(hyperons = true, durca = false).emissivity)) == 0
end
