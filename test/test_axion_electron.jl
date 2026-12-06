# Axion–electron coupling: electron–nucleus bremsstrahlung in the crust
# (Sedrakian 2019 prescription and the Born rate derived for NSTherm).
using LinearAlgebra, Random

const AXE = NSTherm

# --- explicit Dirac-matrix evaluation of the soft-axion bremsstrahlung amplitude
module DiracCheck
using LinearAlgebra
const I2 = Matrix{ComplexF64}(I, 2, 2)
const Z2 = zeros(ComplexF64, 2, 2)
const σ = [ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1]]
const γ0 = [I2 Z2; Z2 -I2]
const γv = [[Z2 σ[i]; -σ[i] Z2] for i in 1:3]
const γ5 = [Z2 I2; I2 Z2]
slash(p) = p[1] * γ0 - sum(p[i+1] * γv[i] for i in 1:3)
mdot(a, b) = a[1] * b[1] - a[2] * b[2] - a[3] * b[3] - a[4] * b[4]
function spinor(p, m, s)                       # ū u = 2m
    χ = s == 1 ? ComplexF64[1, 0] : ComplexF64[0, 1]
    return sqrt(p[1] + m) * vcat(χ, (sum(p[i+1] * σ[i] for i in 1:3) * χ) / (p[1] + m))
end
unitvec(rng) = (v = randn(rng, 3); v / norm(v))
# exact Σ|M|² (pseudoscalar vertex γ5, potential vertex γ0, both orderings) over
# the formula 2[q² − (q·k̂)²]/(E²(1 − v·k̂)(1 − v′·k̂))
function ratio(rng; m = 1.0, pmag = 3.0, ω = 1e-6 * pmag)
    E = sqrt(pmag^2 + m^2); p = vcat(E, pmag * unitvec(rng))
    kh = unitvec(rng); k = vcat(ω, ω * kh)
    E2 = E - ω; p2 = vcat(E2, sqrt(E2^2 - m^2) * unitvec(rng))
    SA = (slash(p .- k) + m * I) / (mdot(p .- k, p .- k) - m^2)
    q4 = p2 .+ k; SB = (slash(q4) + m * I) / (mdot(q4, q4) - m^2)
    tot = 0.0
    for s in 1:2, s2 in 1:2
        M = (spinor(p2, m, s2)' * γ0) * (γ0 * SA * γ5 + γ5 * SB * γ0) * spinor(p, m, s)
        tot += abs2(M)
    end
    qv = p2[2:4] .+ k[2:4] .- p[2:4]
    a, a2 = 1 - dot(p[2:4] / E, kh), 1 - dot(p2[2:4] / E2, kh)
    return tot / (2 * (dot(qv, qv) - dot(qv, kh)^2) / (a * a2 * E^2))
end
end

# zones: outer crust (no free neutrons) and a Negele–Vautherin inner-crust cell
function axe_outer_zone(; rho = 1e9, Z = 26.0, A = 56.0)
    comp = (Ye = Z / A, Ymu = 0.0, Yn = 0.0, Yp = 0.0, mstn = 1.0, mstp = 1.0, A_cell = A, A_ion = A, Z = Z)
    return ZoneProps(rho, 1e27, rho / AXE.Const.mu, 1.15e6, 0.8, AXE.OUTER_CRUST, comp)
end
function axe_inner_zone()
    Z, A, Ac, nb = 50.0, 161.0, 1100.0, 5.77e-3
    comp = (Ye = Z / Ac, Ymu = 0.0, Yn = 1 - A / Ac, Yp = 0.0, mstn = 1.0, mstp = 1.0, A_cell = Ac, A_ion = A, Z = Z)
    return ZoneProps(9.685e12, 1e30, nb * 1e39, 1.12e6, 0.8, AXE.INNER_CRUST, comp)
end

@testset "axion–electron: matrix element" begin
    rng = MersenneTwister(7)
    for pm in (0.1, 1.0, 30.0)
        r = [DiracCheck.ratio(rng; pmag = pm) for _ in 1:150]
        @test maximum(abs.(r .- 1)) < 1e-4
    end
end

@testset "axion–electron: angular factor G_a" begin
    for y in (1e-6, 0.01, 0.3, 1.0)
        @test axion_electron_G(y, 1e-3) ≈ 1 rtol = 1e-5
    end
    for xr in (0.3, 1.0, 10.0)                      # backscattering, closed form
        v2 = xr^2 / (1 + xr^2); v = sqrt(v2)
        ref = 0.75 * (1 - v2) * (2 - (1 - v2) / v * log((1 + v) / (1 - v))) / v2
        @test axion_electron_G(1.0, xr) ≈ ref rtol = 1e-8
    end
    @test axion_electron_G(1e-12, 1e3) ≈ 1.5 rtol = 1e-3      # y ≪ 1/x_r²: 3/2
    # direct quadrature of J over k̂ (independent of the Feynman-parameter reduction)
    let y = 0.1, xr = 3.0
        v = xr / sqrt(1 + xr^2); ϑ = acos(1 - 2y)
        p1 = [0.0, 0.0, 1.0]; p2 = [sin(ϑ), 0.0, cos(ϑ)]
        qh = (p2 - p1) / norm(p2 - p1)
        μ, wμ = AXE.gauss_legendre(600)
        nφ = 720; J = 0.0
        for i in eachindex(μ), j in 0:nφ-1
            φ = 2π * j / nφ; st = sqrt(1 - μ[i]^2)
            kh = [st * cos(φ), st * sin(φ), μ[i]]
            J += wμ[i] * (2π / nφ) * (1 - dot(qh, kh)^2) / ((1 - v * dot(p1, kh)) * (1 - v * dot(p2, kh)))
        end
        @test axion_electron_G(y, xr) ≈ 3 / (8π) * (1 - v^2) * J rtol = 1e-6
    end
    @test_throws DomainError axion_electron_G(0.0, 1.0)
end

@testset "axion–electron: Born F" begin
    # non-relativistic limit: F = (4/3)[Λ₀(s, w + w₁, 0) − Λ₀(s, w₁, 0)]
    for (s, w, w1) in ((1e-3, 1e3, 0.0), (2e-3, 74.0, 0.3), (1e-3, 3.7, 1.1), (3e-4, 1e4, 5.0))
        ex = 4 / 3 * (coulomb_lambda0(s, w + w1, 0.0) - coulomb_lambda0(s, w1, 0.0))
        @test AXE._axe_F(s, w, w1, 1e-3) ≈ ex rtol = 1e-6
    end
    # table interpolation in x_r against G_a computed at the quadrature nodes
    tab = AXE.AXE_TABLES
    for xr in (0.05, 0.7, 4.3, 37.0, 210.0), (s, w, w1) in ((2e-3, 74.0, 0.3), (1e-3, 3.7, 1.1))
        direct = 2 / 3 * sum(tab.wy[j] * tab.y[j] * (exp(-w1 * tab.y[j]) - exp(-(w + w1) * tab.y[j])) *
                             axion_electron_G(tab.y[j], xr) / (tab.y[j] + s)^2 for j in eachindex(tab.y))
        @test AXE._axe_F(s, w, w1, xr) ≈ direct rtol = 2e-3
    end
    # ultrarelativistic, uncorrelated, Thomas–Fermi screening (s = α/π): the
    # bracket B of Iwamoto's form (π²/120) α Z² n_i g² T⁴ B/ε_e², B = F (2α/π) γ²,
    # grows as 2 ln γ (Sedrakian 2016, Eq. 25)
    α = AXE.ALPHA_F
    B(xr) = AXE._axe_F(α / π, 1e10, 0.0, xr) * 2α / π * (1 + xr^2)
    @test B(1000.0) - B(300.0) ≈ 2 * log(sqrt(1 + 1000.0^2) / sqrt(1 + 300.0^2)) rtol = 0.02
    # F decreases with density in the inner crust (relativistic suppression)
    z1, z2 = axe_outer_zone(rho = 1e10), axe_inner_zone()
    F(z) = axion_electron_F(z.comp.Ye * z.nb, z.comp.Z, z.comp.A_ion, 1e9)
    @test 0 < F(z2) < F(z1) < 1
end

@testset "axion–electron: Sedrakian (2019) fits" begin
    # Eqs. A1-A6
    uS0 = 0.488049 + 1.25585 - 0.743902          # u_S(Γ₀) = 0.999997 as printed
    @test log10(axion_electron_F_sedrakian(1e10, 1000.0)) ≈ 0.21946 + 0.00287263e2 - 0.000142016e4 - (1 - uS0) rtol = 1e-10
    @test log10(axion_electron_F_sedrakian(1e13, 1000.0)) ≈ -6.47808 + 0.068645 * 169 - 0.000252677 * 169^2 - (1 - uS0) rtol = 1e-10
    uL = 0.672409 + 0.182774 * 0.1 + 0.144817 * 0.01
    @test log10(axion_electron_F_sedrakian(1e10, 100.0)) ≈ 0.21946 + 0.00287263e2 - 0.000142016e4 - (1 - uL) rtol = 1e-10
    # near-continuity at x₀ = 11.4 and at Γ = 180 (≤ 0.02 dex as printed)
    @test abs(log10(axion_electron_F_sedrakian(10^11.4 * (1 - 1e-9), 1e3) /
                    axion_electron_F_sedrakian(10^11.4 * (1 + 1e-9), 1e3))) < 0.02
    @test abs(log10(axion_electron_F_sedrakian(1e11, 180.0) / axion_electron_F_sedrakian(1e11, 180.0 + 1e-9))) < 0.025
    # the printed solid fit collapses for Γ ≳ 2000; gamma_cap holds it
    @test axion_electron_F_sedrakian(1e12, 3000.0) < 1e-3 * axion_electron_F_sedrakian(1e12, 1000.0)
    @test axion_electron_F_sedrakian(1e12, 3000.0; gamma_cap = 1e3) == axion_electron_F_sedrakian(1e12, 1000.0)
    # Fig. 9 of the paper: log F ≈ 0.2 at ρ = 10⁴, ≈ −2.7 at 10¹⁴ g cm⁻³ (Γ = 1000)
    @test isapprox(log10(axion_electron_F_sedrakian(1e4, 1e3)), 0.2; atol = 0.05)
    @test isapprox(log10(axion_electron_F_sedrakian(1e14, 1e3)), -2.7; atol = 0.1)
end

@testset "axion–electron: emissivity" begin
    c = AxionCouplings(Cn = 0.0, Cp = 0.0, Ce = 1 / 3, fa = 1e8)
    z = axe_outer_zone()
    T = 3e8
    gae = c.Ce * 0.51099895e-3 / c.fa
    a26 = 1e26 * gae^2 / 4π
    Z, A = z.comp.Z, z.comp.A_ion
    ni = z.comp.Ye * z.nb / Z
    rhoN = ni * A * AXE.Const.mu
    m1 = AxionElectronBremsstrahlung(c; F = 1.0)
    Q1 = AXE.emissivity(m1, T, z)
    # Sedrakian Eq. 9 = 10.85 ρ α_ae,26 (Z²/A) T₈⁴ F; Eq. 10 prints 1.08
    @test Q1 / (rhoN * a26 * Z^2 / A * (T / 1e8)^4) ≈ 10.846 rtol = 1e-3
    @test AXE.emissivity(AxionElectronBremsstrahlung(c; F = 1.0, prefactor = :eq10), T, z) /
          (rhoN * a26 * Z^2 / A * (T / 1e8)^4) ≈ 1.08 rtol = 1e-12
    # per unit mass: 1.08×10²³ α_ae T₇⁴ (Z²/A) F erg g⁻¹ s⁻¹ (Nakagawa et al. 1987)
    @test Q1 / rhoN / (gae^2 / 4π * (T / 1e7)^4 * Z^2 / A) ≈ 1.0846e23 rtol = 1e-3
    # scalings
    @test AXE.emissivity(m1, 2T, z) ≈ 16Q1 rtol = 1e-12
    c2 = AxionCouplings(Cn = 0.0, Cp = 0.0, Ce = 2 / 3, fa = 2e8)
    @test AXE.emissivity(AxionElectronBremsstrahlung(c2; F = 1.0), T, z) ≈ Q1 rtol = 1e-12
    @test AXE.emissivity(m1, T, ax_zone()) == 0                          # core
    @test AXE.emissivity(AxionElectronBremsstrahlung(ksvz_couplings(1e8)), T, z) == 0
    # Sedrakian F path: Γ of his Eq. 8 (22.73 Z²/T₆ (ρ₆/A)^{1/3})
    ms = AxionElectronBremsstrahlung(c)
    Γ8 = 22.73 * Z^2 / (T / 1e6) * cbrt(rhoN / 1e6 / A)
    @test AXE.emissivity(ms, T, z) / Q1 ≈ axion_electron_F_sedrakian(rhoN, Γ8) rtol = 5e-3
    # density option: equal in the outer crust; ρ/(n_i A m_u) in the inner crust (at fixed F)
    @test AXE.emissivity(AxionElectronBremsstrahlung(c; F = 1.0, density = :total), T, z) ≈ Q1 rtol = 1e-3
    zi = axe_inner_zone()
    nii = zi.comp.Ye * zi.nb / zi.comp.Z
    @test AXE.emissivity(AxionElectronBremsstrahlung(c; F = 1.0, density = :total), T, zi) /
          AXE.emissivity(AxionElectronBremsstrahlung(c; F = 1.0), T, zi) ≈ zi.rho / (nii * zi.comp.A_ion * AXE.Const.mu) rtol = 1e-10
    # Born F path
    mb = AxionElectronBremsstrahlung(c; F = :born)
    @test AXE.emissivity(mb, T, zi) / AXE.emissivity(m1, T, zi) ≈
          axion_electron_F(zi.comp.Ye * zi.nb, zi.comp.Z, zi.comp.A_ion, T) rtol = 1e-12
    # derivatives (T, f_a)
    for m in (ms, mb), zz in (z, zi)
        Tq = zz === z ? 5e8 : 2e9          # away from Γ = 180
        d = ForwardDiff.derivative(t -> AXE.emissivity(m, t, zz), Tq)
        fd = (AXE.emissivity(m, Tq * (1 + 1e-6), zz) - AXE.emissivity(m, Tq * (1 - 1e-6), zz)) / (2e-6 * Tq)
        @test d ≈ fd rtol = 1e-5
    end
    dfa = ForwardDiff.derivative(f -> AXE.emissivity(AxionElectronBremsstrahlung(
        AxionCouplings(Cn = 0.0, Cp = 0.0, Ce = 1 / 3, fa = f)), T, z), 1e8)
    @test dfa ≈ -2 * AXE.emissivity(ms, T, z) / 1e8 rtol = 1e-10
    # constructor checks and labels
    @test_throws ArgumentError AxionElectronBremsstrahlung(c; F = :nope)
    @test_throws ArgumentError AxionElectronBremsstrahlung(c; F = -1.0)
    @test_throws ArgumentError AxionElectronBremsstrahlung(c; density = :x)
    @test_throws ArgumentError AxionElectronBremsstrahlung(c; prefactor = :x)
    @test AXE.label(ms) == "AxionElectronBremsstrahlung(eZ, sedrakian2019)"
    @test AXE.channel(ms) === :axion
end

@testset "axion–electron: couplings and wiring" begin
    # Sedrakian (2019) Table I and Fig. 6
    table = ((0.0, -0.14, -0.13, 0.00), (0.25, -0.04, -0.24, 0.08), (0.5, 0.06, -0.36, 0.17),
             (0.75, 0.16, -0.47, 0.25), (1.0, 0.26, -0.58, 0.33))
    for (c2, Cn, Cp, Ce) in table
        c = sedrakian_dfsz_couplings(1e9; cos2β = c2)
        @test isapprox(c.Cn, Cn; atol = 0.006) && isapprox(c.Cp, Cp; atol = 0.006) && isapprox(c.Ce, Ce; atol = 0.006)
    end
    c6 = sedrakian_dfsz_couplings(1e9; cos2β = 0.344)
    @test abs(c6.Cn) < 2e-3 && isapprox(c6.Cp, -0.284; atol = 1e-3) && isapprox(c6.Ce, 0.115; atol = 1e-3)
    @test_throws DomainError sedrakian_dfsz_couplings(1e9; cos2β = 1.2)
    # DFSZ-I / II (thesis β convention)
    s2 = 100 / 101
    @test dfsz_couplings(1e9; tanβ = 10.0).Ce ≈ s2 / 3
    @test dfsz_couplings(1e9; tanβ = 10.0, model = :II).Ce ≈ -(1 - s2) / 3
    @test_throws ArgumentError dfsz_couplings(1e9; tanβ = 10.0, model = :III)
    # bundles
    has_e(Q) = any(m -> m isa AxionElectronBremsstrahlung, Q)
    d = dfsz_couplings(3e8; tanβ = 10.0)
    @test has_e(axion_emissivities(d))
    @test !has_e(axion_emissivities(ksvz_couplings(3e8)))
    @test !has_e(axion_emissivities(d; electrons = false))
    Qb = axion_emissivities(d; electron_options = (; F = :born))
    @test only(filter(m -> m isa AxionElectronBremsstrahlung, Qb)).F === :born
    @test has_e(standard_physics(axion = d).emissivity)
    @test !has_e(standard_physics(axion = d, axion_options = (; electrons = false)).emissivity)
end
