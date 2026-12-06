# Axion emission by electrons: electron–nucleus bremsstrahlung in the crust,
#
#     e + (A, Z) → e + (A, Z) + a,
#
# for the axion–electron coupling L = C_e/(2 f_a) ēγ^μγ₅e ∂_μ a, i.e. the
# Yukawa coupling g_ae = C_e m_e / f_a and α_ae = g_ae²/4π.
#
# Prescriptions for the factor F:
#
#   :sedrakian2019  Sedrakian, PRD 99, 043011 (2019), Eqs. 8-10 and the
#                   Appendix fits A1-A6 to the correlation functions of
#                   Nakagawa, Kohyama & Itoh (1987) (liquid) and Nakagawa,
#                   Adachi, Kohyama & Itoh (1988) (solid, lattice part):
#                     ε ∝ ρ α_ae (Z²/A) T⁴ F_{L/S}  (Eqs. 9-10, see below),
#                     log F = a + b x² + c x⁴ − [1 − u_{L/S}(Γ)],  x = log ρ,
#                   liquid for Γ ≤ 180. As printed, u_S(Γ) < 0 for Γ ≳ 2000, so
#                   F collapses in a cold crystal (Sedrakian's Fig. 4 shows it).
#   :born           relativistic Born rate derived for this code, below.
#   number          fixed F.
#
# Rate (derived for this code; design document, "Axion–electron
# coupling"). For soft axions (ω ≪ q, ε_F) emitted by degenerate electrons
# scattering on the screened, correlated ions, the spin-summed matrix element
# of the pseudoscalar (equivalently derivative) coupling is
#
#     Σ|M|² = g_ae² |U(q)|² · 2[q² − (q·k̂)²] / [ε² (1 − v·k̂)(1 − v′·k̂)],
#
# (checked against an explicit Dirac-matrix evaluation in the tests), which
# gives, per unit volume,
#
#     Q = (π²/15) α² α_ae Z² n_i T⁴ F / m_e²  =  (π/60) α² C_e² Z n_e T⁴ F / f_a²,
#
#     F = (2/3) ∫₀¹ dy y S(y) G_a(y, x_r) / (y + s)²,     y = (q / 2p_F)².
#
# The prefactor is Sedrakian's Eq. 9 (n_B = A n_i) = 10.85 ρ α_ae,26 (Z²/A) T₈⁴ F
# erg cm⁻³ s⁻¹ = 1.08×10²³ α_ae T₇⁴ (Z²/A) F erg g⁻¹ s⁻¹ (Nakagawa et al. 1987);
# his Eq. 10 prints the coefficient as 1.08 (T₇⁴ = 10⁴ T₈⁴ dropped), which is
# available as prefactor = :eq10. For ultrarelativistic
# electrons without ion correlations and with Thomas–Fermi screening
# (s = α/π) it gives (π²/120) α Z² n_i g_ae² T⁴ [2 ln(2γ) + ln(α/π) + O(1)]/ε_e²,
# Iwamoto's (1984) form as quoted in Sedrakian (2016), Eq. 25, which has
# −ln(α/π): the emission logarithm runs from the beaming angle 1/γ to the
# typical scattering angle 2√s, ln(4γ²s). S(y)/(y + s)² is the effective screened and correlated
# electron–ion interaction of the crust conductivity module (Gnedin, Yakovlev &
# Potekhin 2001: electron and ion screening s, ion correlations / phonons w,
# finite nuclear size w₁). G_a is the angular factor of the axion emission,
#
#     G_a(y, x_r) = (3/8π) (1 − v²) ∫ dΩ_k [1 − (q̂·k̂)²] / [(1 − v·k̂)(1 − v′·k̂)],
#
# equal to 1 for non-relativistic electrons (then F = (4/3) Λ, Λ the Coulomb
# logarithm of electrical conduction without the Mott factor) and, for
# x_r = p_F/m_e c ≫ 1, ≈ 3/2 at y ≪ 1/x_r² and ∝ ln(x_r² y)/(x_r² y) above.
# The emission of relativistic electrons is therefore reduced by ~(m_e/p_F)²
# away from small-angle scattering: F ≈ 1 in white-dwarf matter, F ≪ 1 in the
# inner crust.
#
# Not included: the static-lattice (Bragg) contribution in the crystal, the
# band-structure corrections and non-Born effects beyond those in s and w; the
# electron processes in the core (e–p, e–e bremsstrahlung ∝ T⁶, further
# suppressed by (m_e/ε_F)² and proton degeneracy).

const AX_ME = 0.51099895          # MeV

# ---------------------------------------------------------------------------
# Angular factor G_a(y, x_r)
#
# With the Feynman parameter x, 1/(ab) = ∫₀¹ dx [x a + (1 − x) b]⁻², the k̂
# integral becomes one over x of
#     2π [I₀(c) − cos²χ I₂(c) − sin²χ (I₀(c) − I₂(c))/2],
#     I₀ = ∫dμ (1 − cμ)⁻² = 2/(1 − c²),  I₂ = ∫dμ μ² (1 − cμ)⁻²,
#     c² = v² [1 − 4x(1 − x) y],  cos²χ = (1 − 2x)² y / [1 − 4x(1 − x) y],
# symmetric under x ↔ 1 − x. The integrand peaks at x ≲ (1 − v²)/(4v²y); the
# quadrature is in ln(x + x₀) with x₀ = (1 − v²)/(4v²y).

function _axe_I02(c, omc2)
    I0 = 2 / omc2
    if c < 0.05
        c2 = c^2
        I2 = 2 / 3 + 6c2 / 5 + 10c2^2 / 7 + 14c2^3 / 9 + 18c2^4 / 11
    else
        L = 2log1p(c) - log(omc2)                       # ln((1 + c)/(1 − c))
        I2 = (2c / omc2 - 2L + 2c) / c^3
    end
    return I0, I2
end

"""
    axion_electron_G(y, xr; n = 200)

Angular factor G_a(y, x_r) of axion emission in electron–ion bremsstrahlung
(see `src/physics/axion_electron.jl`): `y` = (q/2p_F)² ∈ (0, 1], `xr` = p_F/m_e c.
G_a → 1 for x_r → 0; G_a(1, x_r) = (3/4)(1 − v²)[2 − (1 − v²) v⁻¹ ln((1+v)/(1−v))]/v².
Computed by `n`-point Gauss–Legendre quadrature over the Feynman parameter.
"""
function axion_electron_G(y::Real, xr::Real; n::Int = 200)
    (0 < y <= 1) || throw(DomainError(y, "y must be in (0, 1]"))
    t, wt = n == 200 ? _AXE_GL200 : gauss_legendre(n)
    v2 = xr^2 / (1 + xr^2)
    eps = 1 / (1 + xr^2)                                 # 1 − v²
    x0 = clamp(eps / (4v2 * y + floatmin(Float64)), 1e-16, 1.0)
    ua, ub = log(x0), log(0.5 + x0)
    s = 0.0
    for i in eachindex(t)
        u = (ua + ub) / 2 + (ub - ua) / 2 * t[i]
        x = clamp(exp(u) - x0, 0.0, 0.5)
        d = 4x * (1 - x) * y
        omc2 = eps + v2 * d                              # 1 − c²
        c = sqrt(max(v2 * (1 - d), 0.0))
        cos2 = 1 - d > 0 ? (1 - 2x)^2 * y / (1 - d) : 1.0
        sin2 = 1 - cos2
        I0, I2 = _axe_I02(c, omc2)
        s += wt[i] * (ub - ua) / 2 * (x + x0) * (I0 - cos2 * I2 - sin2 * (I0 - I2) / 2)
    end
    return 3 / (8π) * eps * 4π * s
end

const _AXE_GL200 = gauss_legendre(200)

# Table of ln G_a on fixed quadrature nodes in y (Gauss–Legendre in ln y on
# [10⁻⁸, 1]) and a uniform grid in ln x_r (10⁻³ ≤ x_r ≤ 10⁴, 10 per decade).
const _AXE_NY = 64
const _AXE_YLO = 1e-8
const _AXE_LXR0 = log(1e-3)
const _AXE_DLXR = log(10.0) / 10
const _AXE_NXR = 71

function _axe_tables()
    t, w = gauss_legendre(_AXE_NY)
    ua, ub = log(_AXE_YLO), 0.0
    y = exp.((ua + ub) / 2 .+ (ub - ua) / 2 .* t)
    wy = (ub - ua) / 2 .* w .* y                         # dy = y du
    lnG = [log(axion_electron_G(y[j], exp(_AXE_LXR0 + (i - 1) * _AXE_DLXR))) for j in 1:_AXE_NY, i in 1:_AXE_NXR]
    return (y = y, wy = wy, lnG = lnG)
end
const AXE_TABLES = _axe_tables()

# F = (2/3) Σ_j w_j y_j S(y_j) G_a(y_j, x_r) / (y_j + s)², G_a interpolated in
# ln x_r (cubic Hermite, centred differences); clamped outside the table.
function _axe_F(s, w, w1, xr)
    tab = AXE_TABLES
    n = _AXE_NXR
    σ = (log(xr) - _AXE_LXR0) / _AXE_DLXR
    σv = ForwardDiff.value(σ)
    if σv <= 0
        k, τ = 1, zero(σ)
    elseif σv >= n - 1
        k, τ = n - 1, one(σ)
    else
        k = floor(Int, σv) + 1
        τ = σ - (k - 1)
    end
    h00 = (1 + 2τ) * (1 - τ)^2; h10 = τ * (1 - τ)^2; h01 = τ^2 * (3 - 2τ); h11 = τ^2 * (τ - 1)
    L = tab.lnG
    acc = zero(s) * zero(w) * zero(w1) * zero(τ)
    @inbounds for j in 1:_AXE_NY
        dk = k == 1 ? L[j, 2] - L[j, 1] : (L[j, k+1] - L[j, k-1]) / 2
        dk1 = k + 1 == n ? L[j, n] - L[j, n-1] : (L[j, k+2] - L[j, k]) / 2
        G = exp(h00 * L[j, k] + h10 * dk + h01 * L[j, k+1] + h11 * dk1)
        y = tab.y[j]
        S = exp(-w1 * y) - exp(-(w + w1) * y)
        acc += tab.wy[j] * y * S * G / (y + s)^2
    end
    return 2 / 3 * acc
end

"""
    axion_electron_F(ne, Z, A, T; proton_radius = 1.6, u_m2 = 13.0)

Dimensionless factor F of axion emission in electron–ion bremsstrahlung,
Q = (π²/15) α² α_ae Z² n_i T⁴ F / m_e², for electron density `ne` [cm⁻³], ion
charge `Z` and mass number `A`, temperature `T` [K]. Relativistic Born result
with the effective electron–ion interaction of Gnedin et al. (2001)
([`gnedin_structure_parameters`](@ref)); `proton_radius` r₀ [fm] sets the
proton-core radius r₀ Z^{1/3} of the nuclei (0 for point nuclei), `u_m2` the
phonon moment u₋₂. In the non-relativistic limit F = (4/3)[Λ₀(s, w + w₁, 0) −
Λ₀(s, w₁, 0)] ([`coulomb_lambda0`](@ref)).
"""
function axion_electron_F(ne, Z, A, T; proton_radius = 1.6, u_m2 = 13.0)
    ai = cbrt(3Z / (4π * ne))
    xnuc = proton_radius * Const.fm * cbrt(Z) / ai
    (; s, w, w1, p) = gnedin_structure_parameters(ne, Z, A, T, xnuc; u_m2)
    return _axe_F(s, w, w1, p.xr)
end

# ---------------------------------------------------------------------------
# Sedrakian (2019), Appendix: fits to the correlation functions F_{L/S}

"""
    axion_electron_F_sedrakian(rho, Gamma; gamma_cap = Inf)

Correlation function F of Sedrakian, PRD 99, 043011 (2019), Eqs. A1–A6:
log₁₀ F = a + b x² + c x⁴ − [1 − u(Γ)], x = log₁₀ ρ [g cm⁻³],
(a, b, c) = (0.21946, 0.00287263, −0.000142016) for x ≤ 11.4 and
(−6.47808, 0.068645, −0.000252677) above; u = u₀ + u₁ g + u₂ g², g = Γ/10³, with
(0.672409, 0.182774, 0.144817) in the liquid (Γ ≤ 180) and
(0.488049, 1.25585, −0.743902) in the solid. `gamma_cap` limits the Γ used in
u (as printed, u_S turns negative for Γ ≳ 2000 and F vanishes).
"""
function axion_electron_F_sedrakian(rho, Gamma; gamma_cap = Inf)
    x = log10(rho)
    a, b, c = x <= 11.4 ? (0.21946, 0.00287263, -0.000142016) : (-6.47808, 0.068645, -0.000252677)
    G = min(Gamma, gamma_cap)
    g = G / 1e3
    u = Gamma <= 180 ? 0.672409 + 0.182774g + 0.144817g^2 : 0.488049 + 1.25585g - 0.743902g^2
    return exp10(a + b * x^2 + c * x^4 - (1 - u))
end

# ---------------------------------------------------------------------------
# Module

"""
    AxionElectronBremsstrahlung(couplings; F = :sedrakian2019, density = :nuclei,
                                gamma_cap = Inf, prefactor = :eq9, proton_radius = 1.6, u_m2 = 13.0)

Axion emission by electron–nucleus bremsstrahlung in the crust (zero in the
core), from the axion–electron coupling C_e of `couplings` (g_ae = C_e m_e/f_a):

    Q = (π²/15) α² α_ae Z² n_i T⁴ F / m_e²  = (π/60) α² C_e² Z² n_i T⁴ F / f_a²
      = 10.85 ρ_N α_ae,26 (Z²/A) T₈⁴ F erg cm⁻³ s⁻¹    (Sedrakian 2019, Eq. 9),

with ρ_N = n_i A m_u, α_ae,26 = 10²⁶ α_ae, T₈ = T/10⁸ K. The coefficient 10.85
equals 1.08×10²³ α_ae T₇⁴ erg g⁻¹ s⁻¹ of Nakagawa et al. (1987); Sedrakian's
Eq. 10 prints 1.08 (a factor 10.04 smaller), available with
`prefactor = :eq10`.

`F`:
- `:sedrakian2019` (default): the fits of Sedrakian (2019), Appendix
  ([`axion_electron_F_sedrakian`](@ref)), with Γ of his Eq. 8; liquid for
  Γ ≤ 180, crystal lattice (no phonons) above. `gamma_cap` limits the Γ used in
  the fit (default: as printed).
- `:born`: the relativistic Born rate derived for this code with the screened,
  correlated electron–ion interaction of the crust conductivity
  ([`axion_electron_F`](@ref); `proton_radius` [fm], `u_m2` as in
  [`CrustElectronConductivity`](@ref)).
- a number: fixed F.

`density` sets the ion density n_i and the ρ of Eqs. 8–10 in the inner crust:
`:nuclei` (default) uses the ions of the composition, n_i = n_e/Z and
ρ_N = n_i A m_u (Sedrakian's n_B = A n_i); `:total` uses the total mass density
ρ (free neutrons included), n_i = ρ/(A m_u). Both agree in the outer crust.
"""
struct AxionElectronBremsstrahlung{C<:AxionCouplings,FT} <: AbstractEmissivity
    couplings::C
    F::FT
    density::Symbol
    gamma_cap::Float64
    prefactor::Symbol
    proton_radius::Float64
    u_m2::Float64
    function AxionElectronBremsstrahlung(c::C, F::FT, density::Symbol, gamma_cap::Real, prefactor::Symbol,
                                         proton_radius::Real, u_m2::Real) where {C<:AxionCouplings,FT}
        if F isa Symbol
            F in (:sedrakian2019, :born) ||
                throw(ArgumentError("F must be :sedrakian2019, :born or a non-negative number"))
        elseif F isa Real
            F >= 0 || throw(ArgumentError("F must be non-negative"))
        else
            throw(ArgumentError("F must be :sedrakian2019, :born or a non-negative number"))
        end
        density in (:nuclei, :total) || throw(ArgumentError("density must be :nuclei or :total"))
        gamma_cap > 0 || throw(ArgumentError("gamma_cap must be positive"))
        prefactor in (:eq9, :eq10) || throw(ArgumentError("prefactor must be :eq9 or :eq10"))
        proton_radius >= 0 || throw(ArgumentError("proton_radius must be non-negative"))
        new{C,FT}(c, F, density, Float64(gamma_cap), prefactor, Float64(proton_radius), Float64(u_m2))
    end
end
AxionElectronBremsstrahlung(c::AxionCouplings; F = :sedrakian2019, density::Symbol = :nuclei,
                            gamma_cap = Inf, prefactor::Symbol = :eq9, proton_radius = 1.6, u_m2 = 13.0) =
    AxionElectronBremsstrahlung(c, F, density, gamma_cap, prefactor, proton_radius, u_m2)
AxionElectronBremsstrahlung(; couplings, kw...) = AxionElectronBremsstrahlung(couplings; kw...)

channel(::AxionElectronBremsstrahlung) = :axion
label(m::AxionElectronBremsstrahlung) = "AxionElectronBremsstrahlung(eZ, " *
    (m.F isa Symbol ? string(m.F) : "F = " * string(m.F)) * ")"
references(m::AxionElectronBremsstrahlung) = m.F === :born ?
    ["Rate derived for NSTherm (design document, 'Axion-electron coupling'); normalization as in " *
     "Sedrakian, PRD 99, 043011 (2019), Eqs. 9-10",
     "Effective electron-ion interaction: Gnedin, Yakovlev & Potekhin, MNRAS 324, 725 (2001), Eqs. A6-A10"] :
    ["Sedrakian, PRD 99, 043011 (2019), Eqs. 8-10 and Appendix (fits A1-A6)",
     "Nakagawa, Kohyama & Itoh, ApJ 322, 291 (1987); Nakagawa, Adachi, Kohyama & Itoh, ApJ 326, 241 (1988)"]

function emissivity(m::AxionElectronBremsstrahlung, T, z)
    iscore(z) && return zero(T)
    c = z.comp
    (c.Z > 0 && c.Ye > 0 && c.A_ion > 0) || return zero(T)
    Ce, fa = m.couplings.Ce, m.couplings.fa
    iszero(Ce) && return zero(T)
    Z, A = c.Z, c.A_ion
    ne = c.Ye * z.nb
    ni = m.density === :nuclei ? ne / Z : z.rho / (A * Const.mu)
    if m.F === :sedrakian2019
        ai = cbrt(3 / (4π * ni))
        Gamma = Z^2 * Const.e^2 / (ai * Const.kB * T)                 # Eq. 8
        F = axion_electron_F_sedrakian(ni * A * Const.mu, Gamma; gamma_cap = m.gamma_cap)
    elseif m.F === :born
        F = axion_electron_F(ne, Z, A, T; proton_radius = m.proton_radius, u_m2 = m.u_m2)
    else
        F = m.F
    end
    if m.prefactor === :eq10                                          # Sedrakian Eq. 10 as printed
        gae = Ce * AX_ME / (1e3 * fa)
        return 1.08 * (ni * A * Const.mu) * (1e26 * gae^2 / 4π) * Z^2 / A * (T / 1e8)^4 * F
    end
    Tm = AX_KB * T
    ni_nat = ni * 1e-39 * AX_HBARC^3                                  # MeV³
    Q = π / 60 * ALPHA_F^2 * Ce^2 * Z^2 * ni_nat * Tm^4 * F / (1e3 * fa)^2
    return Q * AX_NAT_TO_CGS
end

register!(:emissivity, "axion_electron_bremsstrahlung", AxionElectronBremsstrahlung)
