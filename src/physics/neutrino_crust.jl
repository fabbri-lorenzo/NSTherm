# Neutrino emission in the crust (non-magnetized).
#
# Defaults follow Table 1 of Potekhin, Pons & Page (2015):
#   plasmon decay                   Kantor & Gusakov, MNRAS 381, 1702 (2007), Eqs. 15-32
#   electron-nucleus bremsstrahlung Ofengeim, Kaminker & Yakovlev, EPL 108, 31002 (2014),
#                                   Eqs. 2-6, 14-21
# Older fits kept as options (used by the NSCool benchmark):
#   plasmon decay                   Yakovlev et al., Phys. Rep. 354, 1 (2001), Eqs. 38, 42
#   electron-nucleus bremsstrahlung Kaminker et al. (1999), Yakovlev et al. (2001) Eq. 76
# The nn bremsstrahlung of dripped neutrons is NucleonBremsstrahlung(:nn; crust = true).
#
# Not included: e⁺e⁻ pair annihilation (Sect. 2.2; negligible at ρ ≥ 10¹⁰ g cm⁻³
# for T ≲ 10¹⁰ K because positrons are exponentially suppressed by electron
# degeneracy), synchrotron emission (needs B), beta processes, Cooper pairing
# (Milestone 3).

const QC_COMPTON = 1.023e23       # G_F² m_e⁹ c¹⁴ / ħ¹⁰ [erg cm⁻³ s⁻¹], Eq. 23
const SUM_CV2 = 0.9248            # Σ_ν C_V² (three flavours), Eq. 38

"""
    PlasmonDecay(; fit = :kantor_gusakov2007, core = false)

Neutrino emission from plasmon decay.

`fit = :kantor_gusakov2007` (default): the fit of Kantor & Gusakov (2007),
Eqs. 15-32, to their numerical emissivity of transverse and longitudinal
plasmons in an electron gas of any degeneracy and relativity
(T = 10⁷-10¹¹ K, ρ/μ_e = 2×10²-10¹⁴ g cm⁻³; rms error 4 %, maximum 7.9 %).
Here ρ/μ_e = n_e m_u.

`fit = :yakovlev2001`: degenerate relativistic electrons (Yakovlev et al.
2001, Eqs. 38 and 42; the interpolation 42 reproduces Itoh et al. 1992
within ≈ 10 % for ρ ≳ 10⁸ g cm⁻³):

    Q_pl = Q_c/(96π⁴α_f) Σ_ν C_V² I_pl,   Q_c = 1.023×10²³ erg cm⁻³ s⁻¹,
    I_pl = t_r⁹ (16.23 f_p⁶ + 4.604 f_p^{15/2}) e^{-f_p},
    t_r = k_B T/(m_e c²),  f_p = ħω_pe/(k_B T) = [4α_f x_r³/(3π√(1+x_r²))]^{1/2}/t_r.

Applied in the crust; with `core = true` also in the core (where it is
exponentially negligible, ħω_pe ∼ 10 MeV).
"""
struct PlasmonDecay <: AbstractEmissivity
    fit::Symbol
    core::Bool
    function PlasmonDecay(fit::Symbol, core::Bool)
        fit in (:kantor_gusakov2007, :yakovlev2001) ||
            throw(ArgumentError("fit must be :kantor_gusakov2007 or :yakovlev2001"))
        new(fit, core)
    end
end
PlasmonDecay(; fit::Symbol = :kantor_gusakov2007, core::Bool = false) = PlasmonDecay(fit, core)
references(m::PlasmonDecay) = m.fit === :kantor_gusakov2007 ?
    ["Kantor & Gusakov, MNRAS 381, 1702 (2007), Eqs. 15-32"] :
    ["Yakovlev, Kaminker, Gnedin & Haensel, Phys. Rep. 354, 1 (2001), Eqs. 38, 42"]

const ZETA3_KG = 1.202057

# Kantor & Gusakov (2007): ħω_p/(k_B T) and Q [erg cm⁻³ s⁻¹] for temperature
# T [K] and ρ̃ = ρ/μ_e [g cm⁻³].
function plasmon_kantor_gusakov(T, rhot)
    t = Const.kB * T / (Const.me * Const.c^2)
    pF = Const.hbar / (Const.me * Const.c) * cbrt(3π^2 * rhot / Const.mu)   # p̃_F
    # plasma frequency, Eqs. 15-21
    asy1 = 4 * ALPHA_F / (3π) * pF^3 / sqrt(1 + pF^2)
    p1, p2, p3 = 1.793, 0.0645, 0.433
    asy2 = 4π * ALPHA_F / 9 * p2 * (t^2 / p2 + 1 + p2 / t^2) * (1 + p3 / (t / sqrt(p2))^p1)^(-10)
    p4, p5, p6, p7, p8, p9, p10 = 0.01139, 2.484e6, -0.6195, 0.0009632, 0.4372, 1.614, 8.504e8
    g = 1 + p5 * rhot^p6
    c1 = p4 * g / (1 + p7 * g)
    c2 = p8 + p9 * rhot / (p10 + rhot)
    C = 1 - c2 * (c1 * t)^2 / (1 + (c1 * t)^2)
    d1 = 6 / π^2 * pF^2 * (1 + pF^2) / (2pF^2 + 5)
    d2 = π^2 / 6 / (sqrt(1 + pF^2) - 1)
    D = t^2 / (d1 * sqrt(1 + (d2 * t)^2))
    wp2 = sqrt(asy2^2 + (asy1 * (1 - C * D))^2)            # (ħω_p/m_e c²)²
    f = sqrt(wp2) / t
    # characteristic velocity and β⁶, Eqs. 30-31
    vF = pF / sqrt(1 + pF^2)
    s1, s2, s3 = 9.079, 1.399, -0.06592
    h = s1 * t^s2 * rhot^s3
    vs = cbrt((vF^3 + h) / (1 + h))
    r1, r2, r3 = 0.3520, 1.195, -0.1060
    b6F = _kg_beta(vF)^6
    k = t^r2 * rhot^r3
    beta6 = b6F + (3.375 - b6F) * k / (r1 + k)
    # emissivity, Eqs. 22-27, 32
    q1, q2, q3, q4, q5 = 0.7886, 0.2642, 1.024, 0.07839, 0.1784
    a1 = 4 * ZETA3_KG * beta6
    a2 = 8 / 105 + (0.349 - 8 / 105) * vs^10
    b1 = sqrt(2π) * (1 + vs^2 / 5)^(-1.5)
    b2 = sqrt(π / 2) * (3vs^2 / 5)^(-1.5)
    Wt = a1 * f^6 + b1 * f^7.5 * exp(q3 / (f^q1 + q2))
    al1 = a2 * f^8
    al2 = b2 * f^7.5
    X = al1 + q4 * (1 + q5 * vs^2.5)^3.5 * f^9
    Wl = al2 * X / (al2 + X)
    Q0 = 1.3858e21
    return Q0 * t^9 * (Wt + Wl) * exp(-f), f
end

# β(v) of Kantor & Gusakov Eq. 12 (→ 1 for v → 0)
function _kg_beta(v)
    v < 1e-3 && return sqrt(1 + v^2 / 5)
    return sqrt(3 / (2v^2) * (1 - (1 - v^2) / (2v) * log((1 + v) / (1 - v))))
end

function emissivity(m::PlasmonDecay, T, z)
    (m.core || !iscore(z)) || return zero(T)
    ne = number_density(z, :e)
    ne > 0 || return zero(T)
    m.fit === :kantor_gusakov2007 && return first(plasmon_kantor_gusakov(T, ne * Const.mu))
    xr = Const.hbar * cbrt(3π^2 * ne) / (Const.me * Const.c)
    tr = Const.kB * T / (Const.me * Const.c^2)
    fp = sqrt(4 * ALPHA_F * xr^3 / (3π * sqrt(1 + xr^2))) / tr
    Ipl = tr^9 * (16.23 * fp^6 + 4.604 * fp^7.5) * exp(-fp)
    return QC_COMPTON / (96 * π^4 * ALPHA_F) * SUM_CV2 * Ipl
end

"""
    ElectronIonBremsstrahlung(; fit = :ofengeim2014, proton_radius = 1.6)

Neutrino-pair bremsstrahlung of electrons scattering off atomic nuclei in the
crust.

`fit = :ofengeim2014` (default): Ofengeim, Kaminker & Yakovlev (2014),

    Q = 5.362×10¹⁵ Z² n_i34 T₉⁶ L R_NB  erg cm⁻³ s⁻¹,  R_NB = 1 + 0.00554Z + 0.0000737Z²,

with the Coulomb logarithm L(Z, Γ, τ, ξ) of their Eqs. 14-21 (liquid and
bcc crystal, multiphonon processes, finite nuclear size), n_i34 = n_i/10³⁴ cm⁻³.
The nuclear proton-core radius is R_p = `proton_radius` × Z^{1/3} fm, as in
[`CrustElectronConductivity`](@ref). Fitted for Z = 6-50, n_i = 10²⁹-10³⁴ cm⁻³,
T = 10⁸-10⁹ K; outside this range the formula is used as is.

`fit = :kaminker1999`: the older fit (Kaminker et al. 1999, quoted as
Eq. 76 of Yakovlev et al. 2001) for the ground-state crust:

    lg Q_br = 11.204 + 7.304τ + 0.2976r − 0.370τ² + 0.188τr − 0.103r²
              + 0.0547τ²r − 6.77 lg(1 + 0.228 ρ/ρ₀)   [erg cm⁻³ s⁻¹],

τ = lg T₈, r = lg ρ₁₂, ρ₀ = 2.8×10¹⁴ g cm⁻³. The fit is for the smooth-
composition ground-state crust and covers 10⁹ ≤ ρ ≤ 1.4×10¹⁴ g cm⁻³,
5×10⁷ ≤ T ≤ 2×10⁹ K (≲ 1 % error in lg Q). Outside this box lg Q is continued
linearly in (τ, r) from the nearest point of the box with the local gradient
(continuous value and slope), which at low T gives Q ∝ T^{7.5–8}.
Zero in the core.
"""
struct ElectronIonBremsstrahlung{T} <: AbstractEmissivity
    fit::Symbol
    proton_radius::T
    function ElectronIonBremsstrahlung(fit::Symbol, proton_radius::T) where {T}
        fit in (:ofengeim2014, :kaminker1999) ||
            throw(ArgumentError("fit must be :ofengeim2014 or :kaminker1999"))
        new{T}(fit, proton_radius)
    end
end
ElectronIonBremsstrahlung(; fit::Symbol = :ofengeim2014, proton_radius = 1.6) =
    ElectronIonBremsstrahlung(fit, proton_radius)
references(m::ElectronIonBremsstrahlung) = m.fit === :ofengeim2014 ?
    ["Ofengeim, Kaminker & Yakovlev, EPL 108, 31002 (2014), Eqs. 2-6, 14-21"] :
    ["Kaminker, Pethick, Potekhin, Thorsson & Yakovlev, A&A 343, 1009 (1999)",
     "Yakovlev, Kaminker, Gnedin & Haensel, Phys. Rep. 354, 1 (2001), Eq. 76"]

# f(x) of Ofengeim et al. Eq. 21: ½[√(π/x) erf(√x) + ln x − Ei(−x)], Ei(−x) = −E₁(x)
function _ofengeim_f(x)
    x < 1e-4 && return 0.7113921675 + x / 6 - x^2 / 40
    return (sqrt(π / x) * erf(sqrt(x)) + log(x) + expint_e1_scaled(x) * exp(-x)) / 2
end

"""
    ofengeim_coulomb_logarithm(Z, A, ni, T, Rp_fm) -> L

Coulomb logarithm of electron-nucleus bremsstrahlung, Ofengeim et al. (2014)
Eqs. 2-5 and 14-21 (ion number density `ni` in cm⁻³, proton-core radius
`Rp_fm` in fm).
"""
function ofengeim_coulomb_logarithm(Z, A, ni, T, Rp_fm)
    ni34 = ni / 1e34
    T9 = T / 1e9
    G = 0.5798 * Z^2 / T9 * cbrt(ni34)                     # Γ, Eq. 3
    tau = 0.9914 * T9 / Z * sqrt(A / ni34)                  # τ, Eq. 4
    xi = 0.06665 * Rp_fm * cbrt(Z * ni34)                   # ξ, Eq. 5
    Lam = 1 + (Z / 35.5)^2 / (1 + G / (223Z))
    taus = 0.095 * (2tau / (0.095 * sqrt(tau^2 + 4)))^(1 / Lam)       # Eq. 19
    Gg = 0.5 + 0.002Z * xi
    H = (1.52 + 0.9 * (1 - taus)) / (1 + 0.5xi)
    Gs = G * exp(-taus^0.053 * (Z / 11.3)^(4 / 9) /
                 (1 + taus^Gg * (G / (19.3 * Z^1.7))^H))               # Eq. 20
    b, um1, um2 = 231.0, 2.798, 12.972
    B = 3 / 5 * cbrt(12π^2) * um2 * Z^0.8 / (1 + (xi / Z) * Gs / (200 + Gs)) *
        (Gs^2 + 1037 * Gs^((1 + 0.15xi) / 2) / ((1 + Gs / 204)^4 * Z^0.10))^(-1 / 2)   # Eq. 18
    w1 = B * b * taus / sqrt((b * taus)^2 + um2^2 * exp(-7.6 * (taus + 18 / Gs)))    # Eq. 16
    w = B * (1 + um1 / (2um2 * taus) * exp(-9.1 * (taus + 216 / Gs)))                 # Eq. 17
    alpha = 0.23
    return _ofengeim_f(w + 4alpha * xi^2) - _ofengeim_f(w - w1 + 4alpha * xi^2)      # Eq. 21
end

const _EIB_TAU = (log10(0.5), log10(20.0))       # T₈ ∈ [0.5, 20]
const _EIB_R = (-3.0, log10(140.0))              # ρ₁₂ ∈ [10⁻³, 140]
const _RHO0_EIB = 2.8e14

# lg Q and its gradient (∂/∂τ, ∂/∂r) at (τ, r)
function _eib_lgQ(tau, r)
    x = 0.228 * 1e12 * exp10(r) / _RHO0_EIB
    lgQ = 11.204 + 7.304tau + 0.2976r - 0.370tau^2 + 0.188tau * r - 0.103r^2 +
          0.0547tau^2 * r - 6.77 * log10(1 + x)
    dtau = 7.304 - 0.740tau + 0.188r + 0.1094tau * r
    dr = 0.2976 + 0.188tau - 0.206r + 0.0547tau^2 - 6.77 * x / (1 + x)
    return lgQ, dtau, dr
end

function emissivity(m::ElectronIonBremsstrahlung, T, z)
    iscore(z) && return zero(T)
    (z.comp.Z > 0) || return zero(T)
    if m.fit === :ofengeim2014
        Z, A = z.comp.Z, z.comp.A_ion
        ni = number_density(z, :e) / Z
        (ni > 0 && A > 0) || return zero(T)
        L = ofengeim_coulomb_logarithm(Z, A, ni, T, m.proton_radius * cbrt(Z))
        RNB = 1 + 0.00554Z + 0.0000737Z^2
        return 5.362e15 * Z^2 * (ni / 1e34) * (T / 1e9)^6 * L * RNB
    end
    tau = log10(T / 1e8)
    r = log10(z.rho / 1e12)
    tc = clamp(tau, _EIB_TAU...)
    rc = clamp(r, _EIB_R...)
    lgQ, dtau, dr = _eib_lgQ(tc, rc)
    lgQ += dtau * (tau - tc) + dr * (r - rc)
    return exp10(lgQ)
end

register!(:emissivity, "plasmon_decay", PlasmonDecay)
register!(:emissivity, "electron_ion_bremsstrahlung", ElectronIonBremsstrahlung)
