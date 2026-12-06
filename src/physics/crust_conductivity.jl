# Electron thermal conductivity of the crust.
#
#   electron-ion / electron-phonon : Gnedin, Yakovlev & Potekhin (2001),
#                                    MNRAS 324, 725, Appendix A (Eqs. A1-A19)
#   electron-electron              : Shternin & Yakovlev (2006), PRD 74,
#                                    043004, Eqs. 10, 12, 21-23
#   electron-impurity              : Potekhin, Pons & Page (2015), App. A.4
#                                    (Z → Q_imp/Z in the ei collision frequency)
#
# Collision frequencies add (Matthiessen rule, review Sect. 2.7.1):
#   κ = π² k_B² T n_e / (3 m*_e ν),   ν = ν_ei + ν_imp + ν_ee,
#   m*_e = m_e (1 + x_r²)^{1/2} = ε_F/c².

# ---------------------------------------------------------------------------
# Coulomb-logarithm building blocks (Gnedin et al. 2001, Eqs. A13-A15)
#
# With the effective screening function A5, the Coulomb logarithm A3 becomes
#   Λ₀(s, w) = ½ ∫₀¹ dy y (1 - e^{-wy}) (1 - β_r² y) / (y + s)²,   y = (q/2k_F)²,
# whose closed form is A13-A15 (Λ₀ = Λ₁ - β_r² Λ₂).

"""
    coulomb_lambda0(s, w, beta_r)

Λ₀(s, w) = Λ₁(s, w) − β_r² Λ₂(s, w) of Gnedin et al. (2001), Eqs. A13–A15,
for s > 0, w ≥ 0 (closed form via the scaled exponential integral).
"""
function coulomb_lambda0(s, w, beta_r)
    w > 0 || return zero(s) * zero(w) * zero(beta_r)
    sw = s * w
    ew = exp(-w)
    lnr = log1p(1 / s)                                  # ln((s+1)/s)
    omw = -expm1(-w)                                    # 1 - e^{-w}
    # e^{sw} [E₁(sw) - E₁(sw + w)]
    dE = expint_e1_scaled(sw) - ew * expint_e1_scaled(sw + w)
    L1 = (lnr + s / (s + 1) * omw - (1 + sw) * dE) / 2
    L2 = ((w + expm1(-w)) / w - s^2 / (s + 1) * omw - 2s * lnr + s * (2 + sw) * dE) / 2
    return L1 - beta_r^2 * L2
end

"""
    coulomb_lambda0_inf(s, beta_r)

Limit w → ∞ of [`coulomb_lambda0`](@ref): the Coulomb logarithm of an
uncorrelated, statically screened point charge,
½[ln(1+1/s) − 1/(1+s)] − β_r² ½[1 − 2s ln(1+1/s) + s/(1+s)].
"""
function coulomb_lambda0_inf(s, beta_r)
    lnr = log1p(1 / s)
    L1 = (lnr - 1 / (1 + s)) / 2
    L2 = (1 - 2s * lnr + s / (1 + s)) / 2
    return L1 - beta_r^2 * L2
end

"""
    crust_plasma_parameters(ne, Z, A, T)

Dimensionless plasma parameters of an electron–ion plasma used by the crust
transport fits: returns a NamedTuple with `kF` [cm⁻¹], `xr` (= p_F/m_e c),
`beta_r` (= v_F/c), `meff` [g], `ni` [cm⁻³], `ai` [cm], `Gamma`, `Tp` [K],
`tp` (= T/T_p).
"""
function crust_plasma_parameters(ne, Z, A, T)
    kF = cbrt(3π^2 * ne)
    xr = Const.hbar * kF / (Const.me * Const.c)
    gr = sqrt(1 + xr^2)
    ni = ne / Z
    ai = cbrt(3 / (4π * ni))
    Gamma = Z^2 * Const.e^2 / (ai * Const.kB * T)
    Tp = Const.hbar * sqrt(4π * ni * Z^2 * Const.e^2 / (A * Const.mu)) / Const.kB
    return (; kF, xr, beta_r = xr / gr, meff = Const.me * gr, ni, ai, Gamma, Tp, tp = T / Tp)
end

const ALPHA_F = Const.e^2 / (Const.hbar * Const.c)

"""
    gnedin_structure_parameters(ne, Z, A, T, xnuc; u_m2 = 13.0)

Parameters of the effective electron–ion interaction of Gnedin, Yakovlev &
Potekhin (2001), Eqs. A6–A8 and A10, in which the screened, correlated
interaction enters as [e^{−w₁y} − e^{−(w+w₁)y}]/(y + s)², y = (q/2k_F)²:

    s  = (s_i + s_e) e^{-β_Z},  s_e = α_f/(πβ_r),  s_i = s_D (1 + 0.06Γ) e^{-√Γ},
    s_D = (2k_F r_D)⁻²,  β_Z = π α_f Z β_r,
    w  = (u₋₂/s_D)(1 + β_Z/3),  w₁ = 14.73 x_nuc² (1 + √x_nuc Z/13)(1 + β_Z/3).

Returns `(; s, w, w1, bZ, p)` with `p` from [`crust_plasma_parameters`](@ref).
Used by [`gnedin_coulomb_logarithms`](@ref) and [`axion_electron_F`](@ref).
"""
function gnedin_structure_parameters(ne, Z, A, T, xnuc; u_m2 = 13.0)
    p = crust_plasma_parameters(ne, Z, A, T)
    br = p.beta_r
    se = ALPHA_F / (π * br)
    sD = 3 * p.Gamma / (2 * p.kF * p.ai)^2              # (2k_F r_D)⁻²
    bZ = π * ALPHA_F * Z * br
    si = sD * (1 + 0.06 * p.Gamma) * exp(-sqrt(p.Gamma))
    s = (si + se) * exp(-bZ)
    w = (u_m2 / sD) * (1 + bZ / 3)
    w1 = 14.73 * xnuc^2 * (1 + sqrt(xnuc) * Z / 13) * (1 + bZ / 3)
    return (; s, w, w1, bZ, p)
end

"""
    gnedin_coulomb_logarithms(ne, Z, A, T, xnuc; u_m1 = 2.8, u_m2 = 13.0,
                              umklapp_freezing = false)

Effective electron–ion Coulomb logarithms `(Λσ, Λκ)` for electrical and
thermal conduction in the crust (liquid and solid, one formula), from Gnedin,
Yakovlev & Potekhin (2001), Eqs. A6–A12:

    s  = (s_i + s_e) e^{-β_Z},  s_e = α_f/(πβ_r),  s_i = s_D (1 + 0.06Γ) e^{-√Γ},
    s_D = (2k_F r_D)⁻²,  r_D = a_i/√(3Γ),  β_Z = π α_f Z β_r,
    w  = (u₋₂/s_D)(1 + β_Z/3),
    w₁ = 14.73 x_nuc² (1 + √x_nuc Z/13)(1 + β_Z/3),
    G_σ = (1 + 0.0361 Z^{-1/3} t_p^{-2})^{-1/2} (1 + 0.122 β_Z²),
    G_κ = G_σ + 0.0105 t_p (t_p² + 0.0081)^{-3/2} (1 + β_r³ β_Z)(1 − 1/Z)(1 + x_nuc² √(2Z)),
    D  = exp[−0.42 √(x_r/(AZ)) u₋₁ e^{−9.1 t_p}],
    Λ^{σ,κ} = [Λ₀(s, w + w₁) − Λ₀(s, w₁)] G_{σ,κ} D.

`ne` [cm⁻³], ion charge `Z`, ion mass number `A`, `T` [K], `xnuc` = r_nuc/a_i
(proton-core radius over ion-sphere radius; 0 for point-like nuclei).
`u_m1`, `u_m2` are the reduced phonon-frequency moments u₋₁, u₋₂ of the bcc
Coulomb lattice (Gnedin et al. quote ≈ 3 and ≈ 13).

With `umklapp_freezing = true`, Λ is interpolated to the normal-process
asymptotes below T_u = T_p Z^{1/3} α_f/(3β_r) (Eqs. A17–A19). This is off by
default: Chugunov (2012) showed the freezing to be largely compensated
(Potekhin, Pons & Page 2015, App. A.2.1).

!!! note "Sign of the t_p exponent in G_σ"
    The typeset Eq. A9 reads `(1 + 0.0361 Z^{-1/3} t_p²)^{-1/2}`. That form tends
    to 1 for a quantum crystal (t_p → 0) and suppresses scattering in the
    classical liquid, the opposite of the "ionic quantum effects" it is said to
    describe. We use t_p^{-2}, so that G_σ → 1 for t_p ≫ 0.19 Z^{-1/6} and
    G_σ ∝ t_p in the quantum crystal; with this choice the T-dependence of κ
    in Gnedin et al. Fig. A1 is reproduced (see test_crust_physics.jl).
"""
function gnedin_coulomb_logarithms(ne, Z, A, T, xnuc; u_m1 = 2.8, u_m2 = 13.0,
                                   umklapp_freezing::Bool = false)
    (; s, w, w1, bZ, p) = gnedin_structure_parameters(ne, Z, A, T, xnuc; u_m2)
    br, tp = p.beta_r, p.tp
    Gs = (1 + 0.0361 * Z^(-1 / 3) / tp^2)^(-1 / 2) * (1 + 0.122 * bZ^2)
    Gk = Gs + 0.0105 * tp / (tp^2 + 0.0081)^(3 / 2) * (1 + br^3 * bZ) * (1 - 1 / Z) *
              (1 + xnuc^2 * sqrt(2Z))
    D = exp(-0.42 * sqrt(p.xr / (A * Z)) * u_m1 * exp(-9.1 * tp))
    L0 = coulomb_lambda0(s, w + w1, br) - coulomb_lambda0(s, w1, br)
    Ls, Lk = L0 * Gs * D, L0 * Gk * D
    if umklapp_freezing
        Tu = p.Tp * cbrt(Z) * ALPHA_F / (3 * br)
        azeta = 180 * sqrt(3 / (π * ALPHA_F) * Const.me / Const.mu) * ZETA5
        pre = azeta * sqrt(p.xr) / (sqrt(A) * Z)
        Ls_low = pre * (4 / 3) * (ALPHA_F / br) * tp^5
        Lk_low = pre * tp^3
        f = exp(-Tu / T)
        Ls = Ls * f + Ls_low * (1 - f)
        Lk = Lk * f + Lk_low * (1 - f)
    end
    return Ls, Lk
end

# ---------------------------------------------------------------------------
# Electron-electron collisions (Shternin & Yakovlev 2006)

"""
    shternin_yakovlev_I(u, theta)

Fit to the dimensionless ee collision integral I(u, θ) = I_l + I_t + I_lt of
Shternin & Yakovlev (2006), Eqs. 21–23 (u = v_F/c, θ = √3 T_pe/T).
Maximum fit error of I: 2.5 %.
"""
function shternin_yakovlev_I(u, theta)
    Il = (0.1587 - 0.02538 / (1 + 0.0435 * theta)) *
         log1p(128.56 / (37.1 * theta + 10.83 * theta^2 + theta^3)) / u
    # transverse
    A = 20 + 450 * u^3
    C1 = 0.05067 + 0.03216 * u^2
    C2 = 0.0254 + 0.04127 * u^4
    C = A * exp(C1 / C2)
    It = u^3 * (2.404 / C + (C2 - 2.404 / C) / (1 + 0.1 * theta * u)) *
         log1p(C / (A * theta * u + theta^2 * u^2))
    # mixed
    A = 12.2 + 25.2 * u^3
    B = 1 - 0.75 * u
    C1 = 0.123636 + 0.016234 * u^2
    C2 = 0.0762 + 0.05714 * u^4
    C = A * exp(C1 / C2)
    Ilt = u * (18.52 * u^2 / C + (C2 - 18.52 * u^2 / C) / (1 + 0.1558 * theta^B)) *
          log1p(C / (A * theta + 10.83 * theta^2 * u^2 + (theta * u)^(8 / 3)))
    return Il + It + Ilt
end

"""
    ee_collision_frequency(ne, T)

Effective electron–electron collision frequency for thermal conduction of
strongly degenerate electrons [s⁻¹] (Shternin & Yakovlev 2006, Eq. 10):

    ν_ee = 36 n_e α_f² ħ² c I(u, θ) / (π m*_e k_B T),

u = v_F/c, θ = √3 T_pe/T, T_pe = ħ ω_pe/k_B, ω_pe = (4π e² n_e/m*_e)^{1/2}.
"""
function ee_collision_frequency(ne, T)
    kF = cbrt(3π^2 * ne)
    xr = Const.hbar * kF / (Const.me * Const.c)
    gr = sqrt(1 + xr^2)
    meff = Const.me * gr
    u = xr / gr
    Tpe = Const.hbar * sqrt(4π * Const.e^2 * ne / meff) / Const.kB
    theta = sqrt(3) * Tpe / T
    I = shternin_yakovlev_I(u, theta)
    return 36 * ne * ALPHA_F^2 * Const.hbar^2 * Const.c * I / (π * meff * Const.kB * T)
end

# ---------------------------------------------------------------------------
"""
    CrustElectronConductivity(; Qimp = 0.0, finite_size = true, proton_radius = 1.6,
                                electron_electron = true, umklapp_freezing = false,
                                u_m1 = 2.8, u_m2 = 13.0)

Electron thermal conductivity in the crust (zero in the core):

    κ = π² k_B² T n_e / (3 m*_e ν),   ν = ν_ei + ν_imp + ν_ee,
    ν_ei  = 4 Z α_f² m*_e c² Λ_κ / (3πħ)               (Gnedin et al. 2001, Eq. A2),
    ν_imp = 4 (Q_imp/Z) α_f² m*_e c² Λ_imp / (3πħ)       (review App. A.4),
    ν_ee                                                (Shternin & Yakovlev 2006),

with Λ_κ from [`gnedin_coulomb_logarithms`](@ref) (one formula for liquid and
solid; ions of charge `Z`, mass number `A_ion`, number density n_e/Z) and
Λ_imp = [`coulomb_lambda0_inf`](@ref)(s_e, β_r), the electron-screened
Coulomb logarithm of an uncorrelated impurity.

Finite nuclear size (`finite_size = true`): x_nuc = r_nuc/a_i with a uniform
proton core of radius r_nuc = `proton_radius` × Z^{1/3} fm. The default
1.6 fm reproduces the equivalent uniform-sphere charge radius of stable heavy
nuclei (≈ 1.2 A^{1/3} fm for A ≈ 2.5 Z); the fit of Gnedin et al. was made
for x_nuc ≤ 0.4.
"""
Base.@kwdef struct CrustElectronConductivity{T} <: AbstractConductivity
    Qimp::T = 0.0
    finite_size::Bool = true
    proton_radius::Float64 = 1.6
    electron_electron::Bool = true
    umklapp_freezing::Bool = false
    u_m1::Float64 = 2.8
    u_m2::Float64 = 13.0
end
references(m::CrustElectronConductivity) = [
    "Gnedin, Yakovlev & Potekhin, MNRAS 324, 725 (2001), Appendix A",
    "Shternin & Yakovlev, PRD 74, 043004 (2006), Eqs. 10, 21-23",
    "Potekhin, Pons & Page, Space Sci. Rev. 191, 239 (2015), Eq. 12 and App. A.4"]

"""Proton-core radius over ion-sphere radius for the module's nuclear-size model."""
function nuclear_size_parameter(m::CrustElectronConductivity, Z, ai)
    m.finite_size || return 0.0
    return m.proton_radius * Const.fm * cbrt(Z) / ai
end

function conductivity(m::CrustElectronConductivity, T, z)
    iscore(z) && return zero(T)
    c = z.comp
    (c.Z > 0 && c.Ye > 0 && c.A_ion > 0) || return zero(T)
    Z, A = c.Z, c.A_ion
    ne = c.Ye * z.nb
    p = crust_plasma_parameters(ne, Z, A, T)
    xnuc = nuclear_size_parameter(m, Z, p.ai)
    _, Lk = gnedin_coulomb_logarithms(ne, Z, A, T, xnuc; u_m1 = m.u_m1, u_m2 = m.u_m2,
                                      umklapp_freezing = m.umklapp_freezing)
    nu0 = 4 * ALPHA_F^2 * p.meff * Const.c^2 / (3π * Const.hbar)
    nu = nu0 * Z * Lk
    if m.Qimp != 0
        Limp = coulomb_lambda0_inf(ALPHA_F / (π * p.beta_r), p.beta_r)
        nu += nu0 * (m.Qimp / Z) * Limp
    end
    m.electron_electron && (nu += ee_collision_frequency(ne, T))
    return π^2 * Const.kB^2 * T * ne / (3 * p.meff * nu)
end

register!(:conductivity, "crust_electrons", CrustElectronConductivity)
