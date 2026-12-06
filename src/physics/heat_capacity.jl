# Heat capacities: degenerate fermion gases and ions.

"""
    DegenerateFermionHeatCapacity(species; pastore = false, superfluidity = nothing,
                                  smoothing = 0.0)

Heat capacity per unit volume of an ideal Fermi gas.

Degenerate limit (review Eq. 8; thesis Eq. 2.51):

    C_V = m* p_F k_B² T / (3 ħ³),   p_F = ħ (3π² n)^{1/3}

- `:e`, `:mu` : leptons, m* = (m²c⁴ + p_F²c²)^{1/2}/c²; n = Y n_b (`Ye`, `Ymu`;
  in the crust `Ye = Z/A_cell`)
- `:n`, `:p`  : nucleons, m* = (`mstn`/`mstp`) × bare mass; in the crust `:n`
  are the unbound neutrons (`Yn`)
- hyperons (`:lam`, `:sigm`, `:sig0`, `:sigp`, `:xim`, `:xi0`) and Δ isobars
  (`:dm`, `:d0`, `:dp`, `:dpp`; spin degeneracy 4): m* from their `mst*`
  ratio; C_V = (g/2) m* p_F k_B² T/(3ħ³) with p_F = ħ(6π² n/g)^{1/3}. They are
  taken as normal (no hyperon pairing).

With `pastore = true` (nucleons only), the interpolation of Pastore, Chamel &
Margueron (2015) between the degenerate and the ideal-gas limit is used
(review Eq. 11): C_V = (3/2) n k_B (1 − e^{−T/T_cl}), T_cl = 3ε_F/(π² k_B),
ε_F = p_F²/(2m*). It equals the degenerate result for T ≪ ε_F and is accurate to
17 % at any degeneracy; it matters for the dripped neutrons just above neutron
drip.

With a [`Superfluidity`](@ref) model, nucleon heat capacities are multiplied
by the control functions of Levenfish & Yakovlev (1994) for the local pairing
type ([`cv_reduction`](@ref)), which jump by 2.43 (singlet) or 2.19 (triplet) at
Tc. `smoothing = s > 0` replaces the jump by a linear ramp over
Tc < T < (1 + s) Tc (NSCool uses s = 0.1 for protons).
"""
struct DegenerateFermionHeatCapacity{S} <: AbstractHeatCapacity
    species::Symbol
    pastore::Bool
    superfluidity::S
    smoothing::Float64
    function DegenerateFermionHeatCapacity(s::Symbol, pastore::Bool, sf::S = nothing,
                                           smoothing::Real = 0.0) where {S}
        (s in (:e, :mu) || s in BARYONS) || throw(ArgumentError("unknown species $s"))
        pastore && !(s in (:n, :p)) &&
            throw(ArgumentError("the Pastore interpolation is for (non-relativistic) nucleons"))
        sf === nothing || sf isa Superfluidity ||
            throw(ArgumentError("superfluidity must be nothing or a Superfluidity"))
        smoothing >= 0 || throw(ArgumentError("smoothing must be ≥ 0"))
        new{S}(s, pastore, sf, smoothing)
    end
end
DegenerateFermionHeatCapacity(s::Symbol; pastore::Bool = false, superfluidity = nothing,
                              smoothing::Real = 0.0) =
    DegenerateFermionHeatCapacity(s, pastore, superfluidity, smoothing)
DegenerateFermionHeatCapacity(; species::Symbol, pastore::Bool = false, superfluidity = nothing,
                              smoothing::Real = 0.0) =
    DegenerateFermionHeatCapacity(species, pastore, superfluidity, smoothing)

function references(m::DegenerateFermionHeatCapacity)
    r = m.pastore ?
        ["Potekhin, Pons & Page, Space Sci. Rev. 191, 239 (2015), Eqs. 8, 10, 11",
         "Pastore, Chamel & Margueron, MNRAS 448, 1887 (2015)"] :
        ["Potekhin, Pons & Page, Space Sci. Rev. 191, 239 (2015), Eqs. 8, 10"]
    m.superfluidity === nothing ||
        push!(r, "Levenfish & Yakovlev, Astron. Rep. 38, 247 (1994); Yakovlev, Levenfish & Shibanov, Phys. Usp. 42, 737 (1999), Eq. 18")
    return r
end

# superfluid factor of the heat capacity of nucleons
function _sf_cv_factor(m::DegenerateFermionHeatCapacity, T, z)
    sf = m.superfluidity
    sf === nothing && return one(T)
    if m.species === :n
        kn = kF_fm(z, :n)
        kn > 0 || return one(T)
        Tc, type = neutron_pairing(sf, kn)
    elseif m.species === :p
        kp = kF_fm(z, :p)
        (iscore(z) && kp > 0) || return one(T)
        Tc, type = critical_temperature(sf.p1S0, kp), :A
    else
        return one(T)
    end
    Tc > 0 || return one(T)
    T < Tc && return cv_reduction(gap_v(T / Tc, type), type)
    s = m.smoothing
    if s > 0 && T < (1 + s) * Tc
        w = ((1 + s) * Tc - T) / (s * Tc)
        return w * cv_reduction(zero(T), type) + (1 - w)
    end
    return one(T)
end

@inline function _fermi(m::DegenerateFermionHeatCapacity, z)
    c = z.comp
    if m.species === :e
        Y, mass, mst = c.Ye, Const.me, NaN
    elseif m.species === :mu
        Y, mass, mst = c.Ymu, Const.mmu, NaN
    elseif m.species === :n
        Y, mass, mst = c.Yn, Const.mn, c.mstn
    elseif m.species === :p
        Y, mass, mst = c.Yp, Const.mp, c.mstp
    else
        info = species_info(m.species)
        Y, mass, mst = fraction(c, m.species), info.mass_MeV * Const.MeV / Const.c^2, mstar_ratio(c, m.species)
    end
    return Y, mass, mst
end

function heat_capacity(m::DegenerateFermionHeatCapacity, T, z)
    Y, mass, mst = _fermi(m, z)
    Y > 0 || return zero(T)
    n = Y * z.nb
    g = species_info(m.species).g
    pF = Const.hbar * (g == 2 ? cbrt(3π^2 * n) : cbrt(6π^2 * n / g))
    meff = isnan(mst) ? sqrt(mass^2 + (pF / Const.c)^2) : mst * mass
    R = _sf_cv_factor(m, T, z)
    if m.pastore
        epsF = pF^2 / (2meff)
        Tcl = 3epsF / (π^2 * Const.kB)
        return R * 1.5 * n * Const.kB * (-expm1(-T / Tcl))
    end
    return R * (g / 2) * meff * pF * Const.kB^2 * T / (3 * Const.hbar^3)
end

# ---------------------------------------------------------------------------
# Ions (crust): harmonic bcc Coulomb crystal and classical OCP liquid.

include("coulomb_crystal_table.jl")      # generated by tools/coulomb_crystal_phonons.jl
include("ocp_liquid_fit.jl")             # generated by tools/fit_ocp_liquid.jl

const _BCC_CV_ITP = HermiteInterpolant(BCC_CV_LNT, BCC_CV_LNC, BCC_CV_DLNC; monotone = false)

"""
    coulomb_crystal_cv(t)

Heat capacity per ion, C_V/(N k_B), of the harmonic body-centred-cubic
one-component Coulomb crystal at t = T/T_p (T_p = ħω_p/k_B, ω_p² = 4πn_iZ²e²/m_i).

Computed in `tools/coulomb_crystal_phonons.jl` from the Ewald dynamical matrix
(checks: Madelung constant −0.895929256, Kohn sum rule ⟨ω²⟩ = ω_p²/3,
u₁ = ⟨ω⟩/ω_p = 0.5113875) by Brillouin-zone quadrature on a 128³ grid:

- t ≤ 0.01: C = A t³(1 + Bt² + Ct⁴), A = 2511.98 from the transverse sound
  speeds (Debye-equivalent Θ_D = 0.4532 T_p), B, C matched to the quadrature;
- 0.01 < t < 5: cubic Hermite interpolation of ln C in ln t with exact slopes;
- t ≥ 5: C = 3[1 − u₂/(12t²) + u₄/(240t⁴)] (high-temperature expansion).

Relative accuracy ≈ 10⁻⁴ (≈ 10⁻³ near t = 0.01).
"""
function coulomb_crystal_cv(t)
    if t <= BCC_CV_TLO
        t2 = t^2
        return BCC_CV_LOW_A * t * t2 * (1 + BCC_CV_LOW_B * t2 + BCC_CV_LOW_C * t2^2)
    elseif t >= BCC_CV_THI
        return 3 * (1 - BCC_U2 / (12t^2) + BCC_U4 / (240t^4))
    end
    return exp(_BCC_CV_ITP(log(t)))
end

"""
    ocp_liquid_u_excess_mc(Γ), ocp_liquid_cv_excess_mc(Γ)

Excess internal energy U_ex/(N k_B T) and excess heat capacity C_V,ex/(N k_B)
of the classical one-component plasma liquid, from a fit to Monte Carlo
simulations made with `tools/ocp_liquid_mc.jl` (Ewald sums, N = 250); an
independent check of [`ocp_liquid_cv_excess`](@ref) (Potekhin & Chabrier 2000),
with which it agrees within 1.1 % for 5 ≤ Γ ≤ 175:

    u(Γ) = A₁[√(Γ(A₂+Γ)) − A₂ ln(√(Γ/A₂) + √(1+Γ/A₂))] + 2A₃[√Γ − arctan √Γ]
           + B₁[Γ − B₂ ln(1 + Γ/B₂)],
    c(Γ) = u − Γ du/dΓ,

with A₃ fixed by the Debye–Hückel limit u → −(√3/2)Γ^{3/2}. The fit covers
0.5 ≤ Γ ≤ 200; `tools/fit_ocp_liquid.jl` compares c(Γ) with the independent
fluctuation estimate.
"""
function ocp_liquid_u_excess_mc(G)
    sG = sqrt(G)
    return OCP_A1 * (sqrt(G * (OCP_A2 + G)) - OCP_A2 * log(sqrt(G / OCP_A2) + sqrt(1 + G / OCP_A2))) +
           2OCP_A3 * (sG - atan(sG)) + OCP_B1 * (G - OCP_B2 * log1p(G / OCP_B2))
end
function ocp_liquid_cv_excess_mc(G)
    du = OCP_A1 * sqrt(G / (OCP_A2 + G)) + OCP_A3 * sqrt(G) / (1 + G) + OCP_B1 * G / (OCP_B2 + G)
    return ocp_liquid_u_excess_mc(G) - G * du
end

# Potekhin & Chabrier (2000), Table I, fit to the Monte Carlo data of Caillol (1999)
const PC00_OCP = (A1 = -0.907347, A2 = 0.62849, B1 = 4.50e-3, B2 = 170.0, B3 = -8.4e-5, B4 = 3.70e-3)
const PC00_OCP_A3 = -sqrt(3) / 2 - PC00_OCP.A1 / sqrt(PC00_OCP.A2)

"""
    ocp_liquid_u_excess(Γ), ocp_liquid_cv_excess(Γ)

Excess internal energy and heat capacity per ion of the classical
one-component plasma liquid (Potekhin & Chabrier 2000, Eqs. 15 and 17, Table I
parameters fitted to the Monte Carlo data of Caillol 1999; Debye–Hückel limit
built in):

    u = Γ^{3/2}[A₁/√(Γ+A₂) + A₃/(Γ+1)] + B₁Γ²/(Γ+B₂) + B₃Γ²/(Γ²+B₄),
    c = (Γ^{3/2}/2)[A₃(Γ−1)/(Γ+1)² − A₁A₂/(Γ+A₂)^{3/2}] + Γ²[B₃(Γ²−B₄)/(Γ²+B₄)² − B₁B₂/(Γ+B₂)²].
"""
function ocp_liquid_u_excess(G)
    p = PC00_OCP
    return G^1.5 * (p.A1 / sqrt(G + p.A2) + PC00_OCP_A3 / (G + 1)) + p.B1 * G^2 / (G + p.B2) +
           p.B3 * G^2 / (G^2 + p.B4)
end
"""
    ocp_liquid_cv_excess(Γ)

Excess heat capacity per ion (in k_B) of the classical one-component plasma
liquid, Potekhin & Chabrier (2000); see [`ocp_liquid_u_excess`](@ref).
"""
function ocp_liquid_cv_excess(G)
    p = PC00_OCP
    return G^1.5 / 2 * (PC00_OCP_A3 * (G - 1) / (G + 1)^2 - p.A1 * p.A2 / (G + p.A2)^1.5) +
           G^2 * (p.B3 * (G^2 - p.B4) / (G^2 + p.B4)^2 - p.B1 * p.B2 / (G + p.B2)^2)
end

# ---------------------------------------------------------------------------
# Electron polarization (ion-electron) corrections, Potekhin & Chabrier (2000)

const PC00_BCC_IE = (a1 = 1.1866, a2 = 0.684, a3 = 17.9, a4 = 41.5, q = 0.205)   # Table III, bcc
const A_TF_IE = 0.00352                                                         # (54/175)(12/π)^{1/3} α_f
const BOHR_RADIUS = Const.hbar^2 / (Const.me * Const.e^2)

_log1pexp(z) = z > 0 ? z + log1p(exp(-z)) : log1p(exp(z))

"""
    polarization_f_liquid(Γ_e, r_s, x_r, Z)

Electron-polarization free energy F_ie/(N_i k_B T) of the Coulomb liquid
(Potekhin & Chabrier 2000, Eqs. 19–21; h₂ = (1 + x_r²)^{-1/2}).
Γ_e = e²/(a_e k_B T), r_s = a_e/a_0, x_r = p_F/(m_e c).
"""
function polarization_f_liquid(Ge, rs, xr, Z)
    lZ = log(Z)
    cDH = Z / sqrt(3) * ((1 + Z)^1.5 - 1 - Z^1.5)
    cTF = (18 / 175) * (12 / π)^(2 / 3) * Z^(7 / 3) * (1 - Z^(-1 / 3) + 0.2 / sqrt(Z))
    a = 1.11 * Z^0.475
    b = 0.2 + 0.078 * lZ^2
    nu = 1.16 + 0.08 * lZ
    g1 = 1 + 0.78 / (21 + Ge * (Z / rs)^3) * sqrt(Ge / Z)
    g2 = 1 + (Z - 1) / 9 * (1 + 1 / (0.001 * Z^2 + 2Ge)) * rs^3 / (1 + 6rs^2)
    h1 = (1 + xr^2 / 5) / (1 + 0.18 * Z^(-0.25) * xr + 0.37 * xr^2 / sqrt(Z) + xr^2 / 5)
    h2 = 1 / sqrt(1 + xr^2)
    return -Ge * (cDH * sqrt(Ge) + cTF * a * Ge^nu * g1 * h1) /
           (1 + (b * sqrt(Ge) + a * g2 * Ge^nu / rs) * h2)
end

"""
    polarization_f_solid(Γ, η, x_r, Z)

Electron-polarization free energy F_ie/(N_i k_B T) of the bcc Coulomb crystal
(Potekhin & Chabrier 2000, Eq. 42 and Table III), with the quantum factor
Q(η) = [ln(1 + e^{(qη)²})]^{1/2} [ln(e − (e − 2)e^{−(qη)²})]^{-1/2} of
Potekhin & Chabrier (2010, Eq. 10), η = T_p/T.
"""
function polarization_f_solid(G, eta, xr, Z)
    p = PC00_BCC_IE
    lZ = log(Z)
    s = 1 / (1 + 0.01 * lZ^1.5 + 0.097 / Z^2)
    b1 = 1 - p.a1 * Z^(-0.267) + 0.27 / Z
    b2 = 1 + 2.25 / cbrt(Z) * (1 + p.a2 * Z^5 + 0.222 * Z^6) / (1 + 0.222 * Z^6)
    b3 = p.a4 / (1 + lZ)
    b4 = 0.395 * lZ + 0.347 * Z^(-1.5)
    finf = A_TF_IE * Z^(2 / 3) * b1 * sqrt(1 + b2 / xr^2)
    A = (b3 + p.a3 * xr^2) / (1 + b4 * xr^2)
    z = (p.q * eta)^2
    Q = sqrt(_log1pexp(z) / log(ℯ - (ℯ - 2) * exp(-z)))
    return -finf * G * (1 + A * (Q / G)^s)
end

# heat capacity per ion from a reduced free energy F(y) = f at T e^y:
# C/(N k_B) = −(F'(0) + F''(0))   (y = ln T)
function _cv_from_reduced_f(F)
    d1(y) = ForwardDiff.derivative(F, y)
    return -(d1(0.0) + ForwardDiff.derivative(d1, 0.0))
end

"""
    polarization_cv_liquid(Γ_e, r_s, x_r, Z), polarization_cv_solid(Γ, η, x_r, Z)

Electron-polarization contributions to the heat capacity per ion, from the
free energies [`polarization_f_liquid`](@ref) and [`polarization_f_solid`](@ref)
(Γ_e, Γ, η ∝ 1/T at fixed density).
"""
polarization_cv_liquid(Ge, rs, xr, Z) = _cv_from_reduced_f(y -> polarization_f_liquid(Ge * exp(-y), rs, xr, Z))
"""
    polarization_cv_solid(Γ, η, x_r, Z)

Electron-polarization contribution to the heat capacity per ion of the
Coulomb crystal; see [`polarization_cv_liquid`](@ref).
"""
polarization_cv_solid(G, eta, xr, Z) =
    _cv_from_reduced_f(y -> polarization_f_solid(G * exp(-y), eta * exp(-y), xr, Z))

# Anharmonic correction to the Coulomb crystal (Potekhin & Chabrier 2010, Eqs. 7-8):
#   f_ah = f_ah⁽⁰⁾(Γ) e^{-c₁η²} − b₁η²/Γ,  f_ah⁽⁰⁾ = −(a₁/Γ + a₂/(2Γ²) + a₃/(3Γ³)),
#   a₁ = 10.9, a₂ = 247, a₃ = 1.765×10⁵, b₁ = 0.12, c₁ = b₁/a₁, η = T_p/T.
# The minus sign of f_ah⁽⁰⁾ is not printed in the paper's equation but follows from
# its Figs. 1-2 (−f_ah > 0; C_V,ah ≈ 0.28 at Γ = 175) and from the positive
# classical anharmonic energy a₁/Γ + a₂/Γ² + a₃/Γ³ (Farouki & Hamaguchi 1993).
const ANH_A = (10.9, 247.0, 1.765e5)
const ANH_B1 = 0.12
const ANH_C1 = ANH_B1 / ANH_A[1]

"""
    coulomb_crystal_cv_anharmonic(Γ, η)

Anharmonic contribution to the heat capacity per ion of the Coulomb crystal,
C/(N k_B) = −(∂f/∂ln T + ∂²f/∂(ln T)²) for the free energy f_ah of Potekhin &
Chabrier (2010), Eqs. 7–8 (Γ, η ∝ 1/T; the zero-point term −b₁η²/Γ ∝ T⁰ in
F gives no heat capacity):

    C_ah = Σₙ (aₙ/n) Γ⁻ⁿ e^{−c₁η²} [(n + q) + (n + q)² − 2q],   q = 2c₁η²,

i.e. 2a₁/Γ + 3a₂/Γ² + 4a₃/Γ³ in the classical limit (≈ 0.28 at Γ = 175).
"""
function coulomb_crystal_cv_anharmonic(G, eta)
    q = 2ANH_C1 * eta^2
    e = exp(-ANH_C1 * eta^2)
    s = zero(G) * zero(eta)
    for n in 1:3
        m = n + q
        s += ANH_A[n] / n * G^(-n) * (m + m^2 - 2q)
    end
    return s * e
end

"""
    IonHeatCapacity(; Gamma_m = 175.0, crystal = :harmonic, liquid = :ocp, debye_ratio = 0.45)

Heat capacity of the nuclei in the crust (zero in the core), per unit volume
n_i k_B × c, n_i = n_b/A_cell, ion mass A_ion m_u, Γ = Z²e²/(a_i k_B T),
a_i = (3/4πn_i)^{1/3}, T_p = ħ(4πZ²e²n_i/m_i)^{1/2}/k_B:

- crystal (Γ ≥ Γ_m): `:anharmonic` (default) — harmonic bcc Coulomb lattice,
  c = [`coulomb_crystal_cv`](@ref)(T/T_p) (3 at T ≫ T_p, T³ below ≈ 0.02 T_p),
  plus the anharmonic correction [`coulomb_crystal_cv_anharmonic`](@ref)(Γ, T_p/T)
  of Potekhin & Chabrier (2010) (+0.28 at Γ = 175 in the classical limit,
  suppressed for T ≪ T_p); `:harmonic` — without it; `:debye` — Debye model
  with Θ_D = `debye_ratio` × T_p;
- liquid (Γ < Γ_m): `:ocp` (default) — c = 3/2 + [`ocp_liquid_cv_excess`](@ref)(Γ)
  − η²/12 (Potekhin & Chabrier 2000 fit; the last term is the lowest-order
  quantum (Wigner–Kirkwood) correction f = η²/24 of Potekhin & Chabrier 2010,
  η = T_p/T ≲ 0.6 in the liquid crust); `:classical_ocp` — without it;
  `:ocp_mc` — own Monte Carlo fit [`ocp_liquid_cv_excess_mc`](@ref) instead of
  Potekhin & Chabrier (with the quantum term); `:ideal` — 3/2;
- `polarization = true` (default): electron-polarization corrections
  [`polarization_cv_liquid`](@ref), [`polarization_cv_solid`](@ref)
  (Potekhin & Chabrier 2000, 2010), not added to the `:ideal` and `:debye`
  models.

Not included: the latent heat of melting and the entrainment of dripped
neutrons by the nuclei.
"""
Base.@kwdef struct IonHeatCapacity <: AbstractHeatCapacity
    Gamma_m::Float64 = 175.0
    crystal::Symbol = :anharmonic
    liquid::Symbol = :ocp
    polarization::Bool = true
    debye_ratio::Float64 = 0.45
    function IonHeatCapacity(Gamma_m, crystal, liquid, polarization, debye_ratio)
        crystal in (:anharmonic, :harmonic, :debye) ||
            throw(ArgumentError("crystal must be :anharmonic, :harmonic or :debye"))
        liquid in (:ocp, :classical_ocp, :ocp_mc, :ideal) ||
            throw(ArgumentError("liquid must be :ocp, :classical_ocp, :ocp_mc or :ideal"))
        new(Gamma_m, crystal, liquid, polarization, debye_ratio)
    end
end
references(m::IonHeatCapacity) = [
    "Harmonic bcc Coulomb crystal: Ewald dynamical matrix computed in tools/coulomb_crystal_phonons.jl (cf. Baiko, Potekhin & Yakovlev, PRE 64, 057402 (2001))",
    "OCP liquid and electron polarization: Potekhin & Chabrier, PRE 62, 8554 (2000), Eqs. 15-21, 42, Tables I, III",
    "Anharmonic crystal, quantum liquid, Q(η): Potekhin & Chabrier, Contrib. Plasma Phys. 50, 82 (2010), Eqs. 7-8, 10",
    "OCP liquid cross-check: Monte Carlo from tools/ocp_liquid_mc.jl and tools/fit_ocp_liquid.jl",
    "Potekhin, Pons & Page, Space Sci. Rev. 191, 239 (2015), Sect. 2.5.1"]

const _GL24 = gauss_legendre(24)

# Debye heat-capacity function D(x), D(0) = 1, D(x) → (4π⁴/5)/x³ for x → ∞.
function debye_cv(x)
    x < 1e-3 && return one(x) - x^2 / 20
    if x > 60
        return (4π^4 / 5) / x^3
    end
    xg, wg = _GL24
    s = zero(x)
    for k in eachindex(xg)
        t = 0.5x * (xg[k] + 1)
        s += wg[k] * t^4 / (4 * sinh(t / 2)^2)
    end
    return 3 / x^3 * 0.5x * s
end

function heat_capacity(m::IonHeatCapacity, T, z)
    iscore(z) && return zero(T)
    c = z.comp
    (c.A_cell > 0 && c.Z > 0) || return zero(T)
    ni = z.nb / c.A_cell
    ai = cbrt(3 / (4π * ni))
    Z = c.Z
    Gamma = Z^2 * Const.e^2 / (ai * Const.kB * T)
    mi = c.A_ion * Const.mu
    Tp = Const.hbar * sqrt(4π * Z^2 * Const.e^2 * ni / mi) / Const.kB
    ae = xr = zero(ni)                          # electron-sphere radius and x_r (polarization only)
    if m.polarization
        ne = Z * ni
        ae = cbrt(3 / (4π * ne))
        xr = Const.hbar * cbrt(3π^2 * ne) / (Const.me * Const.c)
    end
    if Gamma < m.Gamma_m
        m.liquid === :ideal && return 1.5 * ni * Const.kB + zero(T)
        cl = 1.5 + (m.liquid === :ocp_mc ? ocp_liquid_cv_excess_mc(Gamma) : ocp_liquid_cv_excess(Gamma))
        m.liquid === :classical_ocp || (cl -= (Tp / T)^2 / 12)
        if m.polarization
            Ge = Const.e^2 / (ae * Const.kB * T)
            cl += polarization_cv_liquid(Ge, ae / BOHR_RADIUS, xr, Z)
        end
        return ni * Const.kB * cl
    end
    m.crystal === :debye && return 3 * ni * Const.kB * debye_cv(m.debye_ratio * Tp / T)
    cs = coulomb_crystal_cv(T / Tp)
    m.crystal === :anharmonic && (cs += coulomb_crystal_cv_anharmonic(Gamma, Tp / T))
    m.polarization && (cs += polarization_cv_solid(Gamma, Tp / T, xr, Z))
    return ni * Const.kB * cs
end

register!(:heat_capacity, "degenerate_fermion", DegenerateFermionHeatCapacity)
register!(:heat_capacity, "ions", IonHeatCapacity)
