# Axion emission from nucleons, and the in-medium nucleon rates of
# Buschmann et al. (2022) that go with their axion rates. The emission by
# electrons (coupling C_e) is in axion_electron.jl.
#
# Sources (the PDFs are in the project folder "Axions luminosity"):
#   couplings       Hamaguchi, Nagata, Yanagi & Zheng, PRD 98, 103015 (2018), Eq. 4 and
#                   the KSVZ / DFSZ values quoted there (= thesis Eqs. 3.4-3.6);
#                   g_aNN = C_N m_N / f_a (Sedrakian, PRD 93, 065044 (2016);
#                   Buschmann et al., PRL 128, 091102 (2022));
#                   m_a ≈ 5.70 meV (10⁹ GeV / f_a) (Buschmann et al. 2022)
#   PBF, :thesis    Sedrakian (2016), Eqs. 10, 11, 15, 16 (= thesis Eqs. 3.8-3.9;
#                   Hamaguchi, Nagata & Zheng, JCAP 06 (2025) 038, Eqs. 20-21);
#                   the phase-space integrals are computed exactly here, the
#                   fits of Sedrakian Eqs. 22-24 are available for comparison
#   bremsstrahlung, Iwamoto, PRD 64, 043002 (2001) one-pion exchange, as written
#   :thesis         in the thesis, Eqs. 3.11-3.16
#   :b22            Buschmann et al. (2022), Supplementary Material, Eqs. S1-S10
#                   (axions) and S11-S23 (nucleon neutrino rates), with the
#                   in-medium factor γ of Eq. S6
#
# Natural units (ħ = c = k_B = 1, MeV) inside the formulas; emissivities are
# returned in erg cm⁻³ s⁻¹ at the local temperature T [K].

const AX_MN = 939.56542052          # MeV
const AX_MP = 938.27208816          # MeV
const AX_MPI0 = 134.9768            # MeV
const AX_MPIC = 139.57039           # MeV
const AX_HBARC = 197.3269804        # MeV fm
const AX_HBAR = 6.582119569e-22     # MeV s
const AX_KB = 8.617333262e-11       # MeV / K
# MeV⁵ (natural units) → erg cm⁻³ s⁻¹
const AX_NAT_TO_CGS = Const.MeV * 1e39 / (AX_HBARC^3 * AX_HBAR)

# ---------------------------------------------------------------------------
# Couplings

"""
    AxionCouplings(; Cn, Cp, Ce = 0.0, fa)

Axion couplings L = Σ_N C_N/(2 f_a) N̄γ^μγ₅N ∂_μ a (+ electrons, C_e), with the
decay constant `fa` in GeV. The Yukawa couplings are g_aNN = C_N m_N / f_a.
See [`ksvz_couplings`](@ref), [`dfsz_couplings`](@ref), [`axion_fa`](@ref).
"""
struct AxionCouplings{T}
    Cn::T
    Cp::T
    Ce::T
    fa::T
end
AxionCouplings(; Cn, Cp, Ce = 0.0, fa) = AxionCouplings(promote(float(Cn), float(Cp), float(Ce), float(fa))...)
numtype(c::AxionCouplings{T}) where {T} = promote_type(Float64, T)
Base.show(io::IO, c::AxionCouplings) =
    print(io, "AxionCouplings(Cn = ", c.Cn, ", Cp = ", c.Cp, ", Ce = ", c.Ce, ", fa = ", c.fa, " GeV)")

"""
    ksvz_couplings(fa) -> AxionCouplings

KSVZ axion: C_p = −0.47, C_n = −0.02, C_e = 0 (Hamaguchi et al. 2018).
"""
ksvz_couplings(fa) = AxionCouplings(Cn = -0.02, Cp = -0.47, Ce = 0.0, fa = fa)

"""
    dfsz_couplings(fa; tanβ, model = :I) -> AxionCouplings

DFSZ axion with tan β = ⟨H_u⟩/⟨H_d⟩, i.e. C_u = cos²β/3 and C_d = sin²β/3
(thesis Eq. 3.6; Hamaguchi et al. 2018): C_p = −0.182 − 0.435 sin²β,
C_n = −0.160 + 0.414 sin²β, and

- `model = :I` (electrons couple to H_d, like the d quarks): C_e = sin²β/3;
- `model = :II` (electrons couple to H_u): C_e = −cos²β/3

(Di Luzio, Giannotti, Nardi & Visinelli, Phys. Rep. 870, 1 (2020), Sect. 2.7).
Papers that define tan β by the inverse ratio write the DFSZ-I coupling as
cos²β/3. For tan β = 10: C_p = −0.6127, C_n = +0.2499, C_e = 0.3300 (I).
"""
function dfsz_couplings(fa; tanβ, model::Symbol = :I)
    s2 = tanβ^2 / (1 + tanβ^2)
    Ce = model === :I ? s2 / 3 : model === :II ? -(1 - s2) / 3 :
         throw(ArgumentError("model must be :I or :II"))
    return AxionCouplings(Cn = -0.160 + 0.414s2, Cp = -0.182 - 0.435s2, Ce = Ce, fa = fa)
end

"""
    sedrakian_dfsz_couplings(fa; cos2β, z = 0.5, w = 0.025, Δu = 0.84, Δd = -0.43, Δs = -0.09)

DFSZ couplings of Sedrakian, PRD 99, 043011 (2019), Eqs. 4–6 (his β: C_e = C_d =
C_s = cos²β/3, C_u = sin²β/3, so his cos²β is sin²β of [`dfsz_couplings`](@ref)):

    C_p = (C_u − η)Δu + (C_d − ηz)Δd + (C_s − ηw)Δs,
    C_n = (C_u − η)Δd + (C_d − ηz)Δu + (C_s − ηw)Δs,   η = 1/(1 + z + w).

Reproduces his Table I, e.g. cos²β = 1: C_n = 0.26, C_p = −0.58, C_e = 0.33;
C_n = 0 at cos²β = 0.344.
"""
function sedrakian_dfsz_couplings(fa; cos2β, z = 0.5, w = 0.025, Δu = 0.84, Δd = -0.43, Δs = -0.09)
    (0 <= cos2β <= 1) || throw(DomainError(cos2β, "cos2β must be in [0, 1]"))
    η = 1 / (1 + z + w)
    Cu, Cd = (1 - cos2β) / 3, cos2β / 3
    Cs = Cd
    Cp = (Cu - η) * Δu + (Cd - η * z) * Δd + (Cs - η * w) * Δs
    Cn = (Cu - η) * Δd + (Cd - η * z) * Δu + (Cs - η * w) * Δs
    return AxionCouplings(Cn = Cn, Cp = Cp, Ce = cos2β / 3, fa = fa)
end

"""
    axion_fa(ma_meV) -> f_a [GeV]

f_a from the axion mass, m_a ≈ 5.70 meV × (10⁹ GeV / f_a) (Buschmann et al. 2022).
"""
axion_fa(ma_meV) = 5.70e9 / ma_meV
"""Axion mass [meV] for decay constant `fa` [GeV]; inverse of [`axion_fa`](@ref)."""
axion_mass_meV(fa) = 5.70e9 / fa

_gaNN(c::AxionCouplings, N::Symbol) = N === :n ? c.Cn * AX_MN / (1e3 * c.fa) : c.Cp * AX_MP / (1e3 * c.fa)

# ---------------------------------------------------------------------------
# Functions of the one-pion-exchange bremsstrahlung (Iwamoto 2001; B22 Eq. S4)

"""F(x) = 1 − (3/2) x arctan(1/x) + x²/(2(1+x²)) (thesis Eq. 3.15, B22 Eq. S4); F(±∞) = 0."""
function ope_F(x)
    u = abs(x)
    isinf(u) && return zero(u)
    return 1 - 1.5u * atan(1 / u) + u^2 / (2 * (1 + u^2))
end
"""G(x) = 1 − x arctan(1/x) (thesis Eq. 3.16, B22 Eq. S4)."""
ope_G(x) = 1 - abs(x) * atan(1 / abs(x))

# C_g and C_h of B22 Eq. S4 (= the bracket of thesis Eq. 3.12), x_n, x_p = m_π/2p_F
function ope_CgCh(xn, xp)
    s = 2xn * xp
    Fp = ope_F(s / (xn + xp))
    Fm = xp == xn ? zero(Fp) : ope_F(s / (xp - xn))
    r = xp / xn
    B = Fp + Fm + r * (Fp - Fm)
    base = ope_F(xp) / 2 + ope_G(xp)
    return base + B, base + B / 2
end

"""
    b22_gamma(z, species = :n)

In-medium factor of Buschmann et al. (2022), Eq. S6:
γ = [1 + (1/3)(m*_N/m_N)(p_F,N / 1.68 fm⁻¹)]⁻¹, with the neutron quantities
(`species = :n`, as in their Fig. S1) or the proton ones (`:p`).
"""
function b22_gamma(z, species::Symbol = :n)
    mst = species === :n ? z.comp.mstn : z.comp.mstp
    return 1 / (1 + mst * kF_fm(z, species) / (3 * 1.68))
end

# ---------------------------------------------------------------------------
# Phase-space integrals of the axion PBF process (Sedrakian 2016, Eqs. 11, 16)
#
#   I_A(y) = y² ∫₀^∞ dx z² / (e^z + 1)²,  z = √(x² + y²)       (¹S₀, y = Δ/T)
#   I_B(y) = ∫ dΩ/4π I_A(y √(1 + 3cos²θ))                    (³P₂ m_J = 0)
#   I_C(y) = ∫ dΩ/4π I_A(y sin θ)                             (³P₂ |m_J| = 2)
#
# I_A(y) → (9ζ(3) − π²)/6 y² at y → 0 (Sedrakian Eq. 18). Tabulated as
# ln(I/y²) on 0 ≤ y ≤ 40 and interpolated (monotone cubic).

function _axion_IA_quad(y::Float64)
    gx, gw = gauss_legendre(10)
    X = sqrt((y + 45)^2 - y^2)
    npan = ceil(Int, X / 0.25)
    h = X / npan
    s = 0.0
    for k in 0:npan-1
        a = k * h
        for (xi, wi) in zip(gx, gw)
            x = a + h * (xi + 1) / 2
            z = sqrt(x^2 + y^2)
            e = exp(-z)
            s += wi * h / 2 * z^2 * e^2 / (1 + e)^2
        end
    end
    return s   # I_A / y²
end

const _AX_YGRID = collect(0.0:0.01:40.0)

function _axion_pbf_tables()
    ys = _AX_YGRID
    rA = [_axion_IA_quad(y) for y in ys]                       # I_A / y²
    itpA = SteffenInterpolant(ys, log.(rA))
    IA(y) = y == 0 ? 0.0 : y^2 * exp(itpA(y))
    mu, wmu = gauss_legendre(48)
    mu = (mu .+ 1) ./ 2; wmu = wmu ./ 2                       # on [0, 1]
    rB = similar(rA); rC = similar(rA)
    for (j, y) in enumerate(ys)
        if y == 0
            rB[j] = 2rA[1]; rC[j] = 2rA[1] / 3
            continue
        end
        rB[j] = sum(wmu[k] * IA(y * sqrt(1 + 3mu[k]^2)) for k in eachindex(mu)) / y^2
        rC[j] = sum(wmu[k] * IA(y * sqrt(1 - mu[k]^2)) for k in eachindex(mu)) / y^2
    end
    return (A = itpA, B = SteffenInterpolant(ys, log.(rB)), C = SteffenInterpolant(ys, log.(rC)))
end

const AXION_PBF_TABLES = _axion_pbf_tables()

"""
    axion_pbf_integral(y, type) -> I

Phase-space integral of axion emission by Cooper pair breaking and formation
(Sedrakian 2016, Eqs. 11 and 16; thesis Eq. 3.9), computed by quadrature:
`type` `:A` (¹S₀, I^S), `:B` (³P₂ with m_J = 0, gap ∝ √(1+3cos²θ), Sedrakian's
P^A), `:C` (³P₂ with |m_J| = 2, gap ∝ sin θ, Sedrakian's P^B); `y` = Δ(T)/T
(for `:B` the minimum, for `:C` the maximum of the gap over the Fermi
surface, i.e. Yakovlev's v).
"""
function axion_pbf_integral(y, type::Symbol)
    y > 0 || return zero(y)
    itp = type === :A ? AXION_PBF_TABLES.A : type === :B ? AXION_PBF_TABLES.B :
          type === :C ? AXION_PBF_TABLES.C : throw(ArgumentError("type must be :A, :B or :C"))
    return y^2 * exp(itp(y))
end

"""
    axion_pbf_integral_fit(y, type)

Fits of Sedrakian (2016): Eq. 22 (`:A`), Eq. 23 (`:B`, his P^A) and Eq. 24
(`:C`, his P^B). For comparison with [`axion_pbf_integral`](@ref).
"""
function axion_pbf_integral_fit(z, type::Symbol)
    if type === :A
        a, c, h = 0.158151, 0.543166, 0.0535359
        f = π / (4c^2)
        return (a * z^2 + c * z^4) * sqrt(1 + f * z) * exp(-sqrt(4z^2 + h^2) + h)
    elseif type === :B
        a, b, c, f, g, h = 2 * 0.158151, 0.856577, 0.0255728, 2.22858, 0.000449543, 2.22569
        return (a * z^2 + c * z^4) * (1 + f * z^2) / (1 + b * z^2 + g * z^4) * exp(-sqrt(4z^2 + h^2) + h)
    elseif type === :C
        a, b, c, f, g = 2 / 3 * 0.158151, -0.043745, -0.000271463, 0.0063470221, 0.0216661
        return (a * z^2 + c * z^4) * sqrt(1 + f * z^2) / (1 + b * z^2 + g * z^4)
    end
    throw(ArgumentError("type must be :A, :B or :C"))
end

# ---------------------------------------------------------------------------
# Axion bremsstrahlung

"""
    AxionBremsstrahlung(pair, couplings; prescription = :thesis, superfluidity = nothing,
                        reduction = :nscool, gamma = :neutron, np_masses = :vacuum)

Axion emission in nucleon-nucleon bremsstrahlung, `pair` ∈ (`:nn`, `:np`, `:pp`),
in the core, with the superfluid reduction factors of the neutrino
bremsstrahlung ([`brems_superfluid_factor`](@ref); `reduction` `:nscool` or
`:yakovlev2001`).

`prescription = :thesis` (Iwamoto 2001 one-pion exchange as written in the
thesis, Eqs. 3.11-3.16; f = 1, m_π = m_π⁰):

    ε_NN = 31/(3780π) g_N² (f/m_π)⁴ m*_N² p_F,N T⁶ F(x_N),         N = n, p
    ε_np = 31/(5670π) (f/m_π)⁴ M² p_F,p T⁶ [g² C_g + h² C_h],
    g = g_p + g_n, h = g_p − g_n, g_N = C_N m_N/f_a, x_N = m_π/(2p_F,N),

with C_g, C_h the bracket of Eq. 3.12 (= B22 Eq. S4) and M² = m_n m_p
(`np_masses = :vacuum`, as printed) or m*_n m*_p (`:effective`).

`prescription = :b22` (Buschmann et al. 2022, SM Eqs. S1-S4): vacuum masses,
x_N = m_π±/(2p_F,N), the short-range factors β_nn = 0.56, β_pp = 0.7,
β_np = 0.66, the two-pion factor 0.838 and the in-medium factor γ⁶ (Eq. S6;
`gamma = :neutron` as in the paper, or `:species` for γ of the emitting
species in nn and pp).
"""
struct AxionBremsstrahlung{C<:AxionCouplings,S} <: AbstractEmissivity
    pair::Symbol
    couplings::C
    prescription::Symbol
    superfluidity::S
    reduction::Symbol
    gamma::Symbol
    np_masses::Symbol
    function AxionBremsstrahlung(pair::Symbol, c::C, prescription::Symbol, sf::S, reduction::Symbol,
                                 gamma::Symbol, np_masses::Symbol) where {C,S}
        pair in (:nn, :np, :pp) || throw(ArgumentError("pair must be :nn, :np or :pp"))
        prescription in (:thesis, :b22) || throw(ArgumentError("prescription must be :thesis or :b22"))
        reduction in (:nscool, :yakovlev2001) || throw(ArgumentError("reduction must be :nscool or :yakovlev2001"))
        gamma in (:neutron, :species) || throw(ArgumentError("gamma must be :neutron or :species"))
        np_masses in (:vacuum, :effective) || throw(ArgumentError("np_masses must be :vacuum or :effective"))
        new{C,S}(pair, c, prescription, sf, reduction, gamma, np_masses)
    end
end
AxionBremsstrahlung(pair::Symbol, c::AxionCouplings; prescription::Symbol = :thesis, superfluidity = nothing,
                    reduction::Symbol = :nscool, gamma::Symbol = :neutron, np_masses::Symbol = :vacuum) =
    AxionBremsstrahlung(pair, c, prescription, superfluidity, reduction, gamma, np_masses)
AxionBremsstrahlung(; pair::Symbol, couplings, kw...) = AxionBremsstrahlung(pair, couplings; kw...)

channel(::AxionBremsstrahlung) = :axion
label(m::AxionBremsstrahlung) = "AxionBremsstrahlung(" * string(m.pair) * ")"
references(m::AxionBremsstrahlung) = m.prescription === :thesis ?
    ["Iwamoto, PRD 64, 043002 (2001), as written in Yanagi's doctoral thesis, Eqs. 3.11-3.16",
     "Hamaguchi, Nagata, Yanagi & Zheng, PRD 98, 103015 (2018)"] :
    ["Buschmann, Dessert, Foster, Long & Safdi, PRL 128, 091102 (2022), Supplementary Material, Eqs. S1-S6"]

function emissivity(m::AxionBremsstrahlung, T, z)
    iscore(z) || return zero(T)
    kn, kp = kF_fm(z, :n), kF_fm(z, :p)
    c = m.couplings
    gn, gp = _gaNN(c, :n), _gaNN(c, :p)
    R = brems_superfluid_factor(m.superfluidity, m.pair, T, z, m.reduction === :nscool)
    if m.prescription === :thesis
        Tm = AX_KB * T
        pFn, pFp = AX_HBARC * kn, AX_HBARC * kp
        mpi = AX_MPI0
        if m.pair === :nn
            kn > 0 || return zero(T)
            Q = 31 / (3780π) * gn^2 / mpi^4 * (z.comp.mstn * AX_MN)^2 * pFn * Tm^6 * ope_F(mpi / (2pFn))
        elseif m.pair === :pp
            kp > 0 || return zero(T)
            Q = 31 / (3780π) * gp^2 / mpi^4 * (z.comp.mstp * AX_MP)^2 * pFp * Tm^6 * ope_F(mpi / (2pFp))
        else
            (kn > 0 && kp > 0) || return zero(T)
            M2 = m.np_masses === :vacuum ? AX_MN * AX_MP : z.comp.mstn * AX_MN * z.comp.mstp * AX_MP
            Cg, Ch = ope_CgCh(mpi / (2pFn), mpi / (2pFp))
            Q = 31 / (5670π) / mpi^4 * M2 * pFp * Tm^6 * ((gp + gn)^2 * Cg + (gp - gn)^2 * Ch)
        end
        return Q * AX_NAT_TO_CGS * R
    else
        T8_6 = (T / 1e8)^6
        γ = b22_gamma(z, (m.gamma === :species && m.pair === :pp) ? :p : :n)
        xn, xp = AX_MPIC / (2AX_HBARC * kn), AX_MPIC / (2AX_HBARC * kp)
        if m.pair === :nn
            kn > 0 || return zero(T)
            Q = 7.373e11 * (gn / 1e-10)^2 * ope_F(xn) / 0.601566 * (kn / 1.68) * T8_6
        elseif m.pair === :pp
            kp > 0 || return zero(T)
            Q = 9.191e11 * (gp / 1e-10)^2 * ope_F(xp) / 0.601556 * (kp / 1.68) * T8_6
        else
            (kn > 0 && kp > 0) || return zero(T)
            Cg, Ch = ope_CgCh(xn, xp)
            geff2 = (gp + gn)^2 * Cg + (gp - gn)^2 * Ch
            Q = 9.617e11 * geff2 / 1e-20 * (kp / 1.68) * T8_6
        end
        return Q * γ^6 * R
    end
end

# ---------------------------------------------------------------------------
# Axion emission by Cooper pair breaking and formation

"""
    AxionPBF(pairing, couplings, superfluidity; prescription = :thesis,
             gap3P2 = :yakovlev2001, gamma = :neutron)

Axion emission by Cooper pair breaking and formation, `pairing` ∈ (`:n1S0`,
`:n3P2`, `:p1S0`); the neutron channel at each point is the one with the larger
T_c ([`Superfluidity`](@ref)), so `:n1S0` also acts on the dripped neutrons of
the crust.

`prescription = :thesis` (Sedrakian 2016, Eqs. 10, 15; thesis Eq. 3.8):

    ε = 2 C_N² m*_N p_F,N T⁵ I(y) / (3π³ f_a²) × {v_F,N² (¹S₀); 1 (³P₂)},

I from [`axion_pbf_integral`](@ref) with y = Δ/T from Yakovlev et al. (2001)
Eq. 188 (`gap3P2 = :nscool` uses NSCool's 1.764/τ in the ³P₂ m_J = 0 gap instead
of 1.188/τ). Equals Eq. 24 of Hamaguchi, Nagata & Zheng (2025).

`prescription = :b22` (Buschmann et al. 2022, SM Eqs. S7-S10):

    ¹S₀: ε = 4.692 (n), 4.711 (p) ×10¹² (g_aNN/10⁻¹⁰)² (p_F/1.68 fm⁻¹)³ T₈⁵ (m*/m)⁻¹ γ² I/0.022
    ³P₂: ε = 3.769×10¹³ (g_ann/10⁻¹⁰)² (p_F,n/1.68 fm⁻¹) T₈⁵ (m*_n/m_n) γ² I/0.022

(1.5 times the thesis rate, times γ²). `gamma = :species` uses γ of the
emitting species (protons for `:p1S0`), which reproduces Fig. 5b of Hamaguchi,
Nagata & Zheng (2025).
"""
struct AxionPBF{C<:AxionCouplings,S} <: AbstractEmissivity
    pairing::Symbol
    couplings::C
    superfluidity::S
    prescription::Symbol
    gap3P2::Symbol
    gamma::Symbol
    function AxionPBF(pairing::Symbol, c::C, sf::S, prescription::Symbol, gap3P2::Symbol,
                      gamma::Symbol) where {C,S}
        pairing in (:n1S0, :n3P2, :p1S0) || throw(ArgumentError("pairing must be :n1S0, :n3P2 or :p1S0"))
        prescription in (:thesis, :b22) || throw(ArgumentError("prescription must be :thesis or :b22"))
        gap3P2 in (:yakovlev2001, :nscool) || throw(ArgumentError("gap3P2 must be :yakovlev2001 or :nscool"))
        gamma in (:neutron, :species) || throw(ArgumentError("gamma must be :neutron or :species"))
        new{C,S}(pairing, c, sf, prescription, gap3P2, gamma)
    end
end
AxionPBF(pairing::Symbol, c::AxionCouplings, sf::Superfluidity; prescription::Symbol = :thesis,
         gap3P2::Symbol = :yakovlev2001, gamma::Symbol = :neutron) =
    AxionPBF(pairing, c, sf, prescription, gap3P2, gamma)
AxionPBF(pairing::Symbol, c::AxionCouplings; superfluidity::Superfluidity, kw...) =
    AxionPBF(pairing, c, superfluidity; kw...)
AxionPBF(; pairing::Symbol, couplings, superfluidity, kw...) = AxionPBF(pairing, couplings, superfluidity; kw...)

channel(::AxionPBF) = :axion
label(m::AxionPBF) = "AxionPBF(" * string(m.pairing) * ")"
references(m::AxionPBF) = m.prescription === :thesis ?
    ["Sedrakian, PRD 93, 065044 (2016), Eqs. 10-16",
     "Hamaguchi, Nagata & Zheng, JCAP 06 (2025) 038, Eqs. 20-24"] :
    ["Buschmann, Dessert, Foster, Long & Safdi, PRL 128, 091102 (2022), Supplementary Material, Eqs. S6-S10"]

function emissivity(m::AxionPBF, T, z)
    st = pairing_state(m.superfluidity, T, z)
    if m.pairing === :p1S0
        st.vp > 0 || return zero(T)
        N, y, type = :p, st.vp, :A
    else
        st.vn > 0 || return zero(T)
        if m.pairing === :n1S0
            st.ntype === :A || return zero(T)
            y, type = st.vn, :A
        else
            st.ntype === :A && return zero(T)
            type = st.ntype
            y = st.vn
            if type === :B && m.gap3P2 === :nscool
                tau = T / st.Tcn
                y = sqrt(1 - tau) * (0.7893 + 1.764 / tau)
            end
        end
        N = :n
    end
    I = axion_pbf_integral(y, type)
    k = kF_fm(z, N)
    mst = N === :n ? z.comp.mstn : z.comp.mstp
    CN = N === :n ? m.couplings.Cn : m.couplings.Cp
    if m.prescription === :thesis
        mN = N === :n ? AX_MN : AX_MP
        pF = AX_HBARC * k
        ms = mst * mN
        vF2 = type === :A ? (pF / ms)^2 : one(pF)
        fa = 1e3 * m.couplings.fa
        Q = 2 * CN^2 * ms * pF * (AX_KB * T)^5 * I * vF2 / (3π^3 * fa^2)
        return Q * AX_NAT_TO_CGS
    else
        g = _gaNN(m.couplings, N)
        γ = b22_gamma(z, m.gamma === :species ? N : :n)
        T8_5 = (T / 1e8)^5
        if type === :A
            pre = N === :n ? 4.692e12 : 4.711e12
            return pre * (g / 1e-10)^2 * (k / 1.68)^3 * T8_5 / mst * γ^2 * I / 0.022
        else
            return 3.769e13 * (g / 1e-10)^2 * (k / 1.68) * T8_5 * mst * γ^2 * I / 0.022
        end
    end
end

# ---------------------------------------------------------------------------
# Buschmann et al. (2022) nucleon neutrino rates (SM Eqs. S11-S15, S20-S23)

"""
    B22NeutrinoRate(process; superfluidity = nothing, reduction = :nscool, gamma = :neutron)

Core nucleon neutrino emissivities of Buschmann et al. (2022), SM Eqs. S11-S15:
`process` ∈ (`:murca_n`, `:murca_p`, `:nn`, `:np`, `:pp`). Vacuum masses,
the short-range (β) and two-pion (0.838) factors in the prefactors, the
Friman-Maxwell α factors of Eqs. S20-S23 with C = −0.157 and x = m_π±/2p_F, and
the in-medium factor γ⁶ (Eq. S6). Superfluid reduction as
[`ModifiedUrca`](@ref) and [`NucleonBremsstrahlung`](@ref) (`reduction = :nscool`:
NSCool's single-species factors).

    murca_n: 4.64×10¹³ ((p_F,e + p_F,μ)/1.68 fm⁻¹) T₈⁸ α_n γ⁶ R
    murca_p: 4.62×10¹³ (p_F,e/1.68 fm⁻¹) (p_F,e + 3p_F,p − p_F,n)²/(8p_F,e p_F,p) T₈⁸ α_p γ⁶ R Θ(…)
    nn: 9.18×10¹¹ (p_F,n/1.68) T₈⁸ F(x_n) γ⁶ R;  np: 2.16×10¹² (p_F,p/1.68) T₈⁸ α_np γ⁶ R;
    pp: 1.14×10¹² (p_F,p/1.68) T₈⁸ F(x_p) γ⁶ R
    α_n = α_p = 2/(1+4x_n²)² + 2C/(1+4x_n²) + 3C²,
    α_np = F(x_e) + 2/(1+4x_n²)² + 4C/(1+4x_n²) + 6C²   [erg cm⁻³ s⁻¹]
"""
struct B22NeutrinoRate{S} <: AbstractEmissivity
    process::Symbol
    superfluidity::S
    reduction::Symbol
    gamma::Symbol
    function B22NeutrinoRate(process::Symbol, sf::S, reduction::Symbol, gamma::Symbol) where {S}
        process in (:murca_n, :murca_p, :nn, :np, :pp) ||
            throw(ArgumentError("process must be :murca_n, :murca_p, :nn, :np or :pp"))
        reduction in (:nscool, :yakovlev2001) || throw(ArgumentError("reduction must be :nscool or :yakovlev2001"))
        gamma in (:neutron, :species) || throw(ArgumentError("gamma must be :neutron or :species"))
        new{S}(process, sf, reduction, gamma)
    end
end
B22NeutrinoRate(process::Symbol; superfluidity = nothing, reduction::Symbol = :nscool,
                gamma::Symbol = :neutron) = B22NeutrinoRate(process, superfluidity, reduction, gamma)
B22NeutrinoRate(; process::Symbol, kw...) = B22NeutrinoRate(process; kw...)

label(m::B22NeutrinoRate) = "B22NeutrinoRate(" * string(m.process) * ")"
references(::B22NeutrinoRate) =
    ["Buschmann, Dessert, Foster, Long & Safdi, PRL 128, 091102 (2022), Supplementary Material, Eqs. S6, S11-S15, S20-S23"]

const _B22_C = -0.157

function emissivity(m::B22NeutrinoRate, T, z)
    iscore(z) || return zero(T)
    kn, kp, ke, kmu = kF_fm(z, :n), kF_fm(z, :p), kF_fm(z, :e), kF_fm(z, :mu)
    (kn > 0 && kp > 0) || return zero(T)
    T8_8 = (T / 1e8)^8
    xf(k) = AX_MPIC / (2AX_HBARC * k)
    xn = xf(kn)
    q = 1 + 4xn^2
    C = _B22_C
    ns = m.reduction === :nscool
    γ = b22_gamma(z, (m.gamma === :species && m.process === :pp) ? :p : :n)
    if m.process === :murca_n
        α = 2 / q^2 + 2C / q + 3C^2
        Q = 4.64e13 * ((ke + kmu) / 1.68) * T8_8 * α
        R = murca_superfluid_factor(m.superfluidity, :n, T, z, ns)
    elseif m.process === :murca_p
        x = ke + 3kp - kn
        (x > 0 && ke > 0) || return zero(T)
        α = 2 / q^2 + 2C / q + 3C^2
        Q = 4.62e13 * (ke / 1.68) * x^2 / (8 * ke * kp) * T8_8 * α
        R = murca_superfluid_factor(m.superfluidity, :p, T, z, ns)
    elseif m.process === :nn
        Q = 9.18e11 * (kn / 1.68) * T8_8 * ope_F(xn)
        R = brems_superfluid_factor(m.superfluidity, :nn, T, z, ns)
    elseif m.process === :np
        α = (ke > 0 ? ope_F(xf(ke)) : zero(xn)) + 2 / q^2 + 4C / q + 6C^2
        Q = 2.16e12 * (kp / 1.68) * T8_8 * α
        R = brems_superfluid_factor(m.superfluidity, :np, T, z, ns)
    else
        Q = 1.14e12 * (kp / 1.68) * T8_8 * ope_F(xf(kp))
        R = brems_superfluid_factor(m.superfluidity, :pp, T, z, ns)
    end
    return Q * γ^6 * R
end

"""
    B22MediumFactor(inner; power = 2, gamma = :neutron)

Multiplies the emissivity of `inner` by γ^power, γ of Buschmann et al. (2022)
Eq. S6 ([`b22_gamma`](@ref)); with `power = 2` this is their treatment of the
neutrino Cooper-pair emission (SM Eqs. S16-S19). The channel is that of `inner`.
"""
struct B22MediumFactor{M<:AbstractEmissivity} <: AbstractEmissivity
    inner::M
    power::Int
    gamma::Symbol
end
B22MediumFactor(inner::AbstractEmissivity; power::Int = 2, gamma::Symbol = :neutron) =
    B22MediumFactor(inner, power, gamma)
channel(m::B22MediumFactor) = channel(m.inner)
label(m::B22MediumFactor) = label(m.inner) * "×γ^" * string(m.power)
references(m::B22MediumFactor) = vcat(references(m.inner),
    ["Buschmann, Dessert, Foster, Long & Safdi, PRL 128, 091102 (2022), Supplementary Material, Eq. S6"])
emissivity(m::B22MediumFactor, T, z) = emissivity(m.inner, T, z) * b22_gamma(z, :n)^m.power

# ---------------------------------------------------------------------------
# Bundles

"""
    axion_emissivities(couplings; prescription = :thesis, superfluidity = nothing,
                       reduction = :nscool, gamma = :neutron, gap3P2 = :yakovlev2001,
                       np_masses = :vacuum, pairs = (:nn, :np, :pp),
                       electrons = (couplings.Ce != 0), electron_options = (;))

Tuple of axion modules: bremsstrahlung for `pairs`; if `superfluidity` is
given, PBF for n ¹S₀, n ³P₂ and p ¹S₀; if `electrons`, electron–nucleus
bremsstrahlung in the crust ([`AxionElectronBremsstrahlung`](@ref), keywords
`electron_options`, e.g. `(; F = :born)`), included by default whenever C_e ≠ 0.
"""
function axion_emissivities(c::AxionCouplings; prescription::Symbol = :thesis, superfluidity = nothing,
                            reduction::Symbol = :nscool, gamma::Symbol = :neutron,
                            gap3P2::Symbol = :yakovlev2001, np_masses::Symbol = :vacuum,
                            pairs = (:nn, :np, :pp), electrons::Bool = (c.Ce != 0),
                            electron_options = (;))
    Q = Tuple(AxionBremsstrahlung(p, c; prescription, superfluidity, reduction, gamma, np_masses) for p in pairs)
    if superfluidity !== nothing
        Q = (Q..., (AxionPBF(ch, c, superfluidity; prescription, gap3P2, gamma) for ch in (:n1S0, :n3P2, :p1S0))...)
    end
    electrons && (Q = (Q..., AxionElectronBremsstrahlung(c; electron_options...)))
    return Q
end

register!(:emissivity, "axion_bremsstrahlung", AxionBremsstrahlung)
register!(:emissivity, "axion_pbf", AxionPBF)
register!(:emissivity, "b22_neutrino", B22NeutrinoRate)
