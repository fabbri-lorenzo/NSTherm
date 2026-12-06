# Nucleon superfluidity: gap models, temperature dependence of the gap, and
# the control (reduction) functions used by the heat-capacity, emissivity and
# conductivity modules.
#
# Sources:
#   gap shapes            thesis Eq. 2.34 and Table 2.2; Kaminker, Haensel &
#                         Yakovlev, A&A 373, L17 (2001) form with the parameter
#                         sets of Ho et al., PRC 91, 015806 (2015), Table II; tabulated
#   v(τ)                  Yakovlev et al., Phys. Rep. 354, 1 (2001), Eq. 188
#   heat capacity         Levenfish & Yakovlev (1994), as given by Yakovlev,
#                         Levenfish & Shibanov, Phys. Usp. 42, 737 (1999), Eq. 18
#                         (sign of (0.2846v)² as corrected in the review footnote 1);
#                         checked against the defining integral in the tests
#   direct Urca           Yakovlev et al. (2001), Eqs. 199, 204
#   modified Urca         Yakovlev et al. (2001), Eqs. 211-216; Gusakov (2002)
#   bremsstrahlung        Yakovlev et al. (2001), Eqs. 220-222, 228-229; Gusakov (2002), Eqs. 54, 60
#   Cooper pairing        Yakovlev et al. (2001), Eqs. 236-241; Leinson, PRC 81, 025501 (2010)
#   spin-wave decay       Leinson (spin waves in the ³P₂ superfluid), Eq. 33
#   neutron conduction    Baiko, Haensel & Yakovlev, A&A 374, 151 (2001), Eqs. 45-51
#   lepton conduction     Shternin & Yakovlev, PRD 75, 103004 (2007), Eqs. 61, 88, 92

# ---------------------------------------------------------------------------
# Gap models: critical temperature [K] as a function of the Fermi wavenumber
# k_F [fm⁻¹] of the paired species.

abstract type AbstractGap end

"""
    critical_temperature(gap, kF) -> Tc [K]

Critical temperature of a gap model at Fermi wavenumber `kF` [fm⁻¹].
"""
function critical_temperature end

"""No pairing (Tc = 0)."""
struct NoGap <: AbstractGap end
critical_temperature(::NoGap, kF) = zero(kF)

"""
    GaussianGap(Tcmax, kF0, dkF, r = 0)

Modified Gaussian critical temperature (thesis Eq. 2.34):

    Tc(k_F) = Tcmax exp(−u² − r u⁴),  u = (k_F − kF0)/dkF   [K, fm⁻¹].

Presets of thesis Table 2.2 are in [`GAP_PRESETS`](@ref).
"""
struct GaussianGap{T} <: AbstractGap
    Tcmax::T
    kF0::T
    dkF::T
    r::T
end
GaussianGap(Tcmax, kF0, dkF, r = 0.0) = GaussianGap(promote(Tcmax, kF0, dkF, r)...)
function critical_temperature(g::GaussianGap, kF)
    u = (kF - g.kF0) / g.dkF
    return g.Tcmax * exp(-u^2 - g.r * u^4)
end

"""
    KaminkerGap(T0, k1, k2, k3, k4)

Phenomenological shape of Kaminker, Haensel & Yakovlev (2001), used for many
microscopic models by Ho et al. (2015):

    Tc(k) = T0 (k−k1)²/((k−k1)² + k2) · (k−k3)²/((k−k3)² + k4)   for k1 < k < k3,

zero otherwise (k in fm⁻¹, T0 in K). The parameter sets of Ho et al. (2015),
Table II, are available through [`ho15_gap`](@ref).
"""
struct KaminkerGap{T} <: AbstractGap
    T0::T
    k1::T
    k2::T
    k3::T
    k4::T
end
KaminkerGap(T0, k1, k2, k3, k4) = KaminkerGap(promote(T0, k1, k2, k3, k4)...)
function critical_temperature(g::KaminkerGap, k)
    (g.k1 < k < g.k3) || return zero(k) * g.T0
    a, b = (k - g.k1)^2, (k - g.k3)^2
    return g.T0 * a / (a + g.k2) * b / (b + g.k4)
end

const MEV_PER_K_INV = 1.160451812e10       # 1 MeV / k_B in K

# Ho, Elshamouty, Heinke & Potekhin, PRC 91, 015806 (2015), Table II:
# (Δ0 [MeV], k0 [fm⁻¹], k1 [fm⁻²], k2 [fm⁻¹], k3 [fm⁻²]) of their Eq. 2,
# Δ(k) = Δ0 (k−k0)²/((k−k0)² + k1) · (k−k2)²/((k−k2)² + k3), k0 < k < k2.
const _HO15_TABLE = Dict(
    # neutron singlet
    (:ns, :AWP2) => (28.0, 0.20, 1.5, 1.7, 2.5),
    (:ns, :AWP3) => (50.0, 0.20, 2.0, 1.4, 2.0),
    (:ns, :CCDK) => (127.0, 0.18, 4.5, 1.08, 1.1),
    (:ns, :CLS) => (2.2, 0.18, 0.06, 1.3, 0.03),
    (:ns, :GIPSF) => (8.8, 0.18, 0.1, 1.2, 0.6),
    (:ns, :MSH) => (2.45, 0.18, 0.05, 1.4, 0.1),
    (:ns, :SCLBL) => (4.1, 0.35, 1.7, 1.67, 0.06),
    (:ns, :SFB) => (45.0, 0.10, 4.5, 1.55, 2.5),
    (:ns, :WAP) => (69.0, 0.15, 3.0, 1.4, 3.0),
    # proton singlet
    (:ps, :AO) => (14.0, 0.15, 0.22, 1.05, 3.8),
    (:ps, :BCLL) => (1.69, 0.05, 0.07, 1.05, 0.16),
    (:ps, :BS) => (17.0, 0.0, 2.9, 0.8, 0.08),
    (:ps, :CCDK) => (102.0, 0.0, 9.0, 1.3, 1.5),
    (:ps, :CCYms) => (35.0, 0.0, 5.0, 1.1, 0.5),
    (:ps, :CCYps) => (34.0, 0.0, 5.0, 0.95, 0.3),
    (:ps, :EEHO) => (4.5, 0.0, 0.57, 1.2, 0.35),
    (:ps, :EEHOr) => (61.0, 0.0, 6.0, 1.1, 0.6),
    (:ps, :T) => (48.0, 0.15, 2.1, 1.2, 2.8),
    # neutron triplet
    (:nt, :AO) => (4.0, 1.2, 0.45, 3.3, 5.0),
    (:nt, :BEEHS) => (0.45, 1.0, 0.40, 3.2, 0.25),
    (:nt, :EEHO) => (0.48, 1.28, 0.1, 2.37, 0.02),
    (:nt, :EEHOr) => (0.23, 1.2, 0.026, 1.6, 0.0080),
    (:nt, :SYHHP) => (1.0, 2.08, 0.04, 2.7, 0.013),
    (:nt, :T) => (1.2, 1.55, 0.05, 2.35, 0.07),
    (:nt, :TTav) => (3.0, 1.1, 0.60, 2.92, 3.0),
    (:nt, :TToa) => (2.1, 1.1, 0.60, 3.2, 2.4))

"""
    ho15_gap(channel, model) -> KaminkerGap

Gap model of Ho, Elshamouty, Heinke & Potekhin, PRC 91, 015806 (2015),
Table II. `channel` is `:ns` (neutron ¹S₀), `:ps` (proton ¹S₀) or `:nt`
(neutron ³P₂); `model` is the label of the table:

- `:ns`: `:AWP2`, `:AWP3`, `:CCDK`, `:CLS`, `:GIPSF`, `:MSH`, `:SCLBL`, `:SFB`, `:WAP`
- `:ps`: `:AO`, `:BCLL`, `:BS`, `:CCDK`, `:CCYms`, `:CCYps`, `:EEHO`, `:EEHOr`, `:T`
- `:nt`: `:AO`, `:BEEHS`, `:EEHO`, `:EEHOr`, `:SYHHP`, `:T`, `:TTav`, `:TToa`

The table gives the zero-temperature gap Δ(k_F) of their Eq. 2; it is turned
into T_c with their Eq. 1: k_B T_c = 0.5669 Δ (singlet) and 0.1187 Δ
(triplet). The fits stand in for the microscopic calculations they are named
after; compared with NSCool's own tables (Code/tc.f) see the tests.
"""
function ho15_gap(channel::Symbol, model::Symbol)
    key = (channel, model)
    haskey(_HO15_TABLE, key) || throw(ArgumentError("no Ho et al. (2015) gap $(model) for channel $(channel); " *
        "channels :ns, :ps, :nt; models " * join(sort([string(k[2]) for k in keys(_HO15_TABLE) if k[1] == channel]), ", ")))
    Δ0, k0, k1, k2, k3 = _HO15_TABLE[key]
    f = channel === :nt ? 0.1187 : 0.5669
    return KaminkerGap(f * Δ0 * MEV_PER_K_INV, k0, k1, k2, k3)
end

"""
    TabulatedGap(kF, Tc)

Critical temperature interpolated linearly in a table of (k_F [fm⁻¹], Tc [K])
(increasing k_F); zero outside the table.
"""
struct TabulatedGap <: AbstractGap
    kF::Vector{Float64}
    Tc::Vector{Float64}
    function TabulatedGap(kF::AbstractVector, Tc::AbstractVector)
        length(kF) == length(Tc) >= 2 || throw(ArgumentError("need ≥ 2 points of equal length"))
        issorted(kF) || throw(ArgumentError("kF must be increasing"))
        new(collect(Float64, kF), collect(Float64, Tc))
    end
end
function critical_temperature(g::TabulatedGap, k)
    kv = ForwardDiff.value(k)
    (g.kF[1] <= kv <= g.kF[end]) || return zero(k)
    i = clamp(searchsortedlast(g.kF, kv), 1, length(g.kF) - 1)
    w = (k - g.kF[i]) / (g.kF[i+1] - g.kF[i])
    return (1 - w) * g.Tc[i] + w * g.Tc[i+1]
end

"""
    GAP_PRESETS

Gap models of thesis Table 2.2 (Eq. 2.34): proton ¹S₀ `:AO`, `:CCDK`;
neutron ³P₂ (m_J = 0) `:a`, `:b`, `:c`, `:a2`.
"""
const GAP_PRESETS = Dict(
    :AO => GaussianGap(2.35e9, 0.49, 0.31, 0.0),
    :CCDK => GaussianGap(6.6e9, 0.66, 0.46, 0.69),
    :a => GaussianGap(1e9, 1.8, 0.5, 0.0),
    :b => GaussianGap(3e9, 2.0, 0.5, 0.0),
    :c => GaussianGap(1e10, 2.5, 0.7, 0.0),
    :a2 => GaussianGap(5.5e9, 2.3, 0.9, 0.0))

"""
    Superfluidity(; n1S0 = NoGap(), n3P2 = NoGap(), p1S0 = NoGap(), n3P2_type = :B)

Nucleon pairing model: gap models for singlet neutrons (inner crust and outer
core), triplet neutrons (core) and singlet protons (core). Gap models are
`GaussianGap`, `KaminkerGap`, `TabulatedGap`, `NoGap`, or a preset symbol
(`:AO`, `:CCDK`, `:a`, `:b`, `:c`, `:a2`). `n3P2_type` is `:B` (m_J = 0) or `:C`
(|m_J| = 2). At each point the neutron pairing with the larger Tc is used.
"""
struct Superfluidity{A<:AbstractGap,B<:AbstractGap,C<:AbstractGap}
    n1S0::A
    n3P2::B
    p1S0::C
    n3P2_type::Symbol
    function Superfluidity(n1S0::A, n3P2::B, p1S0::C, n3P2_type::Symbol) where {A,B,C}
        n3P2_type in (:B, :C) || throw(ArgumentError("n3P2_type must be :B or :C"))
        new{A,B,C}(n1S0, n3P2, p1S0, n3P2_type)
    end
end
_gap(g::AbstractGap) = g
_gap(s::Symbol) = haskey(GAP_PRESETS, s) ? GAP_PRESETS[s] : throw(ArgumentError("unknown gap preset $s"))
Superfluidity(; n1S0 = NoGap(), n3P2 = NoGap(), p1S0 = NoGap(), n3P2_type::Symbol = :B) =
    Superfluidity(_gap(n1S0), _gap(n3P2), _gap(p1S0), n3P2_type)

numtype(g::AbstractGap) = promote_type(Float64, (numtype(getfield(g, f)) for f in fieldnames(typeof(g)))...)
numtype(::TabulatedGap) = Float64
numtype(s::Superfluidity) = promote_type(numtype(s.n1S0), numtype(s.n3P2), numtype(s.p1S0))

"""
    neutron_pairing(sf, kn) -> (Tc, type)

Critical temperature and type (`:A`, `:B`, `:C`) of neutron pairing at Fermi
wavenumber `kn` [fm⁻¹]: the singlet or triplet channel with the larger Tc.
"""
function neutron_pairing(sf::Superfluidity, kn)
    T1 = critical_temperature(sf.n1S0, kn)
    T3 = critical_temperature(sf.n3P2, kn)
    return T1 >= T3 ? (T1, :A) : (T3, sf.n3P2_type)
end

"""
    gap_v(τ, type) -> v

Dimensionless gap v = Δ(T)/(k_B T) as a function of τ = T/Tc (Yakovlev et al.
2001, Eq. 188; for type B the minimum, for C the maximum of the gap over the
Fermi surface). Zero for τ ≥ 1.
"""
function gap_v(tau, type::Symbol)
    (0 < tau < 1) || return zero(tau)
    if type === :A
        return sqrt(1 - tau) * (1.456 - 0.157 / sqrt(tau) + 1.764 / tau)
    elseif type === :B
        return sqrt(1 - tau) * (0.7893 + 1.188 / tau)
    else
        return sqrt(1 - tau^4) / tau * (2.030 - 0.4903tau^4 + 0.1727tau^8)
    end
end

"""
    pairing_state(sf, T, z) -> (; vn, ntype, Tcn, vp, Tcp)

Gap parameters of neutrons and protons in cell `z` at local temperature `T`
(v = 0 for normal particles).
"""
function pairing_state(sf::Superfluidity, T, z)
    kn, kp = kF_fm(z, :n), kF_fm(z, :p)
    Tcn, ntype = kn > 0 ? neutron_pairing(sf, kn) : (zero(kn), :A)
    Tcp = kp > 0 && iscore(z) ? critical_temperature(sf.p1S0, kp) : zero(kp)
    # v is capped at 100 (all reduction factors are then < 10⁻³⁰; the cap avoids
    # 0/0 in ratios of underflowing factors)
    vn = Tcn > 0 ? min(gap_v(T / Tcn, ntype), 100.0) : zero(T)
    vp = Tcp > 0 ? min(gap_v(T / Tcp, :A), 100.0) : zero(T)
    return (; vn, ntype, Tcn, vp, Tcp)
end

# ---------------------------------------------------------------------------
# Heat capacity (Levenfish & Yakovlev 1994; Yakovlev et al. 1999, Eq. 18)

"""
    cv_reduction(v, type) -> R_C

Superfluid reduction of the heat capacity of nucleons for pairing `type`
(`:A`, `:B`, `:C`), valid for T < Tc (R → 2.426 for A and 2.188 for B, C at
T → Tc⁻; 1 above Tc is up to the caller).
"""
function cv_reduction(v, type::Symbol)
    if type === :A
        return (0.4186 + sqrt(1.007^2 + (0.5010v)^2))^2.5 * exp(1.456 - sqrt(1.456^2 + v^2))
    elseif type === :B
        return (0.6893 + sqrt(0.790^2 + (0.2824v)^2))^2 * exp(1.934 - sqrt(1.934^2 + v^2))
    else
        return (2.188 - (9.537e-5v)^2 + (0.1491v)^4) /
               (1 + (0.2846v)^2 + (0.01335v)^4 + (0.1815v)^6)
    end
end

# ---------------------------------------------------------------------------
# Direct Urca (Yakovlev et al. 2001, Eqs. 199, 204)

function durca_reduction(v, type::Symbol)
    if type === :A
        return (0.2312 + sqrt(0.7688^2 + (0.1438v)^2))^5.5 * exp(3.427 - sqrt(3.427^2 + v^2))
    elseif type === :B
        return (0.2546 + sqrt(0.7454^2 + (0.1284v)^2))^5 * exp(2.701 - sqrt(2.701^2 + v^2))
    else
        return (0.5 + (0.09226v)^2) / (1 + (0.1821v)^2 + (0.16736v)^4) +
               exp(1 - sqrt(1 + (0.4129v)^2)) / 2
    end
end
"""Combined direct-Urca reduction by neutron (`ntype`) and proton (A) pairing, Eq. 204 (min rule)."""
durca_reduction(vn, ntype::Symbol, vp) = min(durca_reduction(vn, ntype), durca_reduction(vp, :A))

# ---------------------------------------------------------------------------
# Modified Urca, single species (Yakovlev et al. 2001, Eqs. 211-216)

# neutron branch reduced by proton singlet pairing (= proton branch by neutron singlet)
function murca_Rn_pA(v)
    a = 0.1477 + sqrt(0.8523^2 + (0.1175v)^2)
    b = 0.1477 + sqrt(0.8523^2 + (0.1297v)^2)
    return (a^7.5 + b^5.5) / 2 * exp(3.4370 - sqrt(3.4370^2 + v^2))
end
# proton branch reduced by proton singlet pairing (= neutron branch by neutron singlet)
murca_Rp_pA(v) = (0.2414 + sqrt(0.7586^2 + (0.1318v)^2))^7 * exp(5.339 - sqrt(5.339^2 + (2v)^2))
# proton branch reduced by neutron triplet B pairing
function murca_Rp_nB(v)
    a = 0.1612 + sqrt(0.8388^2 + (0.1117v)^2)
    b = 0.1612 + sqrt(0.8388^2 + (0.1274v)^2)
    return (a^7 + b^5) / 2 * exp(2.398 - sqrt(2.398^2 + v^2))
end

# ---------------------------------------------------------------------------
# Nucleon-nucleon bremsstrahlung (Yakovlev et al. 2001, Eqs. 220-222;
# `nscool = true`: NSCool's transcription with (4v)², (9v)² and (4v)² in place of
# (2v)², (3v)² and 4v²)

function brems_Rnp_pA(v; nscool::Bool = false)
    a = 0.9982 + sqrt(0.0018^2 + (0.3815v)^2)
    b = 0.3949 + sqrt(0.6051^2 + (0.2666v)^2)
    w = nscool ? (4v)^2 : 4v^2
    return (a * exp(1.306 - sqrt(1.306^2 + v^2)) + 1.732 * b^7 * exp(3.303 - sqrt(3.303^2 + w))) / 2.732
end
function brems_Rpp_pA(v; nscool::Bool = false)
    c = 0.1747 + sqrt(0.8253^2 + (0.07933v)^2)
    d = 0.7333 + sqrt(0.2667^2 + (0.1678v)^2)
    w1, w2 = nscool ? ((4v)^2, (9v)^2) : ((2v)^2, (3v)^2)
    return (c^2 * exp(4.228 - sqrt(4.228^2 + w1)) + d^7.5 * exp(7.762 - sqrt(7.762^2 + w2))) / 2
end
# nn bremsstrahlung by neutron triplet C pairing (Gusakov 2002, Eq. 60)
brems_Rnn_nC(v) = exp(-0.442995v^2 / (1 + 0.250953v^2 + 7.09171e-3 * v^4)^0.410517)

# ---------------------------------------------------------------------------
# Cooper pairing (Yakovlev et al. 2001, Eq. 241)

function pbf_F(v, type::Symbol)
    if type === :A
        return (0.602v^2 + 0.5942v^4 + 0.288v^6) * sqrt(0.5547 + sqrt(0.4453^2 + 0.0113v^2)) *
               exp(-sqrt(4v^2 + 2.245^2) + 2.245)
    elseif type === :B
        return (1.204v^2 + 3.733v^4 + 0.3191v^6) / (1 + 0.3511v^2) *
               (0.7591 + sqrt(0.2409^2 + 0.3145v^2))^2 * exp(-sqrt(4v^2 + 0.4616^2) + 0.4616)
    else
        return (0.4013v^2 - 0.043v^4 + 0.002172v^6) /
               (1 - 0.2018v^2 + 0.02601v^4 - 0.001477v^6 + 0.0000434v^8)
    end
end

# ---------------------------------------------------------------------------
# Neutron conduction (Baiko, Haensel & Yakovlev 2001, Eqs. 45-48, 51); y = gap parameter

function baiko_Rn(y)
    Rn1 = 2 / 3 * (0.9468 + sqrt(0.0532^2 + 0.5346y^2))^3 * exp(0.377 - sqrt(0.377^2 + 4y^2)) +
          (1 + 1.351y^2)^2 * exp(0.169 - sqrt(0.169^2 + 9y^2)) / 3
    Rn2 = (0.6242 + sqrt(0.3758^2 + 0.07198y^2))^3 * exp(3.6724 - sqrt(3.6724^2 + 4y^2)) / 2 +
          (1 + 0.01211y^2)^9 * exp(7.5351 - sqrt(7.5351^2 + 9y^2)) / 2
    return Rn1, Rn2
end
function baiko_Rp(yn, yp)
    if yp == 0
        Rp1 = (0.4459 + sqrt(0.5541^2 + 0.03016yn^2))^2 * exp(2.1178 - sqrt(2.1178^2 + yn^2))
        Rp2 = (0.801 + sqrt(0.199^2 + 0.04645yn^2))^2 * exp(2.3569 - sqrt(2.3569^2 + yn^2))
        return Rp1, Rp2
    elseif yn == 0
        Rp1 = (0.3695 + sqrt(0.6305^2 + 0.01064yp^2)) * exp(2.4451 - sqrt(2.4451^2 + yp^2)) / 2 +
              (1 + 0.1917yp^2)^1.4 * exp(4.6627 - sqrt(4.6627^2 + 4yp^2)) / 2
        Rp2 = 0.0436 * (sqrt(4.345^2 + 19.55yp^2) - 3.345) * exp(2.0247 - sqrt(2.0247^2 + yp^2)) +
              0.0654 * exp(8.992 - sqrt(8.992^2 + 1.5yp^2)) + 0.891 * exp(9.627 - sqrt(9.627^2 + 9yp^2))
        return Rp1, Rp2
    end
    ym, yM = min(yn, yp), max(yn, yp)
    u(y, c) = sqrt(y^2 + c^2) - c
    a, b = 1.485, 1.761
    up, um, un, upp = u(yM, a), u(ym, a), u(yn, a), u(yp, a)
    Rp1 = exp(-up - um) * (0.7751 + 0.4823un + 0.1124upp + 0.04991un^2 + 0.08513un * upp +
                           0.01284un^2 * upp) +
          exp(-2up) * (0.2249 + 0.3539up - 0.2189um - 0.6069un * um + 0.7362upp * up)
    up, um, un, upp = u(yM, b), u(ym, b), u(yn, b), u(yp, b)
    Rp2 = exp(-up - um) * (1.1032 + 0.8645un + 0.2042upp + 0.07937un^2 + 0.1451un * upp +
                           0.01333un^2 * upp) +
          exp(-2up) * (-0.1032 - 0.2340up + 0.06152un * up + 0.7533un * um - 1.007upp * up)
    return Rp1, Rp2
end
baiko_RC(y) = (0.647 + sqrt(0.353^2 + 0.109y^2))^1.5 * exp(1.39 - sqrt(1.39^2 + y^2))

# ---------------------------------------------------------------------------
# Lepton conduction with superconducting protons (Shternin & Yakovlev 2007)

# total transverse collision frequency, Eq. 88
function sy07_Rperp_tot(y, r)
    p1 = 0.48 - 0.17r
    p3 = ((1 - p1) * 45 * ZETA3 / (4π^2 * r))^2
    return p1 * exp(-0.14y^2) + (1 - p1) / sqrt(1 + p3 * y^2)
end
# mixed (ν') frequencies, Eq. 61
sy07_Rmix(y, r) = cbrt(r + 1) / ((r + 1)^2 - 0.757y + (0.50651y)^2)^(1 / 6)
# longitudinal lepton-proton collisions, Eq. 92 with the correction noted in
# footnote f of Table 2 of the review (power 2 removed at its first occurrence
# in the third and fourth lines)
sy07_Rpar_p(y) = (1 + (26.33y^2 + 0.376y^4) * exp(-sqrt(3.675^2 + y^2)) +
                  0.742 * (exp(1.673 - sqrt(1.673^2 + y^2)) - 1)) * exp(1.361 - sqrt(1.361^2 + y^2))

# ---------------------------------------------------------------------------
# Spin-wave decay in the triplet (m_J = 0) neutron superfluid (Leinson)

function spin_wave_F(y)
    Ω = (0.2172 - 0.0059y + 0.0114y^2 + 0.0026y^3) / (1 + 0.0534y + 0.0710y^2 + 0.0175y^3)
    Λ = (1.1038y + 0.2589y^2 + 0.1063y^3) / (1 + 0.5653y + 0.2094y^2 + 0.0780y^3)
    x = 2y * Ω
    return y^7 * Λ * Ω^7 / expm1(x)
end
