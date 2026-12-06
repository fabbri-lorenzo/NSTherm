# Envelope models: relation between the temperature T_b at the envelope
# bottom (local frame) and the surface temperature T_s (local frame).
#
# The surface luminosity is L_s = 4π σ R² T_s⁴; the solver uses its redshifted
# value e^{2Φ(R)} L_s as the outer boundary flux.

"""
    surface_luminosity(env, Tb, grid) -> redshifted L [erg/s]

Redshifted photon luminosity e^{2Φ(R)} 4πσR²T_s⁴ for envelope-bottom
temperature `Tb` (local).
"""
function surface_luminosity(env::AbstractEnvelope, Tb, g)
    Ts = surface_temperature(env, Tb, g.gs)
    return 4π * Const.sigmaSB * g.R^2 * Ts^4 * g.ephi_R^2
end

"""
    Blackbody()

T_s = T_b: the outer boundary radiates as a black body at its own
temperature. For tests and toy models.
"""
struct Blackbody <: AbstractEnvelope end
surface_temperature(::Blackbody, Tb, gs) = Tb

"""
    Insulating()

No energy leaves the outer boundary (L = 0). For tests.
"""
struct Insulating <: AbstractEnvelope end
surface_temperature(::Insulating, Tb, gs) = zero(Tb)
surface_luminosity(::Insulating, Tb, g) = zero(Tb)

"""
    PowerLawEnvelope(; Ts0, Tb0 = 1e8, alpha = 0.5)

T_s = Ts0 (T_b/Tb0)^α. For tests and toy models.
"""
Base.@kwdef struct PowerLawEnvelope{T} <: AbstractEnvelope
    Ts0::T
    Tb0::Float64 = 1e8
    alpha::Float64 = 0.5
end
surface_temperature(e::PowerLawEnvelope, Tb, gs) = e.Ts0 * (Tb / e.Tb0)^e.alpha

"""
    IronEnvelopeGPE83()

Iron envelope of Gudmundsson, Pethick & Epstein (1983), with T_b defined at
ρ_b = 10¹⁰ g cm⁻³:

    T_b = 1.288 × 10⁸ K (T_s6⁴ / g_s14)^0.455,

inverted for T_s (T_s6 = T_s/10⁶ K, g_s14 = g_s/10¹⁴ cm s⁻²).
"""
struct IronEnvelopeGPE83 <: AbstractEnvelope end
function surface_temperature(::IronEnvelopeGPE83, Tb, gs)
    Ts6_4 = (gs / 1e14) * (Tb / 1.288e8)^(1 / 0.455)
    return 1e6 * sqrt(sqrt(Ts6_4))
end
envelope_density(::IronEnvelopeGPE83) = 1e10
references(::IronEnvelopeGPE83) =
    ["Gudmundsson, Pethick & Epstein, ApJ 272, 286 (1983)"]

"""
    PCY97Envelope(; eta = 0.0)

Envelope of iron with an outer layer of light (accreted) elements, Potekhin,
Chabrier & Yakovlev (1997), with T_b defined at ρ_b = 10¹⁰ g cm⁻³, as written in
the doctoral thesis in the project (Eqs. 2.46–2.49):

    T_* = (7 T_b9 g_14^{1/2})^{1/2},   ζ = T_b9 − T_*/10³
    T_s6,Fe⁴ = g_14 [(7ζ)^{2.25} + (ζ/3)^{1.25}]
    T_s6,a⁴  = g_14 (18.1 T_b9)^{2.42}
    T_s6⁴ = (a T_s6,Fe⁴ + T_s6,a⁴)/(a + 1),  a = [1.2 + (5.3×10⁻⁶/η)^{0.38}] T_b9^{5/3}

`eta` is η = g_14² ΔM/M, with ΔM the mass of light elements (no hidden factors;
NSCool's input file uses a rescaled value). η = 0 gives the pure-iron fit.
Fitted for 4.7 ≲ log₁₀ T_s ≲ 6.5.
"""
Base.@kwdef struct PCY97Envelope{T} <: AbstractEnvelope
    eta::T = 0.0
end
envelope_density(::PCY97Envelope) = 1e10
references(::PCY97Envelope) =
    ["Potekhin, Chabrier & Yakovlev, A&A 323, 415 (1997)"]

function surface_temperature(e::PCY97Envelope, Tb, gs)
    g14 = gs / 1e14
    Tb9 = Tb / 1e9
    Tstar = sqrt(7 * Tb9 * sqrt(g14))
    zeta = max(Tb9 - Tstar / 1e3, zero(Tb9))
    TFe4 = g14 * ((7zeta)^2.25 + (zeta / 3)^1.25)
    if e.eta <= 0
        return 1e6 * sqrt(sqrt(TFe4))
    end
    Ta4 = g14 * (18.1 * Tb9)^2.42
    a = (1.2 + (5.3e-6 / e.eta)^0.38) * Tb9^(5 / 3)
    return 1e6 * sqrt(sqrt((a * TFe4 + Ta4) / (a + 1)))
end

# ---------------------------------------------------------------------------
# Beznogov, Potekhin & Yakovlev, MNRAS 459, 1569 (2016), Appendix A

const _BPY16_PARAMS = Dict(
    (:HHe, 8) => (3.150, 1.546, 0.3225, 1.132, 1.621, 1.083, 7.734, 1.894, 2.335e5, 7.071, 5.202, 10.01, 2.007, 0.4703),
    (:HeC, 8) => (5.161, 0.03319, 1.654, 3.614, 0.02933, 1.652, 1.061e5, 1.646, 3.707, 4.011, 1.153),
    (:HeC, 9) => (5.296, 0.07402, 1.691, 3.774, 0.08210, 1.712, 1.057e5, 1.915, 3.679, 3.878, 1.110),
    (:HeC, 10) => (5.386, 0.1027, 1.719, 3.872, 0.1344, 1.759, 1.056e5, 1.881, 3.680, 3.857, 1.102),
    (:CFe, 8) => (0.2420, 0.4844, 38.35, 0.8680, 5.184, 1.651, -0.04390, 0.001929, 3.462e4, 2.728, 4.120, 2.161, 2.065, 0.008442),
    (:CFe, 9) => (0.1929, 0.4239, 48.72, 1.423, 5.218, 1.652, 0.001037, 0.004236, 3.605e4, 2.119, 4.014, 1.943, 1.788, 0.01758),
    (:CFe, 10) => (0.1686, 0.3967, 55.94, 1.992, 5.208, 1.651, 0.03235, 0.005417, 3.652e4, 1.691, 3.930, 2.021, 1.848, 0.02567))

"""
    BPY16Envelope(; mixture = :CFe, rho_star = 1e8, rho_b = 1e10)

Heat-blanketing envelope made of a binary ion mixture with diffusive
transition between the light and the heavy element (Beznogov, Potekhin &
Yakovlev 2016, Eqs. A1-A4, Tables A1-A3): `mixture` `:HHe` (only
ρ_b = 10⁸ g cm⁻³), `:HeC` or `:CFe` (ρ_b = 10⁸, 10⁹, 10¹⁰ g cm⁻³). `rho_star`
[g cm⁻³] is the density where the light-element fraction drops to ½ (it
measures the mass of light elements; they recommend ρ* ≲ 10⁸ g cm⁻³ for He).
The fit gives T_b(T_s, ρ*), T_b = 10⁷ K {f₄ + (f₁ − f₄)[1 + (ρ*/f₂)^{f₃}]^{f₅}}
with Y = (T_s/10⁶ K)(g_s0/g_s)^{1/4}, g_s0 = 2.4271×10¹⁴ cm s⁻²; it is inverted
numerically for T_s(T_b) (bisection in ln Y, then one Newton step so that
derivatives with respect to T_b are exact). Fit errors ≤ 1.7 %.
"""
struct BPY16Envelope{T} <: AbstractEnvelope
    mixture::Symbol
    rho_star::T
    rho_b::Float64
    function BPY16Envelope(mixture::Symbol, rho_star::T, rho_b::Real) where {T}
        haskey(_BPY16_PARAMS, (mixture, round(Int, log10(rho_b)))) && isapprox(log10(rho_b), round(log10(rho_b))) ||
            throw(ArgumentError("BPY16 fits exist for :HHe (ρ_b = 1e8) and :HeC, :CFe (ρ_b = 1e8, 1e9, 1e10)"))
        new{T}(mixture, rho_star, Float64(rho_b))
    end
end
BPY16Envelope(; mixture::Symbol = :CFe, rho_star = 1e8, rho_b = 1e10) = BPY16Envelope(mixture, rho_star, rho_b)
envelope_density(e::BPY16Envelope) = e.rho_b
references(::BPY16Envelope) = ["Beznogov, Potekhin & Yakovlev, MNRAS 459, 1569 (2016), Appendix A"]

function bpy16_Tb(e::BPY16Envelope, Y)
    p = _BPY16_PARAMS[(e.mixture, round(Int, log10(e.rho_b)))]
    L = log10(Y)
    if e.mixture === :HHe
        f1 = p[1] * Y^p[2] * sqrt(1 + p[3] * Y^p[4])
        f4 = p[5] * Y^p[6] * sqrt(1 + p[7] * Y^p[8])
        f2 = p[9] * Y^p[10] / (1 - p[11] * Y + p[12] * Y^2)^2
        f3 = p[13] * Y^(-p[14]); f5 = -0.3
    elseif e.mixture === :HeC
        f1 = p[1] * Y^(p[2] * L + p[3])
        f4 = p[4] * Y^(p[5] * L + p[6])
        f2 = p[7] * Y^(p[8] * L^2 + p[9])
        f3 = p[10] * sqrt(Y / (Y^2 + p[11]^2)); f5 = -0.2
    else
        f1 = p[1] * Y^(-p[2]) * (p[3] * Y^2 + p[4] * Y^4 - 1)
        f4 = p[5] * Y^p[6] * (1 + p[7] * Y^2 - p[8] * Y^4)
        f2 = p[9] * Y^(p[11] - p[10] * L^2)
        f3 = p[12] * sqrt(1 / (Y^2 + p[13]^2)) * (1 - p[14] * Y^2); f5 = -0.4
    end
    return 1e7 * (f4 + (f1 - f4) * (1 + (e.rho_star / f2)^f3)^f5)
end

# ln T_b as a function of ln Y; outside 0.25 ≤ Y ≤ 3.5 (where all fits are
# positive and monotonic) continued linearly with the slope at the edge
const _BPY16_LY = (log(0.25), log(3.5))
function _bpy16_lnTb(e::BPY16Envelope, lY)
    G(x) = log(bpy16_Tb(e, exp(x)))
    lc = clamp(lY, _BPY16_LY...)
    lc == lY && return G(lY)
    return G(lc) + ForwardDiff.derivative(G, lc) * (lY - lc)
end

function surface_temperature(e::BPY16Envelope, Tb, gs)
    F(lY) = ForwardDiff.value(_bpy16_lnTb(e, lY))
    target = log(ForwardDiff.value(Tb))
    lo, hi = log(1e-3), log(1e3)
    for _ in 1:100
        mid = (lo + hi) / 2
        F(mid) < target ? (lo = mid) : (hi = mid)
    end
    lY0 = (lo + hi) / 2
    G(x) = _bpy16_lnTb(e, x)
    lY = lY0 - (G(lY0) - log(Tb)) / ForwardDiff.derivative(G, lY0)
    return 1e6 * exp(lY) * (gs / 2.4271e14)^0.25
end

register!(:envelope, "pcy97", PCY97Envelope)
register!(:envelope, "bpy16", BPY16Envelope)
register!(:envelope, "blackbody", (; kw...) -> Blackbody())
register!(:envelope, "insulating", (; kw...) -> Insulating())
register!(:envelope, "power_law", PowerLawEnvelope)
register!(:envelope, "iron_gpe83", (; kw...) -> IronEnvelopeGPE83())
