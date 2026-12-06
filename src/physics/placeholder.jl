# Placeholder physics: power laws in temperature and density.
#
# These modules are for testing the solver and for toy models. They are not
# physical microphysics. Form: X = X0 (n_b / n_ref)^beta (T / T_ref)^alpha.

const _NREF = Const.n0
const _TREF = 1e9

"""
    PowerLawHeatCapacity(; C0, alpha = 1.0, beta = 0.0)

C_V = C0 (n_b/n₀)^β (T/10⁹ K)^α  [erg cm⁻³ K⁻¹]. Placeholder physics.
"""
Base.@kwdef struct PowerLawHeatCapacity{T} <: AbstractHeatCapacity
    C0::T
    alpha::Float64 = 1.0
    beta::Float64 = 0.0
end
heat_capacity(m::PowerLawHeatCapacity, T, z) =
    m.C0 * (z.nb / _NREF)^m.beta * (T / _TREF)^m.alpha

"""
    PowerLawConductivity(; K0, alpha = -1.0, beta = 0.0)

K = K0 (n_b/n₀)^β (T/10⁹ K)^α  [erg s⁻¹ cm⁻¹ K⁻¹]. Placeholder physics.
"""
Base.@kwdef struct PowerLawConductivity{T} <: AbstractConductivity
    K0::T
    alpha::Float64 = -1.0
    beta::Float64 = 0.0
end
conductivity(m::PowerLawConductivity, T, z) =
    m.K0 * (z.nb / _NREF)^m.beta * (T / _TREF)^m.alpha

"""
    PowerLawEmissivity(; Q0, alpha = 8.0, beta = 0.0, channel = :neutrino)

Q = Q0 (n_b/n₀)^β (T/10⁹ K)^α  [erg cm⁻³ s⁻¹]. With α = 8 it mimics the
temperature dependence of modified Urca. Placeholder physics.
"""
Base.@kwdef struct PowerLawEmissivity{T} <: AbstractEmissivity
    Q0::T
    alpha::Float64 = 8.0
    beta::Float64 = 0.0
    channel::Symbol = :neutrino
end
emissivity(m::PowerLawEmissivity, T, z) =
    m.Q0 * (z.nb / _NREF)^m.beta * (T / _TREF)^m.alpha
channel(m::PowerLawEmissivity) = m.channel

"""
    RedshiftedPowerLawEmissivity(; Q0, alpha = 8.0, channel = :neutrino)

Q = Q0 e^{−2Φ} (T e^Φ / 10⁹ K)^α. For tests only: with a constant heat
capacity, an initially isothermal star stays isothermal and the redshifted
temperature follows an analytic law.
"""
Base.@kwdef struct RedshiftedPowerLawEmissivity{T} <: AbstractEmissivity
    Q0::T
    alpha::Float64 = 8.0
    channel::Symbol = :neutrino
end
emissivity(m::RedshiftedPowerLawEmissivity, T, z) =
    m.Q0 / z.ephi^2 * (T * z.ephi / _TREF)^m.alpha
channel(m::RedshiftedPowerLawEmissivity) = m.channel

"""
    ConstantHeating(; H0, t_on = 0.0, t_off = Inf)

Uniform heating H0 [erg cm⁻³ s⁻¹] between times `t_on` and `t_off` [s].
"""
Base.@kwdef struct ConstantHeating{T} <: AbstractHeating
    H0::T
    t_on::Float64 = 0.0
    t_off::Float64 = Inf
end
heating_rate(m::ConstantHeating, T, z, t) =
    (m.t_on <= t <= m.t_off ? m.H0 : zero(m.H0)) * one(T) * one(t)

register!(:heat_capacity, "power_law", PowerLawHeatCapacity)
register!(:conductivity, "power_law", PowerLawConductivity)
register!(:emissivity, "power_law", PowerLawEmissivity)
register!(:heating, "constant", ConstantHeating)
