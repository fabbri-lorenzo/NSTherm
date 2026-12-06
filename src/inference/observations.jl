# Observed cooling neutron stars and likelihoods for T_s^∞ at an uncertain age.

"""
    AgePrior(kind, center, lo, hi)

Prior of log₁₀(age/yr): `:uniform` on [lo, hi], or `:splitnormal` with mode
`center` and standard deviations `center − lo` (below) and `hi − center`
(above).
"""
struct AgePrior
    kind::Symbol
    center::Float64
    lo::Float64
    hi::Float64
    function AgePrior(kind::Symbol, center::Real, lo::Real, hi::Real)
        kind in (:uniform, :splitnormal) || throw(ArgumentError("kind must be :uniform or :splitnormal"))
        lo < hi || throw(ArgumentError("lo must be < hi"))
        new(kind, center, lo, hi)
    end
end
"""
    uniform_age(lo, hi) -> AgePrior

Prior of log₁₀(age/yr) uniform on [`lo`, `hi`].
"""
uniform_age(lo, hi) = AgePrior(:uniform, (lo + hi) / 2, lo, hi)

"""
    splitnormal_age(c, sm, sp) -> AgePrior

Split-normal prior of log₁₀(age/yr) with mode `c` and standard deviations
`sm` below and `sp` above the mode.
"""
splitnormal_age(c, sm, sp) = AgePrior(:splitnormal, c, c - sm, c + sp)

"""
    CoolingSource(name; log_age, log_Ts, sigma_minus, sigma_plus, note = "")

A neutron star with an age prior (`AgePrior`, in log₁₀ yr) and a measured
log₁₀ T_s^∞ [K] with (asymmetric) 1σ errors in dex, used as a split normal.
"""
struct CoolingSource
    name::String
    age::AgePrior
    log_Ts::Float64
    sigma_minus::Float64
    sigma_plus::Float64
    note::String
end
CoolingSource(name; age::AgePrior, log_Ts, sigma_minus, sigma_plus = sigma_minus, note = "") =
    CoolingSource(String(name), age, log_Ts, sigma_minus, sigma_plus, String(note))

"""
    thesis_sources(; spindown_factor = 3.0) -> Vector{CoolingSource}

The 15 isolated neutron stars of Table 2.3 of K. Yanagi's dissertation
(arXiv:2003.08199; ages, log T_s^∞ and atmosphere models from the references
given there). Kinematic ages are used where available (split normal, or
uniform over a quoted range); otherwise the spin-down age with a factor
`spindown_factor` up and down (uniform in log age), as in the dissertation.
Temperature ranges (PSR B2334+61) are used as centre ± half-width.
"""
function thesis_sources(; spindown_factor::Real = 3.0)
    f = log10(spindown_factor)
    sd(l) = uniform_age(l - f, l + f)
    S(name, age, lT, sm, sp = sm, note = "") = CoolingSource(name; age, log_Ts = lT, sigma_minus = sm, sigma_plus = sp, note)
    return [
        S("PSR J2043+2740", sd(6.1), 5.64, 0.08, 0.08, "H"),
        S("PSR B1055-52", sd(5.7), 5.88, 0.08, 0.08, "BB"),
        S("PSR J0357+3205", sd(5.7), 5.62, 0.08, 0.09, "M+PL"),
        S("PSR J1741-2054", sd(5.6), 5.85, 0.02, 0.03, "BB+PL"),
        S("PSR J0633+1748", sd(5.5), 5.71, 0.01, 0.01, "BB+PL"),
        S("PSR J1740+1000", sd(5.1), 6.04, 0.01, 0.01, "BB"),
        S("PSR B0656+14", sd(5.0), 5.81, 0.01, 0.01, "BB+PL"),
        S("PSR B2334+61", sd(4.6), 5.70, 0.20, 0.20, "M; T range 5.5-5.9"),
        S("PSR J0538+2817", uniform_age(4.3, 4.8), 6.02, 0.02, 0.02, "H; kinematic age"),
        S("XMMU J1732-344", uniform_age(4.0, 4.6), 6.25, 0.01, 0.01, "C; kinematic age"),
        S("PSR B1706-44", sd(4.2), 5.80, 0.13, 0.13, "M+PL"),
        S("PSR B0833-45 (Vela)", splitnormal_age(3.97, 0.24, 0.23), 5.83, 0.02, 0.02, "H; kinematic age"),
        S("PSR J1357-6429", sd(3.9), 5.88, 0.04, 0.03, "H"),
        S("RX J0822-4247", splitnormal_age(3.57, 0.05, 0.04), 6.24, 0.04, 0.04, "H; kinematic age"),
        S("PSR J1119-6127", sd(3.2), 6.09, 0.08, 0.08, "NSA+PL"),
    ]
end

const _GL16 = gauss_legendre(16)

function _age_nodes(a::AgePrior)
    gx, gw = _GL16
    if a.kind === :uniform
        c, h = (a.lo + a.hi) / 2, (a.hi - a.lo) / 2
        return [(c + h * x, w / 2) for (x, w) in zip(gx, gw)]          # weights sum to 1
    end
    sm, sp = a.center - a.lo, a.hi - a.center
    norm = 2 / (sqrt(2π) * (sm + sp))
    nodes = Tuple{Float64,Float64}[]
    for (σ, sgn) in ((sm, -1), (sp, 1))
        h = 2.5σ                       # ±5σ in two halves
        for (x, w) in zip(gx, gw)
            u = h * (x + 1)            # u ∈ [0, 5σ]
            push!(nodes, (a.center + sgn * u, norm * exp(-u^2 / (2σ^2)) * w * h))
        end
    end
    return nodes
end

_logsumexp(v) = (m = maximum(v); m + log(sum(exp.(v .- m))))

"""
    source_loglike(model_logTs, src; sigma_sys = 0.0)

log-likelihood of `src` for a model curve `model_logTs(log10_age)` (log₁₀
T_s^∞), marginalised over the age prior by quadrature (16 Gauss–Legendre
points per uniform range or per half of a split normal). The temperature
error is a split normal with `sigma_sys` (dex) added in quadrature.
"""
function source_loglike(model_logTs, src::CoolingSource; sigma_sys::Real = 0.0)
    terms = map(_age_nodes(src.age)) do (la, w)
        y = model_logTs(la)
        σ = y < src.log_Ts ? src.sigma_minus : src.sigma_plus
        σ2 = σ^2 + sigma_sys^2
        sm = sqrt(src.sigma_minus^2 + sigma_sys^2); sp = sqrt(src.sigma_plus^2 + sigma_sys^2)
        log(w) - (y - src.log_Ts)^2 / (2σ2) + log(2 / (sqrt(2π) * (sm + sp)))
    end
    return _logsumexp(terms)
end
