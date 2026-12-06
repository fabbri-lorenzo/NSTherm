# Fast late-age cooling curves from the isothermal reduced model with a
# stationary heat-blanketing layer.
#
# After thermal relaxation the core and most of the crust share one redshifted
# temperature T̃, and C_tot(T̃) dT̃/dt = −L^∞. The outer crust between the
# envelope boundary ρ_b and the isothermal interior still carries the surface
# luminosity with a temperature gradient (up to ~10 % in T̃ for accreted
# envelopes); its heat capacity and neutrino emission are negligible, so it is
# treated as a stationary layer: with constant luminosity L through the crust
# cells (the full model's discrete conduction), the interior temperature is a
# function of the boundary temperature and the flux, T̃ = T̃_b exp(G(ln T̃_b, L)).
# G is tabulated once per star; the envelope then gives L = L_γ(T̃_b; η) and
# the age is a quadrature in u = ln T̃_b,
#     t(u) = ∫_u^{u_max} C_tot(T̃) T̃ (d ln T̃/du) / (L_ν + s L_a + L_γ) du ,
# so a curve costs ~ms and is differentiable in the envelope parameters, the
# axion scale s = (f_a,ref/f_a)² and (between tables) the mass.

const _GL4_X = let a = sqrt(3 / 7 - 2 / 7 * sqrt(6 / 5)), b = sqrt(3 / 7 + 2 / 7 * sqrt(6 / 5))
    ((1 - b) / 2, (1 - a) / 2, (1 + a) / 2, (1 + b) / 2)
end
const _GL4_W = let wa = (18 + sqrt(30)) / 36, wb = (18 - sqrt(30)) / 36
    (wb / 2, wa / 2, wa / 2, wb / 2)
end

"""
    IsothermalTable

Tabulated isothermal reduced model of one star:
- `lnT`, `lnC`, `lnLnu`, `lnLax`: logarithms of C_tot [erg K⁻¹] and of the
  neutrino and axion luminosities at infinity [erg s⁻¹] on a uniform ln T̃ grid;
- `u`, `lhat`, `G`: the stationary outer layer, ln T̃ − ln T̃_b on a grid of
  u = ln T̃_b and l̂ = ln L − `layer_slope` u (L the luminosity at infinity);
- `M` [M☉], `R` [cm], `gs`, `ephi_R`, `ephi_b` for the envelope.
Build with [`isothermal_table`](@ref); curves with [`isothermal_curve`](@ref).
"""
struct IsothermalTable{T}
    lnT::Vector{Float64}
    lnC::Vector{T}
    lnLnu::Vector{T}
    lnLax::Vector{T}
    u::Vector{Float64}
    lhat::Vector{Float64}
    layer_slope::Float64
    G::Matrix{T}
    M::T
    R::T
    gs::T
    ephi_R::T
    ephi_b::T
    label::String
end

function _iso_sums(model::ThermalModel, Tt)
    g, p = model.grid, model.physics
    C = 0.0; Lnu = 0.0; Lax = 0.0
    for i in 1:ncells(g)
        z = g.zones[i]
        T = Tt / g.ephi[i]
        C += g.dV[i] * total_heat_capacity(p, T, z)
        w = g.dV[i] * g.e2phi[i]
        for m in p.emissivity
            q = w * emissivity(m, T, z)
            channel(m) === :axion ? (Lax += q) : (Lnu += q)
        end
    end
    return C, Lnu, Lax
end

# Newton on x = ln T̃ for an increasing residual f, started just above x0
function _layer_solve(f, x0)
    x = x0
    for _ in 1:60
        F = f(x)
        dx = -F / ForwardDiff.derivative(f, x)
        x += clamp(dx, -0.5, 0.5)
        abs(dx) < 1e-12 && break
    end
    return x
end

# Stationary layer: interior T̃ for boundary temperature T̃_b and luminosity L
# (at infinity), integrating the full model's face conduction inward through
# the crust cells to the first core cell. Returns ln(T̃_inner/T̃_b).
function _layer_G(model::ThermalModel, Ttb, L)
    g, p = model.grid, model.physics
    N = ncells(g)
    K(i, Tt) = total_conductivity(p, Tt / g.ephi[i], g.zones[i])
    # outer cell: L = gsurf K_N (T̃_N − T̃_b)
    T_out = exp(_layer_solve(x -> g.gsurf * K(N, exp(x)) * (exp(x) - Ttb) - L, log(Ttb) + 1e-6))
    i = N
    while i > 1 && g.zones[i].region != CORE
        Ko = K(i, T_out)
        xi = _layer_solve(x -> begin
                              Ki = K(i - 1, exp(x))
                              Kf = (g.wL[i-1] + g.wR[i-1]) / (g.wL[i-1] / Ki + g.wR[i-1] / Ko)
                              g.gface[i-1] * Kf * (exp(x) - T_out) - L
                          end, log(T_out) + 1e-6)
        T_out = exp(xi)
        i -= 1
    end
    return log(T_out / Ttb)
end

"""
    isothermal_table(model; Tmin = 1e5, Tmax = 1e10, n = 301, nu = 141, nl = 13,
                     flux_envelopes = (model.physics.envelope,), lhat_range = nothing,
                     layer_slope = 2.2) -> IsothermalTable

Tabulate the isothermal reduced model of `model` for T̃ ∈ [Tmin, Tmax] (n
nodes, uniform in ln T̃) and the stationary outer layer on `nu` values of
ln T̃_b ∈ [ln(Tmin/5), ln Tmax] and `nl` values of l̂ = ln L − 2.2 ln T̃_b.
The range of l̂ covers the luminosities of `flux_envelopes` (e.g. the
extreme compositions to be sampled) with a margin of ±1.5, or is given as
`lhat_range` (needed to build tables of several masses on one grid).
Heating modules are not supported (they depend on time). Channels other
than `:axion` are counted as neutrino losses.
"""
function isothermal_table(model::ThermalModel; Tmin::Real = 1e5, Tmax::Real = 1e10, n::Integer = 301,
                          nu::Integer = 141, nl::Integer = 13, flux_envelopes = (model.physics.envelope,),
                          lhat_range = nothing, layer_slope::Real = 2.2, label::AbstractString = "")
    isempty(_tuple(model.physics.heating)) ||
        throw(ArgumentError("isothermal_table: heating sources are not supported"))
    g = model.grid
    lnT = collect(range(log(Tmin), log(Tmax); length = n))
    S = [_iso_sums(model, exp(x)) for x in lnT]
    lg(v) = log(max(v, 1e-300))
    lnC = [lg(s[1]) for s in S]; lnLnu = [lg(s[2]) for s in S]; lnLax = [lg(s[3]) for s in S]
    u = collect(range(log(Tmin / 5), log(Tmax); length = nu))
    lo, hi = lhat_range === nothing ? layer_lhat_range(g, flux_envelopes; Tmin, Tmax, layer_slope) :
             Float64.(lhat_range)
    lhat = collect(range(lo, hi; length = nl))
    G = [_layer_G(model, exp(x), exp(l + layer_slope * x)) for x in u, l in lhat]
    return IsothermalTable(lnT, lnC, lnLnu, lnLax, u, lhat, Float64(layer_slope), G, g.M / Const.Msun, g.R,
                           g.gs, g.ephi_R, g.ephi_b, String(label))
end

"""
    layer_lhat_range(grids, envelopes; Tmin = 1e5, Tmax = 1e10, layer_slope = 2.2) -> (lo, hi)

Range of l̂ = ln L − 2.2 ln T̃_b that covers the photon luminosities of all
`envelopes` on all `grids` (one or several, e.g. the masses of an
[`IsothermalTableSet`](@ref)) for T̃_b ∈ [Tmin/5, Tmax], with a margin of
±1.5, rounded outward to integers.
"""
function layer_lhat_range(grids, envelopes; Tmin::Real = 1e5, Tmax::Real = 1e10, layer_slope::Real = 2.2)
    u = range(log(Tmin / 5), log(Tmax); length = 141)
    lh = [log(surface_luminosity(e, exp(x) / g.ephi_b, g)) - layer_slope * x
          for g in _tuple(grids) for e in _tuple(envelopes) for x in u]
    lh = filter(isfinite, lh)
    return floor(minimum(lh) - 1.5), ceil(maximum(lh) + 1.5)
end
layer_lhat_range(grids::AbstractVector, envelopes; kw...) = layer_lhat_range(Tuple(grids), envelopes; kw...)

# cubic Hermite on a uniform grid with centred-difference slopes (one-sided at the ends)
@inline function _uniform_cubic(x0, h, y::AbstractVector, x)
    n = length(y)
    s = (x - x0) / h
    k = clamp(floor(Int, ForwardDiff.value(s)) + 1, 1, n - 1)
    τ = s - (k - 1)
    d(j) = j == 1 ? y[2] - y[1] : j == n ? y[n] - y[n-1] : (y[j+1] - y[j-1]) / 2
    h00 = (1 + 2τ) * (1 - τ)^2; h10 = τ * (1 - τ)^2; h01 = τ^2 * (3 - 2τ); h11 = τ^2 * (τ - 1)
    return h00 * y[k] + h10 * d(k) + h01 * y[k+1] + h11 * d(k + 1)
end

function _layer_lnT(tab::IsothermalTable, u, lnL)
    lh = lnL - tab.layer_slope * u
    hu = tab.u[2] - tab.u[1]; hl = tab.lhat[2] - tab.lhat[1]
    # interpolate in l̂ on the four u rows around u, then in u
    s = (u - tab.u[1]) / hu
    k = clamp(floor(Int, ForwardDiff.value(s)) + 1, 2, length(tab.u) - 2)
    rows = [_uniform_cubic(tab.lhat[1], hl, view(tab.G, j, :), lh) for j in k-1:k+2]
    return u + _uniform_cubic(tab.u[k-1], hu, rows, u)
end

_lnT_at(tab::IsothermalTable, y, x) = _uniform_cubic(tab.lnT[1], tab.lnT[2] - tab.lnT[1], y, x)

"""
    IsothermalCurve

Age–temperature relation of the isothermal model for one envelope and axion
scale: node values of u = ln T̃_b, ln t [yr] and d ln t/du for cubic Hermite
inversion. Query with [`Ts_inf_isothermal`](@ref) or [`Ttilde_isothermal`](@ref).
"""
struct IsothermalCurve{T,E,TT}
    u::Vector{Float64}
    lnt::Vector{T}
    dlnt_du::Vector{T}
    envelope::E
    tab::TT
end

"""
    isothermal_curve(tab, envelope; axion_scale = 1.0, t_max_yr = 1e-10, nint = 160) -> IsothermalCurve

Cooling curve of the table's star with `envelope` (any envelope model; its
parameters may be dual numbers) and axion luminosity multiplied by
`axion_scale` (= (f_a,ref/f_a)² for fixed C_N). The age is `t_max_yr` when
the interior is at the table's T̃_max; `nint` intervals in ln T̃_b with four
Gauss–Legendre points each.
"""
function isothermal_curve(tab::IsothermalTable, envelope; axion_scale = 1.0, t_max_yr::Real = 1e-10,
                          nint::Integer = 160)
    geo = (gs = tab.gs, R = tab.R, ephi_R = tab.ephi_R)
    lnLg(u) = log(surface_luminosity(envelope, exp(u) / tab.ephi_b, geo))
    lnTt(u) = _layer_lnT(tab, u, lnLg(u))
    function rate(u)                      # |dt/du| [s]
        x = lnTt(u)
        dx = ForwardDiff.derivative(lnTt, u)
        C = exp(_lnT_at(tab, tab.lnC, x))
        L = exp(_lnT_at(tab, tab.lnLnu, x)) + axion_scale * exp(_lnT_at(tab, tab.lnLax, x)) + exp(lnLg(u))
        return C * exp(x) * dx / L
    end
    # u range: interior T̃ within the table
    root(f) = (a = tab.u[2]; b = tab.u[end-1];
               for _ in 1:80; m = (a + b) / 2; f(m) < 0 ? (a = m) : (b = m); end; (a + b) / 2)
    ua = root(u -> ForwardDiff.value(lnTt(u)) - tab.lnT[1])
    ub = root(u -> ForwardDiff.value(lnTt(u)) - tab.lnT[end])
    un = collect(range(ua, ub; length = nint + 1))
    h = un[2] - un[1]
    rn = [rate(x) for x in un]
    T = eltype(rn)
    t = Vector{T}(undef, nint + 1)
    t[end] = convert(T, yr_to_s(t_max_yr))
    for k in nint:-1:1
        s = zero(T)
        for j in 1:4
            s += _GL4_W[j] * rate(un[k] + _GL4_X[j] * h)
        end
        t[k] = t[k+1] + h * s
    end
    lnt = log.(s_to_yr.(t))
    dlnt = [-rn[k] / t[k] for k in eachindex(t)]     # d ln t / du
    return IsothermalCurve(un, lnt, dlnt, envelope, tab)
end

function _u_at(c::IsothermalCurve, age_yr)
    x = log(age_yr)
    n = length(c.lnt)
    # lnt decreases with u (index); beyond the oldest node, linear with the end slope
    x > c.lnt[1] && return c.u[1] + (x - c.lnt[1]) / c.dlnt_du[1]
    x < c.lnt[n] && throw(DomainError(age_yr, "age below the start of the curve"))
    xv = ForwardDiff.value(x)
    lo, hi = 1, n
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        ForwardDiff.value(c.lnt[mid]) >= xv ? (lo = mid) : (hi = mid)
    end
    k = lo
    # cubic Hermite for u(ln t) between nodes k+1 (younger) and k, slopes du/d ln t
    x0, x1 = c.lnt[k+1], c.lnt[k]
    y0, y1 = c.u[k+1], c.u[k]
    d0, d1 = 1 / c.dlnt_du[k+1], 1 / c.dlnt_du[k]
    Δ = x1 - x0
    τ = (x - x0) / Δ
    h00 = (1 + 2τ) * (1 - τ)^2; h10 = τ * (1 - τ)^2; h01 = τ^2 * (3 - 2τ); h11 = τ^2 * (τ - 1)
    return h00 * y0 + h10 * Δ * d0 + h01 * y1 + h11 * Δ * d1
end

"""
    Ts_inf_isothermal(curve, age_yr)

Redshifted surface temperature T_s^∞ [K] at `age_yr`.
"""
function Ts_inf_isothermal(c::IsothermalCurve, age_yr)
    u = _u_at(c, age_yr)
    return surface_temperature(c.envelope, exp(u) / c.tab.ephi_b, c.tab.gs) * c.tab.ephi_R
end

"""
    Ttilde_isothermal(curve, age_yr)

Redshifted interior temperature T̃ [K] at `age_yr` (below the stationary layer).
"""
function Ttilde_isothermal(c::IsothermalCurve, age_yr)
    u = _u_at(c, age_yr)
    geo = (gs = c.tab.gs, R = c.tab.R, ephi_R = c.tab.ephi_R)
    return exp(_layer_lnT(c.tab, u, log(surface_luminosity(c.envelope, exp(u) / c.tab.ephi_b, geo))))
end

"""
    IsothermalTableSet(tables)

Tables of the same microphysics for several masses, on common grids (build
them with the same `Tmin`, `Tmax`, `n`, `nu`, `nl` and an explicit
`lhat_range`). `table_at(set, M)` interpolates them in M (monotone cubic,
Steffen slopes), so that curves are differentiable with respect to the mass.
"""
struct IsothermalTableSet
    M::Vector{Float64}
    proto::IsothermalTable{Float64}
    Y::Matrix{Float64}        # [lnC; lnLnu; lnLax; vec(G)] × masses
    D::Matrix{Float64}
    S::Matrix{Float64}        # [R, gs, ephi_R, ephi_b] × masses
    DS::Matrix{Float64}
    function IsothermalTableSet(tables::AbstractVector)
        p = sortperm([t.M for t in tables])
        ts = collect(tables[p])
        length(ts) >= 2 || throw(ArgumentError("need at least two tables"))
        all(t -> t.lnT == ts[1].lnT && t.u == ts[1].u && t.lhat == ts[1].lhat &&
                 t.layer_slope == ts[1].layer_slope, ts) ||
            throw(ArgumentError("tables must share the temperature and layer grids (pass lhat_range)"))
        M = [t.M for t in ts]
        Y = reduce(hcat, [vcat(t.lnC, t.lnLnu, t.lnLax, vec(t.G)) for t in ts])
        S = reduce(hcat, [[t.R, t.gs, t.ephi_R, t.ephi_b] for t in ts])
        slopes(A) = permutedims(reduce(hcat, [SteffenInterpolant(M, A[i, :]).d for i in 1:size(A, 1)]))
        new(M, ts[1], Y, slopes(Y), S, slopes(S))
    end
end

function _hermite_rows(M, Y, D, m)
    j = clamp(searchsortedlast(M, ForwardDiff.value(m)), 1, length(M) - 1)
    h = M[j+1] - M[j]
    τ = (m - M[j]) / h
    h00 = (1 + 2τ) * (1 - τ)^2; h10 = τ * (1 - τ)^2; h01 = τ^2 * (3 - 2τ); h11 = τ^2 * (τ - 1)
    return [h00 * Y[i, j] + h10 * h * D[i, j] + h01 * Y[i, j+1] + h11 * h * D[i, j+1] for i in 1:size(Y, 1)]
end

"""
    table_at(set, M) -> IsothermalTable

Table at mass `M` [M☉] (may be a dual number) interpolated between the masses
of `set`.
"""
function table_at(set::IsothermalTableSet, m)
    tol = 1e-6 * set.M[end]                   # tables are at the TOV masses (target ± 1e-8)
    (ForwardDiff.value(m) >= set.M[1] - tol && ForwardDiff.value(m) <= set.M[end] + tol) ||
        throw(DomainError(m, "mass outside the tabulated range $(set.M[1]) – $(set.M[end])"))
    y = _hermite_rows(set.M, set.Y, set.D, m)
    s = _hermite_rows(set.M, set.S, set.DS, m)
    t1 = set.proto
    n = length(t1.lnT)
    T = promote_type(eltype(y), eltype(s))
    G = reshape(convert(Vector{T}, y[3n+1:end]), size(t1.G))
    return IsothermalTable{T}(t1.lnT, y[1:n], y[n+1:2n], y[2n+1:3n], t1.u, t1.lhat, t1.layer_slope, G,
                              convert(T, m), s[1], s[2], s[3], s[4], "interpolated")
end
