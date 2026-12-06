# Semi-discrete heat equation on the Lagrangian grid.
#
# Continuous equations (a = enclosed baryon number, T̃ = T e^Φ, L̃ = L e^{2Φ}):
#   ∂L̃/∂a = −(1/n_b) [ C_V ∂T̃/∂t + e^{2Φ} (Q − H) ]
#   L̃     = −(4πr²)² n_b K e^Φ ∂T̃/∂a
# Finite volumes (cell i with proper volume ΔV_i):
#   ΔV_i C_i dT̃_i/dt = −(L̃_{i+1/2} − L̃_{i−1/2}) − ΔV_i e^{2Φ_i} (Q_i − H_i)
# with L̃_{1/2} = 0 at the centre and L̃_{N+1/2} = e^{2Φ(R)} 4πσR²T_s⁴ from the
# envelope model. The temperature T_b at the outer face (ρ = ρ_b) follows from
# flux continuity across the outer half cell:
#   g_b K_N (T̃_N − T̃_b) = L̃_s(T_b),   g_b = (4πr²)² n_b e^Φ / (a_b − a_N),
# solved by Newton's method (see `boundary_temperature`).
# The redshifted thermal energy Σ ΔV_i e^{Φ_i} U_i is then conserved exactly by
# the spatial discretisation, up to the boundary and source terms.
#
# The state is u_i = ln T̃_i and the independent variable is x = ln(t / 1 s).

"""
    ThermalModel(grid, physics)

A grid and a physics bundle. Checks that the envelope model's reference
density, if it has one, matches the grid's outer boundary ρ_b.
"""
struct ThermalModel{G<:Grid,P<:Physics}
    grid::G
    physics::P
    function ThermalModel(g::G, p::P) where {G<:Grid,P<:Physics}
        ρe = envelope_density(p.envelope)
        if ρe !== nothing && abs(log(ρe / g.rho_b)) > 1e-6
            throw(ArgumentError(@sprintf(
                "envelope model %s defines T_b at ρ = %.3g g/cm³ but the grid boundary is ρ_b = %.3g g/cm³",
                label(p.envelope), ρe, g.rho_b)))
        end
        new{G,P}(g, p)
    end
end

ncells(m::ThermalModel) = ncells(m.grid)

"""
    cell_rates!(du, u, model, x)

Right-hand side du/dx for u = ln T̃ and x = ln(t/s). Generic in the element
types of `u` and `x`.
"""
function cell_rates!(du, u, model::ThermalModel, x)
    g, p = model.grid, model.physics
    N = length(u)
    t = exp(x)
    E = promote_type(eltype(u), typeof(x), numtype(p))
    Tt = Vector{E}(undef, N)                    # redshifted temperatures
    @inbounds for i in 1:N
        Tt[i] = exp(u[i])
    end
    C = Vector{E}(undef, N)
    K = Vector{E}(undef, N)
    S = Vector{E}(undef, N)                     # e^{2Φ}(Q − H)
    @inbounds for i in 1:N
        z = g.zones[i]
        T = Tt[i] / g.ephi[i]
        C[i] = total_heat_capacity(p, T, z)
        K[i] = total_conductivity(p, T, z)
        S[i] = g.e2phi[i] * (total_emissivity(p, T, z) - total_heating(p, T, z, t))
    end
    # Face luminosities: Lf[f] for faces f = 1..N+1
    Lin = zero(E)                              # centre
    @inbounds for i in 1:N
        if i < N
            Kf = (g.wL[i] + g.wR[i]) / (g.wL[i] / K[i] + g.wR[i] / K[i+1])
            Lout = -g.gface[i] * Kf * (Tt[i+1] - Tt[i])
        else
            Ttb = boundary_temperature(p.envelope, g, Tt[N], K[N])
            Lout = surface_luminosity(p.envelope, Ttb / g.ephi_b, g)
        end
        du[i] = t * (-(Lout - Lin) / g.dV[i] - S[i]) / (C[i] * Tt[i])
        Lin = Lout
    end
    return du
end

_val(x::ForwardDiff.Dual) = _val(ForwardDiff.value(x))
_val(x::Real) = x

"""
    boundary_temperature(env, grid, TtN, KN) -> T̃_b

Redshifted temperature at the outer face, from flux continuity
g_b K_N (T̃_N − T̃_b) = L̃_s(T̃_b e^{−Φ_b}). The residual is concave and
decreasing in T̃_b, so Newton's method started at T̃_N converges
monotonically from above. Generic in the number type (derivatives of the
solution are exact once the iteration has converged).
"""
function boundary_temperature(env::AbstractEnvelope, g::Grid, TtN, KN)
    gK = g.gsurf * KN
    Ls(y) = surface_luminosity(env, y / g.ephi_b, g)
    y = TtN
    extra = 0
    for _ in 1:50
        F = gK * (TtN - y) - Ls(y)
        dy = F / (gK + ForwardDiff.derivative(Ls, y))
        y += dy
        if abs(_val(dy)) <= 1e-14 * abs(_val(y))
            extra += 1
            extra == 2 && break
        end
    end
    return y
end
boundary_temperature(::Insulating, g::Grid, TtN, KN) = TtN

"""
    luminosities(model, Tt, t) -> NamedTuple

Redshifted luminosities [erg/s] for redshifted cell temperatures `Tt` at time
`t` [s]: `photon`, `heating`, one entry per emissivity channel in `channels`,
plus `Tb` (local) and `Ts` (local).
"""
function luminosities(model::ThermalModel, Tt::AbstractVector, t)
    g, p = model.grid, model.physics
    chans = channels(p)
    Lch = Dict{Symbol,Any}(c => zero(eltype(Tt)) for c in chans)
    H = zero(eltype(Tt)) * zero(t)
    for i in eachindex(Tt)
        z = g.zones[i]
        T = Tt[i] / g.ephi[i]
        w = g.dV[i] * g.e2phi[i]
        for m in p.emissivity
            Lch[channel(m)] += w * emissivity(m, T, z)
        end
        H += w * total_heating(p, T, z, t)
    end
    N = length(Tt)
    KN = total_conductivity(p, Tt[N] / g.ephi[N], g.zones[N])
    Tb = boundary_temperature(p.envelope, g, Tt[N], KN) / g.ephi_b
    Ts = surface_temperature(p.envelope, Tb, g.gs)
    Lph = surface_luminosity(p.envelope, Tb, g)
    return (photon = Lph, heating = H, channels = Lch, Tb = Tb, Ts = Ts)
end

"""
    module_luminosities(model, res) -> Vector{Pair{String,Vector}}

Redshifted luminosity [erg/s] of each emissivity module of `model` at the
output ages of `res` (needs the saved profiles, `evolve(...; save_profiles = true)`,
the default). Keys are the module labels (e.g. `"AxionPBF(p1S0)"`), in the order
of `model.physics.emissivity`; repeated labels get a suffix `#2`, `#3`, ….
"""
function module_luminosities(model::ThermalModel, res)
    size(res.Ttilde, 2) == length(res.t_yr) ||
        throw(ArgumentError("the result has no saved temperature profiles"))
    g = model.grid
    out = Pair{String,Vector{Float64}}[]
    seen = Dict{String,Int}()
    for m in model.physics.emissivity
        lab = label(m)
        seen[lab] = get(seen, lab, 0) + 1
        seen[lab] > 1 && (lab *= "#" * string(seen[lab]))
        L = zeros(length(res.t_yr))
        for j in eachindex(res.t_yr), i in 1:ncells(model)
            T = Float64(ForwardDiff.value(res.Ttilde[i, j])) / g.ephi[i]
            L[j] += g.dV[i] * g.e2phi[i] * Float64(ForwardDiff.value(emissivity(m, T, g.zones[i])))
        end
        push!(out, lab => L)
    end
    return out
end
