# Time integration of the full (spatially resolved) model.

"""
    initial_state(model, T0) -> u0

Initial state u = ln T̃. `T0` is a number (uniform redshifted temperature
[K]), a vector of redshifted cell temperatures, or a function `z -> T̃` of the
cell's `ZoneProps`.
"""
function initial_state(model::ThermalModel, T0)
    g = model.grid
    N = ncells(g)
    if T0 isa Real
        return fill(log(T0), N)
    elseif T0 isa AbstractVector
        length(T0) == N || throw(ArgumentError("T0 has length $(length(T0)), grid has $N cells"))
        return log.(collect(T0))
    else
        return [log(T0(z)) for z in g.zones]
    end
end

# Element type of the solution: the state is promoted to the number type of
# the physics parameters (dual numbers when differentiating them).
_state_eltype(model, u0, x0) = promote_type(eltype(u0), numtype(model.physics))

function _ode_problem(model::ThermalModel, u0, xspan)
    N = length(u0)
    T = eltype(u0)
    jp = Tridiagonal(zeros(T, N - 1), zeros(T, N), zeros(T, N - 1))
    f = ODEFunction{true}((du, u, p, x) -> cell_rates!(du, u, p, x);
                          jac = (J, u, p, x) -> tridiagonal_jacobian!(J, u, p, x),
                          tgrad = (dT, u, p, x) -> time_derivative!(dT, u, p, x),
                          jac_prototype = jp)
    return ODEProblem(f, u0, xspan, model)
end

"""
    CoolingResult

Output of [`evolve`](@ref). Times in years, temperatures in K, luminosities in
erg/s (all luminosities redshifted to infinity). Fields:

- `t_yr` : output ages
- `Ttilde` : redshifted temperature profiles (cells × ages; empty if not saved)
- `Tb`, `Ts` : envelope-bottom and surface temperatures (local frame)
- `Ts_inf` : surface temperature at infinity, `Ts e^{Φ(R)}`
- `L_photon` : photon luminosity at infinity
- `L` : luminosity at infinity per emission channel (`Dict{Symbol,Vector}`)
- `L_heating` : total heating power at infinity
- `energy_violation` : relative violation of the global energy balance
  (NaN if not computed)
- `retcode`, `stats` : integrator status and counters
- `provenance` : full description of the run (see `write_result`)
"""
struct CoolingResult{T}
    t_yr::Vector{Float64}
    Ttilde::Matrix{T}
    Tb::Vector{T}
    Ts::Vector{T}
    Ts_inf::Vector{T}
    L_photon::Vector{T}
    L::Dict{Symbol,Vector{T}}
    L_heating::Vector{T}
    energy_violation::Float64
    retcode::String
    stats::Dict{String,Int}
    provenance::Dict{String,Any}
end

"""
    evolve(model; ages_yr, T0 = 1e10, t0_yr = 1e-10, reltol = 1e-6, abstol = 1e-6,
           alg = Rodas5P(), save_profiles = true, energy_check = true,
           maxiters = 10^6) -> CoolingResult

Evolve the star from age `t0_yr` with initial redshifted temperature `T0`
(see [`initial_state`](@ref)) and return the state at the ages `ages_yr`.
The tolerances apply to ln T̃ (so they are relative tolerances on T̃). The
step size is chosen by the integrator's error estimate; output at the
requested ages does not depend on the internal steps.

With `energy_check = true`, the global balance
ΔE^∞ + ∫ (L_γ + Σ L_channels − H) dt = 0
is evaluated (losses integrated over every accepted step with the
integrator's dense output) and reported as `energy_violation`.
"""
function evolve(model::ThermalModel; ages_yr, T0 = 1e10, t0_yr::Real = 1e-10,
                reltol::Real = 1e-6, abstol::Real = 1e-6, alg = Rodas5P(),
                save_profiles::Bool = true, energy_check::Bool = true,
                maxiters::Integer = 1_000_000)
    ages = sort!(collect(Float64, ages_yr))
    ages[1] > t0_yr || throw(ArgumentError("all output ages must be later than t0_yr"))
    x0, x1 = log(yr_to_s(t0_yr)), log(yr_to_s(ages[end]))
    u0 = initial_state(model, T0)
    u0 = convert(Vector{_state_eltype(model, u0, x0)}, u0)

    xs_out = log.(yr_to_s.(ages))
    prob = _ode_problem(model, u0, (x0, x1))
    if energy_check
        # keep every step (landing exactly on the output ages) and the dense
        # interpolant, to integrate the losses step by step
        sol = solve(prob, alg; reltol = reltol, abstol = abstol, tstops = xs_out,
                    save_everystep = true, dense = true, maxiters = maxiters)
    else
        sol = solve(prob, alg; reltol = reltol, abstol = abstol, saveat = xs_out,
                    maxiters = maxiters)
    end
    ok = SciMLBase.successful_retcode(sol)
    ok || @warn "integration stopped: $(sol.retcode) at t = $(s_to_yr(exp(sol.t[end]))) yr"

    index = Dict(x => k for (k, x) in enumerate(sol.t))
    T = eltype(u0)
    N = ncells(model)
    nout = count(x -> haskey(index, x), xs_out)
    Ttil = save_profiles ? Matrix{T}(undef, N, nout) : Matrix{T}(undef, 0, 0)
    Tb, Ts, Tsinf, Lph, LH = (Vector{T}(undef, nout) for _ in 1:5)
    chans = channels(model.physics)
    L = Dict{Symbol,Vector{T}}(c => Vector{T}(undef, nout) for c in chans)
    for (j, x) in enumerate(xs_out[1:nout])
        Tt = exp.(sol.u[index[x]])
        save_profiles && (Ttil[:, j] .= Tt)
        lum = luminosities(model, Tt, exp(x))
        Tb[j], Ts[j], Tsinf[j] = lum.Tb, lum.Ts, lum.Ts * model.grid.ephi_R
        Lph[j], LH[j] = lum.photon, lum.heating
        for c in chans
            L[c][j] = lum.channels[c]
        end
    end

    viol = (energy_check && ok) ? _energy_violation(model, sol) : NaN
    st = sol.stats
    stats = Dict{String,Int}("naccept" => st.naccept, "nreject" => st.nreject,
                             "nf" => st.nf, "njacs" => st.njacs)
    prov = provenance(model; solver = Dict{String,Any}(
        "alg" => string(nameof(typeof(alg))), "reltol" => reltol, "abstol" => abstol,
        "t0_yr" => t0_yr, "T0" => T0 isa Real ? Float64(ForwardDiff.value(T0)) : "profile",
        "retcode" => string(sol.retcode)))
    return CoolingResult{T}(ages[1:nout], Ttil, Tb, Ts, Tsinf, Lph, L, LH, Float64(viol),
                            string(sol.retcode), stats, prov)
end

# ΔE^∞ from the heat capacity between the first and last states; losses
# integrated over each accepted step with 4-point Gauss-Legendre on the
# integrator's dense output.
function _energy_violation(model, sol)
    g, p = model.grid, model.physics
    xg, wg = _GL4
    loss = 0.0
    for k in 1:length(sol.t)-1
        a, b = sol.t[k], sol.t[k+1]
        b > a || continue
        for q in eachindex(xg)
            x = 0.5 * (a + b) + 0.5 * (b - a) * xg[q]
            Tt = ForwardDiff.value.(exp.(sol(x)))
            lum = luminosities(model, Tt, exp(x))
            Lnet = ForwardDiff.value(lum.photon + sum(values(lum.channels); init = 0.0) - lum.heating)
            loss += 0.5 * (b - a) * wg[q] * exp(x) * Lnet
        end
    end
    Ta = ForwardDiff.value.(exp.(sol.u[1]))
    Tz = ForwardDiff.value.(exp.(sol.u[end]))
    dE = 0.0
    for i in 1:ncells(g)
        z = g.zones[i]
        dE += g.dV[i] * g.ephi[i] *
              _thermal_energy_change(T -> ForwardDiff.value(total_heat_capacity(p, T, z)),
                                     Ta[i] / g.ephi[i], Tz[i] / g.ephi[i])
    end
    scale = max(abs(dE), abs(loss))
    return scale > 0 ? abs(dE + loss) / scale : 0.0      # 0/0 when nothing changes (e.g. Insulating, no losses)
end

# ∫_{T1}^{T2} C(T) dT by composite Gauss-Legendre in ln T.
function _thermal_energy_change(C, T1, T2)
    T1 == T2 && return 0.0
    l1, l2 = log(T1), log(T2)
    npan = max(1, ceil(Int, abs(l2 - l1) / 0.25))
    xg, wg = _GL8
    s = 0.0
    for k in 1:npan
        a = l1 + (k - 1) * (l2 - l1) / npan
        b = l1 + k * (l2 - l1) / npan
        for q in eachindex(xg)
            l = 0.5 * (a + b) + 0.5 * (b - a) * xg[q]
            T = exp(l)
            s += 0.5 * (b - a) * wg[q] * C(T) * T
        end
    end
    return s
end

const _GL8 = gauss_legendre(8)
const _GL4 = gauss_legendre(4)

"""
    Ts_inf_at(model, ages_yr; T0 = 1e10, t0_yr = 1e-10, reltol = 1e-8,
              abstol = 1e-8, alg = Rodas5P()) -> Vector

Surface temperature at infinity at `ages_yr`, without diagnostics or
provenance. Differentiable with ForwardDiff with respect to physics
parameters.
"""
function Ts_inf_at(model::ThermalModel, ages_yr; T0 = 1e10, t0_yr::Real = 1e-10,
                   reltol::Real = 1e-8, abstol::Real = 1e-8, alg = Rodas5P())
    ages = collect(Float64, ages_yr)
    all(>(t0_yr), ages) || throw(ArgumentError("all ages must be later than t0_yr = $t0_yr yr"))
    x0 = log(yr_to_s(t0_yr))
    xs = log.(yr_to_s.(ages))
    u0 = initial_state(model, T0)
    u0 = convert(Vector{_state_eltype(model, u0, x0)}, u0)
    sol = solve(_ode_problem(model, u0, (x0, maximum(xs))), alg;
                reltol = reltol, abstol = abstol, saveat = sort(xs))
    SciMLBase.successful_retcode(sol) ||
        error("Ts_inf_at: integration stopped ($(sol.retcode)) at t = $(s_to_yr(exp(sol.t[end]))) yr")
    g = model.grid
    return map(xs) do x
        k = findfirst(==(x), sol.t)
        luminosities(model, exp.(sol.u[k]), exp(x)).Ts * g.ephi_R
    end
end
